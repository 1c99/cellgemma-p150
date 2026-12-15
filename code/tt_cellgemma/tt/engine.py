"""Generation on the p150: host token and per-layer embeddings, one prefill, then greedy decode.

Gemma-4 E4B feeds every decoder layer a per-layer input (PLI) computed on the host from the token id and its embedding
(upstream `_compute_per_layer_inputs`, replaced at build by `host/pli.py`). Prefill passes the padded ids and
embeddings so upstream builds the PLI rows; decode copies the token embedding and the [1, 1, layers, 256] PLI into the
step's device inputs.

Decode runs eagerly or by replaying a metal trace captured for the request: the first decode step runs eagerly, the
same step is captured right after it, replays serve the remaining steps, and the trace is released when the request
ends, also on failure. No trace is alive while a prefill allocates on the device.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

TILE = 32


def padded_len(n: int) -> int:
    """Prefill length bucket: the next power of two, at least 128."""
    return max(128, 1 << (n - 1).bit_length())


class _RowSlice:
    """The final norm, followed by a cut to the tile-aligned rows [start, end) so the lm_head sees only those."""

    def __init__(self, norm, start: int, end: int):
        self.norm, self.start, self.end = norm, start, end

    def forward(self, x):
        import ttnn

        y = self.norm.forward(x)
        out = ttnn.slice(y, (0, 0, self.start, 0), (1, 1, self.end, y.shape[-1]))
        y.deallocate(True)
        return out


@dataclass
class Generation:
    tokens: list[int]
    timing_ms: dict[str, float] = field(default_factory=dict)


class Engine:
    def __init__(self, mesh, model, args, kv, page_table, trace_decode: bool = True):
        self.mesh, self.model, self.args, self.kv, self.page_table = mesh, model, args, kv, page_table
        self.trace_decode = trace_decode
        self._trace = None

    @property
    def vocab(self) -> int:
        return self.args.vocab_size

    def host_embeds(self, ids: torch.Tensor) -> torch.Tensor:
        """Token embedding x sqrt(hidden) [S, hidden], fp32, as the official model."""
        return F.embedding(ids.reshape(-1).long(), self.model._embed_weight_cpu).float() * self.model.embed_scale

    def host_per_layer_inputs(self, ids: torch.Tensor) -> torch.Tensor:
        """The per-layer inputs [S, layers * 256] the device gets (bf16, `host/pli.py`)."""
        ids = ids.reshape(1, -1)
        pli = self.model._compute_per_layer_inputs(ids.int(), self.host_embeds(ids)[None])
        return torch.cat([p[0] for p in pli], dim=-1).float()

    def prefill(self, ids: torch.Tensor, last_only: bool = True, embeds: torch.Tensor | None = None,
                rows_from: int | None = None) -> torch.Tensor:
        """Logits of a prefill over `ids` [S]: the last position [1, vocab] with `last_only`, else the positions from
        `rows_from` (default 0) to the end [S - rows_from, vocab]; the lm_head then runs on those rows only (a 282k
        vocab over a padded 8k prompt would be 4.6 GB). `embeds` [S, hidden] replaces the token embeddings (golden
        feeds); the PLI still comes from ids."""
        import ttnn

        ids = ids.reshape(-1).long()
        rows = ids.shape[0]
        pad = padded_len(rows) - rows
        ids_p = F.pad(ids, (0, pad))
        e = self.host_embeds(ids_p)
        x = e if embeds is None else F.pad(embeds.float().reshape(rows, -1), (0, 0, 0, pad))
        x_tt = ttnn.from_torch(x.reshape(1, 1, *x.shape).to(torch.bfloat16), device=self.mesh,
                               layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        start = 0 if last_only else (rows_from or 0) // TILE * TILE
        norm = self.model.norm
        if not last_only:
            self.model.norm = _RowSlice(norm, start, -(-rows // TILE) * TILE)
        try:
            logits = self.model.ttnn_prefill_forward(
                x_tt, page_table=self.page_table, kv_cache=self.kv, input_ids_torch=ids_p[None].int(),
                embeds_torch=e[None], get_last_token=rows - 1 if last_only else -1)
        finally:
            self.model.norm = norm
        out = ttnn.to_torch(logits).float()
        logits.deallocate(True)
        out = out.reshape(-1, out.shape[-1])[:, : self.vocab]
        if last_only:
            return out[(rows - 1) % TILE][None]
        return out[(rows_from or 0) - start: rows - start]

    def _decode_inputs(self, token: int, pos: int):
        import ttnn

        embeds, pli = self.model.compute_host_embeddings(token)
        return (ttnn.from_torch(embeds, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                ttnn.from_torch(pli.to(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                ttnn.from_torch(F.pad(torch.tensor([[pos]], dtype=torch.int32), (0, 31)),
                                layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32),
                ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT,
                                dtype=ttnn.int32))

    def _decode_forward(self, x, pli, p, p32):
        logits, _ = self.model.ttnn_decode_forward(x=x, current_pos=p, rot_mat_idxs=p32, page_table=self.page_table,
                                                   kv_cache=self.kv, pli_combined=pli)
        return logits

    def _read(self, logits) -> torch.Tensor:
        import ttnn

        return ttnn.to_torch(logits).float().reshape(-1)[: self.vocab]

    def decode(self, token: int, pos: int) -> torch.Tensor:
        """Logits [vocab] of one decode step: `token` at position `pos`."""
        import ttnn

        if self._trace is not None:
            trace, dev, out = self._trace
            for h, d in zip(self._decode_inputs(token, pos), dev):
                ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
            return self._read(out)
        logits = self._decode_forward(*[h.to(self.mesh) for h in self._decode_inputs(token, pos)])
        out = self._read(logits)
        logits.deallocate(True)
        return out

    def capture_decode(self, token: int, pos: int) -> torch.Tensor:
        """Logits of the step `token` at `pos` run eagerly (compiling every program), then the same step captured as
        the trace `decode` replays until `release_trace`. A failed capture is ended and released before re-raising."""
        import ttnn

        dev = [h.to(self.mesh) for h in self._decode_inputs(token, pos)]
        logits = self._decode_forward(*dev)
        first = self._read(logits)
        logits.deallocate(True)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            out = self._decode_forward(*dev)
            ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        except BaseException:
            with contextlib.suppress(Exception):
                ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
            with contextlib.suppress(Exception):
                ttnn.release_trace(self.mesh, trace)
            raise
        self._trace = (trace, dev, out)
        return first

    def release_trace(self) -> None:
        import ttnn

        if self._trace is not None:
            ttnn.release_trace(self.mesh, self._trace[0])
            self._trace = None

    def generate(self, ids: torch.Tensor, max_new_tokens: int, stops: set[int], check=None) -> Generation:
        """Greedy decoding until a stop id or `max_new_tokens`. `check(name, tensor)` sees every logits row."""
        ids = ids.reshape(-1)
        n = ids.shape[0]
        if n + max_new_tokens > self.args.max_seq_len:
            raise ValueError(f"{n} prompt tokens + {max_new_tokens} new exceed max_seq_len {self.args.max_seq_len}")
        t1 = time.perf_counter()
        last = self.prefill(ids)[0]
        if check:
            check("logits", last)
        t2 = time.perf_counter()
        tokens = [int(last.argmax())]
        try:
            while len(tokens) < max_new_tokens and tokens[-1] not in stops:
                pos = n + len(tokens) - 1
                if self.trace_decode and self._trace is None:
                    out = self.capture_decode(tokens[-1], pos)
                else:
                    out = self.decode(tokens[-1], pos)
                if check:
                    check("logits", out)
                tokens.append(int(out.argmax()))
        finally:
            self.release_trace()
        t3 = time.perf_counter()
        steps = max(1, len(tokens) - 1)
        return Generation(tokens, {"prefill": round((t2 - t1) * 1e3, 3), "decode": round((t3 - t2) * 1e3, 3),
                                   "decode_per_token": round((t3 - t2) * 1e3 / steps, 3)})
