"""The CellGemma decoder on the p150 against the fp32 goldens: per-stage, chained, teacher-forced and decode metrics.

  flock ~/.p150.lock python code/scripts/run_text_stages.py --sample tahoe_panobinostat \
      --out packaging/evidence/p150/text_stages.bf16.tahoe_panobinostat.json

Runs, all in one device session:
  isolated  every layer fed its golden input; attention, MLP and layer output per layer
  chained   host embeddings and per-layer inputs, no golden feeds; every stage and the prompt's last logits
  teacher   prefill over the prompt and the first golden answer tokens; logits on the answer rows
  decode    prefill the prompt, decode the golden answer tokens (step logits), then free greedy decoding to the
            golden length, compared token by token and as ranked genes
  trace     free greedy again with a traced decode; every step's logits must equal the eager ones bit for bit
--control picks a negative control that must fail the gates (see CONTROLS).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cellgemma.compare import gene_agreement, metric, near_tie_agreement, pcc, top1_agreement  # noqa: E402

DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))
RUNS = ("isolated", "chained", "teacher", "decode", "trace")
# no_pli: per-layer inputs dropped (zeros); mlp_next_layer: layer i runs layer i+1's MLP; no_kv_share: the KV-shared
# layers attend to their own (zero-weight) K/V instead of the source layer's.
CONTROLS = ("none", "no_pli", "mlp_next_layer", "no_kv_share")


class Golden:
    """Golden tensors read from the safetensors file on access, so a run holds only the tensors it compares (the
    whole file is about 6 GB)."""

    def __init__(self, path: Path):
        from safetensors import safe_open

        self._f = safe_open(path, "pt")
        self._keys = set(self._f.keys())

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._f.get_tensor(key)

    def __contains__(self, key: object) -> bool:
        return key in self._keys


def load_golden(sample: str) -> tuple[Golden, dict]:
    d = DATA / "goldens" / f"{sample}.float32"
    return Golden(d / "golden.safetensors"), json.loads((d / "golden.json").read_text())


def stage_rows(taps, golden, n_layers: int) -> list[dict]:
    rows = []
    for i in range(n_layers):
        for name in (f"text.{i}.attn", f"text.{i}.mlp", f"text.{i}.out"):
            if name in taps.stages and f"stage/{name}" in golden:
                g = golden[f"stage/{name}"]
                row = metric(name, taps.stages[name], g).row()
                if name.endswith(".out"):
                    err = (taps.stages[name][: g.shape[0]] - g).norm(dim=-1) / g.norm(dim=-1).clamp_min(1e-6)
                    row["worst_rows"] = [[int(k), round(float(err[k]), 4)] for k in err.topk(3).indices]
                rows.append(row)
    return rows


def apply_control(model, control: str) -> None:
    if control == "no_pli":
        orig = model._compute_per_layer_inputs
        model._compute_per_layer_inputs = lambda ids, emb: [torch.zeros_like(p) for p in orig(ids, emb)]
    elif control == "mlp_next_layer":
        mlps = [layer.shared_mlp for layer in model.layers]
        for i, layer in enumerate(model.layers):
            layer.shared_mlp = mlps[(i + 1) % len(mlps)]
    elif control == "no_kv_share":
        model.kv_shared_layer_map = {}


def text_of(tok, ids: list[int]) -> str:
    return tok.decode(ids, skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="tahoe_panobinostat")
    ap.add_argument("--profile", default="bf16")
    ap.add_argument("--layers", type=int, help="first N layers only (smoke)")
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--control", choices=CONTROLS, default="none")
    ap.add_argument("--teacher-steps", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = a.runs.split(",")

    import ttnn
    from transformers import AutoTokenizer

    from tt_cellgemma.tt.engine import Engine
    from tt_cellgemma.tt.model import build, default_model_dir
    from tt_cellgemma.tt.session import open_mesh
    from tt_cellgemma.tt.taps import Taps

    model_dir = default_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir)
    golden, meta = load_golden(a.sample)
    prompt_len = meta["prompt_len"]
    sequence = golden["sequence"][0]
    answer = sequence[prompt_len:].tolist()
    report = {"sample": a.sample, "profile": a.profile, "control": a.control, "prompt_len": prompt_len,
              "golden_generated": len(answer), "runs": {}}

    mesh = open_mesh()
    try:
        t0 = time.perf_counter()
        model, args, kv, page_table, warm = build(mesh, model_dir, DATA / "tt_cache", a.profile, a.max_seq_len,
                                                  a.layers)
        report["build_seconds"], report["warm_cache"] = round(time.perf_counter() - t0, 1), warm
        n = len(model.layers)
        report["layers"] = n
        apply_control(model, a.control)
        taps = Taps(rows=prompt_len, armed=False)
        taps.install(model)
        engine = Engine(mesh, model, args, kv, page_table, trace_decode=False)
        ids = sequence[:prompt_len]
        embeds_golden = golden["stage/text.inputs_embeds"]

        def golden_in(i):
            return embeds_golden if i == 0 else golden[f"stage/text.{i - 1}.out"]

        if "isolated" in runs:
            taps.stages, taps.feed, taps.armed = {}, {f"text.{i}.in": golden_in(i) for i in range(n)}, True
            engine.prefill(ids, embeds=embeds_golden)
            taps.armed = False
            report["runs"]["isolated"] = stage_rows(taps, golden, n)
        if "chained" in runs:
            rows = [metric("text.inputs_embeds", engine.host_embeds(ids), embeds_golden).row()]
            if a.control == "none":
                pli = engine.host_per_layer_inputs(ids)[:, : n * args.hidden_size_per_layer_input]
                g = golden["stage/text.per_layer_inputs"][:, : pli.shape[1]]
                rows.append(metric("text.per_layer_inputs", pli, g).row())
            taps.stages, taps.feed, taps.armed = {}, {}, True
            t = time.perf_counter()
            logits = engine.prefill(ids)
            report["chained_prefill_seconds"] = round(time.perf_counter() - t, 3)
            taps.armed = False
            rows += stage_rows(taps, golden, n)
            if a.layers is None:
                g = golden["step_logits"][:1]
                rows.append({**metric("logits", logits, g).row(), "top1": top1_agreement(logits, g)})
            report["runs"]["chained"] = rows
        if a.layers is None and "teacher" in runs:
            k = min(a.teacher_steps, golden["step_logits"].shape[0], len(answer))
            logits = engine.prefill(sequence[: prompt_len + k], last_only=False, rows_from=prompt_len - 1)[:k]
            g = golden["step_logits"][:k]
            per_pos = [pcc(logits[t], g[t]) for t in range(k)]
            report["runs"]["teacher"] = {**metric("teacher_forced_logits", logits, g).row(),
                                         "answer_top1": top1_agreement(logits, g),
                                         "answer_near_tie": near_tie_agreement(logits, g),
                                         "min_position_pcc": min(per_pos), "positions": k}
        if a.layers is None and "decode" in runs:
            steps = golden["step_logits"]
            got = [engine.prefill(ids)[0]]
            for t in range(1, steps.shape[0]):
                got.append(engine.decode(int(sequence[prompt_len + t - 1]), prompt_len + t - 1))
            step_pcc = [pcc(x, y) for x, y in zip(got, steps)]
            step_top1 = [int(x.argmax() == y.argmax()) for x, y in zip(got, steps)]
            step_near_tie = [near_tie_agreement(x[None], y[None]) for x, y in zip(got, steps)]
            tokens, nxt = [], int(engine.prefill(ids)[0].argmax())
            t = time.perf_counter()
            for s in range(len(answer)):
                tokens.append(nxt)
                if s + 1 < len(answer):
                    nxt = int(engine.decode(nxt, prompt_len + s).argmax())
            decode_seconds = time.perf_counter() - t
            prefix = next((k for k, (x, y) in enumerate(zip(tokens, answer)) if x != y), min(len(tokens), len(answer)))
            report["runs"]["decode"] = {"step_pcc": step_pcc, "min_step_pcc": min(step_pcc), "step_top1": step_top1,
                                        "step_near_tie": step_near_tie, "greedy_tokens": tokens,
                                        "greedy_prefix_match": prefix, "eager_decode_seconds": round(decode_seconds, 3),
                                        "eager_tokens_per_second": round(max(1, len(tokens) - 1) / decode_seconds, 3)}
            report["runs"]["genes"] = gene_agreement(text_of(tok, tokens), text_of(tok, answer))
        if a.layers is None and "trace" in runs:
            traced = Engine(mesh, model, args, kv, page_table, trace_decode=True)
            first = traced.prefill(ids)[0]
            n_steps = min(len(answer), 256)
            try:
                eager = [first]
                for s in range(n_steps - 1):
                    eager.append(engine.decode(int(eager[-1].argmax()), prompt_len + s))
                tok_e = [int(x.argmax()) for x in eager]
                traced.prefill(ids)
                outs = [first, traced.capture_decode(int(first.argmax()), prompt_len)]
                t = time.perf_counter()
                for s in range(1, n_steps - 1):
                    outs.append(traced.decode(int(outs[-1].argmax()), prompt_len + s))
                ttnn.synchronize_device(mesh)
                traced_seconds = time.perf_counter() - t
                tok_t = [int(x.argmax()) for x in outs]
                mism = sum(int(not torch.equal(x, y)) for x, y in zip(eager, outs))
            finally:
                traced.release_trace()
            report["traced_vs_eager_mismatched_steps"] = mism
            report["runs"]["trace"] = {"steps": n_steps, "tokens_equal": tok_e == tok_t,
                                       "traced_tokens_per_second": round((n_steps - 2) / traced_seconds, 3)}
        ttnn.synchronize_device(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
    import resource

    report["host_peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}))
    for k, v in report["runs"].items():
        if isinstance(v, dict):
            print(k, {kk: vv for kk, vv in v.items() if not isinstance(vv, list)})


if __name__ == "__main__":
    main()
