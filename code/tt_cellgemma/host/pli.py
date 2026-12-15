"""Per-layer inputs (PLI) of Gemma-4 E4B on the host, with the same bits on every x86 host.

Upstream `_compute_per_layer_inputs` (tt-metal models/demos/gemma4) projects the token embeddings with an fp32
matrix product and rounds the result to bf16 for the device. The host BLAS picks the order of the fp32 sums per CPU
vendor, instruction set and matrix shape (MKL runs other kernels on an Intel AVX2 core, an AMD Zen 5 core, or for one
decode row), and the last-bit differences survive the bf16 rounding in some elements. The device then gets other
inputs for the same request, and the greedy output of a 4k-token prompt moves after a few tokens.

Here the same steps run in float64 and are rounded to bf16 at the end. Two float64 results that differ only in their
summation order agree far below the bf16 step, so they round to the same bf16 value unless one lies within about
1e-16 of a rounding boundary. That is not a guarantee, but in practice the hosts agree: 11 kernel and thread settings
on one host gave 1 digest per prompt (pli_kernel_screen.json). Weights are read as the checkpoint stores them (bf16); the projection is kept as float64.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class CanonicalPLI:
    """`(input_ids [B, S], embeds [B, S, hidden]) -> layers x [B, S, size] bf16`, the signature of upstream
    `_compute_per_layer_inputs`."""

    def __init__(self, weights: dict[str, torch.Tensor], layers: int, hidden: int, size: int, eps: float):
        self.embed = weights["embed_tokens_per_layer"]  # [vocab, all_layers * size]
        self.proj = weights["per_layer_model_projection"].double()  # [all_layers * size, hidden]
        self.norm = weights["per_layer_projection_norm"].double()  # [size]
        self.layers, self.size, self.eps = layers, size, eps
        self.all_layers = self.embed.shape[-1] // size
        self.embed_scale = size ** 0.5
        self.proj_scale = hidden ** -0.5
        self.input_scale = 2.0 ** -0.5

    def __call__(self, input_ids: torch.Tensor, embeds: torch.Tensor) -> list[torch.Tensor]:
        ids, x = input_ids.reshape(-1).long(), embeds.reshape(-1, embeds.shape[-1])
        # A row's result does not depend on the other rows, so a token that repeats (the prefill padding is one token
        # thousands of times) is computed once, when its embedding repeats too.
        uniq, inv = torch.unique(ids, return_inverse=True)
        first = torch.zeros_like(uniq).scatter_reduce_(0, inv, torch.arange(ids.numel()), "amin", include_self=False)
        if torch.equal(x[first][inv], x):
            out = self._rows(uniq, x[first])[inv]
        else:
            out = self._rows(ids, x)
        out = out.reshape(*input_ids.shape, self.all_layers, self.size)
        return [out[..., i, :] for i in range(self.layers)]

    def _rows(self, ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """[N] ids, [N, hidden] embeddings -> [N, all_layers, size] bf16."""
        shape = (ids.numel(), self.all_layers, self.size)
        e = F.embedding(ids, self.embed).double().reshape(shape) * self.embed_scale
        p = (x.double() @ self.proj.T).reshape(shape) * self.proj_scale
        p = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm
        return ((p + e) * self.input_scale).to(torch.bfloat16)


def install(model) -> CanonicalPLI:
    """Replace the gemma4 model's host PLI with `CanonicalPLI`; prefill and decode both call it. Refuses a model whose
    PLI scales are not the Gemma-4 ones recomputed here."""
    size = model.hidden_size_per_layer_input
    hidden = model.hf_config.hidden_size
    pli = CanonicalPLI(model.per_layer_input_weights, len(model.layers), hidden, size, model.hf_config.rms_norm_eps)
    for name, mine in (("per_layer_embed_scale", pli.embed_scale), ("per_layer_model_projection_scale", pli.proj_scale),
                       ("per_layer_input_scale", pli.input_scale)):
        if not math.isclose(getattr(model, name), mine, rel_tol=1e-12):
            raise ValueError(f"{name} {getattr(model, name)} is not {mine}")
    model._compute_per_layer_inputs = pli
    return pli
