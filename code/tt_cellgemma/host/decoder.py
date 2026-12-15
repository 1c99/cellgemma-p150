"""Stage 2: the dataset-specific ExpressionDecoder (a small MLP, host CPU) that turns ranked genes into expression.

The module is the one in the official model card. `reconstruct` maps the Stage 1 text to the predicted expression
and log fold change over the dataset's genes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .prompts import Cell, parse_genes

# Task one-hot of the mean_global residual task (the card's `[0.0] * 7 + [1.0]`).
TASK_ONE_HOT = [0.0] * 7 + [1.0]


class ExpressionDecoder(nn.Module):
    """Predicts a gene's change relative to baseline; the ELU-like tail keeps baseline + delta non-negative."""

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(root: Path, dataset: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    """The decoder in `root/decoders/<dataset>/` (eval mode) and its mean_delta_global."""
    from safetensors.torch import load_file

    d = Path(root) / "decoders" / dataset
    cfg = json.loads((d / "config.json").read_text())
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(load_file(d / "model.safetensors"))
    return dec.eval(), json.loads((d / "mean_delta_global.json").read_text())


def features(up: list[str], down: list[str], gene_index: dict[str, int], baseline: np.ndarray):
    """(features [n, input_dim], baseline values [n], gene indices [n]) for the up genes, then the down genes."""
    feats, ctrl, idxs = [], [], []
    for is_up, genes in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(genes):
            i = gene_index[g]
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + TASK_ONE_HOT)
            ctrl.append(float(baseline[i]))
            idxs.append(i)
    return torch.tensor(feats, dtype=torch.float32).reshape(-1, 4 + len(TASK_ONE_HOT)), torch.tensor(ctrl), idxs


def reconstruct(text: str, cell: Cell, baseline: np.ndarray, decoder: ExpressionDecoder):
    """(predicted expression, predicted log fold change), each [genes]. A gene named twice keeps its last delta, as
    the card's index assignment does."""
    gene_index = {g: i for i, g in enumerate(cell.genes)}
    up, down = parse_genes(text, set(gene_index))
    residual = np.zeros_like(baseline)
    if up or down:
        f, ctrl, idxs = features(up, down, gene_index, baseline)
        with torch.no_grad():
            residual[idxs] = decoder(f, ctrl).numpy().reshape(-1)
    expr = baseline + residual
    return expr, expr - cell.expression
