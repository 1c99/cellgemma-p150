"""Gate metrics against the fp32 goldens. Host only (torch)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class StageMetric:
    stage: str
    pcc: float
    nrmse: float  # ||got - golden|| / ||golden||
    max_abs: float
    golden_absmax: float

    def row(self) -> dict:
        return asdict(self)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson over the flattened tensors; nan for a constant side, so a constant output never passes a gate."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a @ b) / den) if den > 0 else float("nan")


def metric(stage: str, got: torch.Tensor, golden: torch.Tensor) -> StageMetric:
    got, golden = got.float().reshape(golden.shape), golden.float()
    diff = got - golden
    return StageMetric(stage, pcc(got, golden), float(diff.norm() / golden.norm()), float(diff.abs().max()),
                       float(golden.abs().max()))


def top1_agreement(got: torch.Tensor, golden: torch.Tensor) -> float:
    """Share of rows ([..., vocab]) whose argmax matches."""
    return float((got.float().argmax(-1) == golden.float().argmax(-1)).float().mean())


NEAR_TIE = 0.5  # logits


def near_tie_agreement(got: torch.Tensor, golden: torch.Tensor, tie: float = NEAR_TIE) -> float:
    """Share of rows where the device argmax is the golden argmax, or a token the golden logits put within `tie` of
    their maximum (the fp32 reference itself is then a near-tie between the two)."""
    golden = golden.float()
    pick = got.float().argmax(-1, keepdim=True)
    gap = golden.max(-1).values - golden.gather(-1, pick).squeeze(-1)
    return float((gap <= tie).float().mean())


def signed_genes(text: str) -> list[str]:
    """The ranked output as signed symbols ("+GENE" / "-GENE"), first occurrence kept, in output order."""
    seen, out = set(), []
    for t in text.split():
        if len(t) > 1 and t[0] in "+-" and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3:
        return float("nan")
    ra = torch.tensor(a, dtype=torch.float64).argsort().argsort().double()
    rb = torch.tensor(b, dtype=torch.float64).argsort().argsort().double()
    return pcc(ra, rb)


def gene_agreement(got: str, golden: str, ks: tuple[int, ...] = (10, 25, 50, 100)) -> dict:
    """Ranked-gene agreement of a device output with the fp32 one: the share of the golden top-k signed genes that
    the device top-k also holds (k capped at the shorter list), and the Spearman correlation of the ranks of the
    genes both lists hold."""
    g, w = signed_genes(got), signed_genes(golden)
    out = {"genes_device": len(g), "genes_golden": len(w)}
    for k in ks:
        kk = min(k, len(g), len(w))
        out[f"top{k}_overlap"] = len(set(g[:kk]) & set(w[:kk])) / kk if kk else float("nan")
    rank_g = {x: r for r, x in enumerate(g)}
    shared = [x for x in w if x in rank_g]
    out["shared"] = len(shared)
    out["shared_of_golden"] = len(shared) / len(w) if w else float("nan")
    out["rank_spearman"] = spearman([w.index(x) for x in shared], [rank_g[x] for x in shared])
    return out
