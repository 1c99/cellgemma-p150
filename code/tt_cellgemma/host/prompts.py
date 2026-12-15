"""CellGemma prompts and outputs on the host, as the official model card builds and parses them.

A prompt is a baseline cell (its top 1,000 expressed genes, `Source:`), the dataset-wide mean-shift prediction (its
top 1,000 genes, `Mean Global prediction:`) and a perturbation description, wrapped in the Gemma 4 turn format. The
model answers with ranked residual genes, `+GENE` (up) and `-GENE` (down).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TOP_K = 1000
END_OF_TURN = "<turn|>"


@dataclass(frozen=True)
class Cell:
    """A baseline (control) cell: genes (upper-case HGNC symbols) and their log1p normalized expression."""

    genes: list[str]
    expression: np.ndarray  # [genes] float32

    @classmethod
    def from_controls(cls, controls: dict, dataset: str, index: int) -> "Cell":
        d = controls[dataset]
        return cls([g.upper() for g in d["genes"]], np.asarray(d["cells"][index]["expression"], dtype=np.float32))

    def baseline(self, mean_delta: dict[str, float]) -> np.ndarray:
        """max(0, control + mean_delta_global): the mean-shift prediction the model's residual is relative to."""
        delta = {k.upper(): float(v) for k, v in mean_delta.items()}
        return np.maximum(0.0, self.expression + np.array([delta.get(g, 0.0) for g in self.genes], np.float32))


def top_genes(v: np.ndarray, genes: list[str], k: int = TOP_K) -> str:
    """The top-k genes with expression above zero, highest first, space separated. The sort call is the card's own:
    tied values keep its (default kind) order, so prompts match the official ones token for token."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation: str, cell: Cell, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation}\n\n"
        f"Source: {top_genes(cell.expression, cell.genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, cell.genes)}\n"
        "Target: "
    )


def chat(prompt: str) -> str:
    """The Gemma 4 turn wrapper. Tokenize with add_special_tokens=False so <bos> is not added twice."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def knockdown(kg_sentences: dict[str, str], *genes: str) -> str:
    """`Gene knockdown:` with the gene's knowledge-graph sentence, one entry per gene for a combination."""
    return "\n".join(f"Gene knockdown: {kg_sentences[g].strip()}" for g in genes)


def parse_genes(text: str, known: set[str] | None = None) -> tuple[list[str], list[str]]:
    """(up, down) in output order; with `known`, genes outside it are dropped (the card discards them)."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    if known is not None:
        up = [g for g in up if g in known]
        down = [g for g in down if g in known]
    return up, down
