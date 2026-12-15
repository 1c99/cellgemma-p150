"""The prompts every gate and golden uses. All inputs come from the google/cellgemma-e4b repo (Apache-2.0):
`controls_sample.json` (baseline cells), `decoders/<dataset>/mean_delta_global.json` and `kg_sentences.json`. The two
gate samples are the model card's own examples (Panobinostat on Tahoe A549, MYC knockdown on K562)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .host.prompts import Cell, build_prompt, chat, knockdown

PANOBINOSTAT = ("Drug name: Panobinostat\n"
                "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
                "Concentration: 0.5 uM")


@dataclass(frozen=True)
class Sample:
    dataset: str
    cell: int
    perturbation: str = ""  # literal text, or empty when `knockdown` names genes
    knockdown: tuple[str, ...] = ()

    def perturbation_text(self, kg: dict[str, str]) -> str:
        return knockdown(kg, *self.knockdown) if self.knockdown else self.perturbation


SAMPLES: dict[str, Sample] = {
    "tahoe_panobinostat": Sample("tahoe", 0, PANOBINOSTAT),
    "k562_myc": Sample("k562", 0, knockdown=("MYC",)),
    # held out from gate freezing: other cells, another gene, a combination
    "k562_gata1": Sample("k562", 1, knockdown=("GATA1",)),
    "k562_myc_gata1": Sample("k562", 2, knockdown=("MYC", "GATA1")),
    "tahoe_panobinostat_c1": Sample("tahoe", 1, PANOBINOSTAT),
}
GATE = ("tahoe_panobinostat", "k562_myc")
HELD_OUT = ("k562_gata1", "k562_myc_gata1", "tahoe_panobinostat_c1")


class Inputs:
    """The official repo files that prompts are built from, read once."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._controls = None
        self._kg = None

    @property
    def controls(self) -> dict:
        if self._controls is None:
            self._controls = json.loads((self.model_dir / "controls_sample.json").read_text())
        return self._controls

    @property
    def kg(self) -> dict:
        if self._kg is None:
            self._kg = json.loads((self.model_dir / "kg_sentences.json").read_text())
        return self._kg

    def mean_delta(self, dataset: str) -> dict:
        return json.loads((self.model_dir / "decoders" / dataset / "mean_delta_global.json").read_text())

    def cell(self, s: Sample) -> tuple[Cell, "object"]:
        """(cell, baseline)"""
        cell = Cell.from_controls(self.controls, s.dataset, s.cell)
        return cell, cell.baseline(self.mean_delta(s.dataset))

    def text(self, s: Sample) -> str:
        """The full chat text of a sample, ready for the tokenizer (add_special_tokens=False)."""
        cell, baseline = self.cell(s)
        return chat(build_prompt(s.perturbation_text(self.kg), cell, baseline))
