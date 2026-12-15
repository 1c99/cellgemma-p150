import numpy as np
import torch

from tt_cellgemma.host.decoder import ExpressionDecoder, reconstruct
from tt_cellgemma.host.prompts import PREAMBLE, Cell, build_prompt, chat, knockdown, parse_genes, top_genes

CONTROLS = {"d": {"genes": ["a", "b", "c", "d"], "cells": [{"expression": [0.0, 2.0, 1.0, 3.0]}]}}


def test_cell_baseline_clips_at_zero():
    cell = Cell.from_controls(CONTROLS, "d", 0)
    assert cell.genes == ["A", "B", "C", "D"]
    np.testing.assert_allclose(cell.baseline({"a": 0.5, "B": -3.0, "c": 0.0, "d": 1.0}), [0.5, 0.0, 1.0, 4.0])


def test_top_genes_skips_zero_and_ranks_high_first():
    assert top_genes(np.array([0.0, 2.0, 1.0, 3.0]), ["A", "B", "C", "D"]) == "D B C"
    assert top_genes(np.array([0.0, 2.0, 1.0, 3.0]), ["A", "B", "C", "D"], k=2) == "D B"


def test_prompt_layout_is_the_card_template():
    cell = Cell.from_controls(CONTROLS, "d", 0)
    p = build_prompt("Drug name: X", cell, cell.baseline({}))
    assert p == f"{PREAMBLE}\n\nDrug name: X\n\nSource: D B C\n\nMean Global prediction: D B C\nTarget: "
    assert chat("q") == "<bos><|turn>user\nq<turn|>\n<|turn>model\n"
    assert knockdown({"MYC": " MYC s \n", "GATA1": "GATA1 t"}, "MYC", "GATA1") == \
        "Gene knockdown: MYC s\nGene knockdown: GATA1 t"


def test_parse_genes_keeps_order_and_drops_unknown():
    assert parse_genes("+B -c +zz +D") == (["B", "ZZ", "D"], ["C"])
    assert parse_genes("+B -c +zz +D", {"B", "C", "D"}) == (["B", "D"], ["C"])


def test_reconstruct_matches_card_semantics():
    torch.manual_seed(0)
    dec = ExpressionDecoder(12, [8]).eval()
    cell = Cell.from_controls(CONTROLS, "d", 0)
    base = cell.baseline({})
    expr, lfc = reconstruct("+B -C +NOPE", cell, base, dec)
    assert expr[0] == base[0] and expr[3] == base[3]
    assert expr[1] != base[1] and expr[2] != base[2]
    np.testing.assert_allclose(lfc, expr - cell.expression)
    assert (expr >= 0).all()
    expr0, _ = reconstruct("nothing here", cell, base, dec)
    np.testing.assert_array_equal(expr0, base)


def test_gene_agreement():
    from tt_cellgemma.compare import gene_agreement, signed_genes

    assert signed_genes("+A -B +A x +C") == ["+A", "-B", "+C"]
    same = gene_agreement("+A -B +C +D", "+A -B +C +D")
    assert same["top10_overlap"] == 1.0 and same["rank_spearman"] > 0.999 and same["shared"] == 4
    swapped = gene_agreement("+D +C -B +A", "+A -B +C +D")
    assert swapped["rank_spearman"] < -0.999
    disjoint = gene_agreement("+X +Y +Z", "+A +B +C")
    assert disjoint["top10_overlap"] == 0.0 and disjoint["shared"] == 0
