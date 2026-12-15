import pytest

from tt_cellgemma.gates import check, freeze, observe


def report(pcc=0.99, overlap=0.8, mism=0):
    return {"runs": {"chained": [{"stage": "text.0.out", "pcc": pcc, "nrmse": 0.1},
                                 {"stage": "text.1.out", "pcc": 0.995, "nrmse": 0.05},
                                 {"stage": "logits", "pcc": 0.99, "nrmse": 0.1, "top1": 1.0}],
                     "genes": {"top10_overlap": overlap, "rank_spearman": 0.9, "shared_of_golden": 0.7}},
            "traced_vs_eager_mismatched_steps": mism}


def test_observe_groups_layers():
    o = observe(report())
    assert o["chained.out.pcc"] == (0.99, "min") and o["chained.out.nrmse"] == (0.1, "max")
    assert o["chained.logits.top1"] == (1.0, "min") and o["genes.top10_overlap"] == (0.8, "min")


def test_freeze_then_check_and_never_refreeze():
    gates, seen = freeze(report())
    assert gates["chained.out.pcc"]["bound"] == pytest.approx(0.985)
    assert gates["genes.top10_overlap"]["bound"] == 0.8
    assert gates["trace.mismatched_steps"]["bound"] == 0 and not seen
    assert check(report(), gates) == []
    assert any("top10_overlap" in f for f in check(report(overlap=0.7), gates))
    assert any("out.pcc" in f for f in check(report(pcc=0.9), gates))
    with pytest.raises(ValueError):
        freeze(report(), gates)
