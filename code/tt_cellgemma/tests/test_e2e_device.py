"""End to end on the p150 through the production path: CellGemma.from_pretrained(backend="tt") with its traced decode,
on the gate split (tahoe_panobinostat, k562_myc) and the held-out split (k562_gata1, k562_myc_gata1,
tahoe_panobinostat_c1), against the fp32 CPU greedy output of the same prompts (code/scripts/make_goldens.py, kept off
the repo under $CELLGEMMA_DATA/goldens).

Per sample, one API call of STEPS greedy tokens:
  first_token     1 when the first generated token equals the fp32 one
  top10_overlap   share of the fp32 output's first 10 signed genes (+GENE / -GENE) that the device's first 10 hold
  top25_overlap   the same for 25
  rank_spearman   Spearman correlation of the ranks of the signed genes both outputs hold
  expression_pcc  PCC of the Stage 2 residual expression (prediction minus the mean-shift baseline) of the two outputs

  flock ~/.p150.lock env CELLGEMMA_PROFILE=accurate python -m pytest -q -m device code/tt_cellgemma/tests/test_e2e_device.py

Gate keys are `<split>.<sample>_<metric>` for the default profile (accurate) and `fast:<split>.<sample>_<metric>`.
CELLGEMMA_FREEZE=1 adds the rows of a profile that has none yet (bounds as in tt_cellgemma/gates.py; a bound that
could not fail goes to "observed"); it never changes a frozen row.

test_trace_equals_eager runs one request with the per-request decode trace and the same request eagerly, and
requires every logits row to be equal bit for bit.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.device

SAMPLES = {"gate": ("tahoe_panobinostat", "k562_myc"),
           "heldout": ("k562_gata1", "k562_myc_gata1", "tahoe_panobinostat_c1")}
GATES = Path(__file__).with_name("test_e2e_device.gates.json")
METRICS = {"first_token": "min", "top10_overlap": "min", "top25_overlap": "min", "rank_spearman": "min",
           "expression_pcc": "min"}
STEPS = 256
DEFAULT_PROFILE = "accurate"


def _golden(sample: str) -> tuple[list[int], list[int]]:
    from safetensors import safe_open

    data = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))
    d = data / "goldens" / f"{sample}.float32"
    if not (d / "golden.safetensors").is_file():
        pytest.skip(f"no fp32 golden for {sample} under {d}")
    with safe_open(d / "golden.safetensors", "pt") as f:
        n = f.get_tensor("input/input_ids").shape[1]
        seq = f.get_tensor("sequence")[0].tolist()
    return seq[:n], seq[n:]


def _call(model, sample: str, n: int):
    from tt_cellgemma.samples import SAMPLES as SPEC

    s = SPEC[sample]
    if s.knockdown:
        return model.predict(s.dataset, knockdown=list(s.knockdown), cell_index=s.cell, max_new_tokens=n)
    return model.predict(s.dataset, s.perturbation, cell_index=s.cell, max_new_tokens=n)


def measure(model, sample: str) -> dict[str, float]:
    import numpy as np
    import torch

    from tt_cellgemma.compare import gene_agreement, pcc
    from tt_cellgemma.host.decoder import reconstruct
    from tt_cellgemma.samples import SAMPLES as SPEC

    prompt, answer = _golden(sample)
    want = answer[:STEPS]
    out = _call(model, sample, len(want))
    assert out.prompt_tokens == len(prompt), "the API prompt differs from the golden prompt"
    want_text = model.tokenizer.decode(want, skip_special_tokens=True).strip()
    g = gene_agreement(out.text, want_text)
    s = SPEC[sample]
    cell = model.cell(s.dataset, s.cell, None)
    dec, mean_delta = model.decoder(s.dataset)
    base = cell.baseline(mean_delta)
    e_want, _ = reconstruct(want_text, cell, base, dec)
    return {"first_token": float(out.token_ids[0] == want[0]), "top10_overlap": g["top10_overlap"],
            "top25_overlap": g["top25_overlap"], "rank_spearman": g["rank_spearman"],
            "expression_pcc": pcc(torch.tensor(out.expression - base), torch.tensor(np.asarray(e_want - base)))}


@pytest.fixture(scope="module")
def model():
    from tt_cellgemma.api import CellGemma

    m = CellGemma.from_pretrained(backend="tt", warmup=False)
    yield m
    m.close()


def _table() -> dict:
    return json.loads(GATES.read_text()) if GATES.is_file() else {"version": 1, "gates": {}, "observed": {}}


def test_e2e_gates(model):
    from tt_cellgemma.gates import VacuousGate, bound

    table = _table()
    freeze = os.environ.get("CELLGEMMA_FREEZE") == "1"
    prefix = "" if model.profile == DEFAULT_PROFILE else f"{model.profile}:"
    rows = {f"{prefix}{split}.{s}_{k}": (v, METRICS[k], k)
            for split, names in SAMPLES.items() for s in names for k, v in measure(model, s).items()}
    mine = (lambda k: k.startswith(prefix)) if prefix else (lambda k: ":" not in k)
    have = {k for k in table["gates"] if mine(k)}
    if freeze and not have:
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        for k, (v, d, metric) in rows.items():
            try:
                table["gates"][k] = {"threshold": bound(k, v, d), "direction": d, "metric": metric,
                                     "value_at_freeze": v, "frozen_at": stamp}
            except VacuousGate:
                table["observed"][k] = {"direction": d, "observed": v, "frozen_at": stamp}
        GATES.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
        return
    if not have:
        pytest.fail(f"no frozen gate for profile {model.profile}")
    fails = []
    for k in sorted(have):
        g = table["gates"][k]
        if k not in rows:
            fails.append(f"{k}: not measured")
            continue
        v = rows[k][0]
        ok = v >= g["threshold"] if g["direction"] == "min" else v <= g["threshold"]
        if not ok or v != v:
            fails.append(f"{k}: {v:.6g} vs threshold {g['threshold']:.6g}")
    print(json.dumps({k: v[0] for k, v in rows.items()}, indent=1))
    assert not fails, fails


def test_trace_equals_eager(model):
    rows = {True: [], False: []}
    engine = model._runner.__self__.engine
    for traced in (True, False):
        engine.trace_decode = traced
        runner = model._runner

        def keep(name, t, traced=traced):
            rows[traced].append(t.clone())

        model._runner = lambda ids, n, stops, check=None, runner=runner: runner(ids, n, stops, keep)
        try:
            _call(model, "k562_myc", 48)
        finally:
            model._runner = runner
    engine.trace_decode = True
    import torch

    assert len(rows[True]) == len(rows[False]) == 48
    assert all(torch.equal(a, b) for a, b in zip(rows[True], rows[False]))
