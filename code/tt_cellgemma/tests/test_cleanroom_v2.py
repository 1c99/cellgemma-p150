"""The clean-room v2 adapter (code/scripts/cleanroom_v2_port.py): every gate row has a pre-registered v2 type, and a
reference scored against itself sits at distance 0, so e_ref and d_device measure only the difference."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
port = pytest.importorskip("cleanroom_v2_port")


def _overrides():
    p = ROOT / "eval" / "gates_v2.metrics.json"
    return {k: v["type"] for k, v in json.loads(p.read_text())["metrics"].items()} if p.is_file() else {}


def test_every_gate_row_has_a_v2_type():
    for split in port.SPLITS:
        for metric in port.METRICS[split]:
            assert port.gates_v2.metric_type(metric, _overrides())


def test_the_rows_are_those_of_test_e2e_device():
    gates = json.loads((ROOT / "code" / "tt_cellgemma" / "tests" / "test_e2e_device.gates.json").read_text())["gates"]
    rows = {f"{split}.{m}" for split in port.SPLITS for m in port.METRICS[split]}
    assert rows == {k for k in gates if ":" not in k}
    assert rows == {k.split(":", 1)[1] for k in gates if k.startswith("fast:")}


def test_a_reference_against_itself_is_at_distance_zero():
    if not port.weights_available():
        pytest.skip("no google/cellgemma-e4b snapshot on this host")
    for split in port.SPLITS:
        out = port.synthetic_outputs(split)
        m = port.metrics(out, out, port.synthetic_split(split))
        for metric in port.METRICS[split]:
            kind = port.gates_v2.metric_type(metric, _overrides())
            assert port.gates_v2._DISTANCE[kind](m[metric]) == pytest.approx(0.0, abs=1e-12), (split, metric, m[metric])
