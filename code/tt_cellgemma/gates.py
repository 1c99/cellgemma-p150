"""Gates from device reports: observe the gated numbers, freeze bounds from the first green run, check later runs.

A report is the JSON written by `run_text_stages.py`. Each gated number has a direction: "min" numbers (PCC, top-1,
greedy prefix, gene overlap, rank correlation) must stay at or above their bound, "max" numbers (NRMSE, traced
mismatches) at or below it. Freezing keeps 1.5x the observed distance from perfect as margin for PCC, rank correlation
and NRMSE, and no margin for token and gene-overlap agreement. Bounds are never loosened after freezing: `freeze`
refuses to overwrite a frozen gate.

A bound that no value can fail is not a gate: a "min" bound at or below 0 or an NRMSE bound at or above 1. `bound`
refuses one, and `freeze` records its number in an informational "observed" table instead, which `check` never reads.
"""

from __future__ import annotations

import math
from collections import defaultdict

MARGIN = 1.5
EXACT = ("top1", "answer_top1", "answer_near_tie", "greedy_prefix_match", "step_top1_all", "step_near_tie_all",
         "mismatched_steps", "_overlap", "shared_of_golden")


def _kind(stage: str) -> str:
    """text.12.attn -> attn, logits -> logits."""
    parts = stage.split(".")
    if parts[0] == "text" and len(parts) > 2 and parts[1].isdigit():
        return ".".join(parts[2:])
    return stage


def observe(report: dict) -> dict[str, tuple[float, str]]:
    """name -> (value, "min" | "max") for every gated number in one report."""
    out: dict[str, tuple[float, str]] = {}

    def put(name, value, direction):
        out[name] = (float(value), direction)

    runs = report.get("runs", {})
    for run, rows in runs.items():
        if not isinstance(rows, list):
            continue
        groups = defaultdict(list)
        for r in rows:
            groups[_kind(r["stage"])].append(r)
        for kind, rs in groups.items():
            put(f"{run}.{kind}.pcc", min(r["pcc"] for r in rs), "min")
            put(f"{run}.{kind}.nrmse", max(r["nrmse"] for r in rs), "max")
            if "top1" in rs[0]:
                put(f"{run}.{kind}.top1", min(r["top1"] for r in rs), "min")
    t = runs.get("teacher")
    if isinstance(t, dict):
        put("teacher.logits.pcc", t["pcc"], "min")
        put("teacher.logits.min_position_pcc", t["min_position_pcc"], "min")
        put("teacher.logits.answer_top1", t["answer_top1"], "min")
        put("teacher.logits.answer_near_tie", t["answer_near_tie"], "min")
    d = runs.get("decode")
    if isinstance(d, dict):
        put("decode.step_logits.pcc", d["min_step_pcc"], "min")
        put("decode.step_top1_all", min(d["step_top1"]), "min")
        put("decode.step_near_tie_all", min(d["step_near_tie"]), "min")
        put("decode.greedy_prefix_match", d["greedy_prefix_match"], "min")
    g = runs.get("genes")
    if isinstance(g, dict):
        for k in ("top10_overlap", "top25_overlap", "top50_overlap", "top100_overlap", "rank_spearman",
                  "shared_of_golden"):
            if k in g and not math.isnan(g[k]):
                put(f"genes.{k}", g[k], "min")
    if "traced_vs_eager_mismatched_steps" in report:
        put("trace.mismatched_steps", report["traced_vs_eager_mismatched_steps"], "max")
    return out


class VacuousGate(ValueError):
    """A bound that every value passes."""


def vacuous(name: str, bound: float, direction: str) -> bool:
    return (direction == "min" and bound <= 0) or (name.endswith("nrmse") and bound >= 1)


def bound(name: str, value: float, direction: str) -> float:
    if any(name.endswith(e) for e in EXACT):
        b = value
    elif direction == "min":
        b = math.floor((1 - MARGIN * (1 - value)) * 1e5) / 1e5
    else:
        b = math.ceil(MARGIN * value * 1e5) / 1e5
    if vacuous(name, b, direction):
        raise VacuousGate(f"{name}: a {direction} bound of {b} cannot fail; record {value} as observed")
    return b


def freeze(report: dict, existing: dict | None = None,
           observed: dict | None = None) -> tuple[dict[str, dict], dict[str, dict]]:
    """(gates, observed): the report's numbers added to the frozen gates, or to the informational table when their
    bound could not fail."""
    gates, seen = dict(existing or {}), dict(observed or {})
    for name, (value, direction) in observe(report).items():
        if name in gates or name in seen:
            raise ValueError(f"{name} is already frozen; gates are never re-frozen")
        if math.isnan(value):
            raise ValueError(f"{name} is nan; a gate cannot be frozen from it")
        try:
            gates[name] = {"bound": bound(name, value, direction), "direction": direction, "observed": value}
        except VacuousGate:
            seen[name] = {"direction": direction, "observed": value}
    return gates, seen


def check(report: dict, gates: dict[str, dict], require_all: bool = True) -> list[str]:
    """Failures as readable lines. With require_all, a gate whose number is missing from the report also fails (a
    negative control that runs only some stages sets it False)."""
    seen = observe(report)
    fails = []
    for name, g in sorted(gates.items()):
        if name not in seen:
            if require_all:
                fails.append(f"{name}: missing from the report")
            continue
        v = seen[name][0]
        ok = v >= g["bound"] if g["direction"] == "min" else v <= g["bound"]
        if not ok or math.isnan(v):
            fails.append(f"{name}: {v:.6g} vs bound {g['bound']:.6g} ({g['direction']})")
    return fails
