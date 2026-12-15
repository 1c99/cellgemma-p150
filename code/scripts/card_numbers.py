"""Print every number of the card's performance block from the committed p150 evidence of the WAVEFIVE test PC
(packaging/evidence/p150/wavefive-r7-9700x/; packaging/CARD_SOURCES.md names the files and keys).

    python code/scripts/card_numbers.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x"
GATE = ("tahoe_panobinostat", "k562_myc")
CONTROLS = ("no_pli", "mlp_next_layer", "no_kv_share")
ROWS = {"accurate": "bf16", "fast": "bfp8"}
TESTS = ROOT / "code" / "tt_cellgemma" / "tests"
GATE_KINDS = ("chained.text.per_layer_inputs.pcc", "isolated.attn.pcc", "isolated.mlp.pcc", "isolated.out.pcc",
              "chained.out.pcc", "chained.logits.pcc", "teacher.logits.pcc", "decode.step_logits.pcc")


def load(name: str):
    p = EV / name
    return json.loads(p.read_text()) if p.is_file() else None


def stage_min(report: dict, run: str, kind: str) -> float | None:
    rows = [r for r in report["runs"].get(run, []) if r["stage"] == kind or r["stage"].endswith("." + kind)]
    return min(r["pcc"] for r in rows) if rows else None


def main() -> None:
    out: dict = {}
    for profile, row in ROWS.items():
        reps = {s: load(f"text_stages.{row}.{s}.json") for s in GATE}
        reps = {s: r for s, r in reps.items() if r}
        if not reps:
            continue
        p = out.setdefault(profile, {})
        for run in ("isolated", "chained"):
            for kind in ("attn", "mlp", "out"):
                p[f"{run}.{kind}.pcc_min"] = min(stage_min(r, run, kind) for r in reps.values())
        p["chained.logits.pcc_min"] = min(stage_min(r, "chained", "logits") for r in reps.values())
        p["per_layer_inputs.pcc_min"] = min(stage_min(r, "chained", "text.per_layer_inputs") or 1 for r in reps.values())
        for s, r in reps.items():
            t, d, g, tr = r["runs"]["teacher"], r["runs"]["decode"], r["runs"]["genes"], r["runs"]["trace"]
            p[s] = {"teacher_pcc": t["pcc"], "teacher_min_position_pcc": t["min_position_pcc"],
                    "answer_top1": t["answer_top1"], "answer_near_tie": t["answer_near_tie"],
                    "decode_min_step_pcc": d["min_step_pcc"], "greedy_prefix": d["greedy_prefix_match"],
                    "genes": g, "trace_mismatched_steps": r["traced_vs_eager_mismatched_steps"],
                    "traced_tok_s": tr["traced_tokens_per_second"], "eager_tok_s": d["eager_tokens_per_second"],
                    "chained_prefill_s": r["chained_prefill_seconds"], "prompt_len": r["prompt_len"]}
        agr = load(f"agreement.{row}.json")
        if agr:
            p["agreement"] = {s: {k: v for k, v in x.items() if k != "device_tokens"} for s, x in agr["samples"].items()}
            pre = [x["timing_ms"]["prefill"] for x in agr["samples"].values()]
            dec = [x["timing_ms"]["decode_per_token"] for x in agr["samples"].values()]
            p["agreement_prefill_ms_median"] = statistics.median(pre)
            p["agreement_decode_ms_per_token_median"] = statistics.median(dec)
        stage_gates = json.loads((TESTS / "test_pcc_device.gates.json").read_text())["reports"]
        mine = [g for k, g in stage_gates.items() if k.startswith(f"text_stages.{row}.")]
        p["stage_gate_bound_min"] = {k: min(g[k]["bound"] for g in mine if k in g) for k in GATE_KINDS
                                     if any(k in g for g in mine)}
        e2e = load(f"e2e.{profile}.json")
        if e2e:
            p["e2e"] = {"passed": e2e["passed"], "gates": e2e["gates"],
                        "rows": {k: (round(r["value"], 4), "pass" if r["pass"] else f"FAIL (threshold {r['threshold']})")
                                 for k, r in sorted(e2e["rows"].items())}}
        for sample in GATE:
            b = load(f"serve/bench.{profile}.{sample}.json")
            if b:
                p.setdefault("bench_p50_ms", {})[sample] = {k: v["p50"] for k, v in b["stages_ms"].items()}
        smoke = {s: load(f"serve/smoke.{profile}.{s}.json") for s in GATE}
        p["server_smoke"] = {s: {k: x.get(k) for k in ("result", "predict_rtt_ms")} for s, x in smoke.items() if x}
    stage_gates = json.loads((TESTS / "test_pcc_device.gates.json").read_text())
    e2e = json.loads((TESTS / "test_e2e_device.gates.json").read_text())
    out["gate_counts"] = {"stage": sum(len(g) for g in stage_gates["reports"].values()),
                          "stage_observed": sum(len(g) for g in stage_gates["observed"].values()),
                          "e2e": len(e2e["gates"]), "e2e_observed": len(e2e["observed"])}
    for row, c in ((row, c) for row in ROWS.values() for c in CONTROLS):
        r = load(f"text_stages.{row}.tahoe_panobinostat.{c}.json")
        if r:
            out.setdefault("controls", {}).setdefault(row, {})[c] = {"chained.out.pcc_min": stage_min(r, "chained", "out"),
                                                 "chained.logits.pcc": stage_min(r, "chained", "logits"),
                                                 "teacher_pcc": r["runs"]["teacher"]["pcc"],
                                                 "answer_near_tie": r["runs"]["teacher"]["answer_near_tie"]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
