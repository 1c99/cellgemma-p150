"""Markdown table of device kernel time per op code from a tt-metal profiler ops CSV (ops_perf_results_<ts>.csv).

    python code/scripts/profile_summary.py --csv ops_perf_results_<ts>.csv [--top 15] [--out summary.md]

The CSV comes from a p150 run under the tt-metal device profiler (TT_METAL_DEVICE_PROFILER=1, then
tt-metal's process_ops_logs). This script only reads it.
"""

import argparse
import collections
import csv
from pathlib import Path


def csv_table(path: Path, top: int) -> str:
    rows = list(csv.DictReader(path.open()))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    col = next((c for c in rows[0] if c.startswith("DEVICE KERNEL DURATION")), None)
    if col is None:
        raise SystemExit(f"{path}: no 'DEVICE KERNEL DURATION' column")
    per_op, n = collections.defaultdict(float), collections.Counter()
    for r in rows:
        if r.get(col):
            per_op[r["OP CODE"]] += float(r[col]) / 1e3
            n[r["OP CODE"]] += 1
    total = sum(per_op.values())
    out = [f"Device kernel time from `{path.name}`: {total:.1f} us over {sum(n.values())} ops.", "",
           "| op code | calls | device us | share |", "|---|---|---|---|"]
    for op, us in sorted(per_op.items(), key=lambda x: -x[1])[:top]:
        out.append(f"| {op} | {n[op]} | {us:.1f} | {us / total:.1%} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = csv_table(a.csv, a.top)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
