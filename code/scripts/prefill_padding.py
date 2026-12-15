"""Prefill time and last-position logits for two prompt padding rules: the next power of two (tt-metal's rule) and
the next multiple of 1024. Padding rows sit after the prompt under a causal mask, so both must give the fp32-golden
agreement of the power-of-two rule; the shorter padding only saves work.

  flock ~/.p150.lock python code/scripts/prefill_padding.py --out packaging/evidence/p150/prefill_padding.bf16.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cellgemma.compare import metric  # noqa: E402

DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default="tahoe_panobinostat,k562_myc")
    ap.add_argument("--profile", default="bf16")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from safetensors import safe_open

    from tt_cellgemma.tt import engine as eng
    from tt_cellgemma.tt.model import build, default_model_dir
    from tt_cellgemma.tt.session import open_mesh

    rules = {"pow2": eng.padded_len, "mult1024": lambda n: max(128, -(-n // 1024) * 1024)}
    report = {"profile": a.profile, "samples": {}}
    mesh = open_mesh()
    try:
        model, args, kv, pt, _ = build(mesh, default_model_dir(), DATA / "tt_cache", a.profile, 8192)
        engine = eng.Engine(mesh, model, args, kv, pt, trace_decode=False)
        for s in a.samples.split(","):
            with safe_open(DATA / "goldens" / f"{s}.float32" / "golden.safetensors", "pt") as f:
                ids = f.get_tensor("input/input_ids")[0]
                g = f.get_tensor("step_logits")[0]
            rec = {"prompt_len": int(ids.shape[0])}
            for name, rule in rules.items():
                eng.padded_len = rule
                engine.prefill(ids)
                times, out = [], None
                for _ in range(a.repeats):
                    t = time.perf_counter()
                    out = engine.prefill(ids)[0]
                    times.append(time.perf_counter() - t)
                rec[name] = {"padded": rule(int(ids.shape[0])), "seconds_median": statistics.median(times),
                             "logits": metric("logits", out, g).row(), "top1": int(out.argmax() == g.argmax())}
            eng.padded_len = rules["pow2"]
            report["samples"][s] = rec
            print(s, json.dumps(rec), flush=True)
    finally:
        import ttnn

        ttnn.close_mesh_device(mesh)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
