"""Stage breakdown of warm calls through the Python API: preprocess (prompt, tokenizer), prefill and decode (device),
Stage 2 (host decoder) and end to end, p50 / p99 over --iters calls of a shipped sample, after one untimed call.

    flock ~/.p150.lock python code/scripts/bench.py --backend tt --profile accurate --sample k562_myc \
        --max-new-tokens 256
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_cellgemma" / "samples"


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))], 3)


def summary(samples: dict) -> dict:
    return {k: {"p50": pct(v, 50), "p99": pct(v, 99), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}
            for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="accurate", choices=["fast", "accurate"])
    ap.add_argument("--sample", default="k562_myc", choices=["k562_myc", "tahoe_panobinostat"])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from tt_cellgemma.api import CellGemma

    req = json.loads((SAMPLES / f"{a.sample}.request.json").read_text())
    req["max_new_tokens"] = a.max_new_tokens
    body = {k: v for k, v in req.items() if k != "dataset"}
    stages: dict[str, list[float]] = {}
    with CellGemma.from_pretrained(backend=a.backend, profile=a.profile) as model:
        model.predict(req["dataset"], **body)
        for _ in range(a.iters):
            t0 = time.perf_counter()
            out = model.predict(req["dataset"], **body)
            e2e = (time.perf_counter() - t0) * 1e3
            for k, v in out.timing_ms.items():
                stages.setdefault(k, []).append(v)
            stages.setdefault("e2e", []).append(e2e)
            stages.setdefault("generated_tokens", []).append(out.completion_tokens)
            stages.setdefault("prompt_tokens", []).append(out.prompt_tokens)
        device = model.info.get("device")
    result = {"backend": a.backend, "profile": a.profile, "sample": a.sample, "max_new_tokens": a.max_new_tokens,
              "iters": a.iters, "device": device, "stages_ms": summary(stages)}
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
