"""Greedy generation of one sample on the p150 (no goldens needed); prints the timing and the ranked-gene text.

  flock ~/.p150.lock python code/scripts/smoke_generate.py --sample k562_myc --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="k562_myc")
    ap.add_argument("--profile", default="bf16")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from tt_cellgemma.host.prompts import END_OF_TURN
    from tt_cellgemma.samples import SAMPLES, Inputs
    from tt_cellgemma.tt.model import default_model_dir
    from tt_cellgemma.tt.session import TTSession

    model_dir = default_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(Inputs(model_dir).text(SAMPLES[a.sample]), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids(END_OF_TURN)}
    t0 = time.perf_counter()
    s = TTSession(a.profile, model_dir, trace=not a.no_trace)
    try:
        build = time.perf_counter() - t0
        g = s.generate(ids, a.max_new_tokens, stops)
    finally:
        s.close()
    rec = {"sample": a.sample, "profile": a.profile, "prompt_len": int(ids.shape[0]), "build_seconds": round(build, 1),
           "generated": len(g.tokens), "timing_ms": g.timing_ms, "tokens": g.tokens,
           "text": tok.decode(g.tokens, skip_special_tokens=True).strip()}
    print(json.dumps({k: v for k, v in rec.items() if k != "tokens"}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
