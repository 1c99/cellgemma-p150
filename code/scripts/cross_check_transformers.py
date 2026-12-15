"""The fp32 golden of a sample recomputed with another transformers version, compared with the stored one.

The checkpoint's config names transformers 5.18; the goldens use the pinned 5.12.1 (shared with the other lanes on the
PC). Run this from a separate environment with the newer version (about 32 GB of host RAM: under ~/.ram.lock):

  flock ~/.ram.lock $REF_VENV/bin/python code/scripts/cross_check_transformers.py --sample tahoe_panobinostat \
      --out packaging/evidence/fp32/transformers_cross_check.tahoe_panobinostat.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cellgemma.compare import metric  # noqa: E402

DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="tahoe_panobinostat")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import transformers
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(a.threads)
    d = DATA / "goldens" / f"{a.sample}.float32"
    meta = json.loads((d / "golden.json").read_text())
    with safe_open(d / "golden.safetensors", "pt") as f:
        ids = f.get_tensor("input/input_ids")
        sequence = f.get_tensor("sequence")
        step0 = f.get_tensor("step_logits")[0]
        layer40 = f.get_tensor("stage/text.40.out")
    model = AutoModelForCausalLM.from_pretrained(DATA / "cellgemma-e4b", dtype=torch.float32).eval()
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=a.steps, pad_token_id=0, output_logits=True, output_hidden_states=True,
                             return_dict_in_generate=True)
    logits0 = out.logits[0][0].float()
    tokens = out.sequences[0, ids.shape[1]:].tolist()
    want = sequence[0, ids.shape[1]: ids.shape[1] + a.steps].tolist()
    prefix = next((k for k, (x, y) in enumerate(zip(tokens, want)) if x != y), min(len(tokens), len(want)))
    rec = {"sample": a.sample, "golden_transformers": meta["transformers"], "transformers": transformers.__version__,
           "torch": torch.__version__, "prompt_len": int(ids.shape[1]),
           "first_logits": metric("logits", logits0, step0).row(),
           "text.40.out": metric("text.40.out", out.hidden_states[0][41][0].float(), layer40).row(),
           "greedy_steps": a.steps, "greedy_prefix_match": prefix, "tokens_equal": tokens == want}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
