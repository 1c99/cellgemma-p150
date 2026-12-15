"""fp32 CPU goldens of the samples with the official transformers model (about 32 GB of host RAM: run under
~/.ram.lock).

  flock ~/.ram.lock python code/scripts/make_goldens.py --samples tahoe_panobinostat,k562_myc

Writes $CELLGEMMA_DATA/goldens/<sample>.float32/{golden.safetensors, golden.json}. `--text-only` keeps only the
sequence and the step top-k (agreement prompts), not the stages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cellgemma.reference.goldens import run  # noqa: E402
from tt_cellgemma.samples import SAMPLES, Inputs  # noqa: E402

DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=DATA / "cellgemma-e4b")
    ap.add_argument("--samples", default="tahoe_panobinostat,k562_myc")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--full-steps", type=int, default=128, help="steps whose full-vocab logits are kept")
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--out", type=Path, default=DATA / "goldens")
    a = ap.parse_args()

    import transformers
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32).eval()
    stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    inputs = Inputs(a.model_dir)
    for name in a.samples.split(","):
        text = inputs.text(SAMPLES[name])
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        tensors, meta = run(model, ids, a.max_new_tokens, stops, 0 if a.text_only else a.full_steps)
        if a.text_only:
            tensors = {k: v for k, v in tensors.items() if not k.startswith("stage/")}
        meta.update(sample=name, dtype="float32", transformers=transformers.__version__, torch=torch.__version__,
                    stops=stops, answer=tok.decode(tensors["sequence"][0, meta["prompt_len"]:],
                                                   skip_special_tokens=True).strip())
        d = a.out / f"{name}.float32"
        d.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(d / "golden.safetensors.tmp"))
        os.replace(d / "golden.safetensors.tmp", d / "golden.safetensors")
        (d / "golden.json").write_text(json.dumps(meta, indent=1))
        subprocess.run(["sync"], check=False)
        print(json.dumps({k: v for k, v in meta.items() if k != "answer"}), meta["answer"][:200], flush=True)


if __name__ == "__main__":
    main()
