"""The fp32 CPU reference of each shipped sample request: the first max_new_tokens greedy tokens of its golden (the
golden is the same prompt, greedy, fp32), decoded as /predict decodes them.

  python code/scripts/make_sample_references.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAMPLES = Path(__file__).resolve().parents[1] / "tt_cellgemma" / "samples"
DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def main() -> None:
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DATA / "cellgemma-e4b")
    for req_path in sorted(SAMPLES.glob("*.request.json")):
        name = req_path.name.removesuffix(".request.json")
        req = json.loads(req_path.read_text())
        d = DATA / "goldens" / f"{name}.float32"
        with safe_open(d / "golden.safetensors", "pt") as f:
            n = f.get_tensor("input/input_ids").shape[1]
            ids = f.get_tensor("sequence")[0, n: n + req["max_new_tokens"]].tolist()
        meta = json.loads((d / "golden.json").read_text())
        ref = {"sample": name, "backend": "cpu_fp32", "dtype": "float32", "transformers": meta["transformers"],
               "prompt_tokens": n, "token_ids": ids, "text": tok.decode(ids, skip_special_tokens=True).strip()}
        (SAMPLES / f"{name}.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
        print(name, ref["text"][:120])


if __name__ == "__main__":
    main()
