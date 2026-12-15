"""Greedy generation of every sample on the p150 (traced decode, as served), compared with the fp32 greedy output:
token prefix, ranked-gene agreement, and the Stage 2 expression the two outputs reconstruct (host CPU decoders).

  flock ~/.p150.lock python code/scripts/run_agreement.py --out packaging/evidence/p150/agreement.bf16.json

Each sample generates as many tokens as its fp32 golden holds (the golden stops at its own limit or a stop id).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_cellgemma.compare import gene_agreement, pcc  # noqa: E402
from tt_cellgemma.samples import GATE, HELD_OUT, SAMPLES, Inputs  # noqa: E402

DATA = Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def golden_tokens(sample: str) -> tuple[torch.Tensor, list[int]]:
    from safetensors import safe_open

    d = DATA / "goldens" / f"{sample}.float32"
    with safe_open(d / "golden.safetensors", "pt") as f:
        seq = f.get_tensor("sequence")[0]
        n = f.get_tensor("input/input_ids").shape[1]
    return seq[:n], seq[n:].tolist()


def expression(inputs: Inputs, sample: str, got: str, want: str) -> dict:
    """Stage 2 on the host: the decoder of the sample's dataset applied to both outputs."""
    from tt_cellgemma.host.decoder import load_decoder, reconstruct

    s = SAMPLES[sample]
    dec, _ = load_decoder(inputs.model_dir, s.dataset)
    cell, baseline = inputs.cell(s)
    e_got, l_got = reconstruct(got, cell, baseline, dec)
    e_want, l_want = reconstruct(want, cell, baseline, dec)
    r_got, r_want = torch.tensor(e_got - baseline), torch.tensor(e_want - baseline)
    return {"genes": len(cell.genes), "expression_pcc": pcc(torch.tensor(e_got), torch.tensor(e_want)),
            "lfc_pcc": pcc(torch.tensor(l_got), torch.tensor(l_want)), "residual_pcc": pcc(r_got, r_want),
            "residual_genes_device": int((r_got != 0).sum()), "residual_genes_golden": int((r_want != 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default=",".join(GATE + HELD_OUT))
    ap.add_argument("--profile", default="bf16")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from tt_cellgemma.tt.model import default_model_dir
    from tt_cellgemma.tt.session import TTSession

    model_dir = default_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir)
    inputs = Inputs(model_dir)
    names = [n for n in a.samples.split(",") if (DATA / "goldens" / f"{n}.float32" / "golden.json").is_file()]
    out = {"profile": a.profile, "samples": {}}
    t0 = time.perf_counter()
    session = TTSession(a.profile, model_dir, trace=True)
    out["build_seconds"] = round(time.perf_counter() - t0, 1)
    try:
        for name in names:
            ids, want = golden_tokens(name)
            g = session.generate(ids, len(want), set())
            prefix = next((k for k, (x, y) in enumerate(zip(g.tokens, want)) if x != y), min(len(g.tokens), len(want)))
            got_text, want_text = (tok.decode(t, skip_special_tokens=True).strip() for t in (g.tokens, want))
            out["samples"][name] = {"held_out": name in HELD_OUT, "prompt_len": int(ids.shape[0]),
                                    "tokens": len(g.tokens), "greedy_prefix_match": prefix,
                                    "token_match_rate": sum(x == y for x, y in zip(g.tokens, want)) / len(want),
                                    "timing_ms": g.timing_ms, "genes": gene_agreement(got_text, want_text),
                                    "expression": expression(inputs, name, got_text, want_text),
                                    "device_tokens": g.tokens}
            print(name, json.dumps({k: v for k, v in out["samples"][name].items() if k != "device_tokens"}),
                  flush=True)
    finally:
        session.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
