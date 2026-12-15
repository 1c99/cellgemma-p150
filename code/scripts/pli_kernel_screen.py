"""Per-layer inputs of the gate prompts under many CPU kernel settings: upstream fp32 vs `host/pli.py`.

  python code/scripts/pli_kernel_screen.py --out pli_kernel_screen.json [--intel-mkl-branches]

Each setting runs in its own process (MKL and ATen read their settings once). For both gate samples it records the
sha256 of the bf16 per-layer inputs that upstream's fp32 `_compute_per_layer_inputs` gives, of the ones `host/pli.py`
gives (the prompt, and its first 512 tokens again as one-row decode calls), and of the fp32 per-layer inputs of the
transformers reference, with the run_text_stages metric of the device inputs against that reference.

On an AMD CPU MKL takes its AMD kernels whatever MKL_CBWR or MKL_ENABLE_INSTRUCTIONS say. `--intel-mkl-branches` also
runs MKL's Intel kernels (SSE4.2, AVX2, AVX-512) by preloading a two-function library, compiled here with cc, that
makes MKL's CPU-vendor check answer "Intel".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

SETTINGS = {
    "default": {},
    "threads_1": {"CELLGEMMA_SCREEN_THREADS": "1"},
    "threads_24": {"CELLGEMMA_SCREEN_THREADS": "24"},
    "aten_avx2": {"ATEN_CPU_CAPABILITY": "avx2"},
    "aten_scalar": {"ATEN_CPU_CAPABILITY": "default"},
    "mkl_cbwr_avx2": {"MKL_CBWR": "AVX2"},
    "mkl_cbwr_compatible": {"MKL_CBWR": "COMPATIBLE"},
}
INTEL = {
    "intel_mkl_sse42": {"MKL_ENABLE_INSTRUCTIONS": "SSE4_2"},
    "intel_mkl_avx2": {"MKL_ENABLE_INSTRUCTIONS": "AVX2"},
    "intel_mkl_avx512": {"MKL_CBWR": "AVX512"},
    "intel_mkl_avx2_threads_24": {"MKL_ENABLE_INSTRUCTIONS": "AVX2", "CELLGEMMA_SCREEN_THREADS": "24"},
}
SHIM = "int mkl_serv_intel_cpu_true(void) { return 1; }\nint mkl_serv_intel_cpu(void) { return 1; }\n"
SAMPLES = ("k562_myc", "tahoe_panobinostat")
DECODE_ROWS = 512


def sha(t) -> str:
    import torch

    t = t.contiguous()
    return hashlib.sha256((t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()).hexdigest()


def one() -> dict:
    """The record of this process's setting."""
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.demos.gemma4.tt.model import Gemma4Model
    from transformers import AutoTokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextModel

    from tt_cellgemma.compare import metric
    from tt_cellgemma.host.pli import CanonicalPLI
    from tt_cellgemma.reference.checkpoint import Checkpoint
    from tt_cellgemma.samples import SAMPLES as ALL, Inputs
    from tt_cellgemma.tt.model import default_model_dir

    if os.environ.get("CELLGEMMA_SCREEN_THREADS"):
        torch.set_num_threads(int(os.environ["CELLGEMMA_SCREEN_THREADS"]))
    md = default_model_dir()
    cfg = json.loads((md / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    hidden, size, layers, eps = (cfg["hidden_size"], cfg["hidden_size_per_layer_input"], cfg["num_hidden_layers"],
                                 cfg["rms_norm_eps"])
    ck = Checkpoint(md)
    pre = next(p for p in ("model.language_model.", "model.") if p + "embed_tokens.weight" in ck.weight_map)
    names = ("embed_tokens_per_layer", "per_layer_model_projection", "per_layer_projection_norm")
    w = {k: ck.get(f"{pre}{k}.weight", torch.bfloat16) for k in names}
    table = ck.get(f"{pre}embed_tokens.weight", torch.bfloat16)
    upstream = types.SimpleNamespace(hidden_size_per_layer_input=size, layers=[None] * layers,
                                     per_layer_embed_scale=size ** 0.5, per_layer_model_projection_scale=hidden ** -0.5,
                                     per_layer_input_scale=2.0 ** -0.5, per_layer_input_weights=w,
                                     hf_config=types.SimpleNamespace(rms_norm_eps=eps))
    canonical = CanonicalPLI(w, layers, hidden, size, eps)
    proj = torch.nn.Linear(hidden, layers * size, bias=False)
    proj.weight.data = w["per_layer_model_projection"].float()
    norm = Gemma4RMSNorm(size, eps=eps)
    norm.weight.data = w["per_layer_projection_norm"].float()
    ref = types.SimpleNamespace(per_layer_model_projection=proj, per_layer_model_projection_scale=hidden ** -0.5,
                                config=types.SimpleNamespace(num_hidden_layers=layers),
                                hidden_size_per_layer_input=size, per_layer_projection_norm=norm,
                                per_layer_input_scale=2.0 ** -0.5)
    tok = AutoTokenizer.from_pretrained(md)
    inputs = Inputs(md)
    out = {"capability": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads(), "samples": {}}
    with torch.no_grad():
        for name in SAMPLES:
            ids = tok(inputs.text(ALL[name]), return_tensors="pt", add_special_tokens=False)["input_ids"]
            emb = F.embedding(ids, table).float() * hidden ** 0.5  # Engine.host_embeds
            up = torch.cat([p[0] for p in Gemma4Model._compute_per_layer_inputs(upstream, ids.int(), emb)], -1)
            can = torch.cat([p[0] for p in canonical(ids.int(), emb)], -1)
            rows = torch.cat([torch.cat([p[0] for p in canonical(ids[:, t:t + 1].int(), emb[:, t:t + 1])], -1)
                              for t in range(DECODE_ROWS)])
            g_tok = F.embedding(ids, w["embed_tokens_per_layer"].float()) * torch.tensor(size ** 0.5)
            g_emb = F.embedding(ids, table.float()) * torch.tensor(hidden ** 0.5)
            gold = Gemma4TextModel.project_per_layer_inputs(ref, g_emb, g_tok.reshape(*ids.shape, layers, size))
            gold = gold[0].reshape(ids.shape[1], -1)
            out["samples"][name] = {
                "tokens": int(ids.shape[1]), "upstream_fp32_bf16": sha(up), "canonical_bf16": sha(can),
                "canonical_decode_rows_bf16": sha(rows), "canonical_prefill_rows_bf16": sha(can[:DECODE_ROWS]),
                "transformers_fp32": sha(gold),
                "upstream_vs_transformers": metric("text.per_layer_inputs", up.float(), gold).row(),
                "canonical_vs_transformers": metric("text.per_layer_inputs", can.float(), gold).row()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--intel-mkl-branches", action="store_true")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one()))
        return
    settings = {k: (v, None) for k, v in SETTINGS.items()}
    tmp = tempfile.TemporaryDirectory()
    if a.intel_mkl_branches:
        src, lib = Path(tmp.name) / "mkl_intel.c", Path(tmp.name) / "libmkl_intel.so"
        src.write_text(SHIM)
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", str(lib), str(src)], check=True)
        settings.update({k: (v, str(lib)) for k, v in INTEL.items()})
    records = {}
    for name, (env, preload) in settings.items():
        e = {**os.environ, **env}
        if preload:
            e["LD_PRELOAD"] = preload
        run = subprocess.run([sys.executable, __file__, "--one"], env=e, capture_output=True, text=True, check=True)
        records[name] = {"env": {**env, **({"LD_PRELOAD": "the MKL Intel-vendor library"} if preload else {})},
                         **json.loads(run.stdout.strip().splitlines()[-1])}
        print(name, {s: (r["upstream_fp32_bf16"][:12], r["canonical_bf16"][:12]) for s, r in
                     records[name]["samples"].items()}, flush=True)
    summary = {}
    for s in SAMPLES:
        rs = [r["samples"][s] for r in records.values()]
        summary[s] = {k: len({r[k] for r in rs}) for k in ("upstream_fp32_bf16", "canonical_bf16",
                                                           "canonical_decode_rows_bf16", "transformers_fp32")}
        summary[s]["canonical_decode_rows_equal_prefill_rows"] = all(
            r["canonical_decode_rows_bf16"] == r["canonical_prefill_rows_bf16"] for r in rs)
    report = {"what": __doc__.strip().splitlines()[0], "settings": len(records), "distinct_digests": summary,
              "records": records}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
