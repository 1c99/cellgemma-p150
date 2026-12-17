"""CellGemma adapter of cleanroom_v2.py: the end-to-end samples of test_e2e_device.py, with its five metrics.

ref_fp32 is the official transformers model (google/cellgemma-e4b at the pinned revision) in float32, greedy for up to
STEPS tokens from the sample's prompt; ref_bf16 is the same model after `model.to(torch.bfloat16)`, greedy for as many
tokens as ref_fp32 generated (the device gets the same budget, as in test_e2e_device.py). The prompt is token ids, so no
input is cast. Each reference output holds the generated token ids and the top-TOPK logits of every step; the metrics
read the tokens, and the logits make two different computations differ in tensor_sha256 even when their tokens agree.
The device is `CellGemma.predict` on the p150 in each profile.

The metrics are those of test_e2e_device.py, of each output against ref_fp32: first_token, top10_overlap,
top25_overlap and rank_spearman of the ranked signed genes, and expression_pcc of the Stage 2 residual expression. Stage
2 (the dataset's ExpressionDecoder, a small host MLP that the device pipeline also runs in float32 on the CPU) is
applied the same way to the text of all three outputs, so the envelope measures the language model only.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from tt_cellgemma._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)

PORT = "cellgemma-p150"
PROFILES = ("accurate", "fast")
SPLITS = ("gate", "heldout")
SAMPLES = {"gate": ("tahoe_panobinostat", "k562_myc"),
           "heldout": ("k562_gata1", "k562_myc_gata1", "tahoe_panobinostat_c1")}
KINDS = ("first_token", "top10_overlap", "top25_overlap", "rank_spearman", "expression_pcc")
METRICS = {split: tuple(f"{s}_{k}" for s in names for k in KINDS) for split, names in SAMPLES.items()}
STEPS = 256
TOPK = 16
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "eval" / "cache" / "v2"


@dataclass(frozen=True)
class Split:
    name: str
    names: tuple[str, ...]
    prompts: tuple[tuple[int, ...], ...]

    def describe(self) -> dict:
        return {"n": len(self.names), "max_new_tokens": STEPS,
                "samples": [{"name": n, "prompt_tokens": len(p),
                             "prompt_ids_sha256": refmanifest.tensor_sha256(torch.tensor(p))}
                            for n, p in zip(self.names, self.prompts)]}


@lru_cache(maxsize=1)
def _host():
    """(model_dir, tokenizer, Inputs, stop ids) of the pinned weights."""
    from transformers import AutoTokenizer

    from tt_cellgemma.api import resolve_weights
    from tt_cellgemma.host.prompts import END_OF_TURN
    from tt_cellgemma.samples import Inputs

    path, _ = resolve_weights(None)
    tok = AutoTokenizer.from_pretrained(path)
    stops = [i for i in (tok.eos_token_id, tok.convert_tokens_to_ids(END_OF_TURN)) if i is not None]
    return path, tok, Inputs(path), stops


@lru_cache(maxsize=None)
def load_split(split: str) -> Split:
    from tt_cellgemma.samples import SAMPLES as SPEC

    _, tok, inputs, _ = _host()
    prompts = tuple(tuple(tok(inputs.text(SPEC[n]), add_special_tokens=False)["input_ids"]) for n in SAMPLES[split])
    return Split(split, SAMPLES[split], prompts)


def _fp32_tokens(split: str) -> list[list[int]]:
    """The token ids of ref_fp32 for every sample of the split: the budget of ref_bf16 and of the device."""
    from safetensors.torch import load_file

    path = CACHE / f"{split}.fp32.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: ref_fp32 of {split} first (refs runs fp32 before bf16)")
    out = load_file(str(path))
    return [out[f"{k}.tokens"].long().tolist() for k in range(len(SAMPLES[split]))]


def reference(dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    path, _, _, stops = _host()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    if dtype == torch.bfloat16:
        model.to(torch.bfloat16)

    @torch.inference_mode()
    def run(s: Split) -> dict[str, torch.Tensor]:
        budget = [STEPS] * len(s.names) if dtype == torch.float32 else [len(t) for t in _fp32_tokens(s.name)]
        out = {}
        for k, (prompt, n) in enumerate(zip(s.prompts, budget)):
            ids = torch.tensor([prompt], dtype=torch.long)
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=n,
                               eos_token_id=stops, pad_token_id=0, output_logits=True, return_dict_in_generate=True)
            logits = torch.stack([x[0].float() for x in g.logits])
            out[f"{k}.tokens"] = g.sequences[0, ids.shape[1]:].float()
            out[f"{k}.top_logits"] = logits.topk(TOPK, dim=-1).values
        return out
    return run


@contextmanager
def device(profile: str):
    from tt_cellgemma.api import CellGemma
    from tt_cellgemma.samples import SAMPLES as SPEC

    model = CellGemma.from_pretrained(backend="tt", profile=profile, warmup=False)

    def run(s: Split) -> dict[str, torch.Tensor]:
        out = {}
        for k, (name, prompt, want) in enumerate(zip(s.names, s.prompts, _fp32_tokens(s.name))):
            spec = SPEC[name]
            if spec.knockdown:
                p = model.predict(spec.dataset, knockdown=list(spec.knockdown), cell_index=spec.cell,
                                  max_new_tokens=len(want))
            else:
                p = model.predict(spec.dataset, spec.perturbation, cell_index=spec.cell, max_new_tokens=len(want))
            if p.prompt_tokens != len(prompt):
                raise AssertionError(f"{name}: the API prompt differs from the reference prompt")
            out[f"{k}.tokens"] = torch.tensor(p.token_ids, dtype=torch.float32)
        return out
    try:
        yield run
    finally:
        model.close()


@lru_cache(maxsize=None)
def _stage2(name: str):
    """(cell, baseline, decoder) of a sample, as CellGemma.predict builds them."""
    from tt_cellgemma.host.decoder import load_decoder
    from tt_cellgemma.host.prompts import Cell
    from tt_cellgemma.samples import SAMPLES as SPEC

    path, _, inputs, _ = _host()
    spec = SPEC[name]
    dec, mean_delta = load_decoder(path, spec.dataset)
    cell = Cell.from_controls(inputs.controls, spec.dataset, spec.cell)
    return cell, cell.baseline(mean_delta), dec


def sample_metrics(got: list[int], want: list[int], got_text: str, want_text: str, stage2) -> dict[str, float]:
    """test_e2e_device.py `measure` of one output against ref_fp32."""
    import numpy as np

    from tt_cellgemma.compare import gene_agreement, pcc
    from tt_cellgemma.host.decoder import reconstruct

    g = gene_agreement(got_text, want_text)
    cell, base, dec = stage2
    e_got, _ = reconstruct(got_text, cell, base, dec)
    e_want, _ = reconstruct(want_text, cell, base, dec)
    return {"first_token": float(bool(got) and bool(want) and got[0] == want[0]),
            "top10_overlap": g["top10_overlap"], "top25_overlap": g["top25_overlap"],
            "rank_spearman": g["rank_spearman"],
            "expression_pcc": pcc(torch.tensor(np.asarray(e_got - base)), torch.tensor(np.asarray(e_want - base)))}


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    _, tok, _, _ = _host()
    text = lambda ids: tok.decode(ids, skip_special_tokens=True).strip()  # noqa: E731
    rows = {}
    for k, name in enumerate(s.names):
        got, want = out[f"{k}.tokens"].long().tolist(), ref[f"{k}.tokens"].long().tolist()
        for kind, v in sample_metrics(got, want, text(got), text(want), _stage2(name)).items():
            rows[f"{name}_{kind}"] = float(v)
    return rows


def weights_available() -> bool:
    try:
        _host()
        return True
    except Exception:  # noqa: BLE001  (no snapshot on this host)
        return False


def synthetic_split(split: str) -> Split:
    return load_split(split)


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    """A plausible ref_fp32 of every sample: a short ranked-gene answer."""
    _, tok, _, _ = _host()
    out = {}
    for k, name in enumerate(SAMPLES[split]):
        cell, _, _ = _stage2(name)
        text = " ".join(f"{'+' if i % 2 else '-'}{g}" for i, g in enumerate(cell.genes[:40]))
        out[f"{k}.tokens"] = torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.float32)
    return out
