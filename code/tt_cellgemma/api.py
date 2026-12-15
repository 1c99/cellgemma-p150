"""Python API: ``CellGemma.from_pretrained(...)`` and ``model.predict(dataset, perturbation, ...)``, shared by the server.

One prediction is the two-stage system of the model card: Stage 1 (the decoder LM, on the p150 or the fp32 CPU
reference) writes ranked residual genes, Stage 2 (the dataset's ExpressionDecoder, a small MLP on the host CPU) turns
them into expression and log fold change over the dataset's genes.

Backends: ``tt`` (TTNN on one Blackhole p150) and ``cpu_fp32`` (the official transformers model in fp32, about 32 GB
of RAM). ``CELLGEMMA_BACKEND`` picks one (default ``tt``); a ``tt`` start that fails raises, it never falls back to
CPU. Decoding is greedy (the card's evaluation samples at temperature 0.7; greedy makes a request reproducible and
comparable with the fp32 reference).

Weights resolve before any device opens: ``weights_dir``, then ``CELLGEMMA_WEIGHTS_DIR``, then the HF snapshot of
google/cellgemma-e4b at the pinned revision.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .host.prompts import END_OF_TURN, Cell, build_prompt, chat, parse_genes
from .host.prompts import knockdown as knockdown_text

REPO = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
ALLOW_PATTERNS = ("config.json", "model-*.safetensors", "model.safetensors.index.json", "tokenizer.json",
                  "tokenizer_config.json", "controls_sample.json", "kg_sentences.json", "decoders/*/config.json",
                  "decoders/*/mean_delta_global.json", "decoders/*/model.safetensors")
BACKENDS = ("tt", "cpu_fp32")
# Serving profile -> device precision row of tt/model.py PROFILES.
PROFILES = {"accurate": "bf16", "fast": "bfp8"}
DATASETS = ("dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000", "norman", "parse", "rpe1", "sciplex", "tahoe",
            "tisch", "vcc")


class InputError(ValueError):
    """A request the model refuses (the server answers 400)."""


class NonFiniteOutput(RuntimeError):
    def __init__(self, name: str):
        super().__init__(f"non-finite values in {name}")
        self.output = name


def check_finite(name: str, t) -> None:
    import torch

    if not bool(torch.isfinite(t).all()):
        raise NonFiniteOutput(name)


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"CELLGEMMA_{name}") or default


@dataclass
class Prediction:
    text: str
    token_ids: list[int]
    up: list[str]
    down: list[str]
    genes: list[str]
    expression: np.ndarray
    lfc: np.ndarray
    finish_reason: str  # "stop" (end of turn) or "length"
    prompt_tokens: int
    completion_tokens: int
    backend: str
    profile: str
    timing_ms: dict[str, float] = field(default_factory=dict)
    revision: str | None = REVISION

    def to_dict(self, vectors: bool = True) -> dict[str, Any]:
        out = {"model": CellGemma.MODEL_NAME, "weights": f"{REPO}@{self.revision or 'unknown'}",
               "backend": self.backend,
               "profile": self.profile, "text": self.text, "token_ids": list(self.token_ids), "up": self.up, "down": self.down,
               "finish_reason": self.finish_reason,
               "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens},
               "timing_ms": dict(self.timing_ms)}
        if vectors:
            out.update(genes=self.genes, expression=[round(float(x), 6) for x in self.expression],
                       lfc=[round(float(x), 6) for x in self.lfc])
        return out


def resolve_weights(weights_dir: str | Path | None = None) -> tuple[Path, dict]:
    """The snapshot directory and what it holds: the pinned revision from the hub, or for a local directory the
    revision its hub path or snapshot.json records (None when it records none)."""
    local = weights_dir or _env("WEIGHTS_DIR")
    if local:
        from .tt.model import weights_revision

        path = Path(local)
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"{path} is not a CellGemma snapshot (no config.json)")
        try:
            revision = weights_revision(path)
        except FileNotFoundError:
            revision = None
        return path, {"repo": REPO, "revision": revision, "local_dir": str(path)}
    from huggingface_hub import constants, snapshot_download

    path = snapshot_download(REPO, revision=REVISION, allow_patterns=list(ALLOW_PATTERNS),
                             local_files_only=constants.HF_HUB_OFFLINE)
    return Path(path), {"repo": REPO, "revision": REVISION}


class CellGemma:
    MODEL_NAME = "cellgemma-p150"
    DEFAULT_PROFILE = "accurate"
    DEFAULT_REVISION = REVISION
    DEFAULT_MAX_NEW_TOKENS = 512
    MAX_NEW_TOKENS = 8192

    def __init__(self, *, model_dir: Path, tokenizer, backend: str, profile: str, runner, close, device: dict,
                 max_seq_len: int, weights: dict | None = None):
        from .samples import Inputs

        self.model_dir, self.tokenizer, self.backend, self.profile = model_dir, tokenizer, backend, profile
        self._runner, self._close, self._device, self.max_seq_len = runner, close, device, max_seq_len
        self.inputs = Inputs(model_dir)
        self.weights = weights or {"repo": REPO, "revision": REVISION}
        self.stop_ids = [i for i in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(END_OF_TURN))
                         if i is not None]
        self._decoders: dict[str, Any] = {}
        self.warmup_ms: float | None = None

    @classmethod
    def from_pretrained(cls, *, weights_dir: str | Path | None = None, backend: str | None = None,
                        profile: str | None = None, warmup: bool | None = None) -> "CellGemma":
        backend = backend or _env("BACKEND", "tt")
        profile = profile or _env("PROFILE", cls.DEFAULT_PROFILE)
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}: expected one of {BACKENDS}")
        if profile not in PROFILES:
            raise ValueError(f"profile {profile!r}: expected one of {sorted(PROFILES)}")
        if warmup is None:
            warmup = _env("WARMUP", "1") not in ("0", "none")
        path, weights = resolve_weights(weights_dir)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
        if backend == "tt":
            from .tt.session import MAX_SEQ_LEN, TTSession

            session = TTSession(PROFILES[profile], path)
            runner, close, max_seq_len = session.generate, session.close, MAX_SEQ_LEN
            device = {"backend": "tt", "arch": "blackhole", "mesh_shape": "1x1", "dispatch": session.dispatch,
                      "grid": f"{session.grid[0]}x{session.grid[1]}", "decode_trace": session.engine.trace_decode}
        else:
            runner, close, max_seq_len = cpu_runner(path), (lambda: None), 16384
            device = {"backend": "cpu_fp32", "device": "cpu"}
        try:
            model = cls(model_dir=path, tokenizer=tok, backend=backend, profile=profile if backend == "tt" else "fp32",
                        runner=runner, close=close, device=device, max_seq_len=max_seq_len, weights=weights)
            if warmup:
                t0 = time.perf_counter()
                model.predict("k562", knockdown=["MYC"], cell_index=0, max_new_tokens=2)
                model.warmup_ms = (time.perf_counter() - t0) * 1e3
        except BaseException:
            close()
            raise
        return model

    def decoder(self, dataset: str):
        from .host.decoder import load_decoder

        if dataset not in self._decoders:
            self._decoders[dataset] = load_decoder(self.model_dir, dataset)
        return self._decoders[dataset]

    def cell(self, dataset: str, cell_index: int | None, control: dict[str, float] | None) -> Cell:
        """The baseline cell: `control` (gene -> log1p normalized expression) or row `cell_index` of the repo's
        controls_sample.json (tahoe and k562 only)."""
        if (control is None) == (cell_index is None):
            raise InputError("give exactly one of control (gene -> expression) or cell_index")
        if control is not None:
            if not control:
                raise InputError("control: empty")
            vals = np.asarray(list(control.values()), dtype=np.float32)
            if not np.isfinite(vals).all() or (vals < 0).any():
                raise InputError("control: expression must be finite and non-negative (log1p normalized)")
            genes = [g.upper() for g in control]
            dupes = sorted({g for g in genes if genes.count(g) > 1})
            if dupes:
                raise InputError(f"control: genes named twice (case-insensitive): {dupes}")
            return Cell(genes, vals)
        sample = self.inputs.controls.get(dataset)
        if sample is None:
            raise InputError(f"cell_index: controls_sample.json has no {dataset!r} cells "
                             f"(it has {sorted(self.inputs.controls)}); pass control instead")
        if not 0 <= cell_index < len(sample["cells"]):
            raise InputError(f"cell_index {cell_index}: expected 0..{len(sample['cells']) - 1}")
        return Cell.from_controls(self.inputs.controls, dataset, cell_index)

    def predict(self, dataset: str, perturbation: str | None = None, *, knockdown: list[str] | None = None,
                cell_index: int | None = None, control: dict[str, float] | None = None,
                max_new_tokens: int | None = None) -> Prediction:
        """Ranked residual genes and the reconstructed expression of one baseline cell under one perturbation.
        `perturbation` is the card's free text (drug name, SMILES and concentration; a cytokine; a treatment);
        `knockdown` names genes whose knowledge-graph sentences make the `Gene knockdown:` lines."""
        t0 = time.perf_counter()
        if dataset not in DATASETS:
            raise InputError(f"dataset {dataset!r}: expected one of {DATASETS}")
        if bool(perturbation and perturbation.strip()) == bool(knockdown):
            raise InputError("give exactly one of perturbation (text) or knockdown (gene symbols)")
        if knockdown:
            missing = [g for g in knockdown if g.upper() not in self.inputs.kg]
            if missing:
                raise InputError(f"knockdown: no knowledge-graph sentence for {missing}")
            perturbation = knockdown_text(self.inputs.kg, *[g.upper() for g in knockdown])
        n = self.DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        if not 1 <= n <= self.MAX_NEW_TOKENS:
            raise InputError(f"max_new_tokens {n}: expected 1..{self.MAX_NEW_TOKENS}")
        cell = self.cell(dataset, cell_index, control)
        dec, mean_delta = self.decoder(dataset)
        baseline = cell.baseline(mean_delta)
        text = chat(build_prompt(perturbation, cell, baseline))
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if ids.shape[0] + n > self.max_seq_len:
            raise InputError(f"prompt of {ids.shape[0]} tokens + max_new_tokens {n} exceeds {self.max_seq_len}")
        t1 = time.perf_counter()
        gen = self._runner(ids, n, set(self.stop_ids), check_finite)
        t2 = time.perf_counter()
        out_text = self.tokenizer.decode(gen.tokens, skip_special_tokens=True).strip()
        from .host.decoder import reconstruct

        expr, lfc = reconstruct(out_text, cell, baseline, dec)
        up, down = parse_genes(out_text, set(cell.genes))
        stopped = bool(gen.tokens) and gen.tokens[-1] in self.stop_ids
        t3 = time.perf_counter()
        return Prediction(out_text, list(gen.tokens), up, down, cell.genes, expr, lfc, "stop" if stopped else "length", int(ids.shape[0]),
                          len(gen.tokens), self.backend, self.profile,
                          {"preprocess": round((t1 - t0) * 1e3, 3), **gen.timing_ms,
                           "generate": round((t2 - t1) * 1e3, 3), "stage2": round((t3 - t2) * 1e3, 3),
                           "model_total": round((t3 - t0) * 1e3, 3)}, self.weights["revision"])

    @property
    def info(self) -> dict[str, Any]:
        if self.backend == "tt":
            from .tt.model import PROFILES as ROWS

            precision = {"name": PROFILES[self.profile], **ROWS[PROFILES[self.profile]]}
        else:
            precision = {"name": "cpu_fp32", "weights": "float32"}
        return {"model": self.MODEL_NAME, "backend": self.backend, "profile": self.profile, "precision": precision,
                "weights": dict(self.weights), "warmup_ms": self.warmup_ms,
                "datasets": list(DATASETS), "control_cells": {k: len(v["cells"]) for k, v in
                                                              self.inputs.controls.items()},
                "max_new_tokens": self.MAX_NEW_TOKENS, "max_seq_len": self.max_seq_len,
                "decoding": "greedy", "stop_token_ids": list(self.stop_ids), "device": dict(self._device),
                "use": "research only; biology, not clinical"}

    def close(self) -> None:
        if self._close is not None:
            self._close()
            self._close = None

    def __enter__(self) -> "CellGemma":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def cpu_runner(path: Path):
    """Greedy generation with the official transformers model in fp32 on the host CPU."""
    import torch
    from transformers import AutoModelForCausalLM

    from .tt.engine import Generation

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()

    @torch.inference_mode()
    def run(ids, max_new_tokens, stops, check=None):
        t0 = time.perf_counter()
        ids = ids.reshape(1, -1)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, eos_token_id=sorted(stops), pad_token_id=0, output_logits=True,
                             return_dict_in_generate=True)
        if check:
            for row in out.logits:
                check("logits", row)
        ms = round((time.perf_counter() - t0) * 1e3, 3)
        return Generation(out.sequences[0, ids.shape[1]:].tolist(), {"cpu_generate": ms})

    return run
