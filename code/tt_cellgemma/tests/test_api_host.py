import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tt_cellgemma.api import CellGemma, InputError
from tt_cellgemma.host.decoder import ExpressionDecoder
from tt_cellgemma.tt.engine import Generation

GENES = ["A", "B", "C", "D"]


class Tok:
    eos_token_id = 1
    vocab = {"<turn|>": 106, "+B": 10, "-C": 11, "+ZZ": 12}

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        self.last = text
        return {"input_ids": torch.arange(len(text.split()))[None]}

    def convert_tokens_to_ids(self, t):
        return self.vocab[t]

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids if not (skip_special_tokens and i in (1, 106)))


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "controls_sample.json").write_text(json.dumps(
        {"k562": {"genes": GENES, "cells": [{"expression": [0.0, 2.0, 1.0, 3.0]}]}}))
    (tmp_path / "kg_sentences.json").write_text(json.dumps({"MYC": "MYC functional MAX"}))
    d = tmp_path / "decoders" / "k562"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [8]}))
    (d / "mean_delta_global.json").write_text(json.dumps({"a": 0.5, "b": 0.0, "c": 0.0, "d": 0.0}))
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in ExpressionDecoder(12, [8]).state_dict().items()}
    save_file(state, str(d / "model.safetensors"))
    return tmp_path


def make(model_dir, tokens):
    calls = []

    def runner(ids, n, stops, check=None):
        calls.append((ids, n, stops))
        return Generation(tokens[:n], {"decode": 1.0})

    m = CellGemma(model_dir=model_dir, tokenizer=Tok(), backend="tt", profile="accurate", runner=runner,
                  close=lambda: None, device={}, max_seq_len=128)
    return m, calls


def test_predict_knockdown_two_stages(model_dir):
    m, calls = make(model_dir, [10, 11, 12, 106])
    p = m.predict("k562", knockdown=["myc"], cell_index=0, max_new_tokens=8)
    assert "Gene knockdown: MYC functional MAX" in m.tokenizer.last
    assert m.tokenizer.last.startswith("<bos><|turn>user\n")
    assert calls[0][2] == {1, 106}
    assert (p.up, p.down, p.finish_reason) == (["B"], ["C"], "stop")
    assert p.expression[0] == 0.5 and p.expression[3] == 3.0
    np.testing.assert_allclose(p.lfc, p.expression - np.array([0.0, 2.0, 1.0, 3.0]))
    d = p.to_dict()
    assert d["genes"] == GENES and len(d["expression"]) == 4 and d["usage"]["completion_tokens"] == 4


def test_predict_with_own_control_and_length(model_dir):
    m, _ = make(model_dir, [10, 10, 10])
    p = m.predict("k562", "Drug name: X", control={"a": 1.0, "b": 0.0, "c": 2.0, "d": 0.5}, max_new_tokens=2)
    assert p.finish_reason == "length" and p.completion_tokens == 2


@pytest.mark.parametrize("kwargs,msg", [
    (dict(dataset="mouse", perturbation="x", cell_index=0), "dataset"),
    (dict(dataset="k562", cell_index=0), "exactly one of perturbation"),
    (dict(dataset="k562", perturbation="x", knockdown=["MYC"], cell_index=0), "exactly one of perturbation"),
    (dict(dataset="k562", knockdown=["NOPE"], cell_index=0), "knowledge-graph"),
    (dict(dataset="k562", perturbation="x"), "control"),
    (dict(dataset="k562", perturbation="x", cell_index=5), "cell_index"),
    (dict(dataset="tahoe", perturbation="x", cell_index=0), "no 'tahoe' cells"),
    (dict(dataset="k562", perturbation="x", control={"a": -1.0}), "non-negative"),
    (dict(dataset="k562", perturbation="x", cell_index=0, max_new_tokens=0), "max_new_tokens"),
    (dict(dataset="k562", perturbation="x " * 200, cell_index=0, max_new_tokens=8), "exceeds"),
])
def test_predict_refuses(model_dir, kwargs, msg):
    m, calls = make(model_dir, [10])
    with pytest.raises(InputError, match=msg):
        m.predict(**kwargs)
    assert not calls


def test_control_genes_that_collide_after_upper_casing_are_refused(model_dir):
    m, calls = make(model_dir, [10])
    with pytest.raises(InputError, match="MYC"):
        m.predict("k562", "x", control={"myc": 1.0, "MYC": 2.0, "b": 0.5}, max_new_tokens=8)
    assert not calls


def test_a_tokenizer_without_eos_stops_on_end_of_turn_only(model_dir):
    class NoEos(Tok):
        eos_token_id = None

    calls = []
    m = CellGemma(model_dir=model_dir, tokenizer=NoEos(), backend="tt", profile="accurate",
                  runner=lambda ids, n, stops, check=None: calls.append(stops) or Generation([10, 106], {}),
                  close=lambda: None, device={}, max_seq_len=128)
    p = m.predict("k562", knockdown=["MYC"], cell_index=0, max_new_tokens=4)
    assert calls == [{106}] and m.info["stop_token_ids"] == [106] and p.finish_reason == "stop"


@pytest.mark.parametrize("pinned", [True, False])
def test_reported_weights_are_the_loaded_snapshot(model_dir, monkeypatch, pinned):
    import transformers

    from tt_cellgemma import api

    rev = "0123456789abcdef0123456789abcdef01234567"
    if pinned:
        (model_dir / "snapshot.json").write_text(json.dumps({"revision": rev}))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: Tok())
    monkeypatch.setattr(api, "cpu_runner", lambda path: lambda ids, n, stops, check=None: Generation([10, 106], {}))
    m = CellGemma.from_pretrained(weights_dir=model_dir, backend="cpu_fp32", warmup=False)
    want = rev if pinned else None
    assert m.info["weights"] == {"repo": api.REPO, "revision": want, "local_dir": str(model_dir)}
    body = m.predict("k562", "x", cell_index=0, max_new_tokens=2).to_dict()
    assert body["weights"] == f"{api.REPO}@{want or 'unknown'}"
