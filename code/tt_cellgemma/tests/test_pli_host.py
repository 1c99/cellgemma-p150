import hashlib
import math
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tt_cellgemma.host.pli import CanonicalPLI, install

H, P, L = 256, 64, 6  # P a power of 4, as in CellGemma (256): sqrt(P) scales bf16 exactly


def weights(seed=0, vocab=97, hidden=H, size=P, layers=L):
    g = torch.Generator().manual_seed(seed)
    return {"embed_tokens_per_layer": (torch.randn(vocab, layers * size, generator=g)).to(torch.bfloat16),
            "per_layer_model_projection": (torch.randn(layers * size, hidden, generator=g) * 0.05).to(torch.bfloat16),
            "per_layer_projection_norm": (torch.rand(size, generator=g) + 0.5).to(torch.bfloat16)}


def embeds(ids, seed=1, vocab=97, hidden=H):
    table = torch.randn(vocab, hidden, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return F.embedding(ids, table).float() * hidden ** 0.5


def canonical(w, layers=L, hidden=H, size=P):
    return CanonicalPLI(w, layers=layers, hidden=hidden, size=size, eps=1e-6)


def float64_oracle(ids, emb, w, layers=L, hidden=H, size=P, eps=1e-6):
    """The upstream PLI steps in numpy float64, rounded to bf16 once."""
    e = w["embed_tokens_per_layer"].double().numpy()[ids.numpy()] * size ** 0.5
    proj = emb.double().numpy() @ w["per_layer_model_projection"].double().numpy().T * hidden ** -0.5
    proj = proj.reshape(*proj.shape[:-1], -1, size)
    proj = proj / np.sqrt((proj ** 2).mean(-1, keepdims=True) + eps) * w["per_layer_projection_norm"].double().numpy()
    out = (proj + e.reshape(proj.shape)) * 2.0 ** -0.5
    return torch.from_numpy(out).to(torch.bfloat16)


def test_matches_the_float64_math_rounded_once():
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(2))
    emb = embeds(ids)
    w = weights()
    got = canonical(w)(ids.int(), emb)
    assert len(got) == L and all(p.shape == (1, 40, P) and p.dtype == torch.bfloat16 for p in got)
    oracle = float64_oracle(ids, emb, w)
    assert torch.equal(torch.stack(got, dim=2), oracle)


def test_repeated_tokens_and_padding():
    ids = torch.cat([torch.randint(0, 97, (1, 50), generator=torch.Generator().manual_seed(7)),
                     torch.zeros(1, 206, dtype=torch.long)], dim=1)
    emb, w = embeds(ids), weights()
    assert torch.equal(torch.stack(canonical(w)(ids.int(), emb), dim=2), float64_oracle(ids, emb, w))


def test_same_token_with_other_embeddings():
    """Golden feeds pass embeddings that are not the table's; equal ids then do not mean equal rows."""
    ids = torch.tensor([[5, 5, 7, 5]])
    emb, w = embeds(ids), weights()
    emb[0, 1] += 0.25
    got = torch.stack(canonical(w)(ids.int(), emb), dim=2)
    assert torch.equal(got, float64_oracle(ids, emb, w))
    assert not torch.equal(got[0, 0], got[0, 1])


def test_close_to_the_upstream_fp32_steps():
    """Same math as tt-metal's `_compute_per_layer_inputs`; the fp32 version differs by bf16 rounding only."""
    ids = torch.randint(0, 97, (1, 33), generator=torch.Generator().manual_seed(3))
    emb, w = embeds(ids), weights()
    e = (F.embedding(ids, w["embed_tokens_per_layer"]) * P ** 0.5).reshape(1, 33, L, P)
    proj = (F.linear(emb, w["per_layer_model_projection"].float()) * H ** -0.5).reshape(1, 33, L, P)
    proj = proj * torch.rsqrt(proj.pow(2).mean(-1, keepdim=True) + 1e-6) * w["per_layer_projection_norm"].float()
    fp32 = ((proj + e.float()) * 2.0 ** -0.5).to(torch.bfloat16)
    got = torch.stack(canonical(w)(ids.int(), emb), dim=2)
    ulp = fp32.float().abs() * 2.0 ** -7
    assert ((got.float() - fp32.float()).abs() <= ulp + 1e-30).all()


def _digest(t):
    return hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("threads", [1, 2, 3, 4])
def test_same_bits_for_any_thread_count(threads):
    ids = torch.randint(0, 97, (1, 257), generator=torch.Generator().manual_seed(4))
    emb, w = embeds(ids, hidden=1024), weights(hidden=1024, size=64, layers=8)
    pli = canonical(w, layers=8, hidden=1024, size=64)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        ref = _digest(torch.stack(pli(ids.int(), emb), dim=2))
        torch.set_num_threads(threads)
        assert _digest(torch.stack(pli(ids.int(), emb), dim=2)) == ref
    finally:
        torch.set_num_threads(before)


def test_a_decode_row_equals_its_prefill_row():
    """One token alone (the decode path, a matrix-vector product) gets the bits it gets inside a prefill (a matrix
    product), so prefill and decode feed the device the same per-layer input for the same token."""
    ids = torch.randint(0, 97, (1, 300), generator=torch.Generator().manual_seed(5))
    emb, w = embeds(ids, hidden=1024), weights(hidden=1024, size=64, layers=8)
    pli = canonical(w, layers=8, hidden=1024, size=64)
    full = torch.stack(pli(ids.int(), emb), dim=2)
    for t in (0, 17, 299):
        one = torch.stack(pli(ids[:, t:t + 1].int(), emb[:, t:t + 1]), dim=2)
        assert torch.equal(one[0, 0], full[0, t])


def test_install_replaces_the_upstream_method():
    w = weights()
    model = types.SimpleNamespace(per_layer_input_weights=w, layers=[None] * L, hidden_size_per_layer_input=P,
                                  hf_config=types.SimpleNamespace(rms_norm_eps=1e-6, hidden_size=H),
                                  per_layer_embed_scale=P ** 0.5, per_layer_model_projection_scale=H ** -0.5,
                                  per_layer_input_scale=2.0 ** -0.5)
    install(model)
    ids = torch.randint(0, 97, (1, 9), generator=torch.Generator().manual_seed(6))
    emb = embeds(ids)
    assert torch.equal(torch.stack(model._compute_per_layer_inputs(ids.int(), emb), dim=2),
                       float64_oracle(ids, emb, w))


def test_install_refuses_other_scales():
    model = types.SimpleNamespace(per_layer_input_weights=weights(), layers=[None] * L, hidden_size_per_layer_input=P,
                                  hf_config=types.SimpleNamespace(rms_norm_eps=1e-6, hidden_size=H),
                                  per_layer_embed_scale=P ** 0.5, per_layer_model_projection_scale=H ** -0.5,
                                  per_layer_input_scale=math.sqrt(0.6))
    with pytest.raises(ValueError, match="per_layer_input_scale"):
        install(model)
