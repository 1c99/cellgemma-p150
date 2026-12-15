import torch
from safetensors.torch import save_file

from tt_cellgemma.reference.checkpoint import Checkpoint
from tt_cellgemma.tt.lazy_state import LazyStateDict, substate


def test_lazy_reads_placeholders_and_injected(tmp_path):
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.ones(4, 2),
               "model.embed_tokens_per_layer.weight": torch.full((3, 2), 2.0)}, str(tmp_path / "model.safetensors"))
    sd = LazyStateDict(Checkpoint(tmp_path), placeholders=True)
    assert sd["model.embed_tokens_per_layer.weight"].eq(2).all()
    assert sd["model.layers.0.self_attn.q_proj.weight"].shape == (4, 2)
    k = "model.layers.0.self_attn.k_proj.weight"
    assert k not in sd
    sd.setdefault(k, torch.zeros(1, 2))
    assert k in sd and sd[k].eq(0).all()
    attn = substate(substate(sd, "model.layers.0"), "self_attn")
    assert sorted(attn) == ["k_proj.weight", "q_proj.weight"]
    assert attn["k_proj.weight"].eq(0).all()
