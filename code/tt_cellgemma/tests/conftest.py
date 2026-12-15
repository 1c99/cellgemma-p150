from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "cellgemma_e4b.config.json"


def tiny_config_dict() -> dict:
    """The CellGemma config with every size shrunk and every structural switch kept: per-layer embeddings, KV sharing
    over the last layers, wider global heads, proportional partial rope, sliding/full mix, softcap, tied embeddings."""
    c = json.loads(CONFIG.read_text())
    c.update(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             global_head_dim=32, num_hidden_layers=6, num_kv_shared_layers=2, sliding_window=8, vocab_size=320,
             vocab_size_per_layer_input=320, hidden_size_per_layer_input=8,
             layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                          "sliding_attention", "full_attention"])
    c.pop("per_layer_config", None)
    return c


@pytest.fixture(scope="session")
def tiny_config():
    from transformers import Gemma4TextConfig

    return Gemma4TextConfig(**tiny_config_dict())


@pytest.fixture(scope="session")
def tiny_model(tiny_config):
    from transformers import Gemma4ForCausalLM

    torch.manual_seed(0)
    model = Gemma4ForCausalLM(tiny_config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.08)
        for layer in model.model.layers:
            layer.layer_scalar.fill_(0.9)
    return model
