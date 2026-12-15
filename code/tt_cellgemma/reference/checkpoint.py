"""Read-only view of a sharded (or single-file) safetensors checkpoint directory."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        index = model_dir / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(model_dir / "model.safetensors", "pt") as f:
                weight_map = {k: "model.safetensors" for k in f.keys()}
        self._files = {name: safe_open(model_dir / name, "pt") for name in sorted(set(weight_map.values()))}
        self.weight_map = weight_map

    def keys(self) -> list[str]:
        return list(self.weight_map)

    def shape(self, key: str) -> list[int]:
        return self._files[self.weight_map[key]].get_slice(key).get_shape()

    def get(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        return self._files[self.weight_map[key]].get_tensor(key).to(dtype)
