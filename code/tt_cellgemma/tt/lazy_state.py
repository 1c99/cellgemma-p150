"""A read-on-access state dict for the tt-metal gemma4 model, so the checkpoint never sits in host RAM twice.

Upstream `Gemma4ModelArgs.load_state_dict` reads every shard into one dict. Here each tensor is read from its
safetensors shard when a module asks for it, and dropped once `ttnn.as_tensor` has copied it to the device. On a warm
tensor cache `as_tensor` ignores the host tensor, so keys for which `placeholders` is true get uninitialised tensors
of the right shape instead, except for the weights the model reads on the host.

`setdefault` adds a tensor that the checkpoint does not hold: upstream injects zero K/V projections for the
KV-shared layers, whose checkpoints omit them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

import torch

from ..reference.checkpoint import Checkpoint

# Read on the host by the gemma4 model (F.embedding, per-layer inputs, .item()), so they must be real even on a warm
# cache.
HOST_WEIGHT_SUFFIXES = ("embed_tokens.weight", "embed_tokens_per_layer.weight", "per_layer_model_projection.weight",
                        "per_layer_projection_norm.weight", ".layer_scalar", "layer_scalar")


class LazyStateDict(Mapping):
    def __init__(self, checkpoint: Checkpoint, prefix: str = "", placeholders: Callable[[str], bool] | bool = False,
                 dtype: torch.dtype = torch.bfloat16, extra: dict[str, torch.Tensor] | None = None):
        self._ckpt = checkpoint
        self._prefix = prefix
        self._placeholders = placeholders
        self._dtype = dtype
        self._extra = {} if extra is None else extra
        self._keys = [k[len(prefix):] for k in checkpoint.keys() if k.startswith(prefix)]

    def _has(self, full: str) -> bool:
        return full in self._ckpt.weight_map or full in self._extra

    def __getitem__(self, key: str) -> torch.Tensor:
        full = self._prefix + key
        if full in self._extra:
            return self._extra[full]
        if full not in self._ckpt.weight_map:
            raise KeyError(key)
        cached = self._placeholders(full) if callable(self._placeholders) else self._placeholders
        if cached and not full.endswith(HOST_WEIGHT_SUFFIXES):
            return torch.empty(self._ckpt.shape(full), dtype=self._dtype)
        return self._ckpt.get(full, self._dtype)

    def setdefault(self, key: str, value: torch.Tensor) -> torch.Tensor:
        full = self._prefix + key
        if not self._has(full):
            self._extra[full] = value
        return self[key]

    def __iter__(self) -> Iterator[str]:
        extra = [k[len(self._prefix):] for k in self._extra if k.startswith(self._prefix)]
        return iter(self._keys + [k for k in extra if k not in self._keys])

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._has(self._prefix + key)

    def sub(self, key: str) -> "LazyStateDict":
        return LazyStateDict(self._ckpt, f"{self._prefix}{key}.", self._placeholders, self._dtype, self._extra)


def substate(state, key: str):
    """Drop-in for `models.demos.gemma4.utils.substate.substate` that keeps a LazyStateDict lazy."""
    if isinstance(state, LazyStateDict):
        return state.sub(key)
    prefix = f"{key}."
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
