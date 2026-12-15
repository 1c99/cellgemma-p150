"""Build the tt-metal 18b718f8 `models/demos/gemma4` text model (the E4B path: per-layer inputs, KV sharing) on one
p150 (1x1 mesh) from a lazy state dict over the CellGemma checkpoint.

Upstream code runs unchanged except that `substate` in the gemma4 modules is swapped for the lazy-aware one
(`lazy_state.py`), the per-module dtypes come from `PROFILES` (upstream's `precision_overrides.json` has no entry
for a checkpoint directory named after CellGemma, and keys its lookup on that name), and the host per-layer inputs
come from `host/pli.py`, which gives every x86 host the same bits.

A build writes the ttnn tensor cache for the layers it constructs, then a marker with the tt-metal commit, the layer
count and every cache file. Later builds check the marker and hand out placeholders for cached weights, except the host weights.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROFILES: dict[str, dict[str, str]] = {
    # Upstream's E4B single-p150 default: every module bf16.
    "bf16": {"shared_mlp": "bf16", "attention": "bf16", "router": "bf16", "lm_head": "bf16", "embedding": "bf16"},
    # Attention and MLP weights in bfloat8_b (decode reads about half the layer bytes); lm_head stays bf16 for the
    # 282k-way argmax.
    "bfp8": {"shared_mlp": "bfp8", "attention": "bfp8", "router": "bf16", "lm_head": "bf16", "embedding": "bf16"},
}
MARKER = "complete.json"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
TT_METAL_SHA = "18b718f8cc9c9f15ecec754e28489d1dc915dd81"  # v0.81.0-rc1, the tensor cache format of this package
_GEMMA4_MODULES = ("model", "layer")
_LAYER_KEY = re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def cache_dir(root: Path, revision: str, profile: str) -> Path:
    return Path(root) / revision / profile


def cached_layers(path: Path, revision: str, profile: str) -> int:
    """How many leading decoder layers the cache at `path` holds in full for this build; 0 when there is no marker,
    it is for another build, or any recorded file is gone."""
    marker = Path(path) / MARKER
    if not marker.is_file():
        return 0
    meta = json.loads(marker.read_text())
    if (meta.get("revision"), meta.get("profile"), meta.get("tt_metal")) != (revision, profile, TT_METAL_SHA):
        return 0
    if not all((Path(path) / f).is_file() for f in meta["files"]):
        return 0
    return int(meta["layers"])


def mark_complete(path: Path, revision: str, profile: str, layers: int) -> None:
    files = sorted(p.relative_to(path).as_posix() for p in Path(path).rglob("*.tensorbin"))
    (Path(path) / MARKER).write_text(json.dumps({"revision": revision, "profile": profile, "tt_metal": TT_METAL_SHA,
                                                 "layers": layers, "files": files}))


def cached_key(layers: int):
    """Predicate for LazyStateDict: True for checkpoint keys whose tensors the cache already holds."""

    def cached(key: str) -> bool:
        m = _LAYER_KEY.match(key)
        return layers > 0 and (m is None or int(m.group(1)) < layers)

    return cached


def weights_revision(model_dir: Path) -> str:
    """The tensor cache key of a weights directory: a Hugging Face hub `snapshots/<commit>` directory's commit, else
    the revision recorded in its `snapshot.json`. A directory with neither is refused, so two checkpoints can never
    share a tensor cache."""
    model_dir = Path(model_dir)
    if model_dir.parent.name == "snapshots" and _COMMIT.fullmatch(model_dir.name):
        return model_dir.name
    snap = model_dir / "snapshot.json"
    if not snap.is_file():
        raise FileNotFoundError(f"{snap} is missing: record the weights revision before building a tensor cache")
    return json.loads(snap.read_text())["revision"]


def install_overlay() -> None:
    import importlib

    from .lazy_state import substate

    for name in _GEMMA4_MODULES:
        importlib.import_module(f"models.demos.gemma4.tt.{name}").substate = substate


def dtypes() -> dict:
    import ttnn

    return {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32}


def build(mesh_device, model_dir: Path, cache_root: Path, profile: str = "bf16", max_seq_len: int = 8192,
          num_layers: int | None = None, paged_block_size: int | None = 64):
    """Returns (model, model_args, kv_cache, page_table or None, warm)."""
    import torch
    import ttnn
    from models.demos.gemma4.config import MeshConfig, ModeConfig
    from models.demos.gemma4.tt.model import Gemma4Model
    from models.demos.gemma4.tt.model_config import Gemma4ModelArgs
    from models.demos.gemma4.tt.precision import Gemma4Precision
    from models.tt_transformers.tt.common import PagedAttentionConfig

    from ..host.pli import install as install_pli
    from ..reference.checkpoint import Checkpoint
    from .lazy_state import LazyStateDict

    install_overlay()
    hf_config = Gemma4ModelArgs.load_hf_config(str(model_dir))
    args = Gemma4ModelArgs.from_hf_config(hf_config)
    args._hf_text_config = getattr(hf_config, "text_config", hf_config)
    args.max_seq_len = max_seq_len
    if num_layers is not None:
        args.num_hidden_layers = num_layers

    revision = weights_revision(model_dir)
    path = cache_dir(cache_root, revision, profile)
    path.mkdir(parents=True, exist_ok=True)
    n_layers = num_layers or args.num_hidden_layers
    have = cached_layers(path, revision, profile)
    state = LazyStateDict(Checkpoint(model_dir), placeholders=cached_key(have))

    paged = None
    if paged_block_size:
        paged = PagedAttentionConfig(block_size=paged_block_size, max_num_blocks=max_seq_len // paged_block_size)
    precision = Gemma4Precision({k: dtypes()[v] for k, v in PROFILES[profile].items()})
    model = Gemma4Model(
        mesh_device=mesh_device,
        hf_config=args,
        state_dict=state,
        ccl_manager=None,
        dtype=ttnn.bfloat16,
        tensor_cache_path=str(path),
        mesh_config=MeshConfig((1, 1), decode=ModeConfig(tp=1)),
        max_seq_len=max_seq_len,
        max_local_batch_size=1,
        num_layers=num_layers,
        paged_attention_config=paged,
        create_kv_cache=True,
        precision=precision,
    )
    install_pli(model)
    if n_layers > have:
        mark_complete(path, revision, profile, n_layers)

    page_table = None
    if paged is not None:
        table = torch.arange(paged.max_num_blocks, dtype=torch.int32).reshape(1, paged.max_num_blocks)
        page_table = ttnn.from_torch(table, device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.int32)
    return model, args, model.tt_kv_cache, page_table, have >= n_layers


def default_data() -> Path:
    return Path(os.environ.get("CELLGEMMA_DATA", Path.home() / "data" / "cellgemma-p150"))


def default_model_dir() -> Path:
    return Path(os.environ.get("CELLGEMMA_MODEL_DIR", default_data() / "cellgemma-e4b"))
