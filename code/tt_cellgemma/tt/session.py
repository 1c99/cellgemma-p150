"""Device lifecycle of the `tt` backend: open the p150, build the decoder, generate, close.

Every device path opens the card through `open_mesh` here. The device is closed if anything after the open fails.
"""

from __future__ import annotations

import os
from pathlib import Path

DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("worker", "eth")
TRACE_REGION = 200_000_000
MAX_SEQ_LEN = 16384


def resolve_dispatch(value: str | None = None) -> str:
    """`worker` (default: the stock Tensix dispatch, an 11x10 grid on a p150) or `eth`. Anything else is refused
    before the device opens."""
    mode = (value or os.environ.get(DISPATCH_ENV) or "worker").strip().lower()
    if mode not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={mode!r}: expected one of {DISPATCH_MODES}")
    return mode


def open_mesh(trace_region_size: int = TRACE_REGION, dispatch: str | None = None):
    import ttnn

    kwargs = {"mesh_shape": ttnn.MeshShape(1, 1), "trace_region_size": trace_region_size}
    if resolve_dispatch(dispatch) == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    return ttnn.open_mesh_device(**kwargs)


def default_cache_root() -> Path:
    return Path(os.environ.get("CELLGEMMA_CACHE") or Path.home() / ".cache" / "tt_cellgemma" / "tt_cache")


class TTSession:
    """One opened p150 with the CellGemma decoder. With `trace`, each request's decode replays a trace captured for
    that request (`Engine.generate`)."""

    def __init__(self, profile: str, model_dir: Path, cache_root: Path | None = None, trace: bool = True,
                 dispatch: str | None = None, max_seq_len: int = MAX_SEQ_LEN):
        import ttnn

        from .engine import Engine
        from .model import build

        self.dispatch = resolve_dispatch(dispatch)
        self.mesh = open_mesh(dispatch=self.dispatch)
        try:
            g = self.mesh.compute_with_storage_grid_size()
            self.grid = (int(g.x), int(g.y))
            model, args, kv, page_table, _ = build(self.mesh, model_dir, cache_root or default_cache_root(), profile,
                                                   max_seq_len)
            self.engine = Engine(self.mesh, model, args, kv, page_table, trace)
            ttnn.synchronize_device(self.mesh)
        except BaseException:
            ttnn.close_mesh_device(self.mesh)
            raise

    def generate(self, ids, max_new_tokens: int, stops: set[int], check=None):
        return self.engine.generate(ids, max_new_tokens, stops, check)

    def close(self) -> None:
        import ttnn

        if self.mesh is not None:
            try:
                self.engine.release_trace()
            finally:
                ttnn.close_mesh_device(self.mesh)
                self.mesh = None
