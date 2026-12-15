"""ASGI app of cellgemma-p150, served by tt-model-manager as ``kind: tt-dit-server``::

    python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_cellgemma.server.app:app

Routes: ``GET /``, ``/health`` and ``/v1/health`` (always 200: ok / starting / error), ``/info``, ``/v1/models`` and
``POST /predict``. CellGemma is not conversational (its model card), so there is no chat route. Errors: 400 bad input,
413 body over ``CELLGEMMA_MAX_BODY_MB``, 422 schema error, 503 while starting, 500 inference failure or non-finite
output. Importing this module reads no environment and opens no device. The lifespan builds the model with
``CellGemma.from_pretrained`` (weights, then device, then warm-up), so uvicorn's ``Application startup complete``
means ready. A failed start raises: uvicorn exits non-zero, there is no CPU fallback. ``/predict`` returns exactly
``model.predict(...).to_dict()`` plus the server's timings.

Environment (lifespan only): ``CELLGEMMA_WEIGHTS_DIR``, ``CELLGEMMA_BACKEND``, ``CELLGEMMA_PROFILE``,
``CELLGEMMA_WARMUP``, ``CELLGEMMA_MAX_BODY_MB`` (default 8), ``TT_MESH_SHAPE`` (only 1x1), ``TT_DISPATCH_CORE_TYPE``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

MODEL_NAME = "cellgemma-p150"
TASK = "single-cell perturbation response prediction (ranked residual genes, then expression)"
HARDWARE = "Tenstorrent Blackhole p150 (single chip) via tt-nn"
log = logging.getLogger("tt_cellgemma.server")
_SHAPE = re.compile(r"^\s*[\(\[]?\s*(\d+)\s*[xX,]\s*(\d+)\s*[\)\]]?\s*$")


def parse_mesh_shape(value: Optional[str]) -> tuple:
    if value is None or not value.strip():
        return (1, 1)
    m = _SHAPE.match(value)
    if not m:
        raise RuntimeError(f"TT_MESH_SHAPE={value!r} is not a mesh shape; expected '1x1', '(1, 1)' or '1,1'")
    return (int(m.group(1)), int(m.group(2)))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str
    perturbation: Optional[str] = None
    knockdown: Optional[list[str]] = None
    cell_index: Optional[int] = None
    control: Optional[dict[str, float]] = None
    max_new_tokens: Optional[int] = None
    return_vectors: bool = True


def config_from_env(env=None) -> dict:
    env = os.environ if env is None else env
    return {"weights_dir": env.get("CELLGEMMA_WEIGHTS_DIR") or None, "backend": env.get("CELLGEMMA_BACKEND") or "tt",
            "profile": env.get("CELLGEMMA_PROFILE") or None, "mesh_shape": parse_mesh_shape(env.get("TT_MESH_SHAPE")),
            "max_body_bytes": int(float(env.get("CELLGEMMA_MAX_BODY_MB") or 8) * (1 << 20))}


def default_model_factory(cfg: dict):
    from tt_cellgemma.api import CellGemma

    return CellGemma.from_pretrained(weights_dir=cfg["weights_dir"], backend=cfg["backend"], profile=cfg["profile"])


@dataclass
class ServerState:
    model_factory: Callable[[dict], Any] = default_model_factory
    model: Any = None
    ready: bool = False
    error: Optional[str] = None
    config: dict = field(default_factory=dict)
    boot_ms: Optional[float] = None
    lock: Any = field(default_factory=threading.Lock)  # one chip, batch 1

    def status(self) -> str:
        return "ok" if self.ready else ("error" if self.error else "starting")


def _non_finite(obj, path="body") -> Optional[str]:
    if isinstance(obj, float):
        return None if math.isfinite(obj) else path
    if isinstance(obj, dict):
        return next((p for k, v in obj.items() if (p := _non_finite(v, f"{path}.{k}"))), None)
    if isinstance(obj, (list, tuple)):
        return next((p for i, v in enumerate(obj) if (p := _non_finite(v, f"{path}[{i}]"))), None)
    return None


class _BodyLimit:
    """413 for a body over CELLGEMMA_MAX_BODY_MB: from Content-Length up front, and by counting the bytes as they
    arrive, so a chunked upload without Content-Length is cut off too."""

    def __init__(self, app, limit: Callable[[], Optional[int]]):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        limit = self.limit() if scope["type"] == "http" else None
        if not limit:
            return await self.app(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            return await self._reject(send, limit)
        seen, over, started = 0, False, False

        async def counted():
            nonlocal seen, over
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded(message):
            nonlocal started
            if over and not started:
                started = True
                return await self._reject(send, limit)
            if not over:
                started = started or message["type"] == "http.response.start"
                await send(message)

        try:
            await self.app(scope, counted, guarded)
        except Exception:
            if not over:
                raise
            if not started:
                await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit: int):
        body = json.dumps({"detail": f"request body exceeds CELLGEMMA_MAX_BODY_MB ({limit} bytes)"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def create_app(model_factory: Optional[Callable[[dict], Any]] = None) -> FastAPI:
    state = ServerState(model_factory or default_model_factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        cfg = config_from_env()
        if cfg["mesh_shape"] != (1, 1):
            raise RuntimeError(f"TT_MESH_SHAPE={cfg['mesh_shape']}: {MODEL_NAME} runs on exactly one Blackhole chip")
        state.config, state.ready, state.error = cfg, False, None
        t0 = time.perf_counter()
        try:
            state.model = state.model_factory(cfg)
        except Exception as e:  # a failed start exits uvicorn non-zero: no silent CPU fallback
            state.error = f"{type(e).__name__}: {e}"
            log.exception("startup failed")
            raise
        state.boot_ms = (time.perf_counter() - t0) * 1e3
        state.ready = True
        log.info("%s ready in %.1f s", MODEL_NAME, state.boot_ms / 1e3)
        try:
            yield
        finally:
            state.ready = False
            model, state.model = state.model, None
            if model is not None:
                with state.lock:
                    model.close()

    app = FastAPI(title=MODEL_NAME, lifespan=lifespan,
                  description="CellGemma (Gemma-4 E4B) on one Tenstorrent Blackhole p150: POST /predict. "
                              "Research use only; biology, not clinical.")
    app.state.cellgemma = state
    app.add_middleware(_BodyLimit, limit=lambda: (state.config or {}).get("max_body_bytes"))

    def model_info() -> dict:
        return dict(getattr(state.model, "info", {}) or {}) if state.model is not None else {}

    @app.get("/")
    async def root() -> dict:
        return {"model": MODEL_NAME, "routes": ["/health", "/v1/health", "/info", "/v1/models", "/predict"],
                "docs": "/docs"}

    @app.get("/health")
    async def health() -> dict:
        info = model_info()
        return {"status": state.status(), "model": MODEL_NAME, "backend": info.get("backend"),
                "profile": info.get("profile"), "device": info.get("device"), "error": state.error}

    @app.get("/v1/health")
    async def v1_health() -> dict:
        return await health()

    @app.get("/v1/models")
    async def v1_models() -> dict:
        from tt_cellgemma.api import REPO

        return {"object": "list", "data": [{"id": REPO, "object": "model", "owned_by": "google"}]}

    @app.get("/info")
    async def info() -> dict:
        mi = model_info()
        return {"model": MODEL_NAME, "task": TASK, "status": state.status(), "hardware": HARDWARE,
                "mesh_shape": "1x1", "boot_ms": state.boot_ms, "max_body_bytes": state.config.get("max_body_bytes"),
                "input": {"dataset": mi.get("datasets"), "perturbation": "card free text (drug, cytokine, treatment)",
                          "knockdown": "gene symbols (knowledge-graph sentences from the repo)",
                          "cell_index": mi.get("control_cells"), "control": "gene -> log1p normalized expression",
                          "max_new_tokens": mi.get("max_new_tokens"), "batch_size": 1},
                **{k: v for k, v in mi.items() if k not in ("datasets", "control_cells", "max_new_tokens")}}

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict:
        from tt_cellgemma.api import InputError

        t0 = time.perf_counter()
        with state.lock:
            if not state.ready:
                raise HTTPException(status_code=503, detail="model is not ready" if not state.error
                                    else f"model failed to start: {state.error}")
            t1 = time.perf_counter()
            try:
                out = state.model.predict(req.dataset, req.perturbation, knockdown=req.knockdown,
                                          cell_index=req.cell_index, control=req.control,
                                          max_new_tokens=req.max_new_tokens)
            except InputError as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
            except Exception as e:  # noqa: BLE001 -- device or runtime failure
                log.exception("inference failed")
                raise HTTPException(status_code=500, detail=f"inference failed: {type(e).__name__}: {e}") from None
        body = out.to_dict(vectors=req.return_vectors)
        bad = _non_finite(body)
        if bad is not None:
            raise HTTPException(status_code=500, detail=f"inference failed: non-finite value at {bad}")
        body["timing_ms"] = {**body["timing_ms"], "lock_wait": round((t1 - t0) * 1e3, 3),
                             "total": round((time.perf_counter() - t0) * 1e3, 3)}
        return body

    return app


app = create_app()
