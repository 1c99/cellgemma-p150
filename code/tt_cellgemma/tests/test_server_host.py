import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_cellgemma.api import InputError, Prediction
from tt_cellgemma.server.app import create_app, parse_mesh_shape


class Fake:
    info = {"backend": "tt", "profile": "bf16", "datasets": ["k562"], "control_cells": {"k562": 100},
            "max_new_tokens": 8192, "device": {"backend": "tt"}}

    def __init__(self):
        self.calls, self.closed = [], False

    def predict(self, dataset, perturbation=None, **kw):
        self.calls.append((dataset, perturbation, kw))
        if dataset == "bad":
            raise InputError("dataset 'bad'")
        if dataset == "boom":
            raise RuntimeError("device")
        expr = np.array([1.0, float("nan") if dataset == "nan" else 2.0])
        return Prediction("+A -B", [5, 6], ["A"], ["B"], ["A", "B"], expr, expr - 1, "stop", 10, 3, "tt", "bf16",
                          {"decode": 1.0})

    def close(self):
        self.closed = True


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CELLGEMMA_MAX_BODY_MB", "0.001")
    fake = Fake()
    with TestClient(create_app(lambda cfg: fake)) as c:
        yield c, fake
    assert fake.closed


def test_health_info_models(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    info = c.get("/info").json()
    assert info["input"]["cell_index"] == {"k562": 100} and info["backend"] == "tt"
    assert c.get("/v1/models").json()["data"][0]["id"] == "google/cellgemma-e4b"


def test_predict_ok_and_without_vectors(client):
    c, fake = client
    r = c.post("/predict", json={"dataset": "k562", "knockdown": ["MYC"], "cell_index": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["up"] == ["A"] and body["expression"] == [1.0, 2.0] and "total" in body["timing_ms"]
    assert fake.calls[0][2]["knockdown"] == ["MYC"]
    body = c.post("/predict", json={"dataset": "k562", "perturbation": "x", "cell_index": 0,
                                    "return_vectors": False}).json()
    assert "expression" not in body


@pytest.mark.parametrize("payload,code", [
    ({"dataset": "bad", "perturbation": "x", "cell_index": 0}, 400),
    ({"dataset": "boom", "perturbation": "x", "cell_index": 0}, 500),
    ({"dataset": "nan", "perturbation": "x", "cell_index": 0}, 500),
    ({"dataset": "k562", "temperature": 0.7}, 422),
    ({"dataset": "k562", "perturbation": "x" * 2000}, 413),
])
def test_predict_errors(client, payload, code):
    c, _ = client
    assert c.post("/predict", json=payload).status_code == code


def test_mesh_shape():
    assert parse_mesh_shape(None) == (1, 1) and parse_mesh_shape("(1, 2)") == (1, 2)
    with pytest.raises(RuntimeError):
        parse_mesh_shape("one")


def test_a_request_queued_behind_shutdown_gets_503():
    """A request that passed the readiness check and waits for the chip while the server shuts down gets a 503."""
    import asyncio
    import threading
    import time

    started, release = threading.Event(), threading.Event()

    class Slow(Fake):
        def predict(self, dataset, perturbation=None, **kw):
            started.set()
            release.wait(10)
            return super().predict(dataset, perturbation, **kw)

    slow = Slow()
    app = create_app(lambda cfg: slow)
    life, loop = app.router.lifespan_context(app), asyncio.new_event_loop()
    loop.run_until_complete(life.__aenter__())
    c = TestClient(app)
    body = {"dataset": "k562", "perturbation": "x", "cell_index": 0}
    codes = {}

    def post(name):
        codes[name] = c.post("/predict", json=body).status_code

    first = threading.Thread(target=post, args=("first",))
    first.start()
    assert started.wait(10)
    queued = threading.Thread(target=post, args=("queued",))
    queued.start()
    time.sleep(0.3)
    stop = threading.Thread(target=lambda: loop.run_until_complete(life.__aexit__(None, None, None)))
    stop.start()
    time.sleep(0.3)
    release.set()
    for t in (first, queued, stop):
        t.join(10)
    loop.close()
    assert codes == {"first": 200, "queued": 503} and slow.closed
