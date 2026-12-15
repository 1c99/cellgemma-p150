#!/usr/bin/env python3
"""Smoke test of a running cellgemma-p150 server. Standard library only, any Python 3.9+.

    python3 code/tt_cellgemma/server/smoke_test.py --url http://127.0.0.1:20000 --wait 900 \
        --expect-backend tt --profile accurate --out smoke.json

Prints one line, ``PASS ...`` or ``FAIL ...``, and exits 0 or 1. Checks:
  * ``/health`` reports ``ok`` within ``--wait`` seconds; ``/info`` and ``/v1/models`` answer;
  * ``/info.backend == --expect-backend`` and ``/info.profile == --profile`` (when given);
  * ``POST /predict`` of a shipped sample (``--sample``) answers 200 with the documented keys, and an expression and
    log fold change vector per gene;
  * the output agrees with ``<sample>.reference.json`` (the fp32 CPU greedy output of the same request) within
    ``REFERENCE_GATES``: the first generated token, and the share of the reference's first 10 signed genes that the
    output's first 10 hold; the ``cpu_fp32`` backend must reproduce the reference tokens exactly;
  * malformed requests answer 400 or 422.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client  # noqa: E402

MODEL = "cellgemma-p150"
SAMPLES = HERE.parent / "samples"
SAMPLE_STEMS = ("k562_myc", "tahoe_panobinostat")
REFERENCE_GATES = {"first_token_match": 1.0, "top10_overlap": 0.8}
PREDICT_KEYS = ("model", "weights", "backend", "profile", "text", "token_ids", "up", "down", "genes", "expression",
                "lfc", "finish_reason", "usage", "timing_ms")


def signed(text: str) -> List[str]:
    seen, out = set(), []
    for t in text.split():
        if len(t) > 1 and t[0] in "+-" and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def wait_ready(url: str, wait_s: float) -> Dict[str, Any]:
    deadline, last = time.time() + wait_s, {"status": "unreachable"}
    while True:
        try:
            code, body = client.call(url, "/health", timeout=30)
            if code == 200 and isinstance(body, dict):
                last = body
                if body.get("status") in ("ok", "error"):
                    return body
        except (OSError, urllib.error.URLError) as e:
            last = {"status": "unreachable", "error": str(e)}
        if time.time() >= deadline:
            return last
        time.sleep(5)


def compare_reference(body: Dict[str, Any], ref: Dict[str, Any], backend: str) -> tuple:
    got, want = list(body.get("token_ids") or []), list(ref.get("token_ids") or [])
    g, w = signed(body.get("text") or ""), signed(ref.get("text") or "")
    k = min(10, len(g), len(w))
    metrics = {"first_token_match": float(bool(got) and bool(want) and got[0] == want[0]),
               "top10_overlap": len(set(g[:k]) & set(w[:k])) / k if k else 0.0,
               "prefix_tokens": next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want))),
               "tokens": len(got), "reference_tokens": len(want)}
    fails = [f"{n} {metrics[n]} < {v}" for n, v in REFERENCE_GATES.items() if metrics[n] < v]
    if backend == "cpu_fp32" and got != want[:len(got)]:
        fails.append("cpu_fp32 tokens differ from the reference")
    return metrics, fails


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--sample", choices=SAMPLE_STEMS, default="k562_myc")
    ap.add_argument("--expect-backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile")
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    url, fails, evidence = a.url.rstrip("/"), [], {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    health = wait_ready(url, a.wait)
    evidence["health"] = health
    if health.get("status") != "ok":
        print(f"FAIL {MODEL} /health status={health.get('status')!r} after {a.wait:.0f} s: {health.get('error')}")
        return 1
    code_i, info = client.call(url, "/info", timeout=60)
    code_m, models = client.call(url, "/v1/models", timeout=60)
    evidence.update(info=info, models=models)
    if code_i != 200 or code_m != 200:
        fails.append(f"/info HTTP {code_i}, /v1/models HTTP {code_m}")
        info = info if isinstance(info, dict) else {}
    if info.get("backend") != a.expect_backend:
        fails.append(f"/info backend {info.get('backend')!r} != {a.expect_backend!r}")
    if a.profile and info.get("profile") != a.profile:
        fails.append(f"/info profile {info.get('profile')!r} != {a.profile!r}")

    request = client.sample_request(SAMPLES / f"{a.sample}.request.json")
    ref_path = SAMPLES / f"{a.sample}.reference.json"
    t0 = time.perf_counter()
    code, body = client.call(url, "/predict", request)
    evidence.update(sample=a.sample, predict_status=code, predict_rtt_ms=round((time.perf_counter() - t0) * 1e3, 1))
    metrics: Dict[str, Any] = {}
    if code != 200 or not isinstance(body, dict):
        fails.append(f"/predict HTTP {code}: {str(body)[:300]}")
        body = {}
    else:
        fails += [f"/predict missing key {k!r}" for k in PREDICT_KEYS if k not in body]
        n = len(body.get("genes") or [])
        if not n or len(body.get("expression") or []) != n or len(body.get("lfc") or []) != n:
            fails.append("/predict expression and lfc must have one value per gene")
        ref = json.loads(ref_path.read_text()) if ref_path.is_file() else {}
        if not ref:
            fails.append(f"no fp32 CPU reference at {ref_path.name}")
        metrics, more = compare_reference(body, ref, a.expect_backend)
        fails += more
        evidence["predict"] = {k: v for k, v in body.items() if k not in ("genes", "expression", "lfc")}
    evidence["reference_metrics"] = metrics

    bad = [({"dataset": "mouse", "perturbation": "x", "cell_index": 0}, 400),
           ({"dataset": "k562", "knockdown": ["MYC"], "cell_index": 0, "temperature": 0.7}, 422)]
    for req, want in bad:
        code_b, resp = client.call(url, "/predict", req, timeout=60)
        evidence.setdefault("bad_requests", []).append({"status": code_b, "body": resp})
        if code_b != want:
            fails.append(f"malformed /predict answered {code_b}, expected {want}")

    summary = (f"backend={info.get('backend')} profile={info.get('profile')} sample={a.sample} "
               f"tokens={metrics.get('tokens')} first_token_match={metrics.get('first_token_match')} "
               f"top10_overlap={metrics.get('top10_overlap')} text={(body.get('text') or '')[:80]!r}")
    line = (f"FAIL {MODEL} {summary}: " + "; ".join(fails)) if fails else f"PASS {MODEL} {summary}"
    evidence.update(result="FAIL" if fails else "PASS", fails=fails, line=line)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(evidence, indent=1) + "\n")
    print(line)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
