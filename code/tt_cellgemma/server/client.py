#!/usr/bin/env python3
"""Minimal client of a cellgemma-p150 server. Standard library only, any Python 3.9+.

    python3 code/tt_cellgemma/server/client.py --dataset k562 --knockdown MYC --cell-index 0 --max-new-tokens 64
    python3 code/tt_cellgemma/server/client.py --dataset tahoe --cell-index 0 \
        --perturbation $'Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM'
    python3 code/tt_cellgemma/server/client.py --request code/tt_cellgemma/samples/k562_myc.request.json

`--control FILE` sends a baseline cell of your own: a JSON object of gene symbol -> log1p normalized expression.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Tuple


def call(url: str, path: str, body: Optional[dict] = None, timeout: float = 3600) -> Tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


def sample_request(path: Path, max_new_tokens: Optional[int] = None) -> dict:
    req = json.loads(Path(path).read_text())
    if max_new_tokens is not None:
        req["max_new_tokens"] = max_new_tokens
    return req


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--request", type=Path, help="a <name>.request.json body")
    ap.add_argument("--dataset")
    ap.add_argument("--perturbation")
    ap.add_argument("--knockdown", nargs="+")
    ap.add_argument("--cell-index", type=int)
    ap.add_argument("--control", type=Path)
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--no-vectors", action="store_true", help="omit the expression and lfc vectors")
    a = ap.parse_args(argv)
    if a.request:
        body = sample_request(a.request, a.max_new_tokens)
    else:
        body = {"dataset": a.dataset}
        for k, v in (("perturbation", a.perturbation), ("knockdown", a.knockdown), ("cell_index", a.cell_index),
                     ("max_new_tokens", a.max_new_tokens)):
            if v is not None:
                body[k] = v
        if a.control:
            body["control"] = json.loads(a.control.read_text())
    if a.no_vectors:
        body["return_vectors"] = False
    code, out = call(a.url, "/predict", body)
    print(json.dumps(out, indent=1) if isinstance(out, dict) else out)
    return 0 if code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
