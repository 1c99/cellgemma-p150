"""Quickstart: the two-stage CellGemma prediction on a p150 through the Python API.

    python examples/quickstart.py                      # tt backend, accurate profile
    CELLGEMMA_BACKEND=cpu_fp32 python examples/quickstart.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from tt_cellgemma import CellGemma  # noqa: E402

with CellGemma.from_pretrained() as model:
    out = model.predict("k562", knockdown=["MYC"], cell_index=0, max_new_tokens=64)
    print(out.text[:200])
    print("up:", out.up[:10])
    print("down:", out.down[:10])
    print("genes:", len(out.genes), "finish:", out.finish_reason, "timing_ms:", out.timing_ms)
