"""Render media/ from the shipped k562_myc sample through the Python API: the predicted log fold change of the 20 genes
the model ranks first, and a JSON record of the call (timings written as "..."; vectors left out). Adds or replaces
its row in media/ATTRIBUTION.md.

    flock ~/.p150.lock python code/scripts/make_demo.py --backend tt --profile accurate
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

SAMPLES = ROOT / "code" / "tt_cellgemma" / "samples"
MEDIA = ROOT / "media"
HEADER = ["# Media attribution", "", "Every file in `media/`, with its source, licence and how it was made.", "",
          "| file | source | licence | changes | size | backend, profile, hardware |", "| --- | --- | --- | --- | --- | --- |"]


def render(rows: list[tuple[str, float]], caption: str):
    from PIL import Image, ImageDraw

    w, bar_h, left, mid = 720, 18, 90, 405
    scale = 300 / max(1e-6, max(abs(v) for _, v in rows))
    canvas = Image.new("RGB", (w, 60 + bar_h * len(rows) + 40), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), caption, fill="black")
    draw.line([(mid, 40), (mid, 40 + bar_h * len(rows))], fill="gray")
    for i, (gene, v) in enumerate(rows):
        y = 44 + bar_h * i
        x0, x1 = sorted((mid, mid + v * scale))
        draw.rectangle([x0, y, x1, y + bar_h - 5], fill="firebrick" if v > 0 else "steelblue")
        draw.text((left - 80, y), gene, fill="black")
        draw.text((mid + (v * scale) + (6 if v > 0 else -60), y), f"{v:+.2f}", fill="black")
    draw.text((8, 50 + bar_h * len(rows)), "predicted log fold change vs the baseline cell (log1p expression)",
              fill="black")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", default="tt", choices=["tt", "cpu_fp32"])
    ap.add_argument("--profile", default="accurate", choices=["fast", "accurate"])
    a = ap.parse_args()
    from tt_cellgemma.api import CellGemma

    req = json.loads((SAMPLES / "k562_myc.request.json").read_text())
    with CellGemma.from_pretrained(backend=a.backend, profile=a.profile, warmup=False) as model:
        out = model.predict(req["dataset"], knockdown=req["knockdown"], cell_index=req["cell_index"],
                            max_new_tokens=req["max_new_tokens"])
    index = {g: i for i, g in enumerate(out.genes)}
    ranked = [g for pair in zip(out.up, out.down) for g in pair][:20]
    rows = [(g, float(out.lfc[index[g]])) for g in ranked]
    where = "fp32 CPU reference" if a.backend == "cpu_fp32" else f"tt backend, {a.profile} profile, p150"
    stem = "demo_cpu_fp32" if a.backend == "cpu_fp32" else f"demo_tt_{a.profile}"
    MEDIA.mkdir(exist_ok=True)
    png = MEDIA / f"{stem}.png"
    render(rows, f"cellgemma-p150, MYC knockdown, K562 control cell 0 ({where})").save(png)
    body = out.to_dict(vectors=False)
    body["timing_ms"] = {k: "..." for k in body["timing_ms"]}
    (MEDIA / f"{stem}.json").write_text(json.dumps(body, indent=1) + "\n")
    hardware = "none (CPU)" if a.backend == "cpu_fp32" else "p150"
    row = (f"| `{png.name}`, `{stem}.json` | `code/tt_cellgemma/samples/k562_myc.request.json` (K562 control cell 0 of "
           f"`controls_sample.json` and the MYC sentence of `kg_sentences.json`, google/cellgemma-e4b) | Apache-2.0 | "
           f"bar chart of the model output | {png.stat().st_size // 1024} KB | {a.backend}, {a.profile}, {hardware} |")
    att = MEDIA / "ATTRIBUTION.md"
    lines = att.read_text().splitlines() if att.is_file() else HEADER
    lines = [x for x in lines if not x.startswith(f"| `{png.name}`") and "No media files" not in x]
    att.write_text("\n".join(lines + [row]) + "\n")
    print(png, out.text[:120])


if __name__ == "__main__":
    main()
