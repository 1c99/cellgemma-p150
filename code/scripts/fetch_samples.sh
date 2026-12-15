#!/usr/bin/env bash
# Download the upstream files the shipped samples are built from, sha256-checked, into
# ${CELLGEMMA_SAMPLES:-$HOME/.cache/tt_cellgemma/samples}: controls_sample.json (baseline cells), kg_sentences.json
# (gene knowledge-graph sentences) and the k562 and tahoe mean_delta_global.json, from google/cellgemma-e4b at the
# pinned revision (Apache-2.0). The samples' request files name a cell of controls_sample.json; the server reads these
# files from the weights snapshot, so this script is only for inspecting them. Nothing downloaded here is executed.
set -euo pipefail
DEST="${CELLGEMMA_SAMPLES:-$HOME/.cache/tt_cellgemma/samples}"
BASE="https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <path in repo> <sha256>
  local rel="$1" sum="$2"
  mkdir -p "$(dirname "$DEST/$rel")"
  if [ -f "$DEST/$rel" ] && [ "$(sha256 "$DEST/$rel")" = "$sum" ]; then
    echo "ok      $rel"; return
  fi
  curl -fsSL --retry 3 -o "$DEST/$rel.part" "$BASE/$rel"
  [ "$(sha256 "$DEST/$rel.part")" = "$sum" ] || { echo "sha256 mismatch: $rel" >&2; exit 1; }
  mv "$DEST/$rel.part" "$DEST/$rel"; echo "fetched $rel"
}

fetch controls_sample.json 3b8508d709bff931693c7b917a8bee043f42a37cd3e4fe1d0d99ded6516dd935
fetch kg_sentences.json 789851c4a58e60f2affce93b10bcafddb6b30000aeba1f62714a02afd1e697d3
fetch decoders/k562/mean_delta_global.json 4ad1790a79ce45ee77a1b6b6d022492433d4837a11a8b2e758e969acbfb3d69c
fetch decoders/tahoe/mean_delta_global.json a1aede845f37e3273573fcbc54173c479289d1486172c8796ca3c7063fba8407
echo "files in $DEST"
