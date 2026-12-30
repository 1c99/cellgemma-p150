# Serving CellGemma (Gemma-4 E4B) on Blackhole with tt-model-manager

> **This release** does not contain the frozen gates, the fp32 reference outputs (`*.reference.json`) or the
> goldens. Commands below that compare with them need those files: without its reference file the smoke test
> (also inside `container_smoke.sh`) ends in FAIL, and the device accuracy tests cannot score.


This repo is the source of the tt-model container package `1c99/cellgemma-p150` (`kind: tt-dit-server`, schema
5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_cellgemma/server/app.py` the ASGI app uvicorn
runs. The weights are a pinned pointer to `google/cellgemma-e4b`; they are never baked into the image.

Research use only; biology, not clinical. CellGemma's predictions are hypotheses to test in the lab.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unpatched; `models/demos/gemma4` (its E4B path) is used as is, with one in-process attribute replacement (`tt_cellgemma/tt/model.py` `install_overlay`) |
| weights | `google/cellgemma-e4b` @ `6212145e0131d3744171739ea5232afc6aaa7c76`, Apache-2.0, not gated: the decoder shards, config, tokenizer, `controls_sample.json`, `kg_sentences.json` and the 13 `decoders/<dataset>/` |
| app | `tt_cellgemma.server.app:app` (uvicorn; the lifespan does weights, then device, then warm-up) |
| device recipe | `ttnn.open_mesh_device(mesh_shape=MeshShape(1, 1), trace_region_size=200000000)` with worker dispatch; `TT_DISPATCH_CORE_TYPE=eth` adds `dispatch_core_config=DispatchCoreConfig(ETH)` (`code/tt_cellgemma/tt/session.py`) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |

## 1. Run on the host

### p150, `tt` backend

On a host with tt-metal built at `18b718f8` and its `python_env` active (port 20000 is the package default; on a
shared host pick a free one):

```bash
export PYTHONPATH=$PWD/code:$TT_METAL_HOME
CELLGEMMA_BACKEND=tt CELLGEMMA_PROFILE=accurate TT_DISPATCH_CORE_TYPE=worker \
  python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_cellgemma.server.app:app > server.log 2>&1 &
S=$!; python code/tt_cellgemma/server/smoke_test.py --url http://127.0.0.1:20000 --wait 3600 \
  --expect-backend tt --profile accurate --out smoke.json; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

On a shared card, start the server under the card lock (`flock ~/.p150.lock python -m uvicorn ...`). A process holds
the chip until it exits, so never start the server from a process that has already opened the device.

Boot: weights (snapshot download at the pinned commit, or `CELLGEMMA_WEIGHTS_DIR`), then the device open, the weight
conversion into the tt weight cache (`$CELLGEMMA_CACHE/<revision>/<precision>`, default
`~/.cache/tt_cellgemma/tt_cache`; the first start converts all 42 layers, later starts read the cache) and the
warm-up prediction. uvicorn logs `Application startup complete` after that. A startup failure closes the device,
raises, and uvicorn exits non-zero; there is no CPU fallback. SIGTERM closes the chip under the model lock.

### Any machine, `cpu_fp32` backend (no device)

The fp32 CPU reference of the same weights behind the same app (the official transformers model in float32: about
32 GB of RAM and 16 GB of weights on disk; a 4,000-token prompt takes minutes). The smoke test compares against
`<sample>.reference.json` and, for this backend, requires the output tokens to match the reference's. Those files
are not in this release, so without them the test prints `FAIL ... no fp32 CPU reference` and exits 1, even when
`/predict` answers 200. To compare, write them first, on the same machine and environment (the prompt can depend on
the processor, see Caveats):

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[server,test]'
export CELLGEMMA_DATA="$HOME/data/cellgemma-p150"   # its cellgemma-e4b/ is the weights snapshot (a symlink is enough)
.venv/bin/python code/scripts/make_goldens.py --samples tahoe_panobinostat,k562_myc \
  --max-new-tokens 64 --text-only --threads 8
.venv/bin/python code/scripts/make_sample_references.py
```

Then serve and test:

```bash
CELLGEMMA_BACKEND=cpu_fp32 PYTHONPATH=code \
  .venv/bin/python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_cellgemma.server.app:app &
S=$!; .venv/bin/python code/tt_cellgemma/server/smoke_test.py --url http://127.0.0.1:20000 --wait 3600 \
  --expect-backend cpu_fp32 --out smoke.json; R=$?; kill -TERM $S; wait $S; echo exit=$R
```

## 2. Package, serve, push

Run every `tt-model` command from this directory (`source.tt_metal` and `extra_code[].root: code` resolve against
the working directory) and point `--out` outside it.

```bash
# offline validation (no Docker, no device): must print VALID
python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build the image: requires amd64 + Docker; not run
tt-model package --container tt-model.yaml --out <build dir>

# serve + smoke + stop, once per serve profile: requires amd64 + Docker + p150; not run
bash code/scripts/container_smoke.sh <build dir>/cellgemma-p150 20000 --profile accurate
bash code/scripts/container_smoke.sh <build dir>/cellgemma-p150 20000 --profile fast

# publish: copy the overlay files onto the staged dir, then push: requires the owner; not run
rsync -a PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <build dir>/cellgemma-p150/
HF_TOKEN=... tt-model push <build dir>/cellgemma-p150 --publish
```

`container_smoke.sh` and `tt-model package --container` are written, not run: the image needs amd64 and Docker.
Before publishing, the owner records the image in `build_info.json`. The
published README.md is generated from the `card:` block of `tt-model.yaml`.

## 3. Request and response contract

### 3.1 `POST /predict` (`application/json`; unknown fields are a 422)

| field | meaning |
|---|---|
| `dataset` | the ExpressionDecoder and mean shift: `dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc` |
| `perturbation` | the model card's free text (drug: `Drug name:`, `Drug SMILES:`, `Concentration:` lines; cytokine; treatment) |
| `knockdown` | gene symbols instead of `perturbation`; each becomes a `Gene knockdown:` line with its knowledge-graph sentence |
| `cell_index` | a control cell of the weights repo's `controls_sample.json` (tahoe and k562, 100 cells each) |
| `control` | a baseline cell of your own instead: `{gene symbol: log1p normalized expression}` |
| `max_new_tokens` | optional, 1 to 8192, default 512; prompt plus output at most 16384 tokens |
| `return_vectors` | optional, default true; false leaves out `genes`, `expression` and `lfc` |

Exactly one of `perturbation` and `knockdown`, and exactly one of `cell_index` and `control`.

### 3.2 Response (200)

`model`, `weights` (`repo@revision`), `backend`, `profile`, `text` (the ranked `+GENE` / `-GENE` output), `token_ids`,
`up` and `down` (output genes that the dataset knows, in output order), `genes`, `expression` and `lfc` (Stage 2,
one value per gene), `finish_reason` (`stop` or `length`), `usage` and `timing_ms` (`preprocess`, `prefill`,
`decode`, `decode_per_token`, `generate`, `stage2`, `model_total` from the model; `lock_wait` and `total` from the
server; milliseconds). `GET /health` and `/v1/health` always answer 200 with `status` (`ok`, `starting`, `error`).
`GET /info` adds the precision row of the profile, the weights, the datasets, the device and the limits.
`GET /v1/models` lists the weights repo.

### 3.3 Errors

400 for bad input (an unknown dataset, both or neither of `perturbation` and `knockdown` or of `cell_index` and
`control`, a gene without a knowledge-graph sentence, a cell index out of range, a negative or non-finite control
value, a control gene named twice (gene symbols are case-insensitive), too many tokens), 413 for a body over
`CELLGEMMA_MAX_BODY_MB` (8 MB by default), 422 for a schema error, 503 while the model starts, during shutdown or
after a failed start, 500 for an inference failure (with its detail) or non-finite output.

### 3.4 Environment the app reads (lifespan only, never at import)

| variable | meaning |
|---|---|
| `CELLGEMMA_WEIGHTS_DIR` | a local snapshot instead of the Hub; `weights` reports the revision its hub path or `snapshot.json` records, else `unknown` |
| `CELLGEMMA_BACKEND` | `tt` (the image pins it) or `cpu_fp32` |
| `CELLGEMMA_PROFILE` | `accurate` (default) or `fast`; each serve profile pins it |
| `CELLGEMMA_WARMUP` | `1` (default) or `0` |
| `CELLGEMMA_MAX_BODY_MB` | request body limit, default 8 |
| `CELLGEMMA_CACHE` | tt weight cache root, default `~/.cache/tt_cellgemma/tt_cache` |
| `TT_MESH_SHAPE` | must be `1x1` |
| `TT_DISPATCH_CORE_TYPE` | `worker` (default: stock Tensix dispatch, an 11 x 10 grid on a p150) or `eth`. The stock tree at `18b718f8` does not open a p150 with Ethernet dispatch. Any other value is refused before the device opens |

## 4. Caveats

- Decoding is greedy (no sampling). The prompt lists genes ordered by `np.argsort` with numpy's default sort, as in
  the model card's code. That sort does not keep the order of equal values, and the order it gives them can differ
  between processors (in a test with AVX-512 on and off on one PC), so the same request can build a
  different prompt.
- The model card evaluates with sampling at temperature 0.7 and up to 8192 new tokens; sampling is not offered here.
- `/predict` has no admission bound: requests queue on the device lock, one generation at a time.
- The tt weight cache is rebuilt when the container is recreated; set `CELLGEMMA_CACHE` to a persistent mount.
