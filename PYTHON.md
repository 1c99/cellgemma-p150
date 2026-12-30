# Python API: CellGemma (Gemma-4 E4B) on Blackhole

> **This release** does not contain the frozen gates, the fp32 reference outputs (`*.reference.json`) or the
> goldens. Commands below that compare with them need those files: without its reference file the smoke test
> (also inside `container_smoke.sh`) ends in FAIL, and the device accuracy tests cannot score.


Use this API from Python code (a pipeline, a notebook, an evaluation script). You do not need the HTTP server: the
server calls this API, so `POST /predict` returns exactly what `model.predict(...).to_dict()` returns, plus the
server's own timings.

Research use only; biology, not clinical. CellGemma's predictions are hypotheses to test in the lab, not results.

## Install

Install the package on top of an environment that already has `ttnn` (a tt-metal `python_env` at
`18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). From the root of the model
repository (the directory that holds `pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_cellgemma.server.app`, see `SERVING.md`) | `server` |
| host tests (no device): `PYTHONPATH=code python -m pytest -q code/tt_cellgemma/tests -m "not device"` | `server,test` |
| device tests: `PYTHONPATH=code python -m pytest -q code/tt_cellgemma/tests -m device` | `server,test` |

The `cpu_fp32` backend (the fp32 CPU reference) needs no `ttnn`. It runs the official transformers Gemma-4 model in
float32: about 32 GB of RAM, and minutes per prediction.

## Quickstart

```python
from tt_cellgemma import CellGemma

with CellGemma.from_pretrained() as model:      # weights -> HF cache, device open, warm-up
    out = model.predict("k562", knockdown=["MYC"], cell_index=0, max_new_tokens=256)
print(out.up[:10], out.down[:10])               # ranked residual genes
print(out.lfc.shape, out.expression.shape)      # Stage 2, one value per gene of the dataset
```

`examples/quickstart.py` runs this snippet.

## `CellGemma.from_pretrained(*, weights_dir=None, backend=None, profile=None, warmup=None)`

| argument | default | meaning |
|---|---|---|
| `weights_dir` | `CELLGEMMA_WEIGHTS_DIR`, else the HF snapshot of `google/cellgemma-e4b` at `6212145e0131d3744171739ea5232afc6aaa7c76` | a local snapshot directory (config, shards, tokenizer, `controls_sample.json`, `kg_sentences.json`, `decoders/`) |
| `backend` | `CELLGEMMA_BACKEND`, else `tt` | `tt` (one p150) or `cpu_fp32`; a `tt` start that fails raises, it never falls back to CPU |
| `profile` | `CELLGEMMA_PROFILE`, else `accurate` | `accurate` (every weight bf16, as tt-metal's E4B default) or `fast` (attention and MLP weights bfloat8_b) |
| `warmup` | `CELLGEMMA_WARMUP` (default on) | one 2-token prediction before returning |

The `tt` backend opens the p150 as a 1x1 mesh with worker dispatch (`TT_DISPATCH_CORE_TYPE=eth` for Ethernet
dispatch), converts the weights into the tt weight cache on first use (`$CELLGEMMA_CACHE`, default
`~/.cache/tt_cellgemma/tt_cache`; about 11 GB for `accurate`), and keeps the device until `close()` or the end of a
`with` block.

## `model.predict(dataset, perturbation=None, *, knockdown=None, cell_index=None, control=None, max_new_tokens=None)`

One prediction is the model card's two-stage system:

1. **Stage 1** (the decoder language model, on the p150): the prompt is the card's template (preamble, perturbation,
   the baseline cell's top 1,000 genes as `Source:`, the dataset's mean-shift prediction as `Mean Global prediction:`)
   in the Gemma 4 turn format; the model answers with ranked residual genes, `+GENE` (up) and `-GENE` (down). Decoding
   is greedy.
2. **Stage 2** (the dataset's ExpressionDecoder, a small MLP on the host CPU) maps the ranked genes and the baseline
   to expression and log fold change.

| argument | meaning |
|---|---|
| `dataset` | which ExpressionDecoder and mean shift: `dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc` |
| `perturbation` | the card's free text: for a drug `Drug name:`, `Drug SMILES:` and `Concentration:` lines; a cytokine as its gene name and knowledge-graph sentence; a clinical treatment by name |
| `knockdown` | gene symbols instead of `perturbation`: each becomes a `Gene knockdown:` line with its knowledge-graph sentence from the repo's `kg_sentences.json` (several genes for a combination) |
| `cell_index` | a control cell of the repo's `controls_sample.json` (100 Tahoe A549 and 100 K562 cells) |
| `control` | your own baseline cell instead: `{gene symbol: log1p library-size-normalized pseudobulk expression}` |
| `max_new_tokens` | 1 to 8192, default 512 (each gene is two tokens); prompt plus output at most 16384 tokens |

Give exactly one of `perturbation` and `knockdown`, and exactly one of `cell_index` and `control`. A bad input raises
`tt_cellgemma.api.InputError`; non-finite logits raise `NonFiniteOutput`.

The returned `Prediction` holds `text`, `token_ids`, `up` and `down` (genes of the dataset, in output order),
`genes`, `expression` and `lfc` (numpy arrays over `genes`), `finish_reason` (`stop` at the end-of-turn token, else
`length`), `prompt_tokens`, `completion_tokens`, `backend`, `profile` and `timing_ms` (`preprocess`, `prefill`,
`decode`, `decode_per_token`, `generate`, `stage2`, `model_total`). `to_dict(vectors=False)` leaves out the three
vectors.

`model.info` describes the backend, precision, weights, datasets and device.
