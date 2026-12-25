**Research use only. Not a medical device. Not for diagnosis or treatment.**

# CellGemma on Tenstorrent p150a

Google DeepMind's CellGemma E4B (`google/cellgemma-e4b`), a single-cell perturbation response model, running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/cellgemma-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/cellgemma-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Takes a perturbation (a drug, a gene knockdown, a cytokine or a treatment), a baseline cell and the dataset's mean-shift prediction, laid out as the model card's prompt template.
- Stage 1, the 42-layer Gemma 4 E4B decoder, runs on the p150a and writes ranked residual genes by greedy decoding. Stage 2, the dataset's ExpressionDecoder, runs on the host CPU and returns a predicted expression and log fold change for every gene of the dataset.
- Runs the TTNN port on the p150a (`tt`) or the fp32 transformers reference on any CPU (`cpu_fp32`), in two precision profiles: `accurate` (bf16 weights, the default) and `fast` (decoder weights in bfloat8_b).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.
- [tt-bio](https://github.com/moritztng/tt-bio) ported CellGemma to Tenstorrent first, as `tt-bio perturb`. This port runs it on a single p150a.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Prefill, 4,484-token `k562_myc` prompt (p50, N=5) | 1586 | 1600 | ms |
| Decode, one token, traced, `k562_myc` (p50, N=5) | 43.9 | 48.4 | ms |
| Stage 2 ExpressionDecoder on the host CPU, `k562_myc` (p50, N=5) | 2.0 | 2.0 | ms |
| Prediction with 256 generated tokens, both stages, Python API, `k562_myc` (p50, N=5) | 12808 | 13977 | ms |

Source: [`serve/bench.accurate.k562_myc.json`](packaging/evidence/p150/wavefive-r7-9700x/serve/bench.accurate.k562_myc.json), [`serve/bench.fast.k562_myc.json`](packaging/evidence/p150/wavefive-r7-9700x/serve/bench.fast.k562_myc.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/cellgemma-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/cellgemma-p150
cd cellgemma-p150
pip install -e ".[server]"
```

**Run.**

```python
from tt_cellgemma import CellGemma

with CellGemma.from_pretrained() as model:      # backend="cpu_fp32" without a p150a
    out = model.predict("k562", knockdown=["MYC"], cell_index=0, max_new_tokens=256)
print(out.up[:10], out.down[:10])               # ranked residual genes
print(out.lfc.shape, out.expression.shape)      # Stage 2, one value per gene of the dataset
```

**Serve.**

```bash
CELLGEMMA_BACKEND=tt CELLGEMMA_PROFILE=accurate TT_DISPATCH_CORE_TYPE=worker \
  python -m uvicorn --port 20000 --lifespan on tt_cellgemma.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Validation

**v2 accuracy check: FAIL (25 of 50 rows pass), results not published yet.** The check ran on 2026-12-17 on the test PC's p150a, on the model code that this release ships. It compares the p150a with the same model in fp32 on a CPU, with [pass criteria fixed before the measurement](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md). It measures agreement with fp32, not task accuracy or clinical accuracy.

## Limitations

- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
- The model card's Pearson delta benchmark was not reproduced on the device.
- K562 gene lists hold many near ties, so greedy decoding on the device can rank genes differently from the fp32 reference.
- Batch 1 on one chip, one request at a time. Greedy decoding only.
- The `cpu_fp32` backend needs about 32 GB of RAM and takes minutes per prediction.
- tt-med has no adapter for CellGemma's predict call yet; use this package's Python API or server.

## Citation

Cite CellGemma as Google DeepMind asks on its [model card](https://huggingface.co/google/cellgemma-e4b); the
[launch blog](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/) describes it.

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b) at commit
  `6212145e0131d3744171739ea5232afc6aaa7c76` from Hugging Face the first time it runs, including the
  ExpressionDecoders, `controls_sample.json` and `kg_sentences.json` that the samples read.
- **Upstream terms.** CellGemma is released by Google DeepMind under Apache-2.0
  ([Gemma Apache 2.0 page](https://ai.google.dev/gemma/apache_2),
  [model card](https://huggingface.co/google/cellgemma-e4b)). Your use of the weights is governed by those terms.
- **Download.** The repository is not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download google/cellgemma-e4b --revision 6212145e0131d3744171739ea5232afc6aaa7c76
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample requests name control cells and examples of the weights repository (Apache-2.0); no
  expression data is copied here. See [NOTICE](NOTICE) and `code/tt_cellgemma/samples/README.md`.
