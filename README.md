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

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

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

**v2 accuracy check: FAIL (25 of 50 rows pass).** The check ran on 2026-12-17 on the test PC's p150a, on the model code that this release ships. It compares the p150a with the same model in fp32 on a CPU, with [pass criteria fixed before the measurement](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md). It measures agreement with fp32, not task accuracy or clinical accuracy.

Rows per profile: `accurate` 12 PASS, 13 FAIL; `fast` 13 PASS, 12 FAIL. Every row of that run is below, FAIL rows first.

`device vs fp32` and `bf16 CPU vs fp32` are the metric of each output against the fp32 output. `d_device` and `e_ref` are the same two values as distances from a perfect match, and `bound` is 1.5 x `e_ref` plus the floor of the metric's type. A row passes when `d_device` is at most `bound`. `gate` and `heldout` are two fixed sets of cases; both are judged by the same rule.

| profile | split | metric | device vs fp32 | bf16 CPU vs fp32 | d_device | e_ref | bound | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accurate` | gate | `tahoe_panobinostat_top25_overlap` | 0.96 | 1.0 | 0.040000000000000036 | 0.0 | 0.001 | **FAIL** |
| `accurate` | gate | `tahoe_panobinostat_rank_spearman` | 0.9889721530742541 | 0.9958583792289534 | 0.011027846925745877 | 0.004141620771046628 | 0.0062224311565699415 | **FAIL** |
| `accurate` | gate | `k562_myc_top10_overlap` | 0.6 | 1.0 | 0.4 | 0.0 | 0.001 | **FAIL** |
| `accurate` | gate | `k562_myc_top25_overlap` | 0.32 | 0.88 | 0.6799999999999999 | 0.12 | 0.181 | **FAIL** |
| `accurate` | gate | `k562_myc_rank_spearman` | 0.6555707450444292 | 0.9321288740034909 | 0.34442925495557075 | 0.06787112599650913 | 0.10181668899476369 | **FAIL** |
| `accurate` | gate | `k562_myc_expression_pcc` | 0.2454684479981653 | 0.750509402615052 | 0.7545315520018347 | 0.24949059738494805 | 0.3742458960774221 | **FAIL** |
| `accurate` | heldout | `k562_gata1_top10_overlap` | 0.9 | 1.0 | 0.09999999999999998 | 0.0 | 0.001 | **FAIL** |
| `accurate` | heldout | `k562_gata1_top25_overlap` | 0.84 | 0.96 | 0.16000000000000003 | 0.040000000000000036 | 0.061000000000000054 | **FAIL** |
| `accurate` | heldout | `k562_gata1_rank_spearman` | 0.8104107213813531 | 0.952468505277494 | 0.18958927861864694 | 0.04753149472250595 | 0.07130724208375892 | **FAIL** |
| `accurate` | heldout | `k562_myc_gata1_rank_spearman` | 0.8645658671721221 | 0.9327127659574466 | 0.13543413282787786 | 0.06728723404255343 | 0.10094085106383015 | **FAIL** |
| `accurate` | heldout | `tahoe_panobinostat_c1_top10_overlap` | 0.9 | 1.0 | 0.09999999999999998 | 0.0 | 0.001 | **FAIL** |
| `accurate` | heldout | `tahoe_panobinostat_c1_top25_overlap` | 0.92 | 1.0 | 0.07999999999999996 | 0.0 | 0.001 | **FAIL** |
| `accurate` | heldout | `tahoe_panobinostat_c1_rank_spearman` | 0.976758369579905 | 0.9963013141850697 | 0.023241630420094972 | 0.0036986858149302693 | 0.0055580287223954035 | **FAIL** |
| `fast` | gate | `tahoe_panobinostat_top25_overlap` | 0.96 | 1.0 | 0.040000000000000036 | 0.0 | 0.001 | **FAIL** |
| `fast` | gate | `tahoe_panobinostat_rank_spearman` | 0.9913391030684499 | 0.9958583792289534 | 0.008660896931550144 | 0.004141620771046628 | 0.0062224311565699415 | **FAIL** |
| `fast` | gate | `k562_myc_top10_overlap` | 0.7 | 1.0 | 0.30000000000000004 | 0.0 | 0.001 | **FAIL** |
| `fast` | gate | `k562_myc_top25_overlap` | 0.72 | 0.88 | 0.28 | 0.12 | 0.181 | **FAIL** |
| `fast` | gate | `k562_myc_rank_spearman` | 0.8115141187925999 | 0.9321288740034909 | 0.18848588120740006 | 0.06787112599650913 | 0.10181668899476369 | **FAIL** |
| `fast` | gate | `k562_myc_expression_pcc` | 0.5636788555154717 | 0.750509402615052 | 0.4363211444845283 | 0.24949059738494805 | 0.3742458960774221 | **FAIL** |
| `fast` | heldout | `k562_gata1_top25_overlap` | 0.92 | 0.96 | 0.07999999999999996 | 0.040000000000000036 | 0.061000000000000054 | **FAIL** |
| `fast` | heldout | `k562_gata1_rank_spearman` | 0.8459406494960805 | 0.952468505277494 | 0.1540593505039195 | 0.04753149472250595 | 0.07130724208375892 | **FAIL** |
| `fast` | heldout | `tahoe_panobinostat_c1_top10_overlap` | 0.9 | 1.0 | 0.09999999999999998 | 0.0 | 0.001 | **FAIL** |
| `fast` | heldout | `tahoe_panobinostat_c1_top25_overlap` | 0.92 | 1.0 | 0.07999999999999996 | 0.0 | 0.001 | **FAIL** |
| `fast` | heldout | `tahoe_panobinostat_c1_rank_spearman` | 0.9771191327413218 | 0.9963013141850697 | 0.022880867258678217 | 0.0036986858149302693 | 0.0055580287223954035 | **FAIL** |
| `fast` | heldout | `tahoe_panobinostat_c1_expression_pcc` | 0.9935904475227904 | 0.9961571658053532 | 0.006409552477209646 | 0.003842834194646816 | 0.005774251291970223 | **FAIL** |
| `accurate` | gate | `tahoe_panobinostat_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | gate | `tahoe_panobinostat_top10_overlap` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | gate | `tahoe_panobinostat_expression_pcc` | 0.9971526419281765 | 0.9972657945586992 | 0.002847358071823458 | 0.0027342054413007633 | 0.0041113081619511445 | PASS |
| `accurate` | gate | `k562_myc_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `k562_gata1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `k562_gata1_expression_pcc` | 0.6031235035205205 | 0.6641175293902056 | 0.39687649647947953 | 0.33588247060979437 | 0.5038337059146915 | PASS |
| `accurate` | heldout | `k562_myc_gata1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `k562_myc_gata1_top10_overlap` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `k562_myc_gata1_top25_overlap` | 0.88 | 0.92 | 0.12 | 0.07999999999999996 | 0.12099999999999994 | PASS |
| `accurate` | heldout | `k562_myc_gata1_expression_pcc` | 0.621656400687483 | 0.7319011733080537 | 0.37834359931251704 | 0.2680988266919463 | 0.40215824003791945 | PASS |
| `accurate` | heldout | `tahoe_panobinostat_c1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `accurate` | heldout | `tahoe_panobinostat_c1_expression_pcc` | 0.9948477099906448 | 0.9961571658053532 | 0.005152290009355243 | 0.003842834194646816 | 0.005774251291970223 | PASS |
| `fast` | gate | `tahoe_panobinostat_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | gate | `tahoe_panobinostat_top10_overlap` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | gate | `tahoe_panobinostat_expression_pcc` | 0.9962079545665972 | 0.9972657945586992 | 0.0037920454334028353 | 0.0027342054413007633 | 0.0041113081619511445 | PASS |
| `fast` | gate | `k562_myc_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `k562_gata1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `k562_gata1_top10_overlap` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `k562_gata1_expression_pcc` | 0.6432633375345137 | 0.6641175293902056 | 0.3567366624654863 | 0.33588247060979437 | 0.5038337059146915 | PASS |
| `fast` | heldout | `k562_myc_gata1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `k562_myc_gata1_top10_overlap` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |
| `fast` | heldout | `k562_myc_gata1_top25_overlap` | 0.88 | 0.92 | 0.12 | 0.07999999999999996 | 0.12099999999999994 | PASS |
| `fast` | heldout | `k562_myc_gata1_rank_spearman` | 0.9411178424858315 | 0.9327127659574466 | 0.058882157514168476 | 0.06728723404255343 | 0.10094085106383015 | PASS |
| `fast` | heldout | `k562_myc_gata1_expression_pcc` | 0.6398154671123246 | 0.7319011733080537 | 0.3601845328876754 | 0.2680988266919463 | 0.40215824003791945 | PASS |
| `fast` | heldout | `tahoe_panobinostat_c1_first_token` | 1.0 | 1.0 | 0.0 | 0.0 | 0.001 | PASS |

The rows are copied as they are from the run's results file (sha256 `5559b0b134984f25ec6751f440982f093e9858f9d7c3411383e87baf68e7ca67`, code at `c1245de`, scored 2026-12-17). That file is [`results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json); the commit is from the development history, which is not public.

## Limitations

- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
- The model card's Pearson delta benchmark was not reproduced on the device.
- K562 gene lists hold many near ties, so greedy decoding on the device can rank genes differently from the fp32 reference.
- Genes with equal expression are ordered in the prompt by numpy's default sort, as in the model card's code. The order of tied values can differ between processors (in a test with AVX-512 on and off on one PC), so the same request can build a different prompt.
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
