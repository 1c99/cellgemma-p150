# Performance: CellGemma on Tenstorrent p150a

Speed of this port on one Tenstorrent p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16,
Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). The text below is the speed section of the model card
(`tt-model.yaml`, `card.performance`), copied unchanged. File names in it are relative to
[`packaging/evidence/p150/wavefive-r7-9700x/`](../packaging/evidence/p150/wavefive-r7-9700x/).

## Precision profiles

The default profile is `accurate`.

- `fast`: attention and MLP weights of the 42 decoder layers in bfloat8_b; LM head, embeddings and per-layer inputs in bf16.
- `accurate`: every weight in bf16, as tt-metal's Gemma-4 E4B default on one p150.

## Speed on the p150a

Speed on the p150 (warm, batch 1, decode traced with one trace per request; medians of 5 calls through the Python
API after one untimed call, wall clock on the host, with no other large CPU job on the host). A traced decode step
takes about 44 ms in `fast` and 48 ms in `accurate`, so 256 tokens (128 signed genes) take about 11 to 12.5
seconds after a 1.6 s prefill. Decode time includes reading the 282k-entry logits row back to the host each step.

| profile, batch 1 | fast (p150) | accurate (p150) |
| --- | --- | --- |
| Preprocess: prompt and tokenizer on the host (ms; k562_myc / tahoe_panobinostat) | 34 / 37 | 34 / 36 |
| Prefill, 4,484-token k562_myc / 4,128-token tahoe_panobinostat prompt (ms) | 1586 / 1599 | 1600 / 1600 |
| Decode, one token (ms, k562_myc / tahoe_panobinostat; tok/s) | 43.9 / 43.2; 22.8 / 23.2 | 48.4 / 48.0; 20.7 / 20.8 |
| Stage 2 ExpressionDecoder on the host CPU (ms) | 2.0 / 2.5 | 2.0 / 2.5 |
| Prediction with 256 generated tokens, both stages, Python API (ms) | 12808 / 12648 | 13977 / 13877 |

Sources: `serve/bench.<profile>.<sample>.json` for each profile and sample, the p50 of N=5 calls (the file also gives p99, min and max).
The served `/predict` round trip was measured in a smoke test that also compares the output with the fp32
reference; that record is not in this release, so its row is left out.
