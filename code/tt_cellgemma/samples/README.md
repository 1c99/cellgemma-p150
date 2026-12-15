# Samples

> **Release v0.1.** The `*.reference.json` files described here are not in this release; they ship with the
> accuracy results in v0.2.


Each sample is a `/predict` request body (`<name>.request.json`) and the fp32 CPU reference of the same request
(`<name>.reference.json`: the official transformers model in fp32, greedy, the first `max_new_tokens` tokens; written
by `code/scripts/make_sample_references.py` from the fp32 golden of the same prompt).

| sample | request | source of the inputs | licence |
| --- | --- | --- | --- |
| `k562_myc` | MYC knockdown on K562 control cell 0, decoder `k562` | `controls_sample.json`, `kg_sentences.json` and `decoders/k562/mean_delta_global.json` of google/cellgemma-e4b@6212145e; the model card's own knockdown example | Apache-2.0 |
| `tahoe_panobinostat` | Panobinostat 0.5 uM (name, SMILES, concentration as in the model card) on Tahoe A549 control cell 0, decoder `tahoe` | `controls_sample.json` and `decoders/tahoe/mean_delta_global.json` of google/cellgemma-e4b@6212145e; the model card's own drug example | Apache-2.0 |

The request names a cell of `controls_sample.json`; the server reads that file, `kg_sentences.json` and the
decoders from the weights snapshot, so no expression data is copied here. `code/scripts/fetch_samples.sh` downloads
the four source files with their sha256.

The held-out prompts of the device tests (`k562_gata1`: GATA1 knockdown on K562 cell 1; `k562_myc_gata1`: MYC and
GATA1 knockdown on K562 cell 2; `tahoe_panobinostat_c1`: Panobinostat 0.5 uM on Tahoe cell 1) are defined in
`code/tt_cellgemma/samples.py` from the same files.
