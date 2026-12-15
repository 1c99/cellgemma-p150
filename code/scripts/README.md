# code/scripts

Device scripts run on the p150 host under the card lock (`flock ~/.p150.lock ...`). fp32 CPU jobs that hold the
whole model (about 32 GB of RAM) run under the host's RAM lock on a shared machine.

| script | purpose | device |
|---|---|---|
| `bench.py` | stage breakdown of warm API calls (preprocess, prefill, decode, Stage 2, end to end; p50 / p99 / min / max) | yes |
| `profile_summary.py` | markdown table of device kernel time per op code from a tt-metal profiler ops CSV | no |
| `make_demo.py` | renders `media/` from the shipped `k562_myc` sample through the API and records it in `media/ATTRIBUTION.md` | `tt` only |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py` against it, keeps the evidence, always stops it | yes |
| `fetch_samples.sh` | downloads the repo files the shipped samples are built from, sha256-checked | no |
| `make_goldens.py` | fp32 CPU goldens with the official transformers model: per-stage prompt tensors, greedy tokens, step logits | no |
| `cross_check_transformers.py` | recomputes a golden with another transformers version (the checkpoint config names 5.18) and compares | no |
| `make_sample_references.py` | the `*.reference.json` of each shipped request, from its golden | no |
| `smoke_generate.py` | greedy generation of one sample on the p150, with timings | yes |
| `run_text_stages.py` | per-stage, chained, teacher-forced and decode metrics against the goldens, traced vs eager decode, negative controls | yes |
| `run_agreement.py` | greedy generation of every sample (traced, as served) against the fp32 output: tokens, ranked genes, Stage 2 expression | yes |
| `gates.py` | freezes or checks the stage gates from run reports | no |
| `pli_kernel_screen.py` | host per-layer inputs of the gate prompts under many CPU kernel settings: tt-metal's fp32 path against `host/pli.py` | no |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
