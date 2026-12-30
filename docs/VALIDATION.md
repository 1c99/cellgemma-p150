# CellGemma on Tenstorrent p150a: validation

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

The rows are copied as they are from the run's results file (sha256 `5559b0b134984f25ec6751f440982f093e9858f9d7c3411383e87baf68e7ca67`, code at `c1245de`, scored 2026-12-17). That file is [`results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json); the commit is from the development history, which is not public.

Release v0.1 ships the code, the fp32 CPU reference backend, the HTTP server and the speed measurements of the test PC.
The accuracy gates and the reference outputs they are checked against are not part of this release.
Host tests that need those files are reported as skipped, with the missing path in the reason.
