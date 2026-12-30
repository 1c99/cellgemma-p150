# Changelog

All notable changes to cellgemma-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.4] - 2026-12-31

### Added

- `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json`: the record of the accuracy check v2 run of
  2026-12-17 (sha256 `5559b0b134984f25ec6751f440982f093e9858f9d7c3411383e87baf68e7ca67`, the one README and
  `docs/VALIDATION.md` name). No new run; the verdict stays FAIL (25 of 50 rows pass).

### Changed

- `__version__` is 0.1.4, equal to the release tag. Files changed under `code/`: `PYTHON.md`,
  `scripts/card_numbers.py` (its docstring only), `tt_cellgemma/__init__.py` and `tt_cellgemma/samples/README.md`. No model or runtime code changes apart from the
  version string.
- docs: the 50 rows of the accuracy check v2 run of 2026-12-17 are published in the README and `docs/VALIDATION.md`, FAIL rows first. The verdict stays FAIL (25 of 50 rows pass). No new run.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". That wording change touched no code, number or link.

### Fixed

- README and `docs/VALIDATION.md` said that record was not part of the release; it now is.
- README, model card and `SERVING.md` did not say that the prompt can depend on the processor: genes with equal
  expression are ordered by numpy's default sort, and the order of tied values can differ between processors (in a
  test with AVX-512 on and off on one PC), so the same request can build a different prompt.
- `SERVING.md` said the reference files the smoke test compares with are shipped. They are not; it now says how to write
  them. The second step, `make_sample_references.py`, was run on 2026-12-31 on fp32 outputs made earlier; the first,
  `make_goldens.py` (about 32 GB of RAM), was not run again.
- `docs/PERFORMANCE.md` said its text is copied unchanged from the model card. The card shows fewer rows.
- Model card: four related ports linked to Hugging Face pages that are not public; they link to GitHub. A comment in
  `tt-model.yaml` and the docstring of `code/scripts/card_numbers.py` named `packaging/CARD_SOURCES.md`, which is not in
  this repository.
- `NOTICE` and the model card: the `*.reference.json` files they describe are not in this release.
- `PYTHON.md`, `code/PYTHON.md`, `SERVING.md` and the sample notes named release v0.1.1.

## [0.1.3] - 2026-12-25

### Changed

- README, model card and `docs/VALIDATION.md` said that the accuracy validation was in progress. It had finished:
  accuracy check v2 of 2026-12-17 (the test PC's p150a) is FAIL, 25 of 50 rows pass. They now say so. The per-row results
  are not published yet, and the skip message of the host tests no longer promises them in v0.2. No new measurement
  and no change to the model or runtime code apart from the version string.

## [0.1.2] - 2026-12-17

### Removed

- Not listed in the 0.1.1 entry: 0.1.1 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read.

### Fixed

- `docs/PERFORMANCE.md`: the tahoe_panobinostat speed records (`serve/bench.<profile>.tahoe_panobinostat.{json,log}`)
  now ship, the page names the files its rows come from, and the served `/predict` row is left out because its record
  (a smoke test that also scores against the fp32 reference) is not in this release.
- NOTICE names the vendored tt-med-common (`code/tt_cellgemma/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.1.1] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.

### Changed

- Development tooling, not used by the package at run time: the accuracy check v2 reference and gate runner
  (`code/scripts/cleanroom_v2.py`), with tt-med-common 0.2.0 vendored. Its results are not in this release.

### Fixed

- The Hugging Face package ships `tt_py_test_utils_common`, which the `models/common` shims import.

## [0.1.0] - 2026-12-15

### Added

- First public release of CellGemma on Tenstorrent p150a.
- TTNN port of `google/cellgemma-e4b` for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`): Stage 1 on the device, Stage 2 ExpressionDecoder on the host CPU, with the `tt` and `cpu_fp32` backends and the `fast` and `accurate` profiles.
- Python API (`tt_cellgemma.CellGemma`) and a FastAPI server with `POST /predict`.
- Device speed evidence from one p150a in the test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
