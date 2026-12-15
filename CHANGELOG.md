# Changelog

All notable changes to cellgemma-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-15

### Added

- First public release of CellGemma on Tenstorrent p150a.
- TTNN port of `google/cellgemma-e4b` for one Tenstorrent p150a, pinned to tt-metal v0.81.0-rc1 (`18b718f8`): Stage 1 on the device, Stage 2 ExpressionDecoder on the host CPU, with the `tt` and `cpu_fp32` backends and the `fast` and `accurate` profiles.
- Python API (`tt_cellgemma.CellGemma`) and a FastAPI server with `POST /predict`.
- Device speed evidence from one p150a in the WAVEFIVE test PC, measured on 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/`.
- README in the public layout, `docs/VALIDATION.md` (accuracy validation in progress; results in v0.2), `docs/PERFORMANCE.md`, `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow for ruff and the host tests.
