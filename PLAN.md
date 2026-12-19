# Tonari Master Plan

Single living plan for Tonari. See [AGENTS.md](AGENTS.md) for non-negotiable guarantees and [README.md](README.md) for build and usage. Code is the documentation; do not add other markdown documents.

## Core Guarantee & Target Architecture

Tonari returns every valid periodic atom-image pair strictly inside the Euclidean cutoff (`<` on represented FP32/FP64 inputs) exactly once, keyed by `(structure, source, target, shift)` in original user coordinates and basis, across general triclinic cells, 0P/1P/2P/3P periodicity, CPU, CUDA 13+, and MPI multi-GPU.

- **Production library** (`include/tonari/`, `csrc/{core,cuda,mpi,python}/`, `src/tonari/`): C++20 (`tonari::` / `tonari::detail::`), CUDA 13+, MPI 3.1+/4.x, Python 3.12+, zero runtime dependency on `pymatgen` or `scipy`.
- **Verification** (`tests/support/`, `tests/`): Independent `exact_reference` (rational), `pymatgen_reference`, and `ckdtree_reference` oracles; single canonical frozen fixture archive (`tests/data/geometry/cases.json`) shared by native CTest and Python `pytest`.
- **Examples & Benchmarks** (`examples/`, `benchmarks/`): Runnable user example in `examples/point_cloud.py`; verified timing comparisons in `benchmarks/compare.py`; optional CUDA Tensor Core microbenchmarks in `benchmarks/tensor_core/` (`-DTONARI_BUILD_BENCHMARKS=ON`).

## Roadmap

### Phase 1 — Portable Modern Toolchain & Contract
- [x] Update `AGENTS.md` with "code is doc" rule, Python 3.12+, CUDA 13+, and static analysis checks.
- [x] Establish `PLAN.md` as the single master plan document.
- [x] Standardize `pyproject.toml`, `.clang-format`, `.clang-tidy`, `scripts/check_static_analysis.sh`, `.pre-commit-config.yaml`, and `CMakeLists.txt`.

### Phase 2 — Verification First
- [x] Consolidate `native_supplement.txt` edge cases into `tests/data/geometry/cases.json` and generate analytic cluster clouds in C++ (`tests/native/check_fixtures.cpp`).
- [x] Move `ckdtree_reference` and cloud helpers into `tests/support/` alongside `exact_reference` and `pymatgen_reference`.
- [x] Expand Python tests (`tests/test_backends.py`) to run `tonari.neighbor_list` (CPU and CUDA) across all frozen fixtures plus live `pymatgen` and `cKDTree` randomized cross-checks.

### Phase 3 — Prune Dead Weight & Clean Layout
- [x] Remove orphaned dataset downloaders (`scripts/prepare_matbench.py`, `scripts/prepare_qmugs.py`, `tests/scripts/`) and unused `data` (`pyarrow`) dependency group.
- [x] Remove stale markdown docs (`tonari-expansion-design.md`, `benchmarks/performance.md`).
- [x] Turn `examples/point_cloud.py` into a concise runnable example and decouple `benchmarks/compare.py` from `examples/`.

### Phase 4 — C++20 Unification, Precision Alignment & Experimental Tensor Core Mode
- [x] Align Python API precision handling (reject floating `cell`/`positions` dtype mismatches and lossy integer-to-FP32/FP64 narrowing).
- [x] Unify `neighbor_search::robust::` -> `tonari::detail::`, rename legacy `robust_*` files, extract shared `validation.hpp` and `binning.hpp`, replace `std::set` uniqueness checks, and achieve zero `clang-format`/`clang-tidy` diagnostics.
- [x] Add opt-in `Algorithm::experimental_tensor_core` (CUDA-only, certified FP16 WMMA bounds + exact GPU refinement) verified against the full frozen fixture suite and wire `benchmarks/tensor_core/` behind `TONARI_BUILD_BENCHMARKS`.

### Phase 5 — Core Backend Performance & Multi-GPU Scalability (Next)
- [ ] **CPU cell list:** Replace `std::map<Bin, std::vector<size_t>>` with a flat CSR spatial index and parallel target binning.
- [ ] **CUDA backend:** Move `TargetImage` expansion, certified interval binning, and query-box construction to GPU; replace global binary searches with a GPU spatial hash; tune CUDA `Algorithm::automatic` separately from CPU; support zero-copy `PositionMemory::device`; add spatially-binned Tensor Core tile scheduling for dense regimes.
- [ ] **Multi-GPU / MPI:** Prune `O(N_local * P)` halo loop via sorted rank cuts; add quantile-balanced and multi-axis decomposition; evaluate GPU-aware MPI halo staging; qualify on multi-GPU hardware (`check_mpi --cuda --require-distinct-gpus`, `mpi_capacity`).

## Verification Matrix

| Check | Scope | Expected Environment |
| --- | --- | --- |
| `uv lock --check` | Lockfile integrity | Any devbox / CI |
| `uv run --locked --no-sync pre-commit run --all-files` | Ruff, `clang-format`, `clang-tidy`, YAML/TOML/whitespace | Any devbox / CI |
| `bash scripts/check_static_analysis.sh` | `clang-tidy` (`bugprone`, `clang-analyzer`, `modernize`, `performance`, `readability`) + optional `--gcc-analyzer` | Any C++ devbox / CI |
| `uv run --locked --no-sync pytest -q -m "not cuda"` | Full frozen corpus + pymatgen/cKDTree cross-checks (CPU) | Any devbox / CI |
| `bash scripts/check_native.sh cpu` | C++20 CPU build, CTest, install, external consumer | Any C++ devbox / CI |
| `bash scripts/check_native.sh cuda` + `pytest -q -m cuda` | CUDA 13+ native + Python (`brute_force`, `cell_list`, `automatic`, `experimental_tensor_core`) | Single-GPU CUDA 13+ host |
| `bash scripts/check_native.sh cpu-mpi` | CPU MPI (1-4 ranks) + consumer | MPI host / CI |
| `bash scripts/check_native.sh cuda-mpi` + `mpi_capacity` | Multi-GPU CUDA+MPI distinct-device & capacity qualification | Multi-GPU / cluster hardware |
