# Tonari

Tonari builds exact neighbor lists for Cartesian point clouds and periodic atomistic structures in C++20. Every valid periodic atom-image pair strictly inside the Euclidean cutoff (`<` on represented FP32 or FP64 inputs) is returned exactly once, keyed by `(structure, source, target, shift)` in the user's original coordinates and cell basis. FP32 mode accepts FP32 inputs and returns neighbors with FP32 accuracy; FP64 mode accepts FP64 inputs and returns neighbors with FP64 accuracy; internal operations may use arbitrary arithmetic or emulation while preserving exact cutoff membership. General triclinic cells, 0P/1P/2P/3P periodicity, unwrapped coordinates, and arbitrary multi-image cutoffs are supported across CPU, CUDA 13+, and MPI.

## Build and install

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
cmake --install .artifacts/cpu --prefix "$PWD/.artifacts/install"
```

The default CPU build needs a C++20 compiler and CMake 3.24 or later. The `cuda`, `cpu-mpi`, and `cuda-mpi` presets enable their respective backends. CUDA builds require CUDA 13+; set `CUDACXX` to select a toolkit and `CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS` to override target architectures (defaults to `native`). Put MPI compiler wrappers and launcher on `PATH` for MPI presets.

Consume an installed package via CMake:

```cmake
find_package(tonari CONFIG REQUIRED COMPONENTS cpu)
target_link_libraries(my_app PRIVATE tonari::cpu)
```

Pass `-DCMAKE_PREFIX_PATH=/path/to/install`, adding `cuda` and/or `mpi` to `COMPONENTS` as needed. See `tests/native/consumer` for a complete example.

## Local C++20 search

```cpp
#include <tonari/neighbor_list.hpp>

std::vector<double> positions{0, 0, 0, 0.25, 0, 0};
std::array<double, 9> cell{1, 0, 0, 0, 1, 0, 0, 0, 1};
std::array<std::uint8_t, 3> pbc{1, 0, 0};
std::array<std::int64_t, 2> offsets{0, 2};
auto neighbors = tonari::neighbor_list(
    tonari::BatchView<double>{positions, offsets, cell, pbc},
    {.cutoff = 1.5, .vectors = true, .ordering = tonari::Ordering::lexicographic});
```

- `BatchView<T>` borrows concatenated row-major xyz positions (`float` or `double`), `int64_t` structure offsets (`B+1`), row-major cells (`9*B`), and periodic flags (`3*B`, each `0` or `1`).
- Target shifts apply to the original user coordinates: displacement is `target - source + shift * cell`.
- `half_list` keeps the lexicographically smaller forward/reverse edge key; `include_self` controls only the zero-shift self edge.
- Invalid inputs throw `tonari::InputError`; certification and resource budget failures throw `tonari::SearchError`.

## CUDA and MPI execution

Include `<tonari/cuda.hpp>` and pass `tonari::CudaExecution{device, stream}` as the third search argument. Set `PositionMemory::device` to pass device-resident positions on the caller's stream. Use `tonari::Algorithm::experimental_tensor_core` (CUDA only, opt-in) for experimental Tensor Core screening backed by proven conservative bounds and exact GPU refinement.

Include `<tonari/mpi.hpp>` for distributed and multi-GPU search over an application-owned intracommunicator:

```cpp
auto plan = tonari::mpi::make_plan(comm, geometry, options,
    tonari::CpuExecution{}, tonari::mpi::Mode::spatial);
auto owned = plan.distribute(local_positions, global_ids);
auto shard = plan.build(owned);
auto edges_on_root = plan.gather(shard, 0);
```

`Plan::build` migrates moved atoms and updates `owned`. Use `Mode::replicated` to replicate targets or `distribute_batch` / `gather_batch` to distribute batches by whole structure. Destroy plans collectively before `MPI_Finalize`.

## Python (3.12+)

```sh
uv sync --locked
```

```python
from tonari import neighbor_list

result = neighbor_list(
    [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]],
    0.5,
    vectors=True,
    ordering="lexicographic",
)
print(result.source, result.target, result.shifts)
```

`positions` retain their `float32` or `float64` dtype (integral arrays promote to `float64`). When `cell` is a floating array, its dtype must match `positions`. Periodicity defaults to off.

Build the CUDA Python backend with CUDA 13+:

```sh
uv sync --locked --reinstall-package tonari -Ccmake.define.TONARI_BUILD_CUDA=ON
```

Switch back to CPU-only with `uv sync --locked --reinstall-package tonari`.

## Verification, linting, and benchmarks

The test suite is organized into two sets:

1. **Verification suite** (`tests/verification/`, `tests/native/`): fast, complete correctness checks covering exact `<` cutoff semantics on FP32/FP64 inputs, triclinic/skew/non-reduced cells, 0P/1P/2P/3P periodicity, full `(structure, source, target, shift)` keys, zero duplicates, budgets, and independent `exact_reference`, `pymatgen`, and SciPy `cKDTree` oracles.
2. **Performance benchmark suite** (`benchmarks/suite.py`, `benchmarks/compare.py`, `tests/benchmarks/`): scaling and sensitivity benchmarks across power-of-two point counts from `65536` to `65536*1024`, distributions, unit cell shapes, partial periodicity, search parameters, and algorithms, with full-key verification against `cKDTree` and automatic host/GPU OOM detection and skipping.

```sh
uv lock --check
uv run --locked --no-sync pre-commit run --all-files
bash scripts/check_static_analysis.sh
uv run --locked --no-sync pytest -q -m "not cuda"
bash scripts/check_native.sh cpu
```

Run the example, benchmark suite, or single-case comparison:

```sh
uv run --locked --no-sync python -m examples.point_cloud
uv run --locked --no-sync python -m benchmarks.suite --profile standard --threads 1 4 8
uv run --locked --no-sync pytest -q -m "benchmark and not cuda"
uv run --locked --no-sync python -m benchmarks.compare --points 32 --threads 1 --reference both
```
