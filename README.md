# Tonari

Tonari is a pure-CUDA (CUDA 13+, C++20) exact neighbor-search library for Cartesian point clouds and periodic atomistic structures. All neighbor search computation runs strictly on the GPU with zero host computation or host-staging fallback. Every valid periodic atom-image pair strictly inside the Euclidean cutoff (`<` on represented FP32 or FP64 inputs) is returned exactly once, keyed by `(structure, source, target, shift)` in the user's original coordinates and cell basis. General triclinic cells, 0P/1P/2P/3P periodicity, unwrapped coordinates, arbitrary multi-image cutoffs, non-resident (host I/O) and GPU-resident modes, and multi-GPU MPI execution are supported.

## Build and install (C++20 / CUDA 13+)

```sh
cmake --preset cuda
cmake --build --preset cuda --parallel
ctest --preset cuda
cmake --install .artifacts/cuda --prefix "$PWD/.artifacts/install"
```

Requires CMake 3.24+, a C++20 compiler, and CUDA 13+. Set `CUDACXX` to select a toolkit and `CMAKE_CUDA_ARCHITECTURES` / `CUDAARCHS` to override target architectures (defaults to `native`). Use the `cuda-mpi` preset with MPI compiler wrappers and launcher on `PATH` to build multi-GPU CUDA+MPI support.

Consume an installed package via CMake:

```cmake
find_package(tonari CONFIG REQUIRED COMPONENTS cuda)
target_link_libraries(my_app PRIVATE tonari::cuda)
```

Pass `-DCMAKE_PREFIX_PATH=/path/to/install`, adding `mpi` to `COMPONENTS` as needed. See `tests/native/consumer` for a complete example.

## C++20 CUDA and MPI API

```cpp
#include <tonari/cuda.hpp>

std::vector<double> positions{0, 0, 0, 0.25, 0, 0};
std::array<double, 9> cell{1, 0, 0, 0, 1, 0, 0, 0, 1};
std::array<std::uint8_t, 3> pbc{1, 0, 0};
std::array<std::int64_t, 2> offsets{0, 2};
tonari::SearchOptions options{
    .cutoff = 1.5, .vectors = true, .ordering = tonari::Ordering::lexicographic};

// Non-resident (host I/O) mode (H2D input -> GPU-only search -> D2H output):
auto host_result = tonari::neighbor_list(
    tonari::BatchView<double>{positions, offsets, cell, pbc}, options, tonari::CudaExecution{});

// GPU-resident mode (zero H2D/D2H coordinate or neighbor-result transfers):
auto d_pos = tonari::to_device<double>(positions, 0);
auto dev_result = tonari::neighbor_list_device(
    tonari::BatchView<double>{{d_pos.data(), d_pos.size()}, offsets, cell, pbc},
    options, tonari::CudaExecution{0, nullptr, tonari::PositionMemory::device});
```

Multi-GPU execution over an application-owned `MPI_Comm` uses `<tonari/mpi.hpp>`:

```cpp
#include <tonari/mpi.hpp>

auto plan = tonari::mpi::make_plan(
    comm, tonari::mpi::Geometry<double>{cell, pbc}, options, tonari::CudaExecution{dev});

// Host+MPI: edges are returned to the rank that supplied each source point.
auto host_mpi = plan.search(local_positions, local_ids);

// GPU-resident+MPI: device positions/IDs -> device edges (requires CUDA-aware MPI for >1 rank).
auto dev_mpi = plan.search_device(d_local_positions, d_local_ids);
```

- All neighbor search computation executes strictly on GPU in both non-resident and GPU-resident modes (including extreme exponents, large coordinate cancellations, and `tensor_core` acceleration), with no host computation or host-staging fallback. Only small control metadata and scalar counts/status cross PCIe besides the host I/O mode's input upload and result download.
- `FP32` mode (`float`) accepts FP32 inputs and returns FP32-accurate results; `FP64` mode (`double`) accepts FP64 inputs and returns FP64-accurate results. Edge membership is the exact `<` predicate on the represented inputs; returned vectors and distances are within `16 * eps(T)` relative error.
- Batches pass B+1 nondecreasing atom `offsets` (`batch_ptr` in Python) with one `cell` and `pbc` per structure; inactive (`pbc = 0`) cell rows are ignored.
- Target shifts apply to original coordinates: displacement is `target - source + shift * cell`.
- `half_list` keeps the lexicographically smaller forward/reverse edge key; `include_self` toggles only the zero-shift self edge.
- `SearchOptions::tensor_core = true` (`tensor_core=True` in Python) enables optional Tensor Core acceleration in both `FP32` and `FP64` modes across `auto`, `cell_list`, and `brute_force`: exact INT8 `mma` screening on sm_80+ and 2-term FP16 Ozaki/Dekker WMMA screening otherwise, both with proven bounds and exact GPU refinement, so results are identical to `tensor_core = false`.
- `<tonari/mpi.hpp>` returns all edges for each source point to its supplying rank (including canonical edges under `half_list=true`) via `Plan<T>` (`search`, `search_device`, optional `gather` / `gather_device`), one-shot `neighbor_list` / `neighbor_list_device`, and whole-batch `distribute_batch` / `gather_batch` / `distribute_batch_device` / `gather_batch_device`.

## Python (3.12+)

```sh
uv sync --locked
```

```python
import numpy as np
from tonari import neighbor_list, to_device

positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])

# Non-resident (host I/O) mode:
host_res = neighbor_list(positions, 0.5, vectors=True, ordering="lexicographic")

# GPU-resident mode (DeviceArray or __cuda_array_interface__ input -> DeviceArray output):
d_pos = to_device(positions, device=0)
dev_res = neighbor_list(d_pos, 0.5, vectors=True, ordering="lexicographic")
res = dev_res.to_host()
```

`positions` retain their `float32` or `float64` dtype (exact-representable host integers promote to `float64`). Floating `cell` arrays must match `positions` dtype. Periodicity defaults to off.

## Checks and benchmarks

```sh
uv sync --locked
uv lock --check --offline
uv run --locked --no-sync pre-commit run --all-files
uv run --locked --no-sync bash scripts/check_static_analysis.sh
uv run --locked --no-sync pytest -q
bash scripts/check_native.sh cuda      # or cuda-mpi with an MPI installation
```

Run the example, GPU-resident benchmark suite (mixed `half_list`, `vectors=True`, end-to-end and Step 3 `gpu_search_ns` timing; `--output` writes both JSON and a sibling fixed-format Markdown report, overridable via `--markdown-output`), or single-case comparison:

```sh
uv run --locked --no-sync python -m examples.point_cloud
uv run --locked --no-sync python -m benchmarks.suite --profile standard --output .artifacts/bench_standard.json
uv run --locked --no-sync pytest -q -m benchmark
uv run --locked --no-sync python -m benchmarks.compare --points 32 --reference both
```
