# Tonari

Tonari builds neighbor lists for Cartesian point clouds and periodic atomistic structures in C++20. Each edge identifies its structure, source, target and integer image shift. Search uses the strict Euclidean cutoff on the represented inputs. Skew cells, partial periodicity, unwrapped coordinates and multiple images per atom pair are supported.

## Build and install

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
cmake --install .artifacts/cpu --prefix "$PWD/.artifacts/install"
```

The default CPU build needs a C++20 compiler, its standard library and CMake 3.24 or later. The `cuda`, `cpu-mpi` and `cuda-mpi` presets enable their respective backends. Set `CUDACXX` before configuring to select a CUDA toolkit. Put the MPI compiler wrappers and launcher on `PATH` for MPI presets.

An installed consumer selects its components in CMake.

```cmake
find_package(tonari CONFIG REQUIRED COMPONENTS cpu)
target_link_libraries(my_app PRIVATE tonari::cpu)
```

Pass the install prefix to the consumer with `-DCMAKE_PREFIX_PATH=/path/to/install`. Use the `cuda` and `mpi` components for the corresponding execution contexts. A complete consumer is in `tests/native/consumer`.

## Local search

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

The batch contains concatenated xyz positions, int64 structure boundaries, nine row-major cell entries and three periodic flags per structure. Repeated boundaries represent empty structures. `float` and `double` coordinates take a binary64 cutoff. Each target shift applies to the original user representative, so the vector is `target - source + shift * cell`. A half-list keeps the lexicographically smaller forward/reverse identity. Zero-shift self edges are controlled by `include_self`.

The synchronous call borrows the input spans and returns owned edges, optional vectors and distances, and per-call diagnostics. CPU execution defaults to one worker. Optional budgets bound images, target nodes and emitted edges. Invalid inputs throw `tonari::InputError`. Certification and search limits throw `tonari::SearchError`.

## CUDA and MPI execution

Include `<tonari/cuda.hpp>` and pass `CudaExecution{device, stream}` as the third search argument. The default accepts host positions. Select `PositionMemory::device` to stage device positions on the caller’s stream for geometry preparation. CUDA classifies and refines cutoff candidates on the GPU. The call completes before returning its host result.

Include `<tonari/mpi.hpp>` for distributed search. The application initializes MPI and supplies an intracommunicator. Each process can supply its own atom shard and stable, noncontiguous IDs.

```cpp
auto plan = tonari::mpi::make_plan(comm, geometry, options,
    tonari::CpuExecution{}, tonari::mpi::Mode::spatial);
auto owned = plan.distribute(local_positions, global_ids);
auto shard = plan.build(owned);
auto edges_on_root = plan.gather(shard, 0);
```

`build` migrates moved atoms and updates the owned layout. Each rank can consume its shard directly, including CSR offsets, local slots, ownership maps and traffic counters. Use `Mode::replicated` to replicate targets, or `distribute_batch` to distribute a root-owned batch by whole structure. The CUDA+MPI target accepts a CUDA execution context and transfers host MPI buffers on its stream. Destroy plans collectively before `MPI_Finalize`.

## Python

```sh
uv sync --locked
```

```python
from tonari import neighbor_list

result = neighbor_list(
    [[0, 0, 0], [0.25, 0, 0]],
    0.5,
    vectors=True,
    ordering="lexicographic",
)
print(result.source, result.target, result.shifts)
```

The call accepts a single set of Cartesian positions or a concatenated batch with
`batch_ptr` and per-structure `cell` and `pbc`. It returns NumPy arrays for
`structure`, `source`, `target` and `shifts`. Request `vectors` and `distances`
to receive floating geometry. Input positions retain their FP32 or FP64 dtype.
The cell uses the positions dtype, and periodicity defaults to off.

Use `backend="cuda"` with a CUDA-enabled build. Both backends accept and return
host NumPy arrays. Select a GPU with `device=0` or another CUDA device index.
Build with a local CUDA toolkit using `uv sync --locked --reinstall-package tonari -Ccmake.define.TONARI_BUILD_CUDA=ON`. To switch back to CPU, run `uv sync --locked --reinstall-package tonari`.

## Verification

Native CTest and Python tests compare full atom-image keys against frozen reference data.

```sh
uv run --locked --no-sync pytest -q -m "not cuda"
```

Run the fixed-density sweep at 128, 512, 2,048, and 8,192 atoms. It compares
nonperiodic and skew-periodic FP64 clouds with SciPy cKDTree using one and four
Tonari CPU threads.

```sh
mkdir -p .artifacts
uv run --locked --no-sync python -m benchmarks.compare > .artifacts/compare-sweep.json
```

Use `--sizes 128 512` to set sweep sizes or `--points 128` for a single
skew-periodic cloud. Use `--workload nonperiodic` to select the nonperiodic
workload. CPU runs use one and four threads by default. Use `--threads 1`
to measure only the one-thread configuration. With a CUDA-enabled
build, use `--backend cuda --device 0` to measure the local Python CUDA
interface, including transfers between host and device.

Replay a cloud saved with `examples.point_cloud.save_case` against both references.
Replay uses the dtype, cell, periodic flags, and cutoff stored in the NPZ.
Use `--reference pymatgen` to select pymatgen alone.

```sh
uv run --locked --no-sync python -m benchmarks.compare --input cloud.npz --reference both > .artifacts/compare-replay.json
```

The report includes raw topology-only call times, timing summaries, and full-key
comparisons for each measured repetition. A failed or incomplete row makes the
benchmark exit with a nonzero status.
