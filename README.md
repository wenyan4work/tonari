# Tonari

Tonari builds neighbor lists for Cartesian point clouds and periodic atomistic structures in C++20. Each edge identifies its structure, source, target and integer image shift. Search uses the strict Euclidean cutoff on the represented inputs. Skew cells, partial periodicity, unwrapped coordinates and multiple images per atom pair are supported.

## Build and install

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
cmake --install build/cpu --prefix "$PWD/build/install"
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

## Verification

Native CTest suites use frozen reference data. Python is used for independent oracle tests and fixture generation.

```sh
uv sync --locked
uv run --locked --no-sync pytest -q
```

The former NumPy, Torch and Gloo API and its benchmark drivers are available in the pre-cutover Git history. Historical measurements and frozen inputs are retained in the repository.

The [qualification record](benchmarks/results/native-qualification.json) contains the executed presets, reference versions, GPU refinement counters and per-rank measurements. The [CPU comparison](benchmarks/results/native-cutover-cpu.json) records timings for equivalent full-key searches. Distinct-GPU, multi-node, and over-single-GPU capacity qualification require the cluster job.
