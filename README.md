# tonari

**tonari** (隣, “neighbor”) builds atomistic neighbor lists for NumPy and PyTorch on CPU and for PyTorch on CUDA. It supports single structures and batches, nonperiodic through fully periodic cells, and multiple periodic images of each atom. CPU search offers a robust cutoff predicate, and CPU/Gloo utilities distribute batches or a single structure across processes.

[![CI](https://github.com/songfeitong/tonari/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/songfeitong/tonari/actions/workflows/ci.yml)

## API

Use `from tonari import neighbor_list` for a single structure or an in-memory batch.

```python
results = neighbor_list(
    quantities,
    positions,
    cell,
    pbc,
    cutoff,
    batch_ptr=None,
    *,
    algorithm="auto",
    precision="native",
    cpu_threads=None,
    sorted=False,
    half_list=False,
    include_self=False,
)
```

### Inputs

Use NumPy arrays on CPU or PyTorch tensors on one CPU or CUDA device. `positions` and `cell` use matching `float32` or `float64` dtypes, `pbc` is boolean, and `batch_ptr` is `int64`. Use a finite, positive scalar cutoff in the same length unit as the coordinates.

| Argument    | Single structure | Batch          |
| ----------- | ---------------- | -------------- |
| `positions` | `(N, 3)`         | `(N_total, 3)` |
| `cell`      | `(3, 3)`         | `(B, 3, 3)`    |
| `pbc`       | `(3,)`           | `(B, 3)`       |
| `batch_ptr` | `None`           | `(B + 1,)`     |

For a batch of `B` structures, concatenate their positions and pass a nondecreasing `batch_ptr` that starts at zero and ends at `N_total`. Repeated boundaries represent empty structures. Pairs stay within their structure. Cell vectors are rows, and `pbc` flags the active rows. The active rows of a nonempty periodic structure must be linearly independent. Coordinates may be unwrapped.

### Outputs

Each character in `quantities` selects one array in the returned tuple. With `E` edges, the shapes and dtypes are as follows.

| Quantity | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `i` | `(E,)` | `int64` | Source atom indices |
| `j` | `(E,)` | `int64` | Target atom indices |
| `P` | `(E, 2)` | `int64` | Source and target indices together |
| `S` | `(E, 3)` | `int32` | Integer cell shifts applied to the target atoms |
| `d` | `(E,)` | Input float | Distances |
| `D` | `(E, 3)` | Input float | Displacement vectors from source atoms to shifted target atoms |

Each edge is identified by `(i, j, Sx, Sy, Sz)`, with displacement `positions[j] - positions[i] + S @ cell` using its structure's cell. The cutoff is strict under the selected precision mode. All qualifying images are retained, including nonzero-shift self-images. Torch `d` and `D` support gradients with respect to positions and cells at fixed neighbor topology.

### Options

- `algorithm` may be `"auto"` (default), `"brute_force"`, or `"cell_list"`. CPU selects per structure and CUDA selects per call. [Algorithm selection](docs/algorithm-selection.md)
- `precision="native"` (default) uses the historical floating-point cutoff predicate on CPU and CUDA. `precision="robust"` is CPU-only and classifies edges exactly for the represented inputs and binary64 cutoff. Returned `d` and `D` still use the input dtype. [Search contract](docs/design.md)
- `cpu_threads` is the positive CPU thread count, including the calling thread. `None` uses one thread on CPU and is the required setting on CUDA. [CPU multithreading](docs/cpu-multithreading.md)
- `sorted=True` groups pairs by source index. Their order within each source is unspecified.
- `half_list=True` keeps the lexicographically smaller of each edge key and its reverse `(j, i, -Sx, -Sy, -Sz)`. The default returns the full directed list.
- `include_self=True` adds exactly one zero-shift self edge for each atom. The default omits zero-shift self edges.

## Distributed search

| Workload | Entry point | Execution |
| --- | --- | --- |
| Assign whole structures from a locally available batch | `shard_batch` | NumPy or Torch CPU, with no communication |
| Scatter a root-owned batch by whole structure | `distribute_batch` with `Runtime` | NumPy or Torch CPU over Gloo |
| Split one structure across processes | `DistributedNeighborPlan` | Torch CPU over Gloo, robust precision, `spatial` or `replicated` mode |

These APIs live in `tonari.distributed`. Batch results retain original batch atom indices and structure IDs. A single-structure plan returns source-owned edges keyed by caller-supplied global atom IDs. Both collective APIs support an explicit root gather. [Distributed search guide](docs/distributed.md)

## Install from source

The project builds its native code with CMake and packages it with scikit-build-core. Source installation requires Python 3.11–3.14, PyTorch, and a C++20 compiler. NumPy and Torch CPU support are always built. CUDA support is built by default and requires a CUDA-enabled PyTorch installation and a local CUDA toolkit containing `nvcc`.

```bash
# Editable development environment in .venv (CUDA enabled by default)
uv sync --locked

# NumPy and Torch CPU only
BUILD_CUDA=0 uv sync --locked

# Install the locked development checks as commit hooks
uv run --locked --no-sync pre-commit install
```

Development uses Python 3.12 from `.python-version`; uv resolves the shared environment from `uv.lock`. The `dev` group includes lint, test, and example dependencies; add `--group data` for data preparation. Run tools through `uv run --locked --no-sync` after syncing.

The default build fails instead of silently falling back when CUDA prerequisites are unavailable. Use `uv sync --locked --reinstall-package tonari` after changing `BUILD_CUDA`, the PyTorch major/minor version, or CUDA runtime. See [Source builds](docs/source-builds.md) for editable installs, build metadata, and CI behavior.

## Examples

### PyTorch Geometric batch

Given a PyG batch with concatenated positions, cells, and PBC flags, reshape the per-structure metadata before searching.

```python
import torch

from tonari import neighbor_list

pairs, edge_vectors = neighbor_list(
    "PD",
    batch.pos,
    batch.cell.reshape(-1, 3, 3),
    batch.pbc.reshape(-1, 3),
    cutoff=5.0,
    batch_ptr=batch.ptr,
)

edge_index = pairs.T.contiguous()
edge_lengths = torch.linalg.vector_norm(edge_vectors, dim=1)
```

### NumPy with ASE

```python
import numpy as np
from ase.neighborlist import primitive_neighbor_list

from tonari import neighbor_list

positions = np.array([[0.2, 0.0, 0.0], [3.8, 0.0, 0.0]])
cell = 4.0 * np.eye(3)
pbc = np.array([True, False, False])
cutoff = 0.5

source, target, cell_shifts = neighbor_list(
    "ijS",
    positions,
    cell,
    pbc,
    cutoff,
    precision="robust",
)

# ASE comparison
ase_source, ase_target, ase_cell_shifts = primitive_neighbor_list(
    "ijS",
    pbc,
    cell,
    positions,
    cutoff,
)
```

## Performance

These recorded benchmarks cover the native-precision search with a 5 Å cutoff, full lists, and cell shifts. Median construction times exclude data loading and host-to-device transfer. CUDA measurements use float32 on an RTX PRO 6000 Blackwell Workstation Edition. CPU measurements use NumPy float64 on a Threadripper PRO 9975WX. [Benchmark methodology and results](docs/benchmark.md)

### CUDA batches

Time per batch versus batch size for QMugs molecules and Matbench crystals. Tonari processes the batch in one call. Vesin calls each structure separately and concatenates the outputs. [Vesin](https://github.com/Luthaf/vesin)

![CUDA batch latency for QMugs and Matbench](artifacts/readme-cuda-batches.png)

### Large periodic structures

Time per structure versus atom count for supercells of one Matbench crystal, from 64 to 32,768 atoms. The CPU comparison uses one thread and calls ASE's `primitive_neighbor_list`. [ASE](https://gitlab.com/ase/ase)

![CUDA and single-thread CPU latency for large periodic structures](artifacts/readme-large-structures.png)

### CPU multithreading

Time versus thread count for fixed batches of 4,096 QMugs molecules and 1,536 Matbench crystals, using eight physical cores. Vesin uses the specified internal thread count per structure, with sequential structure calls and output concatenation. [Vesin](https://github.com/Luthaf/vesin)

![CPU thread scaling for fixed QMugs and Matbench batches](artifacts/readme-cpu-threads.png)

[Search algorithms](docs/algorithm-overview.md) · [Architecture](docs/architecture.md) · [Code review](docs/review.md)

## License

[MIT License](LICENSE).
