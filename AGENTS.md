# Repository instructions

No edits allowed to this file without explicit human authorization.

## Scope and core guarantee

Tonari is a pure-CUDA (CUDA 13+) exact neighbor-search library (single-GPU and multi-GPU via MPI). It returns every valid periodic atom-image pair strictly inside the Euclidean cutoff exactly once, with zero floating-point boundary mistakes and no minimum-image or 27-cell assumptions.

- Edge identity is the full key `(structure, source, target, shift)`. Shifts are integer lattice translations of the target in the user's original coordinates and cell basis; positions are arbitrary Cartesian coordinates and need not lie inside the cell. Distinct periodic images of one atom pair are distinct edges. Distinct atoms at coincident positions (distance 0) are edges.
- Include every image within the cutoff. Never cap shifts to a fixed shell such as `[-1, 1]^3`, or require the cutoff to be below a cell edge, face spacing, or half box. Exceeding a resource budget raises a named error, never a truncated result.
- Exact cutoff predicate: an edge exists if and only if the exact real value of `|x[target] - x[source] + shift @ cell|`, evaluated without rounding from the represented positions and cell, is strictly `<` the represented binary64 cutoff. Low-precision or Tensor Core screens may only add candidates or certify decisions with proven bounds. Exact predicates resolve every undecided pair.
- Must-have features:
  - general triclinic cells, including skewed and non-reduced bases;
  - 0P nonperiodic point clouds and 1P, 2P, and 3P partial periodicity on any combination of cell axes;
  - FP32 and FP64 precision modes;
  - pure-CUDA 13+ execution in both non-resident (host I/O) and GPU-resident modes, plus multi-GPU execution through the MPI adapter.
- There is no pure-CPU neighbor search backend. `pymatgen` and SciPy `cKDTree` are independent verification references for tests, benchmarks, and examples; production code in `src/`, `csrc/`, and `include/` must not depend on them.

## API, modes, returns, and MPI

Tonari's public API is organized around four orthogonal axes (precision, residency, execution/algorithm/Tensor Core, MPI) over one input and return contract.

- **Inputs and periodicity:**
  - A single structure supplies `positions` (`T[N, 3]`), `cell` (`T[3, 3]`, rows are lattice vectors), `pbc` (three 0/1 flags), and a finite positive binary64 `cutoff`.
  - A batch concatenates B structures: `offsets` (C++ `BatchView::offsets`, Python `batch_ptr`) holds B+1 nondecreasing `int64` atom offsets from 0 to N; structure `b` owns atoms `[offsets[b], offsets[b+1])` and has its own `cell` and `pbc`. `structure` is the batch index `b`; `source` and `target` are concatenated atom indices.
  - Axes with `pbc = 1` are active. Active cell rows must be exactly linearly independent; inactive rows are ignored by the search but must be finite. Shifts are zero on inactive axes. A 0P search needs no cell (Python `cell=None`).
- **Precision modes (`FP32` / `FP64`):**
  - `FP32` mode accepts `float32` positions and cell and returns the exact edge set on those represented inputs, plus `float32` requested `vectors` and `distances`.
  - `FP64` mode accepts `float64` positions and cell and returns the exact edge set on those represented inputs, plus `float64` requested `vectors` and `distances`.
  - Output accuracy: each requested vector component and distance is within `16 * eps(T) * |exact value|` (plus the smallest subnormal of `T`) of the exact real value computed from the represented inputs; correct rounding is not required. Edge membership is decided only by the exact predicate, so a returned rounded distance may equal or exceed the cutoff.
  - Floating cell dtype must match position dtype (no silent casts). Integral host positions promote to `float64` (FP64 mode) and integral cells promote to the position dtype, only when exactly representable; otherwise raise `InputError`. Device positions must be `float32` or `float64`.
  - Internal arithmetic, mixed precision, emulation, or Tensor Core screening may be arbitrary as long as proven bounds and exact predicates preserve the guarantee.
- **Memory residency modes & strict GPU-only execution rule:**
  - **Strict GPU-only CUDA search:** in both residency modes, all neighbor search computation stays strictly on the GPU — **no host computation, host fallback, or host staging of coordinates, candidates, or intermediate arrays is allowed within neighbor search**.
  - **Permitted host traffic (both modes):** small control data only — per-structure metadata (`cell`, `pbc`, `offsets`, `cutoff`, options) uploaded to the device, and scalar counts, sizes, and status read back to size allocations and report errors.
  - **Non-resident (host I/O) mode:** input positions and returned neighbor results reside in host memory. Beyond control data, only the initial position H2D transfer and the final result D2H transfer are permitted.
  - **GPU-resident mode:** input `positions` and all returned neighbor result arrays reside in CUDA device memory on the caller's `(device, stream)`, with no H2D transfer of coordinates and no D2H transfer of neighbor result arrays. Any error or unsupported GPU resource limit raises `SearchError`, never falls back to host search or silently copies coordinates/results over PCIe.
- **Execution, algorithm, and Tensor Core modes:**
  - Execution: CUDA 13+ on any device the toolkit supports, on `(device, stream)`. C++ takes `CudaExecution{device, stream, positions}`; Python takes `device` and uses the stream from the input's `__cuda_array_interface__` (default stream for host input). Multi-GPU uses CUDA+MPI over an application-owned `MPI_Comm`.
  - Algorithms: Python `"auto"` / C++ `Algorithm::automatic`, `cell_list`, and `brute_force`. All algorithms must produce the exact same edge set.
  - Tensor Core mode (`tensor_core=false/true`): an optional feature available in both `FP32` and `FP64` precision modes and composable with all search algorithms, residency modes, and MPI. The internal Tensor Core algorithm is flexible (for example, multi-term Tensor Core floating-point emulation or coarse Tensor Core screening followed by floating-point and exact-predicate refinement) and may be selected per device generation, but the returned results must be accurate — the exact `<` edge set and requested `vectors`/`distances` at the active precision. `tensor_core=true` never raises or changes results because of device generation; where no Tensor Core engine applies, the scalar GPU path runs.
- **Return contract and errors:**
  - Every search returns aligned per-edge results of length `E`: `structure` (`int64`), `source` (`int64`), `target` (`int64`), and `shifts` (`int32[E, 3]`), plus optional `vectors` (`T[E, 3]`, displacement `x[target] - x[source] + shift @ cell`) and `distances` (`T[E]`, Euclidean norm), and `diagnostics` (search/refinement counters, peak device memory, and `gpu_search_ns`, the GPU search time excluding input H2D and result D2H). Python and GPU-resident C++ APIs return SoA arrays; the C++ host I/O API returns AoS `Edge` records with separate `vectors` and `distances` arrays.
  - `half_list` keeps only the lexicographically smaller of `(structure, source, target, shift)` and `(structure, target, source, -shift)`, comparing `shift` component-wise as integers (including nonzero-shift self-images). `include_self` toggles only the zero-shift self edge `(i, i, (0, 0, 0))`. `ordering` supports `unspecified`, `source` (grouped by `(structure, source)`), and `lexicographic` (full edge-key order).
  - Invalid inputs, dtype mismatches, non-finite coordinates, or linearly dependent active cell rows raise `InputError` (`ValueError` in Python). Exceeded `SearchBudget` (`images`, `nodes`, `edges`), `int32` shift overflow, or certification/runtime failures raise `SearchError` (`RuntimeError` in Python). The C++ MPI adapter raises `tonari::mpi::MpiError`, a `SearchError` subclass; there is no Python MPI binding.
- **MPI distributed ownership (C++ `<tonari/mpi.hpp>`):**
  - MPI calls are collective over the communicator. Every rank passes the same geometry (`cell`, `pbc`), options, and execution mode; mismatches raise. Ranks may supply zero points.
  - Point mode: each rank supplies any subset of one structure's points with globally unique nonnegative IDs; `source` and `target` are these global IDs. Batch mode: the root supplies a whole batch with one unique nonnegative ID per structure; whole structures are assigned to ranks, `structure` is the supplied structure ID, and each structure's edges are returned on the rank that owns it.
  - Internal spatial domain decomposition, atom migration, or halo/target replication are execution strategies only. At the API boundary, **neighbor results are returned to the rank that supplied each source point** (for example, if points `1, 2, 3` are supplied on rank 1 and points `4, 5, 6` on rank 2, all edges with `source` in `{1, 2, 3}` are returned on rank 1 and all edges with `source` in `{4, 5, 6}` are returned on rank 2).
  - Under `half_list=true`, each undirected pair's canonical smaller edge is returned on the rank that supplied its `source` point, so the disjoint union across ranks equals the single-process edge set with zero duplicates.
  - Edges returned on rank `r` may reference `target` points supplied by other ranks (by global `target` ID and original-basis `shift`, with requested `vectors` and `distances` computed). `ordering` and `diagnostics` apply per rank. Explicit `gather(root)` is an optional helper (root receives the lexicographically ordered global edge set), not required to consume distributed results.
  - Memory residency composes orthogonally with MPI: non-resident Host+MPI accepts and returns host shards per rank; GPU-resident+MPI accepts and returns device shards per rank without host coordinate/result round-trips (CUDA-aware MPI required for more than one rank).

## Workflow

- Read relevant code and tests before editing; keep changes focused and preserve user work.
- The main agent owns integration and validation. Delegate bounded work when useful; concurrent writers use separate worktrees. Subagents do not launch other agents.
- When changing neighbor search, compare full keys against the references and check for duplicates.
- No backward compatibility is required. Change APIs and defaults deliberately, and update callers, tests, and docs in the same change.
- Floating outputs (`vectors`, `distances`) and intermediate arithmetic need not be bitwise reproducible, and operation order may change. The returned edge set must not change.
- Benchmark pipeline: (1) generate inputs on the host, (2) H2D upload, (3) GPU-resident neighbor search, (4) results stay in device memory, (5) D2H copy of results. Step 3 time is `gpu_search_ns`; end-to-end time covers steps 2-5. Performance benchmarks must run Step 3 in GPU-resident mode, cover both `half_list=True` and `half_list=False`, compute and return displacement vectors (`vectors=True`), and report both end-to-end and Step 3 time. Optimization targets Step 3.
- Run affected checks and report exact commands with passed, failed, blocked, or not run outcomes. Missing hardware or toolchain evidence (for example, no MPI installation) is reported as blocked, never as passing.
- Do not push, deploy, or delete data without explicit user authorization.
- Do not hash fixtures, code, or resources unless requested. Code is the documentation: keep only `README.md` and `AGENTS.md` as markdown docs; do not add other documentation files.
- Work from the current tree; do not search git history.

## Environment, checks, and CUDA/MPI execution

- Use `uv` and the project `.venv`; `.python-version` selects Python 3.12 (bindings require Python 3.12+ and CUDA 13+). If sandboxed home caches are read-only, set `UV_CACHE_DIR` and `PRE_COMMIT_HOME` to writable directories under `.artifacts/` while keeping `.venv` in the project.
- Dependencies live in `pyproject.toml`: group `dev` includes `lint` and `test`; `lint` pins Ruff, `clang-format`, `clang-tidy`, ShellCheck, Codespell, and pre-commit; `test` includes `pymatgen`, pytest, and the `examples` group (SciPy). Use `uv add/remove --group <group>` and commit `uv.lock` changes. System requirements: CUDA 13+ toolkit and driver, CMake 3.24+, a C++20 compiler, and MPI only for `cuda-mpi`.
- Setup:
  - Build & sync Python CUDA extension and tools: `uv sync --locked` (use `--reinstall-package tonari` after switching CUDA toolkits). Every `--no-sync` command below assumes this ran.
  - Hooks (installs both `pre-commit` and `pre-push`, including Gitleaks, Ruff, `clang-format`, `clang-tidy`, ShellCheck, Codespell, and offline `uv lock --check`): `uv run --locked --no-sync pre-commit install`
- Check before handoff:
  - `uv lock --check --offline`
  - `uv run --locked --no-sync pre-commit run --all-files` (plus `--files <paths>` for new untracked files)
  - `uv run --locked --no-sync bash scripts/check_static_analysis.sh` (optional `--gcc-analyzer`)
  - `uv run --locked --no-sync pytest -q` (Set 1 verification; use `-m benchmark` or `python -m benchmarks.suite` for Set 2)
  - Native CMake presets (`compile_commands.json` exported automatically): `bash scripts/check_native.sh <cuda|cuda-mpi>`; report `cuda-mpi` as blocked when no MPI installation is available.
- CUDA & MPI execution:
  - Run every CUDA/GPU process outside the sandbox using approved unsandboxed execution (device probes, CUDA builds, tests, benchmarks, profilers). Never conclude a GPU is unavailable from a sandboxed probe; report blocked if unsandboxed execution or hardware is unavailable.
  - Multi-process MPI tests sharing a single GPU under CUDA MPS (`nvidia-cuda-mps`) are permitted **for correctness verification only**. Never benchmark multi-GPU performance on a single GPU or treat a single-GPU run as multi-GPU hardware qualification.
- Runtime files: put build, cache, and test temporary files in `.artifacts/`. Never commit `.artifacts/`.
