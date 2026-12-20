# Repository instructions

No edits allowed to this file without explicit human authorization.

## Scope and core guarantee

Tonari is a pure-CUDA (CUDA 13+) exact neighbor-search library (single-GPU and multi-GPU via MPI). It returns every valid periodic atom-image pair strictly inside the Euclidean cutoff exactly once, with zero floating-point boundary mistakes and no minimum-image or 27-cell assumptions.

- Edge identity is the full key `(structure, source, target, shift)`. Shifts refer to the user's original coordinates and cell basis. Distinct periodic images of one atom pair are distinct edges.
- Include every image within the cutoff. Never cap shifts to a fixed shell such as `[-1, 1]^3`, or require the cutoff to be below a cell edge, face spacing, or half box. Exceeding a resource budget raises a named error, never a truncated result.
- Decide cutoff membership with `<` on the represented inputs. Low-precision or Tensor Core screens may only add candidates or certify decisions with proven bounds. Exact predicates resolve every undecided pair.
- Must-have features:
  - general triclinic cells, including skewed and non-reduced bases;
  - 0P nonperiodic point clouds and 1P, 2P, and 3P partial periodicity on any combination of cell axes;
  - FP32 and FP64 precision modes;
  - pure-CUDA 13+ execution in both non-resident (host I/O) and GPU-resident modes, plus multi-GPU execution through the MPI adapter.
- There is no pure-CPU neighbor search backend. `pymatgen` and SciPy `cKDTree` are independent verification references for tests, benchmarks, and examples; production code in `src/`, `csrc/`, and `include/` must not depend on them.

## API, modes, returns, and MPI

Tonari's public API is organized around four orthogonal axes:

- **Precision modes (`FP32` / `FP64`):**
  - `FP32` mode accepts `float32` positions and cell (with a finite positive binary64 cutoff) and returns the exact edge set on those represented FP32 inputs, plus FP32-accurate requested `vectors` and `distances` (`float32`).
  - `FP64` mode accepts `float64` positions and cell (with a finite positive binary64 cutoff) and returns the exact edge set on those represented FP64 inputs, plus FP64-accurate requested `vectors` and `distances` (`float64`).
  - Floating cell dtype must match position dtype (no silent casts; integral inputs promote only when exactly representable). Internal arithmetic, mixed precision, emulation, or Tensor Core screening may be arbitrary as long as proven bounds and exact predicates preserve the guarantee.
- **Memory residency modes & strict GPU-only execution rule:**
  - **Strict GPU-only CUDA search:** Regardless of whether non-resident (host I/O) mode or GPU-resident mode is active, all neighbor search computation must stay strictly on the GPU — **no fallback to host computation or host staging of coordinates/intermediates is allowed within neighbor search**.
  - **Non-resident (host I/O) mode:** input coordinates, metadata, and returned neighbor results reside in host memory. Only the initial input H2D transfer and final answer D2H transfer are permitted.
  - **GPU-resident mode:** input `positions` and all returned neighbor result arrays reside in CUDA device memory on the caller's `(device, stream)` with no H2D transfer of coordinates and no D2H transfer of neighbor result arrays. Small per-structure control metadata (`cell`, `pbc`, `offsets`, `cutoff`) and scalar counts/status may reside on host. Any error or unsupported GPU resource limit must raise `SearchError`, never fall back to host search or silently copy coordinates/results over PCIe.
- **Execution, algorithm, and Tensor Core modes:**
  - Execution: CUDA 13+ on `(device, stream)`, and multi-GPU CUDA+MPI over an application-owned `MPI_Comm`.
  - Algorithms: `auto` (`automatic`), `cell_list`, and `brute_force`. All algorithms must produce the exact same edge set.
  - Tensor Core mode (`tensor_core=false/true`): an optional feature available in both `FP32` and `FP64` precision modes and composable with all search algorithms, residency modes, and MPI. The internal Tensor Core algorithm is flexible (for example, multi-term Tensor Core floating-point emulation or coarse Tensor Core screening followed by floating-point and exact-predicate refinement), but the returned results must be accurate — returning the exact `<` edge set and requested `vectors`/`distances` at the active `FP32` or `FP64` precision.
- **Return contract and errors:**
  - Every search returns aligned per-edge results of length `E` (SoA arrays in Python and GPU-resident C++ APIs; AoS or SoA in C++ host I/O APIs): `structure` (`int64`), `source` (`int64`), `target` (`int64`), and `shifts` (`int32[E, 3]`), plus optional `vectors` (`T[E, 3]`, displacement `target - source + shift @ cell`) and `distances` (`T[E]`, Euclidean norm) in the input coordinate dtype `T`, and `diagnostics` (search/refinement counters, peak device memory, and `gpu_search_ns` for Step 3 GPU search time excluding H2D/D2H).
  - `half_list` keeps only the lexicographically smaller of `(source, target, shift)` and `(target, source, -shift)` (including nonzero-shift self-images). `include_self` toggles only the zero-shift self edge `(i, i, (0, 0, 0))`. `ordering` supports `unspecified`, `source` (grouped by `(structure, source)`), and `lexicographic` (full edge-key order).
  - Invalid inputs, dtype mismatches, non-finite coordinates, or singular active cells raise `InputError` (`ValueError` in Python). Exceeded `SearchBudget` (`images`, `nodes`, `edges`), `int32` shift overflow, or certification/runtime failures raise `SearchError` (`RuntimeError` in Python; `MpiError` subclass for MPI).
- **MPI distributed ownership:**
  - Input points (with globally unique nonnegative IDs, or whole structures in batch mode) may be distributed arbitrarily across MPI ranks.
  - Internal spatial domain decomposition, atom migration, or halo/target replication are execution strategies only. At the API boundary, **neighbor results are returned to the rank that supplied each source point** (for example, if points `1, 2, 3` are supplied on rank 1 and points `4, 5, 6` on rank 2, all edges with `source` in `{1, 2, 3}` are returned on rank 1 and all edges with `source` in `{4, 5, 6}` are returned on rank 2).
  - Under `half_list=true`, each undirected pair's canonical smaller edge is returned on the rank that supplied its `source` point, so the disjoint union across ranks equals the single-process edge set with zero duplicates.
  - Edges returned on rank `r` may reference `target` points supplied by other ranks (by global `target` ID and original-basis `shift`, with requested `vectors` and `distances` computed). Explicit `gather(root)` is an optional helper, not required to consume distributed results.
  - Memory residency composes orthogonally with MPI: non-resident Host+MPI accepts and returns host shards per rank; GPU-resident+MPI accepts and returns device shards per rank without host coordinate/result round-trips.

## Workflow

- Read relevant code and tests before editing; keep changes focused and preserve user work.
- The main agent owns integration and validation. Delegate bounded work when useful; concurrent writers use separate worktrees. Subagents do not launch other agents.
- When changing neighbor search, compare full keys against the references and check for duplicates.
- No backward compatibility is required. Change APIs and defaults deliberately, and update callers, tests, and docs in the same change.
- Floating outputs (`vectors`, `distances`) and intermediate arithmetic need not be bitwise reproducible, and operation order may change. The returned edge set must not change.
- Performance benchmarks must run in GPU-resident mode, cover both `half_list=True` and `half_list=False`, compute and return displacement vectors (`vectors=True`), and report both end-to-end time and Step 3 GPU search time (`gpu_search_ns`).
- Run affected checks and report exact commands with passed, failed, blocked, or not run outcomes. Missing hardware evidence is not a passing result.
- Do not push, deploy, or delete data without explicit user authorization.
- Do not hash fixtures, code, or resources unless requested. Code is the documentation: keep only `README.md` and `AGENTS.md` as markdown docs; do not add other documentation files.
- Work from the current tree; do not search git history.

## Environment, checks, and CUDA/MPI execution

- Use `uv` and the project `.venv`; `.python-version` selects Python 3.12 (bindings require Python 3.12+ and CUDA 13+). If sandboxed home caches are read-only, set `UV_CACHE_DIR` and `PRE_COMMIT_HOME` to writable temporary directories while keeping `.venv` in the project.
- Dependencies live in `pyproject.toml` (`dev` includes `lint` and `test`; `test` includes `pymatgen` and `examples`/`scipy`). Use `uv add/remove --group <group>` and commit `uv.lock` changes.
- Setup:
  - Build & sync Python CUDA extension: `uv sync --locked` (use `--reinstall-package tonari` after switching CUDA toolkits)
  - Hooks (installs both `pre-commit` and `pre-push`, including Gitleaks, Ruff, `clang-format`, `clang-tidy`, ShellCheck, Codespell, and offline `uv lock --check`): `uv run --locked --no-sync pre-commit install`
- Check before handoff:
  - `uv lock --check --offline`
  - `uv run --locked --no-sync pre-commit run --all-files` (plus `--files <paths>` for new untracked files)
  - `bash scripts/check_static_analysis.sh` (optional `--gcc-analyzer`)
  - `uv run --locked --no-sync pytest -q` (Set 1 verification; use `-m benchmark` or `python -m benchmarks.suite` for Set 2)
  - Native CMake presets (`compile_commands.json` exported automatically): `bash scripts/check_native.sh <cuda|cuda-mpi>`
- CUDA & MPI execution:
  - Run every CUDA/GPU process outside the sandbox using approved unsandboxed execution (device probes, CUDA builds, tests, benchmarks, profilers). Never conclude a GPU is unavailable from a sandboxed probe; report blocked if unsandboxed execution or hardware is unavailable.
  - Multi-process MPI tests sharing a single GPU under CUDA MPS (`nvidia-cuda-mps`) are permitted **for correctness verification only**. Never benchmark multi-GPU performance on a single GPU or treat a single-GPU run as multi-GPU hardware qualification.
- Runtime files: put build, cache, and test temporary files in `.artifacts/`. Never commit `.artifacts/`.
