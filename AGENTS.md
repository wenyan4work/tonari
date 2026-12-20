# Repository instructions

No edits allowed to this file without explicit human authorization.

## Scope and core guarantee

Tonari returns every valid periodic atom-image pair strictly inside the Euclidean cutoff exactly once. It makes no floating-point boundary mistakes and no minimum-image or 27-cell assumptions.

- Edge identity is the full key `(structure, source, target, shift)`. Shifts refer to the user's original coordinates and cell basis. Distinct periodic images of one atom pair are distinct edges.
- Include every image within the cutoff. Never cap shifts to a fixed shell such as `[-1, 1]^3`, or require the cutoff to be below a cell edge, face spacing, or half box. Exceeding a resource budget raises a named error, never a truncated result.
- Decide cutoff membership with `<` on the represented inputs. Low-precision or Tensor Core screens may only add candidates or certify decisions with proven bounds. Exact predicates resolve every undecided pair.
- Precision modes:
  - FP32 mode: input coordinates (and cell) are FP32, and returned neighbor results (edge set on the represented FP32 inputs, plus requested vectors and distances) have FP32 accuracy. Internal operations can be arbitrary (emulation, mixed precision, or Tensor Core screens are allowed) as long as proven bounds and exact predicates preserve the guarantee.
  - FP64 mode: input coordinates (and cell) are FP64, and returned neighbor results (edge set on the represented FP64 inputs, plus requested vectors and distances) have FP64 accuracy. Internal operations can be arbitrary (emulation, mixed precision, or Tensor Core screens are allowed) as long as proven bounds and exact predicates preserve the guarantee.
- Memory residency modes (API):
  - Host mode: inputs and returned neighbor results reside in host memory.
  - GPU-resident mode: inputs and returned neighbor results reside in CUDA device memory, with no H2D or D2H coordinate or result transfers.
- MPI distributed ownership:
  - When input points are distributed across MPI ranks, neighbor results are returned to the rank that supplied each source point (for example, if points 1, 2, 3 are provided on rank 1 and points 4, 5, 6 on rank 2, neighbors of points 1, 2, 3 are returned on rank 1 and neighbors of points 4, 5, 6 on rank 2).
- Must-have features, on every backend unless noted:
  - general triclinic cells, including skewed and non-reduced bases;
  - 1P, 2P, and 3P partial periodicity on any combination of cell axes, plus nonperiodic point clouds;
  - FP32 and FP64 precision modes;
  - CPU-only builds that need no CUDA toolkit;
  - CUDA, and multi-GPU execution through the MPI adapter.
- pymatgen and SciPy cKDTree are independent verification references for tests, benchmarks, and examples. Production code in `src/`, `csrc/`, and `include/` must not depend on them. Keep them out of the runtime dependencies.

## Workflow

- Read relevant code and tests before editing; keep changes focused and preserve user work.
- The main agent owns integration and validation. Delegate bounded work when useful; concurrent writers use separate worktrees. Subagents do not launch other agents.
- When changing neighbor search, compare full keys against the references and check for duplicates.
- No backward compatibility is required. Change APIs and defaults deliberately, and update callers, tests, and docs in the same change.
- Floating outputs (vectors, distances) and intermediate arithmetic need not be bitwise reproducible, and operation order may change. The returned edge set must not change.
- Run affected checks and report exact commands with passed, failed, blocked, or not run outcomes. Missing hardware evidence is not a passing result. A single-GPU run does not qualify a multi-GPU path.
- Do not push, deploy, or delete data without explicit user authorization.
- Do not hash fixtures, code, or resources unless requested. Code is the documentation: keep only `README.md`, `AGENTS.md`, and `PLAN.md` as markdown docs; do not add other documentation files.
- Work from the current tree; do not search git history.

## Environment and checks

- Use uv and the project `.venv`; `.python-version` selects Python 3.12 for development. The Python bindings require Python 3.12+.
- If sandboxed home caches are read-only, set `UV_CACHE_DIR` and `PRE_COMMIT_HOME` to writable temporary directories; keep `.venv` in the project.
- CPU setup: `uv sync --locked`. Use `uv add --group <group>` or `uv remove --group <group>` for dependencies and include the resulting `uv.lock` changes.
- Install commit hooks after syncing: `uv run --locked --no-sync pre-commit install`.
- Check before handoff: `uv lock --check`, `uv run --locked --no-sync pre-commit run --all-files`, `bash scripts/check_static_analysis.sh`, and `uv run --locked --no-sync pytest -q -m "not cuda"`.
- For new untracked files, also run hooks with `pre-commit run --files <paths>` through uv. Ruff covers Python formatting, linting, and imports; `clang-format` and `clang-tidy` (with Clang Static Analyzer) cover C++/CUDA formatting and static analysis.
- CUDA Python setup: `uv sync --locked --reinstall-package tonari -Ccmake.define.TONARI_BUILD_CUDA=ON`. Reinstall after switching backends or toolkits. CUDA builds require CUDA 13+.
- Native CUDA tests use the `cuda` CMake preset; MPI and multi-GPU tests use `cpu-mpi` or `cuda-mpi`.
- Dependency groups: `test` holds pymatgen and includes `examples`, which holds SciPy. Both are in the default development environment.

## CUDA execution

- Run every CUDA/GPU process outside the sandbox using the execution tool's approved unsandboxed mode. This includes device probes, CUDA builds, tests, benchmarks, and profilers.
- Request the required execution escalation before launching a CUDA process; do not bypass sandbox or network controls. Do not conclude that a GPU is unavailable from a sandboxed probe.
- If approved unsandboxed execution or required hardware is unavailable, report the CUDA check as blocked. Keep CPU validation separate.

## Runtime files

Put build and test temporary files in `.artifacts/`. Do not commit these files into git.
