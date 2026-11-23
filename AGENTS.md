# Repository instructions

## Workflow

- Read relevant code and tests before editing; keep changes focused and preserve user work.
- The main agent owns integration and validation. Delegate bounded work when useful; concurrent writers use separate worktrees. Subagents do not launch other agents.
- Preserve strict cutoff semantics, complete periodic atom-image identities, CPU-only support, and existing API defaults. Compare full keys and check duplicates when changing neighbor search.
- Run affected checks and report exact commands with passed, failed, blocked, or not run outcomes. Missing hardware evidence is not a passing result.
- Do not push, deploy, delete data, or edit this file without explicit user authorization. Do not hash fixtures, code, or resources unless requested. Keep explanations in code unless documentation is requested.

## Environment and checks

- Use uv and the project `.venv`; `.python-version` selects Python 3.12 for development. The package supports Python 3.11–3.14.
- If sandboxed home caches are read-only, set `UV_CACHE_DIR` and `PRE_COMMIT_HOME` to writable temporary directories; keep `.venv` in the project.
- CPU setup: `BUILD_CUDA=0 uv sync --locked`. Use `uv add --group <group>` or `uv remove --group <group>` for dependencies and include the resulting `uv.lock` changes.
- Install commit hooks after syncing: `uv run --locked --no-sync pre-commit install`.
- Check before handoff: `uv lock --check`, `uv run --locked --no-sync pre-commit run --all-files`, and `uv run --locked --no-sync pytest -q -m "not cuda"`.
- For new untracked files, also run hooks with `pre-commit run --files <paths>` through uv. Ruff covers Python formatting, linting, and imports; mypy checks the library and public API typing fixture.
- CUDA setup: `BUILD_CUDA=1 uv sync --locked --reinstall-package tonari`. Rebuild Tonari whenever the provider mode or PyTorch/CUDA compatibility changes. `BUILD_CUDA=0` controls Tonari's build, not which PyTorch distribution uv installs.
- Add `--group data` only for data preparation. The `examples` group contains the point-cloud reference dependency; it is included in the development environment through the test group.

## CUDA execution

- Run every CUDA/GPU process outside the sandbox using the execution tool's approved unsandboxed mode. This includes device probes, CUDA builds, tests, benchmarks, and profilers.
- Request the required execution escalation before launching a CUDA process; do not bypass sandbox or network controls. Do not conclude that a GPU is unavailable from a sandboxed probe.
- If approved unsandboxed execution or required hardware is unavailable, report the CUDA check as blocked. Keep CPU validation separate.

## Runtime files

Put build and test temporary files in `.artifacts/`. Do not commit these files into git.
