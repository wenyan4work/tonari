# Baseline and contract freeze

Parent tasks: **T00**. Completion owners: T00: P0.3.

## Authority and execution contract

**Status: planned.** This is an implementation handoff, not evidence of execution. The [technical specification](../../../tonari-expansion-design.md) remains authoritative; read its relevant sections and sections 3, 6.6, 13.4, 15–16 before work. The [roadmap](README.md) records the unchanged parent task graph. Phase numbers organize packets, not mandatory barriers.

The master owns dispatch, frozen shared interfaces, dependency/lockfile integration, review and final acceptance. Each packet owner prepares its evidence; only the master closes tasks. Subagents do not orchestrate agents, integrate into the target branch, push or deploy. Use exact custom roles `junior`, `worker`, `architect`. Concurrent writers get separate worktrees; master integrates shared files serially. Do not edit AGENTS.md, alter defaults or weaken the specification. New production dependencies require packaging/licensing/CPU-only review; reference dependencies remain development-only.

Before dispatch, the master assigns an absolute worktree path, accepted baseline commit and contract artifact revisions in a Markdown dispatch record. Default path convention is `/tmp/tonari-expansion-<packet-id>`; worktree creation requires normal repository write authorization. Every packet starts from audited commit `803aec8a89ce7269f0b80f66ddfc4f408a99d88a` plus master-integrated prerequisites, never an arbitrary moving branch. Read repository instructions and relevant code/test commands before editing. Resolve open contract questions before execution; new evidence that invalidates a contract is a blocker for master review.

All listed new paths and expansion test commands below are **proposed**, not existing facilities. Write permission is limited to the packet's listed paths in its assigned checkout; dependency/lockfiles, public shared headers/types and shared fixture schemas belong to the master. Submit needed shared changes as a separate patch for serial integration; request master approval before expanding scope. Existing files in a scope retain user changes. Test module names are a proposed handoff contract to implement, not claims that tests already exist.

Preserve native defaults and historical boundary behavior subject to explicit compatibility decisions; robust topology uses exact represented inputs and a strict cutoff. Preserve unrestricted periodic images/cutoffs, original-basis int32 shifts, checked int64 counts/IDs, CPU-only imports and local gradients. Compare complete sorted `(b,i,j,Sx,Sy,Sz)` arrays (global IDs for distributed single-structure keys), independently reject duplicates, and report missing/extra edges. Counts, sets, hashes and distance histograms alone cannot qualify correctness. Do not loosen tolerances, rewrite an oracle to fit an implementation, or use blanket skips/xfails to close a gate.

## Verification protocol

Run commands at the assigned checkout root after the approved environment is prepared. Existing baseline facilities are `BUILD_CUDA=0 uv sync --locked --group dev`, `uv run --no-sync pytest -q -m "not cuda"`, and, on a CUDA build, `uv run --no-sync pytest -q`. Adding pinned reference dependencies requires the master to update the lockfile first. Proposed commands must collect nonzero tests; missing files, skipped required hardware, unavailable dependencies or uncollected fixtures remain blocked/not run, never passed.

For each relevant PIMG case record requirement IDs, fixture hash, radius, active edge lengths, PBC, maximum required shift, expected/observed key counts, outside-first-shell count, actual algorithm/screen, dtype, precision and rank count. Test full/half and self policies and displacement reconstruction. Use predeclared floating-output tolerances independently from exact topology decisions. Hardware: CPU for reference/unit checks; CUDA GPU for kernel checks; one process/device and caller-owned NCCL group on 1,2,3,4 GPUs for distributed qualification (8 when available). Use nondefault streams and empty ranks where relevant. Hardware absence leaves that execution outstanding.

Every return includes changed paths or patch, baseline/integrated revision, exact commands, **passed, failed, blocked, or not run** status per check, fixture hashes, diagnostic/proof artifacts, limitations and blockers. No commits are requested. A parent T-task closes only when all its packets and its gate pass after master diff review and affected checks are rerun on the integrated revision. Prerequisite T-IDs mean that complete parent gate, not merely a compiled component.

## P0.1 — Baseline inventory

- **ID and ownership:** P0.1; parent T00; exact custom role `junior`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Record audited and actual commits, build/test commands, dependency versions, API observations and available CPU/GPU topology. Inventory existing tests without claiming unexecuted results. Ratify workload/noise protocol and proposed performance thresholds with the master.

- **Allowed files and write permission:** `docs/expansion-evidence/baseline.md`, `runs/expansion-baseline/` (generated benchmark evidence only). Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p0-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** None. Use the existing design contracts while producing the T00 freeze; this packet does not depend on a completed T00. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Record audited and actual commits, build/test commands, dependency versions, API observations and available CPU/GPU topology. Inventory existing tests without claiming unexecuted results. Ratify workload/noise protocol and proposed performance thresholds with the master. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following existing commands; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
git rev-parse HEAD
BUILD_CUDA=0 uv sync --locked --group dev
uv run --no-sync pytest -q -m "not cuda"
```

Also run the existing preconfigured benchmark entry points using the workloads and commands in `docs/benchmark.md`; the master records hardware-valid CPU affinity and output paths before dispatch. For CUDA, the existing command is `CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m benchmarks.run_cuda_batch_scaling --batch-sizes 8 16 32 64 128 256 512 1024 --batches 16 --repeats 7 --warmup 2 --seed 20260914 --output runs/expansion-baseline/cuda.json`. Archive reproducible baseline results; unavailable data/hardware or missing transfer-inclusive facilities remain blocked and are returned to the master for protocol resolution. Junior runs existing automation only, with no benchmark implementation assigned.

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P0.2 — Numerical compatibility

- **ID and ownership:** P0.2; parent T00; exact custom role `architect`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Characterize FP32/FP64 native cutoff evaluation across available backends; freeze regression inputs and hashes. Explain represented-input robust semantics and explicitly identify proposed native correctness fixes for compatibility review. Missing hardware evidence remains blocked.

- **Allowed files and write permission:** `docs/expansion-evidence/native-compatibility.md`, `tests/fixtures/native/`, `tests/test_native_compatibility.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p0-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** P0.1. Use the existing design contracts while producing the T00 freeze; this packet does not depend on a completed T00. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Characterize FP32/FP64 native cutoff evaluation across available backends; freeze regression inputs and hashes. Explain represented-input robust semantics and explicitly identify proposed native correctness fixes for compatibility review. Missing hardware evidence remains blocked. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/test_native_compatibility.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P0.3 — Interface contracts

- **ID and ownership:** P0.3; parent T00; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Freeze geometry/predicate boundaries; primary sources versus explicit target-image layouts; IDs, original coordinates, wraps and ownership; result/CSR schema; checked resource errors; lifecycle, epochs, stream completion and collective backward participation. Reconcile overlapping numerical/API decisions before dependent dispatch.

- **Allowed files and write permission:** `docs/expansion-evidence/contracts.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p0-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** P0.1, P0.2. Use the existing design contracts while producing the T00 freeze; this packet does not depend on a completed T00. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Freeze geometry/predicate boundaries; primary sources versus explicit target-image layouts; IDs, original coordinates, wraps and ownership; result/CSR schema; checked resource errors; lifecycle, epochs, stream completion and collective backward participation. Reconcile overlapping numerical/API decisions before dependent dispatch. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following existing commands; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/test_api.py tests/test_validation.py tests/test_pair_options.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T00 source criteria

Design sections: 2, 3, 14, 1.2, 3.6. Required regressions: PIMG-001, PIMG-005, PIMG-007.

- Record audited and implementation-base commits, builds, dependencies, hardware, and full existing test results.
- Characterize native cutoff/cutoff-square rounding and CPU/CUDA differences without assuming bitwise equality.
- Ratify robust semantics, distributed scope, error policy, and performance-noise thresholds.
- Produce reproducible baseline benchmark data and a dependency lock strategy.
- Ratify GEO-ALL-IMAGES and GEO-UNRESTRICTED-CUTOFF explicitly; no 26-neighbor-cell restriction, cutoff-to-edge precondition or radius clamp, with only actual checked resource/numerical errors allowed.

## Master gate and dependency waves

Review and reconcile all baseline and contract artifacts; master freezes interfaces and compatibility decisions. Unresolved evidence blocks acceptance; no implementation proceeds on an invented passing baseline.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
