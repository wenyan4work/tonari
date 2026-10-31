# Local and replicated execution

Parent tasks: **T07, T10**. Completion owners: T07: P4.1, T10: P4.3.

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

## P4.1 — Local API integration

- **ID and ownership:** P4.1; parent T07; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Add precision="native"|"robust" to NumPy, Torch CPU and CUDA, preserving native default, repeated quantity tuple order, dtypes, source-only sorted behavior, pair policy and local gradients. Shared binding/header edits need master-owned interface patches.

- **Allowed files and write permission:** `src/tonari/api.py`, `src/tonari/_numpy_frontend.py`, `src/tonari/_torch_frontend.py`, `csrc/core/neighbors_cpu.cpp`, `csrc/numpy/`, `csrc/torch/bindings*.cpp`, `tests/test_precision_api.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p4-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T03, T06. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Add precision="native"|"robust" to NumPy, Torch CPU and CUDA, preserving native default, repeated quantity tuple order, dtypes, source-only sorted behavior, pair policy and local gradients. Shared binding/header edits need master-owned interface patches. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/test_precision_api.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P4.2 — Acceptance harness

- **ID and ownership:** P4.2; parent T07; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Independently compare sorted full key arrays and reject duplicates before comparison; report missing/extra keys, shifts and output tolerances. Exercise forced brute_force, forced cell_list and auto with actual path diagnostics, FP32/FP64, all backends/options, N=255,256,257 and above measured crossover. Provide shard-union helpers for T10/T12.

- **Allowed files and write permission:** `tests/geometry/test_backend_acceptance.py`, `tests/support/expansion_assertions.py`, `tests/distributed/test_shard_union.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p4-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T03, T06. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Independently compare sorted full key arrays and reject duplicates before comparison; report missing/extra keys, shifts and output tolerances. Exercise forced brute_force, forced cell_list and auto with actual path diagnostics, FP32/FP64, all backends/options, N=255,256,257 and above measured crossover. Provide shard-union helpers for T10/T12. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/geometry/test_backend_acceptance.py tests/distributed/test_shard_union.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P4.3 — Replicated execution

- **ID and ownership:** P4.3; parent T10; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Integrate sharded sources and replicated targets through runtime/subset kernels. Preserve global IDs, deterministic merged ordering, CSR zero-neighbor rows and empty ranks. Explicit gather preflights destination memory. Topology prototypes must error on differentiable D/d until T13. Label replication as correctness/throughput, never aggregate-memory capacity.

- **Allowed files and write permission:** `src/tonari/distributed/replicated.py`, `tests/distributed/test_replicated.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p4-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T06, T07, T09. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Integrate sharded sources and replicated targets through runtime/subset kernels. Preserve global IDs, deterministic merged ordering, CSR zero-neighbor rows and empty ranks. Explicit gather preflights destination memory. Topology prototypes must error on differentiable D/d until T13. Label replication as correctness/throughput, never aggregate-memory capacity. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_replicated.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T07 source criteria

Design sections: 3, 7, 10, 13, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-010.

- Add precision=native|robust with native remaining default.
- Match robust canonical keys across supported NumPy/Torch CPU/CUDA brute/cell/auto paths.
- Pass all pair/quantity/shape validation, local autograd and nondefault-stream tests.
- Report supported limits and meet ratified native-regression gates.
- Qualify both geometry conditions on NumPy/Torch CPU/CUDA, FP32/FP64, brute_force/cell_list/auto and all pair options; auto fallback does not qualify explicit cell_list, and bounded above-edge fixtures must succeed with adequate budgets.

### T10 source criteria

Design sections: 8.1, 8.4, 9, 10, 6.6, 13.4. Required regressions: PIMG-001, PIMG-003, PIMG-005, PIMG-006, PIMG-008.

- Match single-device robust graphs for 1,2,3,4 ranks with global-ID half ownership.
- Test multiple self-images, unwrapped representatives and arbitrary PBC.
- Publish sharded output and optional deterministic gather.
- Label replicated input-memory scaling and reject unsupported differentiable geometry in prototypes.
- Replicated-source-shard unions must pass PIMG-008, retaining all 80 cubic or 298 two-atom full edges as applicable, including empty ranks and radii greater than every cell edge.

## Master gate and dependency waves

P4.1 and P4.2 may develop together in isolated worktrees; master closes T07 only after both pass. Then dispatch P4.3. Require full-key parity and real forced-path execution, native regressions, local gradients, and replicated PIMG-008 on 1–4 ranks.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
