# Reusable search and distribution primitives

Parent tasks: **T06, T08, T11**. Completion owners: T06: P3.1, T08: P3.2, T11: P3.3.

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

## P3.1 — Reusable search kernels

- **ID and ownership:** P3.1; parent T06; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Search source subsets against explicitly expanded target images; keep distinct atom-image identities and never re-expand those buffers. Prove bin/pruning completeness; use checked count/scan/allocation/fill with retained or shared predicate decisions and complete retry/error on capacity exhaustion.

- **Allowed files and write permission:** `csrc/core/source_subset/`, `csrc/torch/source_subset/`, `tests/geometry/test_source_subset.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p3-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T04, T05. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Search source subsets against explicitly expanded target images; keep distinct atom-image identities and never re-expand those buffers. Prove bin/pruning completeness; use checked count/scan/allocation/fill with retained or shared predicate decisions and complete retry/error on capacity exhaustion. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/geometry/test_source_subset.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P3.2 — Whole-structure batch distribution

- **ID and ownership:** P3.2; parent T08; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Shard complete structures, preserve original structure and concatenated atom identity, support empty assignments, and provide explicit optional collection with reversible mappings. Preserve each structure’s full periodic image graph and avoid cross-structure edges.

- **Allowed files and write permission:** `src/tonari/distributed/batches.py`, `tests/distributed/test_batches.py`, `benchmarks/distributed_batches.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p3-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00, T03. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Shard complete structures, preserve original structure and concatenated atom identity, support empty assignments, and provide explicit optional collection with reversible mappings. Preserve each structure’s full periodic image graph and avoid cross-structure edges. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_batches.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P3.3 — Spatial ownership and halo planning

- **ID and ownership:** P3.3; parent T11; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Prove unique half-open ownership and complete certified domain expansion for all PBC masks. Enumerate every intersecting image, including many layers and repeated images to one peer; retain original basis/provenance and deduplicate only complete atom-image keys.

- **Allowed files and write permission:** `src/tonari/distributed/partition.py`, `csrc/distributed/halo_plan/`, `tests/distributed/test_halo_plan.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p3-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T04, T09. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Prove unique half-open ownership and complete certified domain expansion for all PBC masks. Enumerate every intersecting image, including many layers and repeated images to one peer; retain original basis/provenance and deduplicate only complete atom-image keys. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_halo_plan.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T06 source criteria

Design sections: 4.4, 7, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-010.

- Search a source subset against explicitly expanded target images without reapplying PBC expansion.
- Share pair policy and robust predicate; prove conservative bin/stencil inclusion.
- Use checked count/scan/fill and identical resolved decisions between passes.
- Retain ordinary local API behavior and expose candidate/edge/workspace diagnostics.
- Forced brute-force and cell-list kernels must emit the complete distant-image/above-edge graph; allocate or stream all required target images rather than 27 image nodes, and log real kernel coverage including 255/256/257-atom variants.

### T08 source criteria

Design sections: 8.1, 8.3, 3.6, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-006, PIMG-007.

- Shard whole structures using explicit original-identity mappings and cost estimates.
- Match packed/unpacked local reference results after remapping.
- Keep results sharded by default and measure explicit gather/transfer costs.
- Document that this mode does not split one oversized structure.
- Preserve all far-image keys when batching and remapping structures whose cutoff exceeds their longest edge; scheduling cost estimates include geometry-dependent image/output work, with no per-structure edge-ratio rejection.

### T11 source criteria

Design sections: 8.4, 8.5, 8.6, 3.6, 4.5, 6.6, 13.4. Required regressions: PIMG-003, PIMG-004, PIMG-005, PIMG-008, PIMG-010.

- Construct active-subspace completion and deterministic half-open ownership with certified boundary handling.
- Prove halo completeness from coordinate dual-norm expansion.
- Enumerate arbitrary periodic image/rank layers, not a hard-coded one-neighbor layer.
- Validate against exact small fixtures including thin domains, skew bases and partial periodicity.
- Halo planning must span arbitrary required cell repeats and domain layers for cutoff >= cell edges; include skew-cell shifts outside [-1,1]^3 even for a below-edge radius, preserving distinct shifts per peer.

## Master gate and dependency waves

Verify complete search output, reversible batch identity, unique ownership and multi-layer halos against exact small cases. Explicit images must never be treated as primary atoms. Preserve each branch’s original prerequisites; do not wait for unrelated phase work.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
