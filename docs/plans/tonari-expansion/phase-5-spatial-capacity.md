# Spatial execution and capacity

Parent tasks: **T12**. Completion owners: T12: P5.4.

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

## P5.1 — Migration

- **ID and ownership:** P5.1; parent T12; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Redistribute positions and stable identities, return reversible input-shard mappings, track ownership epochs and reject stale layouts. Motion and cell/PBC/cutoff/partition changes invalidate the appropriate metadata; pointer identity never proves unchanged contents.

- **Allowed files and write permission:** `src/tonari/distributed/migration.py`, `tests/distributed/test_migration.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p5-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T10, T11. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Redistribute positions and stable identities, return reversible input-shard mappings, track ownership epochs and reject stale layouts. Motion and cell/PBC/cutoff/partition changes invalidate the appropriate metadata; pointer identity never proves unchanged contents. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_migration.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P5.2 — Halo transport

- **ID and ownership:** P5.2; parent T12; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Exchange checked image payloads using frozen schedules; retain distinct shifts of each atom and peer. Specify count/payload order, zero-length behavior and production/send/receive/consumer lifetimes. Kill atom-only and one-image-per-peer deduplication mutations.

- **Allowed files and write permission:** `src/tonari/distributed/halo_exchange.py`, `tests/distributed/test_halo_exchange.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p5-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T10, T11. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Exchange checked image payloads using frozen schedules; retain distinct shifts of each atom and peer. Specify count/payload order, zero-length behavior and production/send/receive/consumer lifetimes. Kill atom-only and one-image-per-peer deduplication mutations. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_halo_exchange.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P5.3 — Capacity qualification harness

- **ID and ownership:** P5.3; parent T12; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Implement owned/ghost/edge/bin/workspace/transport high-water accounting, adversarial shard comparisons and an already-sharded workload exceeding one GPU’s usable memory. Small cases require full keys; large cases supplement with counts/hashes, complete sampled neighborhoods and ownership invariants. Harness development may precede spatial assembly; capacity evidence may not.

- **Allowed files and write permission:** `tests/distributed/test_capacity.py`, `benchmarks/distributed_spatial.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p5-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T10, T11. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Implement owned/ghost/edge/bin/workspace/transport high-water accounting, adversarial shard comparisons and an already-sharded workload exceeding one GPU’s usable memory. Small cases require full keys; large cases supplement with counts/hashes, complete sampled neighborhoods and ownership invariants. Harness development may precede spatial assembly; capacity evidence may not. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_capacity.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P5.4 — Spatial assembly

- **ID and ownership:** P5.4; parent T12; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Integrate migration, complete halos and subset search after component checks pass. Wait on receive completion before consuming ghosts, preserve source-sharded output and explicit gather, and inspect for unconditional global position/image/output all-gathers. Use the completed capacity harness for actual qualification.

- **Allowed files and write permission:** `src/tonari/distributed/spatial.py`, `tests/distributed/test_spatial.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p5-4` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** P5.1, P5.2, P5.3. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Integrate migration, complete halos and subset search after component checks pass. Wait on receive completion before consuming ghosts, preserve source-sharded output and explicit gather, and inspect for unconditional global position/image/output all-gathers. Use the completed capacity harness for actual qualification. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_spatial.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T12 source criteria

Design sections: 8, 9, 13.2, 14, 6.6, 13.4. Required regressions: PIMG-008, PIMG-010.

- Implement migration, image-aware ghosts, communication completion and local source-only emission.
- Pass full/half shard-union equality for all mandatory distributed adversarial cases.
- Use no unconditional global position/target/output all-gather in the spatial search.
- Demonstrate sharded input/output exceeding one GPU capacity; report halo, imbalance and memory categories.
- Pass PIMG-008 on 1,2,3,4 ranks with actual spatial halos and multiple images per atom/peer; PIMG-010 must produce complete retry/streaming results or collective-consistent resource errors, never truncated graphs or edge-ratio rejections.

## Master gate and dependency waves

First wave: migration, halo transport and harness against frozen interfaces. Second wave: assembly. Close T12 only after PIMG-008 on 1,2,3,4 ranks, thin domains/repeated images, PIMG-010 and actual over-single-GPU-capacity evidence. A harness or replicated run alone is insufficient.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
