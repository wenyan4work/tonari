# Certified geometry and coverage

Parent tasks: **T03, T04, T05**. Completion owners: T03: P2.1, T04: P2.2, T05: P2.3.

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

## P2.1 — Fixture system

- **ID and ownership:** P2.1; parent T03; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Cover B01–B14 primitive/conventional seeds, every PBC mask, reproducible rotations/shears/representatives, dtype-frozen inputs and immutable minimized failures. Record realized radius ratios 1/2, 1, 5/4, 5/2 against longest active edge; exact equality only when representable. Kill fixed-shell, cutoff-clamp and nearest-image mutations.

- **Allowed files and write permission:** `tests/support/lattice_fixtures.py`, `tests/fixtures/geometry/`, `tests/geometry/test_fixtures.py`, `tests/geometry/test_mutations.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p2-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T01, T02. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Cover B01–B14 primitive/conventional seeds, every PBC mask, reproducible rotations/shears/representatives, dtype-frozen inputs and immutable minimized failures. Record realized radius ratios 1/2, 1, 5/4, 5/2 against longest active edge; exact equality only when representable. Kill fixed-shell, cutoff-clamp and nearest-image mutations. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/geometry/test_fixtures.py tests/geometry/test_mutations.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P2.2 — Certified geometry

- **ID and ownership:** P2.2; parent T04; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Prove complete active-subspace bounds for rank 0–3 without requiring a full inverse. Certify stable solve/residual enclosures with outward arithmetic, preserve exact original-basis maps, and check image ranges, int32 public shifts and int64 allocation products. Escalate precision or report named certification/resource errors.

- **Allowed files and write permission:** `csrc/core/geometry_bounds.h`, `csrc/core/geometry_bounds.cpp`, `tests/geometry/test_bounds.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p2-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00, T02. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Prove complete active-subspace bounds for rank 0–3 without requiring a full inverse. Certify stable solve/residual enclosures with outward arithmetic, preserve exact original-basis maps, and check image ranges, int32 public shifts and int64 allocation products. Escalate precision or report named certification/resource errors. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/geometry/test_bounds.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P2.3 — Robust predicate

- **ID and ownership:** P2.3; parent T05; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Implement outward filter for q minus cutoff squared and terminating exact resolution for ambiguity/equality, overflow and underflow. Equality rejects; production uses neither Python nor pymatgen. Share resolved decisions between count/fill and preserve authoritative represented inputs.

- **Allowed files and write permission:** `csrc/core/distance_predicate.h`, `csrc/core/distance_predicate.cpp`, `tests/geometry/test_predicate.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p2-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00, T02. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Implement outward filter for q minus cutoff squared and terminating exact resolution for ambiguity/equality, overflow and underflow. Equality rejects; production uses neither Python nor pymatgen. Share resolved decisions between count/fill and preserve authoritative represented inputs. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/geometry/test_predicate.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T03 source criteria

Design sections: 6, 13, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-010.

- Cover B01-B14, all eight PBC masks, exact primitive/conventional mappings and representative variants.
- Save lossless dtype-specific fixtures and transformation provenance.
- Exercise metamorphic mappings with represented-input rounding and partial-PBC subgroup safeguards.
- Demonstrate tests kill missing-image, wrong-sign, duplicate and strict-boundary mutations.
- Implement PIMG-001 through PIMG-007 and PIMG-010 with full/half/self variants; cover every Bravais seed at ratios 1/2,1,5/4,5/2 to its longest active edge, and kill fixed-shell and cutoff-clamp mutations under Section 13.4.

### T04 source criteria

Design sections: 3, 4, 3.6, 4.5, 6.6. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-010.

- Implement stable right-inverse construction with certified enclosures and high-precision fallback.
- Prove image-range completeness for active ranks 0-3 and preserve original-basis maps.
- Check wrap, shift, range-product and byte-size overflow before allocation.
- Use explicit resource/certification errors, not silently reduced image sets.
- Certify unbounded-by-fixed-shell image intervals for cutoffs below/equal/above cell edges; pass skew shift (-7,1,0), multi-repeat wire, cross-face shift -3 and cutoff-change invalidation fixtures without edge-length-only heuristics.

### T05 source criteria

Design sections: 3.4, 4.3, 11, 3.6, 6.6, 13.4. Required regressions: PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-009.

- Implement outward filtering plus terminating exact/adaptive comparison for ambiguity/equality.
- Account for cutoff squaring, FMA, cancellation, underflow and overflow.
- Validate interval containment against the independent exact oracle.
- Preserve separate native behavior; record exact-fallback counts and synchronization.
- Preserve strict represented-input cutoff decisions at distant-image shells and account for actual large image shifts in error bounds; verify PIMG-007 predecessor/equality/successor counts and no clamp to a cell dimension.

## Master gate and dependency waves

Independently review completeness/filter proofs and compare with the exact oracle. Require PIMG-001–007, applicable PIMG-010 resource cases, and mutation kills. Fixture work awaits both references; geometry/predicate may start as soon as T02 and T00 pass.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
