# Independent references and runtime foundation

Parent tasks: **T01, T02, T09**. Completion owners: T01: P1.1, T02: P1.2, T09: P1.3.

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

## P1.1 — External reference adapter

- **ID and ownership:** P1.1; parent T01; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Pin and source-audit the installed pymatgen build and tolerance arithmetic. Query conservative candidates, normalize target shifts, apply independent strict/self/half filtering, preserve original batch IDs, and test inactive-row completion. Record unsupported adapter cases for exact adjudication without weakening production support.

- **Allowed files and write permission:** `tests/support/pymatgen_reference.py`, `tests/reference/test_pymatgen.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p1-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Pin and source-audit the installed pymatgen build and tolerance arithmetic. Query conservative candidates, normalize target shifts, apply independent strict/self/half filtering, preserve original batch IDs, and test inactive-row completion. Record unsupported adapter cases for exact adjudication without weakening production support. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/reference/test_pymatgen.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P1.2 — Exact reference

- **ID and ownership:** P1.2; parent T02; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Enumerate rational active-subspace bounds using a rational right inverse and L1 norm bound, without wrapping or production geometry imports. Compare exact represented FP32/FP64 values and binary64 cutoff, excluding equality. Explicit oracle resource guards never shrink ranges.

- **Allowed files and write permission:** `tests/support/exact_reference.py`, `tests/reference/test_exact.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p1-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Enumerate rational active-subspace bounds using a rational right inverse and L1 norm bound, without wrapping or production geometry imports. Compare exact represented FP32/FP64 values and binary64 cutoff, excluding equality. Explicit oracle resource guards never shrink ranges. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/reference/test_exact.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P1.3 — Distributed runtime

- **ID and ownership:** P1.3; parent T09; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Implement optional lazy module, borrowed caller groups, collective validation, checked sizes/exchange, deterministic peer order, empty messages, independent workspaces, buffer lifetime and caller-stream completion. Closing does not destroy the caller group; failures use consistent diagnostics and timeout/abort semantics.

- **Allowed files and write permission:** `src/tonari/distributed/runtime.py`, `csrc/distributed/transport/`, `tests/distributed/test_runtime.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p1-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T00. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Implement optional lazy module, borrowed caller groups, collective validation, checked sizes/exchange, deterministic peer order, empty messages, independent workspaces, buffer lifetime and caller-stream completion. Closing does not destroy the caller group; failures use consistent diagnostics and timeout/abort semantics. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_runtime.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T01 source criteria

Design sections: 5, 5.3, 6.6. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007.

- Pin actual package, extension, dependency versions and hashes; inspect tolerance arithmetic.
- Normalize image signs, original representatives, strict cutoff, and self/half policy.
- Pass analytic tests including coincident distinct atoms and singular inactive-cell completion.
- Document adapter limitations instead of deleting unsupported Tonari cases.
- Run PIMG-001 through PIMG-007 through the pymatgen adapter; retain far shifts and above-edge cutoff requests, and adjudicate genuine adapter limitations with the exact oracle rather than deleting cases.

### T02 source criteria

Design sections: 4.1, 4.2, 5.3, 4.5, 6.6. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007.

- Use unwrapped original inputs, exact rational right inverse, L1 column bound and exact q-cutoff^2 comparison.
- Do not import production geometry, wrapping, or predicate helpers.
- Pass exact-boundary, multiple-image, all-active-rank and mutation tests.
- Fail explicitly on oracle resource exhaustion.
- Independently enumerate geometry-derived ranges and verify the analytic PIMG counts, including 80 cubic neighbors (54 outside the adjacent shell), 76 anisotropic neighbors, 298 two-atom edges, and wire shifts up to magnitude 32; no fixed-shell oracle.

### T09 source criteria

Design sections: 8.2, 8.4, 8.7, 9, 6.6, 13.4. Required regressions: PIMG-008, PIMG-010.

- Accept caller-owned process group and explicit selected device; no implicit global initialization.
- Validate replicated metadata, epochs and unique global IDs in scalable form.
- Implement checked size/payload exchange, zero-count handling, ordering, events and lifetime rules.
- Pass empty-rank, nondefault-stream, concurrent-plan and collective-error/timeout tests.
- Transport count/payload protocols must handle many image records of one atom to one peer, with complete image identities and checked budgets; reject atom-ID-only/per-peer deduplication via PIMG-008 and PIMG-010.

## Master gate and dependency waves

Independently review oracle code and analytic PIMG-001–007 self-tests. Verify runtime subgroup use, validation, empty messages and cleanup. CPU results cannot close outstanding CUDA execution.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
