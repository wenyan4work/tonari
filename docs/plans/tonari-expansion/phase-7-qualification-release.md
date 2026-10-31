# Qualification and release documentation

Parent tasks: **T16, T17**. Completion owners: T16: P7.2, T17: P7.4.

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

## P7.1 — Numerical audit

- **ID and ownership:** P7.1; parent T16; exact custom role `architect`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Independently review range/filter/halo proofs, reference independence, original-basis mapping, strictness, count/fill and coverage of every production requirement. Archive minimized failures and fixture hashes; oracle changes require separate review.

- **Allowed files and write permission:** `docs/expansion-evidence/numerical-audit.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p7-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T03, T07, T08, T12, T13. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Independently review range/filter/halo proofs, reference independence, original-basis mapping, strictness, count/fill and coverage of every production requirement. Archive minimized failures and fixture hashes; oracle changes require separate review. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/reference tests/geometry
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P7.2 — Runtime and packaging qualification

- **ID and ownership:** P7.2; parent T16; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Qualify CPU-only wheels/imports, CUDA, nondefault streams, concurrent plans/groups, allocator reuse, collective errors, process failure/timeouts and gradients. CI edits are an isolated proposal integrated serially by master. No missing GPU run may become passing evidence.

- **Allowed files and write permission:** `scripts/qualify_expansion_sanitizers.sh`, `tests/distributed/test_release_runtime.py`, `docs/expansion-evidence/runtime.md`, `.github/workflows/ci.yml`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p7-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T03, T07, T08, T12, T13. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Qualify CPU-only wheels/imports, CUDA, nondefault streams, concurrent plans/groups, allocator reuse, collective errors, process failure/timeouts and gradients. CI edits are an isolated proposal integrated serially by master. No missing GPU run may become passing evidence. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
for ranks in 1 2 3 4; do
  uv run --no-sync torchrun --standalone --nproc-per-node="$ranks" -m pytest -q tests/distributed/test_release_runtime.py || exit 1
done
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P7.3 — Performance qualification

- **ID and ownership:** P7.3; parent T16; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Measure complete API plus device costs, strong/weak scaling, memory categories, halo overhead and exact fallback frequency. Use warmups, synchronized boundaries, repetitions, variability and max-rank completion; report hardware/software/commit, transfer-inclusive and resident timings and high-halo failures. Apply T00-ratified thresholds from design section 14.3.

- **Allowed files and write permission:** `benchmarks/expansion_qualification.py`, `docs/expansion-evidence/performance.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p7-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T03, T07, T08, T12, T13. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Measure complete API plus device costs, strong/weak scaling, memory categories, halo overhead and exact fallback frequency. Use warmups, synchronized boundaries, repetitions, variability and max-rank completion; report hardware/software/commit, transfer-inclusive and resident timings and high-halo failures. Apply T00-ratified thresholds from design section 14.3. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync python benchmarks/expansion_qualification.py --protocol docs/expansion-evidence/baseline.md
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## P7.4 — Release documentation

- **ID and ownership:** P7.4; parent T17; exact custom role `worker`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** After integrated qualification passes, document APIs, native/robust migration, batch versus replicated versus spatial capabilities, supported hardware, limitations, errors/streams/gradients, and reproducible evidence. Write release-ready documentation only; publishing, deployment and remote pushes are excluded.

- **Allowed files and write permission:** `docs/distributed.md`, `docs/precision.md`, `docs/expansion-evidence/release.md`, `README.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-p7-4` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T16. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** After integrated qualification passes, document APIs, native/robust migration, batch versus replicated versus spatial capabilities, supported hardware, limitations, errors/streams/gradients, and reproducible evidence. Write release-ready documentation only; publishing, deployment and remote pushes are excluded. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following existing commands; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
npx --yes prettier@3.8.3 --check --prose-wrap never '**/*.md'
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T16 source criteria

Design sections: 13, 14, 16, 1.2, 3.6, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-008, PIMG-009, PIMG-010.

- Run required CPU, single-GPU, multi-GPU, gradient, sanitizer/runtime and capacity gates.
- Treat missing hardware jobs as unfulfilled gates, not passing skips.
- Archive exact-key comparison results, minimized failures, proof reviews and performance uncertainty.
- Qualify each optional precision backend separately before making it selectable.
- Archive passing GEO-ALL-IMAGES and GEO-UNRESTRICTED-CUTOFF evidence under Section 13.4: PIMG-001 through PIMG-010 as applicable, exact keys, mutation kills, forced paths, Bravais radius coverage, and required rank/architecture jobs.

### T17 source criteria

Design sections: 1, 3, 8, 9, 10, 12, 14, 16, 1.2, 3.6, 6.6, 13.4. Required regressions: PIMG-001, PIMG-002, PIMG-003, PIMG-004, PIMG-005, PIMG-006, PIMG-007, PIMG-008, PIMG-009, PIMG-010.

- Document local versus distributed identities, precision contracts, resource limits, stream and gradient semantics.
- Publish distinct independent-batch, replicated and spatial capability/performance tables.
- Ship stable production path without requiring experimental Tensor Core success.
- Link completed experimental reports when available and record all remaining experimental limitations.
- State prominently that the search is not limited to the unit cell plus 26 neighbors and that the cutoff may equal/exceed any or all cell edges; publish both geometry-condition qualification results separately from genuine resource limits.

## Additional runtime gate commands

Run existing `BUILD_CUDA=0 uv sync --locked --group dev` and `uv run --no-sync pytest -q tests/packaging` in a CPU-only build; rebuild separately with CUDA and run the packet commands and `uv run --no-sync pytest -q tests/backends/test_cuda_runtime.py tests/distributed/test_gradients.py`. Implement and run proposed `bash scripts/qualify_expansion_sanitizers.sh` using the frozen T00 compiler/toolchain and sanitizer flags; the script must build instrumented native code and run the affected CPU/CUDA safety cases, failing on sanitizer errors. Run multi-rank gradients with `uv run --no-sync torchrun --standalone --nproc-per-node=4 -m pytest -q tests/distributed/test_gradients.py`, plus the Phase 6 1/2/3-rank sweep. Archive exact flags and commands. Missing sanitizer configuration is blocked until the T00 protocol is ratified, not presumed passing.

## Master gate and dependency waves

Three independent qualification reviews feed T16; master reconciles requirement evidence and reruns affected checks on the integrated revision. T17 starts only after T16. Missing hardware blocks its corresponding qualification. Research remains separately gated.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
