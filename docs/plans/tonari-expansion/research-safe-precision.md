# Optional research: safe precision acceleration

Parent tasks: **T14, T15**. Completion owners: T14: R.1, T15: R.3.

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

## R.1 — Scalar screening

- **ID and ownership:** R.1; parent T14; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Derive conservative FP32/FP16 bounds including actual shift magnitudes, conversion/FMA/underflow behavior and local coordinates. Screens may add candidates but cannot reject true robust edges; final robust predicate remains authoritative. Measure complete-search costs and report keep/drop.

- **Allowed files and write permission:** `src/tonari/experimental/scalar.py`, `csrc/experimental/scalar/`, `docs/experiments/scalar.md`, `tests/precision/test_scalar.py (implementation owner R.2`, `coordinate through master)`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-r-1` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T07. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Derive conservative FP32/FP16 bounds including actual shift magnitudes, conversion/FMA/underflow behavior and local coordinates. Screens may add candidates but cannot reject true robust edges; final robust predicate remains authoritative. Measure complete-search costs and report keep/drop. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/precision/test_scalar.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## R.2 — Experiment harness

- **ID and ownership:** R.2; parent T14; exact custom role `worker`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Provide exact interval-containment tests, complete robust-key comparisons, quantization-boundary cases, actual-screen/fallback diagnostics and reproducible full-search benchmarks. R.3/R.4 reuse this accepted harness; extending shared tests is serialized through the master.

- **Allowed files and write permission:** `tests/precision/ (exclusive test writer R.2; R.3/R.4 request serialized harness extensions via master)`, `benchmarks/precision.py`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-r-2` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T07; final acceptance after R.1. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Provide exact interval-containment tests, complete robust-key comparisons, quantization-boundary cases, actual-screen/fallback diagnostics and reproducible full-search benchmarks. R.3/R.4 reuse this accepted harness; extending shared tests is serialized through the master. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/precision
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## R.3 — Integer Tensor Core screening

- **ID and ownership:** R.3; parent T15; exact custom role `architect`. Parent completion owner; collect all sibling evidence for master acceptance.

- **Goal and scope:** Evaluate local quantization and bounded integer accumulation without overflow/saturation assumptions; include packing/refinement/communication/output costs. Use conservative screen plus robust predicate; deliver proof, hardware evidence and keep/drop report.

- **Allowed files and write permission:** `csrc/experimental/integer_tensor/`, `docs/experiments/integer-tensor.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-r-3` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T14. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Evaluate local quantization and bounded integer accumulation without overflow/saturation assumptions; include packing/refinement/communication/output costs. Use conservative screen plus robust predicate; deliver proof, hardware evidence and keep/drop report. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/precision/test_integer_tensor.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## R.4 — Floating Tensor Core certification

- **ID and ownership:** R.4; parent T15; exact custom role `architect`. Own this packet; return evidence to the parent completion owner via master.

- **Goal and scope:** Audit instruction/architecture-specific precision, rounding and subnormal guarantees before correctness-affecting rejection. If guarantees are insufficient, advisory-only or no-go is valid; empirical agreement alone cannot certify safety. Include end-to-end keep/drop evidence.

- **Allowed files and write permission:** `csrc/experimental/floating_tensor/`, `docs/experiments/floating-tensor.md`. Write only assigned files in the isolated checkout; excluded: unrelated implementation, shared lockfiles and changes to the technical specification. Test-only shared ownership annotations reserve writing to the named owner.

- **Working directory and baseline:** `/tmp/tonari-expansion-r-4` or master-assigned equivalent, with the baseline and integrated prerequisite revisions recorded before dispatch.

- **Dependencies and frozen interfaces:** T14. Use T00 contracts for inputs, geometry/predicate decisions, source/target images, result/CSR, lifecycle, epochs, streams and backward participation as applicable. Intra-packet “integrate/final execution after” dependencies allow isolated development only; acceptance waits for those components.

- **Acceptance and proof obligations:** Audit instruction/architecture-specific precision, rounding and subnormal guarantees before correctness-affecting rejection. If guarantees are insufficient, advisory-only or no-go is valid; empirical agreement alone cannot certify safety. Include end-to-end keep/drop evidence. Provide the relevant inclusion, integer-range, identity, stream-lifetime or gradient argument from design section 16.2; an unsupported claim does not pass.

- **Verification:** Execute the following proposed command contract; apply the hardware and fixture protocol above. Expected outcome: all required cases collected and passed, no missing/extra/duplicate keys or unjustified cutoff restriction. Documentation/proof audits also require a written independent review; tests alone do not establish proofs.

```bash
uv run --no-sync pytest -q tests/precision/test_floating_tensor.py
```

- **Return evidence:** Changed files/patch, exact check outcomes, diagnostic and proof records, accepted prerequisite revisions and remaining blockers, following the return contract above.

## Companion acceptance checklist

The [reviewed companion](../../../tonari-work-items.json) supplies the following parent-level criteria. The named completion owner assigns evidence to the packets above and returns every criterion to the master; none may be lost in decomposition. Full-screen PIMG-009 checks are conditional on enabled research, not a backward dependency for T05 or a mandatory production experiment. Early runtime/halo PIMG-008 checks use synthetic image payloads/exact schedules; full assembled mode checks remain T10/T12.

### T14 source criteria

Design sections: 11, 12.4, 14, 3.6, 6.6, 13.4. Required regressions: PIMG-009, PIMG-010.

- Implement FP32 and local-FP16 candidate screens with full error propagation.
- Retain authoritative coordinates and certify every possible rejection stage.
- Match robust topology exactly; measure candidate inflation, fallbacks and complete-search cost.
- Produce keep/drop report and explicit robust/error fallback policy.
- Run PIMG-009 with actual enabled scalar screen execution on distant-image and above-longest-edge cases; use actual |S| in error propagation and enlarge every pruning stage without clipping to an edge or first image shell.

### T15 source criteria

Design sections: 12, 14, 3.6, 6.6, 13.4. Required regressions: PIMG-009, PIMG-010.

- Test bin-local/tile-local integer dot products with quantization and no-overflow proof.
- Require instruction/architecture-specific enclosure before floating MMA affects candidate rejection.
- Include packing/padding/refinement/output in timings; prohibit global dense N^2 replacement for sparse cell searches.
- Publish evidence-based promotion or no-go result; do not force production adoption.
- Each selectable safe Tensor Core backend must pass PIMG-009 on distant-image/large-cutoff inputs with actual-screen execution evidence, certified actual-shift error bounds and no tile/image-range truncation; a documented no-go remains acceptable.

## Master gate and dependency waves

T14 closes after scalar and harness evidence; T15 closes after both Tensor Core reports. Require PIMG-009 and exact robust key parity for every advertised screen, actual screen execution on distant-image and above-longest-edge cases, and predeclared performance gates. Evidence-backed no-go is valid and never blocks production.

The master reviews all packet changes, reconciles shared interfaces and serially integrates them, then reruns affected commands. Gate status is **not run** until evidence exists. Record failures and blocked hardware explicitly; do not mark expansion tasks complete during this documentation conversion.
