# Tonari: correctness, multi-GPU execution, and safe precision acceleration

**Document ID:** TONARI-DESIGN-001  
**Version:** 1.1 — proposed implementation contract  
**Prepared:** 2026-10-05  
**Revised:** 2026-10-05 — explicit unrestricted image-range and cutoff requirements  
**Audited repository:** `wenyan4work/tonari`  
**Audited commit:** `803aec8a89ce7269f0b80f66ddfc4f408a99d88a` (2026-09-14)  
**Companion:** `tonari-work-items.json`

## 1. Decision summary and authority

Build the expansion in this order: establish an independent correctness specification and test system; introduce a shared robust geometry/predicate layer; implement independent-batch distribution; implement source-sharded replicated execution; replace replication with spatial ownership and complete periodic halos; then evaluate precision acceleration against the same robust contract.

The production priority is **complete and unique atom-image pairs**, not approximate nearest neighbors. A speed optimization may add candidates, but MUST NOT lose a valid edge or invent a final edge. Low-precision and Tensor Core work is a separately gated experiment; a documented negative performance result is an acceptable experimental outcome.

Upon adoption, **MUST**, **MUST NOT**, and **REQUIRED** are acceptance requirements. **SHOULD** permits a documented deviation reviewed by the relevant numerical or distributed-systems owner. **MAY** describes optional work. Until adoption, this is a proposed design, not a claim of maintainer approval. The repository was inspected, but this document does not claim that Tonari was built, its tests were run, or GPU performance was measured during preparation.

The 14 Bravais types are classes, not 14 isolated cell geometries [E1]. “All cell shapes” therefore means an algorithm valid for arbitrary supported periodic bases, supported by completeness proofs, deterministic coverage of every Bravais type, and continuously sampled/adversarial representations. No finite collection of example cells alone establishes that guarantee.

### 1.1 Scope

| Required capability | Scope of this project |
|---|---|
| Correctness | NumPy CPU, Torch CPU, and Torch CUDA; existing pair options; all eight periodicity masks; arbitrary orientation and non-reduced/skew periodic bases; multiple images; batched inputs |
| Multi-GPU throughput | Independent structures distributed across GPUs, with stable original identity mappings |
| Multi-GPU capacity | One structure spatially distributed across GPUs, with sharded input and output; not merely a replicated input |
| Initial distributed platform | A single machine, one process per GPU, caller-owned PyTorch process group; NCCL transport for CUDA |
| Precision research | Conservative mixed-precision screening; local quantization; Tensor Core experiments only with an explicit correctness argument |
| Compatibility | Existing local API, default semantics, CPU-only installation, lazy imports, dtype/output conventions, and local differentiability retained |

Multi-node tuning, integration into an MD engine, distributed GNN feature propagation, approximate neighbor graphs, and a full simulation integrator are outside the initial release. The transport and identity design MUST NOT preclude a later multi-node implementation. This package remains a neighbor-search library, not an implicit owner of the application's distributed runtime.

### 1.2 Revision 1.1: mandatory periodic-image and cutoff conditions

Two requirements are explicit release blockers, not optional stress tests:

| Requirement ID | Binding condition |
|---|---|
| `GEO-ALL-IMAGES` | Search MUST NOT be limited to the reference unit cell and its 26 immediately adjacent periodic cells. Every atom-image key inside the cutoff is required, including shifts with components outside `{-1, 0, 1}` and multiple images of the same atom. |
| `GEO-UNRESTRICTED-CUTOFF` | The cutoff need not be smaller than any unit-cell edge length. Cutoffs equal to or larger than one, several, or all periodic cell edges are valid, including radii spanning many lattice repeats. No edge-length, half-box, or minimum-image cutoff constraint may be imposed. |

These requirements apply to reference adapters, candidate generation, all supported local/distributed search paths, and every enabled safe precision screen. They do not remove checked integer, certification, or memory/resource limits. The bounded fixtures in Section 6.6 MUST nevertheless succeed under adequate test budgets; neither condition is itself an acceptable reason to reject them. Section 13.4 defines mandatory execution and mutation gates, and the companion JSON links the requirements to tasks and regression IDs.

Revision 1.1 retains the 18 existing task IDs and dependency graph. It strengthens their acceptance criteria and introduces ten named periodic-range regression specifications. These tests are planned implementation work; analytic fixture counts are not a claim that Tonari or a GPU backend has been tested during this document revision.

## 2. Audited baseline and consequences

The following are source observations at the pinned commit, not proposed new behavior [R1–R9].

| Existing behavior or implementation | Consequence for this plan |
|---|---|
| `neighbor_list` supports NumPy and Torch; Torch inputs in a call share one device | Preserve the local function; add explicit distributed entry points rather than secretly spreading an ordinary call across devices |
| Cell vectors are rows; public shifts translate the target | All formulas, oracle adapters, and distributed mappings MUST use the same convention |
| The cutoff is strict; multiple periodic images and nonzero-shift self-images are retained | Minimum-image-only implementations are not equivalent |
| Half-list selection is the lexicographically smaller directed key | Preserve the existing negative-first-nonzero-shift convention for periodic self-images |
| Active periodic rows must be independent, but inactive rows and the full matrix may be singular | A full `3 x 3` inverse cannot be required for every input |
| CUDA bindings copy cell/PBC/batch metadata to the CPU, construct periodic metadata, and transfer it back | Measure and later amortize this overhead; do not assume the current path is fully GPU-resident |
| The host geometry uses a one-sided Jacobi construction with extended intermediates; GPU duals are then cast to input dtype | Reuse the intent of stable active-subspace geometry, but certify bounds and avoid low-precision wrapping in robust modes |
| CUDA brute force uses count/write passes; the cell-list implementation uses Cartesian bins, explicit images, and linked image nodes | Retain a simple baseline; add a reusable source-subset/target-image kernel before distributed work |
| CUDA cell-list execution may reject/fall back for unwrapped representatives or excessive grids | These are existing performance limitations, not justification to silently miss pairs |
| The current reference repeats wrapping and dual-norm image enumeration in Torch | Retain it for regression, but add externally implemented and genuinely independent oracles |
| Local pair indices are int64; returned shifts are int32; several current CUDA node/schedule bounds are narrower | Preserve public types and make every narrowing/limit explicit; use int64 global identities and counts |

The current code's 27-neighbor **Cartesian-bin** stencil is not itself evidence of an incorrect triclinic algorithm. With explicit images and appropriate bin width, that stencil is geometrically legitimate. It must not be confused with examining only 27 **periodic images**, which is insufficient for general small or skew cells.

Current resource checks include a `2^24` aggregate image-shift budget and implementation-specific int32 node/wrap/schedule restrictions [R4, R5]. Preserve documented legacy behavior until a reviewed change replaces it. The expanded implementation MUST report the actual limiting resource rather than presenting a resource limit as a physical restriction on cell shape.

## 3. Normative mathematical contract

### 3.1 Inputs and supported domain

Let the cell matrix be

\[
H=\begin{bmatrix}a_1\\a_2\\a_3\end{bmatrix}\in\mathbb R^{3\times3},
\]

where each row is a Cartesian lattice vector. An atom has a Cartesian row position \(r_i\). The cutoff \(r_c\) is finite and strictly positive, in the same length units as positions and cell vectors.

Let \(P\subseteq\{1,2,3\}\) be the periodic axes and \(A=H[P,:]\in\mathbb R^{k\times3}\), where \(k=|P|\). For every nonempty structure, \(A\) MUST have row rank \(k\). When \(k=0\), there is no periodic rank requirement. Inactive cell rows may be zero, dependent, or otherwise arbitrary finite vectors; they do not generate images. Empty structures retain the existing validation behavior.

Valid mathematical inputs can require impractically many images or output edges. The implementation MUST either return a complete result or fail explicitly with a checked geometry-certification, integer-range, memory, or resource error. It MUST NOT truncate a range, cap per-atom degree silently, drop distant images, or quietly return an approximate graph. A configurable budget is a computational limit, not part of the physical cutoff.

### 3.2 Edge identity and displacement

For integer row shift \(S\in\mathbb Z^3\), with \(S_a=0\) on inactive axes,

\[
D_{ijS}=r_j-r_i+SH,\qquad q_{ijS}=D_{ijS}D_{ijS}^{T}.
\]

The full directed list contains each key

\[
(b,i,j,S_x,S_y,S_z)
\]

exactly once when \(q_{ijS}<r_c^2\), except that the zero-shift self-pair \((i,i,0)\) is controlled exclusively by `include_self`. Atom indices are original concatenated indices for the local API and stable global IDs for the separate distributed API. Edges MUST NOT cross structure boundaries.

Distinct atoms with coincident coordinates are ordinary neighbors. A nonzero-shift self-image is also an ordinary neighbor. Multiple images of the same atom MUST remain distinct even when distances are equal. Neighbor identity MUST NOT be keyed only by `(i,j)` or by distance.

The reversal map is

\[
\mathcal R(i,j,S)=(j,i,-S).
\]

A half-list keeps the lexicographically smaller of a key and its reversal. Equivalently, keep `i < j`; for `i == j`, keep the shift whose first nonzero component is negative. Zero-shift self-pairs remain governed by `include_self`. The ordinary full-list reversal symmetry and half/full reconstruction are REQUIRED tests.

### 3.3 Coordinate wrapping is internal, not a change of user identity

Suppose an internal representation uses

\[
\bar r_i=r_i-w_iH,\qquad w_i\in\mathbb Z^3.
\]

An internal target image \(n\) produces the public shift

\[
\boxed{S=n+w_i-w_j.}
\]

All returned shifts MUST refer to the user's original cell basis and original Cartesian representatives. Internal basis reduction or repartitioning MUST preserve an exact integer map back to that convention. Original coordinates and wrapping counters MUST remain available; repeatedly wrapping and reconstructing from reduced-precision coordinates is prohibited in robust modes.

### 3.4 Precision and compatibility are separate contracts

Add one keyword to the existing local API:

```python
neighbor_list(..., precision="native")  # allowed: "native", "robust"
```

`native` remains the initial default and preserves the historical input-dtype numerical pathway. This does not imply that native FP32 and FP64 make identical decisions at the cutoff, or that all legacy CPU/CUDA evaluation orders are bitwise identical. Phase T00 MUST characterize existing boundary behavior; discovered disagreements become named regression cases, not hidden assumptions. Fixes affecting legacy identities require an explicit compatibility decision.

`robust` defines topology by exact comparison of the real numbers represented by the supplied FP32/FP64 arrays and the binary64 Python cutoff. It uses a fast certified floating-point filter, followed by an exact/adaptive predicate only when necessary. Equality is excluded. This is exactness relative to the represented input, not recovery of information lost before the call.

The distributed API initially targets `robust` semantics. Its comparison baseline is a single-device `precision="robust"` call, not the historical native FP32 graph. Experimental safe screening also targets robust semantics and MUST produce the identical key set.

Returned `D` and `d` retain the input floating dtype and the current local differentiability contract. Robust **topology** does not promise correctly rounded output vectors, bitwise cross-device floating outputs, or a differentiable neighbor identity. A rounded output distance can equal the cutoff even when the exact represented-input predicate is strictly inside. Document this distinction.

### 3.5 Ordering, overflow, and errors

The existing `sorted=True` continues to mean source grouping only. Do not upgrade it silently to a costly full lexicographic sort. The distributed API adds `deterministic=True` for full ordering by `(global_i,global_j,Sx,Sy,Sz)` within a shard, with an explicitly defined globally merged order when gathering.

Counts, row offsets, byte-size calculations, global IDs, and intermediate shift arithmetic MUST use checked int64 or wider host arithmetic. Public `S` remains int32; any required out-of-range shift MUST cause an error before a partial result becomes visible. Local compact indices MAY be int32 after a checked bound. Never cast a large integer shift to low precision without accounting for the resulting error.

For fatal distributed validation errors, all participating ranks MUST receive a consistent failure rather than some entering collectives while others raise locally. Backend failures and process loss need timeout/abort handling; do not promise transparent recovery of a broken communicator.

### 3.6 Unrestricted periodic image range and cutoff

**`GEO-ALL-IMAGES`:** The search domain is the entire periodic translation subgroup permitted by PBC, restricted by the distance predicate—not a hard-coded shell of neighboring unit cells. In particular,

\[
S\in\mathbb Z^3,\qquad S_a=0\text{ on inactive axes},
\]

is NOT replaced by `S in {-1, 0, 1}^3`. Nor may a larger fixed shell such as `[-2, 2]^3` replace the geometry-derived bounds. Search implementations MAY tile, reduce, or stream the image range, but MUST enumerate every needed image and return shifts in the original user basis. Correctness concerns atom-image keys, not the number of distinct target atom IDs.

**`GEO-UNRESTRICTED-CUTOFF`:** There is no requirement that

\[
r_c<\min_{\alpha\in P}\|a_\alpha\|_2,
\]

or that the cutoff be below half a cell edge, a face spacing, or half the shortest nonzero periodic translation. `r_c` may equal or exceed the longest periodic edge and span many repeats. For rank-zero PBC there is no periodic-edge restriction at all; inactive cell rows never constrain the radius.

The implementation MUST NOT clamp or normalize the physical cutoff to a cell dimension, silently switch to a minimum-image-only graph, or deduplicate distinct periodic images into one edge. If the physical graph exceeds an actual resource budget, report the checked resource and estimated demand; do not disguise the failure as an invalid cutoff-to-cell ratio. A requested `cell_list` is not allowed to fail solely because either requirement applies. Genuine separately documented limitations, such as an uncertifiable input or exhausted budget, retain the explicit-error policy of Section 3.1.

These are geometry requirements shared by `native` and `robust`; the separate cutoff-rounding rules in Section 3.4 remain unchanged. Ordinary margin-separated multi-image fixtures MUST pass both modes. Exact represented-input boundary decisions remain the robust-mode requirement. Safe precision and distributed paths MUST preserve the same complete robust image graph.

## 4. Completeness proofs and robust geometry

### 4.1 A finite, complete image range for any active periodic basis

For \(k>0\), choose any right inverse \(B\in\mathbb R^{3\times k}\) such that \(AB=I_k\). One mathematical choice is

\[
B=A^T(AA^T)^{-1}.
\]

This identity is not a recommendation to form a floating-point Gram inverse: production code MUST use a stable QR/SVD-like construction and certify the needed enclosures.

For a pair, write \(\delta=r_j-r_i\), \(z=\delta B\), and let \(n\in\mathbb Z^k\) be its active shift. If \(\|\delta+nA\|_2<R\), then

\[
(\delta+nA)B=z+n,
\]

and Cauchy–Schwarz gives

\[
|z_a+n_a|<R\|B_{:,a}\|_2.
\]

Therefore every valid image lies within

\[
\boxed{\left\lceil-z_a-R\|B_{:,a}\|_2\right\rceil
\le n_a\le
\left\lfloor-z_a+R\|B_{:,a}\|_2\right\rfloor.}
\]

The closed integer range deliberately admits boundary candidates; the final strict predicate removes them. This proof applies to one-, two-, and three-dimensional periodicity and does not require an orthogonal or reduced basis, a positive determinant, or a minimum-image cutoff.

With certified \(z_a\in[z_a^-,z_a^+]\), an upper bound \(b_a^+\ge\|B_{:,a}\|_2\), and upward-bounded \(R^+\), use outward arithmetic to obtain

\[
\left\lceil-z_a^+-R^+b_a^+\right\rceil
\le n_a\le
\left\lfloor-z_a^-+R^+b_a^+\right\rfloor.
\]

An extra outward integer margin is permitted. An inward-rounded bound is not. Applying `nextafter` to an unverified approximate inverse does not certify it.

### 4.2 Independent exact enumeration for small tests

The exact oracle MUST NOT wrap coordinates or import Tonari's geometry helpers. Convert represented floats to exact rational values, form the small right inverse using rational arithmetic, and replace the Euclidean column norm by its rational upper bound

\[
\|B_{:,a}\|_2\le\|B_{:,a}\|_1.
\]

The image intervals are then entirely rational, with exact integer floor/ceiling. Enumerate their Cartesian product and compare \(D\cdot D-r_c^2\) exactly. Using the Gram expression in **exact rational arithmetic** here is acceptable; it avoids the floating-point conditioning problem. For \(k=0\), test only shift zero.

The oracle is intentionally slow and independent. Default exact fixtures SHOULD contain 1–32 atoms with controlled image counts. Its resource guard MUST report that an oracle case is too expensive rather than silently reducing the range. Python `Fraction` is sufficient for the initial test implementation; optimized production predicates MUST NOT depend on Python or pymatgen.

### 4.3 Robust production metadata and predicates

Implement a shared geometry object containing the original cell, active axes, certified dual enclosures, wrapping information, optional reduced basis and integer transforms, image bounds, and resource estimates. Keep authoritative geometry at FP64 or higher precision even for FP32 inputs. FP32 values promoted to FP64 remain the same represented inputs.

A stable approximate inverse alone is insufficient for a proof. Certify a small linear solve or bound the residual and inverse correction. For example, with an approximate right inverse \(\widetilde B\), certify that \(A\widetilde B=I+E\) has an invertible correction, and enclose \(\widetilde B(I+E)^{-1}\). Failure to certify triggers a higher-precision construction or a named geometry-certification failure, never a smaller search range.

The final predicate evaluates an outward interval for \(q-r_c^2\). If the interval is entirely negative, accept; if its lower endpoint is nonnegative, reject; otherwise resolve using adaptive expansion or exact exponent/integer arithmetic. A CPU exact-resolution queue is allowed in the first robust implementation provided synchronization, transfers, and frequency are reported. A device implementation may replace it later without changing the contract. An exact equality MUST terminate as a rejection, not loop forever while increasing precision. Adaptive arithmetic is an established design pattern, but existing orientation predicates are not drop-in distance predicates [E6].

Overflow, underflow, cancellation from large representatives, fused operations, and subnormal behavior MUST be included in the interval derivation. Use exponent scaling or wider arithmetic where required; FP64 alone is not a universal exact predicate [E5]. Count and fill passes MUST use the same resolved decisions or precisely the same certified routine and immutable inputs.

### 4.4 Broad-phase completeness

Every pruning step needs an inclusion proof: periodic image bounds, wrapping, bin assignment, bin stencils, bounding-volume rejection, halo membership, low-precision screens, and task scheduling. A final exact predicate cannot recover a candidate lost earlier.

The first robust implementation SHOULD use conservative high-precision Cartesian bins and an explicitly generated target-image list. Bin uncertainty MUST be represented by interval-expanded query ranges or neighboring-bin coverage. A 27-bin stencil is allowed only when the effective cubic bin width is at least the certified query reach and the assignment error is covered. Smaller bins require a larger proved stencil. Sparse occupied-bin tables are preferred when dense grids would scale with vacuum volume rather than atom count.

Basis reduction MAY reduce image enumeration overhead, but is not required for correctness. It MUST use an exact unimodular mapping, operate only within the periodic subgroup, and map results back to the original basis before canonical half-list selection.

### 4.5 Why neither 26 neighbors nor edge lengths bound the image search

The bounds in Section 4.1 depend on the active dual vectors and the actual query reach `R`; their derivation assumes neither `|S_a| <= 1` nor `R < ||H[a,:]||`. They MUST be recomputed or invalidated when the cutoff increases. Where applicable, `R` includes a skin or certified screening allowance as well as the physical cutoff; none of these expansions may be clipped to a cell edge.

For a fully periodic invertible cell, let `B = H^{-1}`. The spacing between opposite fractional-coordinate planes normal to dual column `B[:,a]` is

\[
h_a=\frac{1}{\|B_{:,a}\|_2},\qquad R\|B_{:,a}\|_2=R/h_a.
\]

A skew cell can have a small `h_a` despite long cell edges. Thus an image-range estimate based only on `ceil(R / ||H[a,:]||)` is not generally complete. The pair-dependent offset `z` in Section 4.1 also matters; atoms near opposite faces can require a larger shift than a source-centered self-image calculation suggests.

For example, the valid full-periodic cell

\[
H=\begin{pmatrix}4&0&0\\28&1/4&0\\0&0&4\end{pmatrix}
\]

has a short translation

\[
(-7,1,0)H=(0,1/4,0).
\]

With one atom at the origin and `r_c = 3/8`, exactly the two shifts `(-7,1,0)` and `(7,-1,0)` are neighbors. The cutoff is smaller than every cell edge, yet both neighbors lie outside the immediately adjacent image shell in the supplied basis. This proves that an edge-length check cannot justify a 27-image assumption even in the small-cutoff regime.

Conversely, for `H = I`, one atom, full PBC, and `r_c = 5/2`, the complete full list has 80 nonzero shifts. Only 26 are in `{-1,0,1}^3`; the other 54 are required too. Section 6.6 makes both examples mandatory regressions. A 27-**bin** Cartesian stencil can still be valid under Section 4.4: all relevant periodic target images must already be represented, and bin width/query uncertainty must justify that stencil.

## 5. Pymatgen reference integration

### 5.1 Three complementary references

| Reference | Role | Not an acceptable use |
|---|---|---|
| Pymatgen, pinned version/build | Primary external end-to-end comparison on the main fixture corpus | Treating default tolerance and self-exclusion as identical to Tonari |
| Existing Torch reference | Legacy regression, dtype-path comparisons, small existing fixtures | Calling it fully independent of Tonari's image enumeration |
| Exact rational oracle | Cutoff boundaries, difficult representatives, adversarial small cells, oracle disagreement | Running an uncontrolled quadratic image enumeration on performance-scale systems |

Pymatgen documents `get_neighbor_list(r, numerical_tol=1e-8, exclude_self=True)` and returns center indices, target indices, image offsets, and distances. Its tolerance and near-self treatment differ from a bare strict-cutoff identity test [E2]. The adapter MUST remove these semantic differences explicitly.

### 5.2 Required adapter procedure

1. Freeze the test input **after casting** to the dtype passed to Tonari. Promote those exact represented values to FP64 for the external call; do not compare an FP32 kernel against a different, unrounded FP64 structure.
2. Pin pymatgen, its compiled extension/build hash, NumPy, Python, and fixture-generation dependencies in a lockfile. The documentation inspected here identifies itself as 2026.9.23; the actual installed reference version and behavior MUST be verified in T00/T01, not inferred from the documentation label.
3. Prefer pymatgen's Cartesian point-search interface when available in the pinned version, avoiding a Cartesian-to-fractional-to-Cartesian round trip. Also exercise `Structure.get_neighbor_list` on conventional fixtures to cover the user-facing integration. Audit the exact installed signatures and tolerance arithmetic before writing the adapter.
4. Request a conservative padded radius and retain self candidates (`exclude_self=False` for the structure interface). The padding rule and any squared-distance versus distance tolerance MUST be source-audited and microtested. A generic `1e-8` is not a universal error bound.
5. Normalize target-image shifts to Tonari's original cell and representative convention. Verify the sign with analytic one-atom periodic examples and the wrapping formula in Section 3.3. Do not infer shifts by rounding a potentially ill-conditioned inverse from returned distances.
6. Recompute displacement from the frozen original coordinates and normalized integer shift. Apply Tonari's requested strict predicate, self policy, and half policy independently. Restore original batch indices.
7. Compare complete canonical key arrays, check duplicates independently, then compare vectors and distances with a documented floating-output tolerance. Do not use an unordered set as the sole test: it hides duplicate output.

For a singular full cell with independent active rows, complete the inactive directions to an invertible reference cell without changing active vectors or Cartesian positions. Keep those added directions nonperiodic. Test that changing this completion does not change the result. If the pinned pymatgen interface cannot represent a case faithfully, record an explicit adapter limitation and adjudicate with the exact oracle. Such a case still belongs to Tonari's correctness suite; it is not discarded.

Padded pymatgen queries are a practical external reference, not an independent proof for arbitrarily ill-conditioned geometry. Oracle disagreements MUST be minimized, stored, and decided from the explicit contract/exact oracle. Never widen the final physical cutoff or increase a comparison tolerance simply to make a mismatch pass.

### 5.3 Oracle self-tests

The pymatgen adapter and exact oracle MUST run `PIMG-001` through `PIMG-007` in Section 6.6. Neither adapter may pre-expand only 26 neighboring cells, cap shifts to a fixed shell, or discard a query because the cutoff equals/exceeds a cell edge. Any genuine external-reference limitation is recorded and adjudicated by the exact oracle without weakening Tonari's contract.

Before comparing Tonari, require analytic tests for one isolated atom; one periodic atom with known shell multiplicities; coincident distinct atoms; a pair exactly at the cutoff; a pair on either adjacent representable side; multiple self-images; an unwrapped atom; and each partial-periodicity rank. Mutation tests MUST detect a reversed shift, a missing image, an extra duplicate, a `<` changed to `<=`, an incorrect half sign, and accidental removal of all `i == j` edges.

## 6. Bravais and geometry coverage

### 6.1 Mandatory 14-type seed catalog

Use standard conventional metrics and explicit centering translations. The 14-type classification and its conventional symbols follow IUCr terminology [E1]. Here `aP` means triclinic primitive, `mC` and `oC` denote one conventional base-centered setting, and `hR` denotes rhombohedral. Equivalent A/B-centered settings are additional representations, not additional Bravais types.

| ID | Type | Conventional metric constraints | Required representations |
|---|---|---|---|
| B01 | aP: triclinic primitive | General positive-definite metric | Acute and obtuse examples; reduced and heavily sheared bases |
| B02 | mP: monoclinic primitive | Unique-b setting: alpha = gamma = 90 degrees; beta differs from 90 degrees | Unique-a, unique-b, unique-c settings; acute/obtuse non-right angle |
| B03 | mC: monoclinic base-centered | Same metric family as mP, with C centering | Conventional and primitive; equivalent centering settings |
| B04 | oP: orthorhombic primitive | All angles 90 degrees; distinct a, b, c | Axis permutations and anisotropic examples |
| B05 | oC: orthorhombic base-centered | Orthorhombic metric plus base centering | C/A/B conventional settings and primitive |
| B06 | oI: orthorhombic body-centered | Orthorhombic metric plus I centering | Conventional and primitive |
| B07 | oF: orthorhombic face-centered | Orthorhombic metric plus F centering | Conventional and primitive |
| B08 | tP: tetragonal primitive | a = b, c differs; all angles 90 degrees | c/a below and above one; transition neighborhoods |
| B09 | tI: tetragonal body-centered | Tetragonal metric plus I centering | Conventional and primitive; cubic-limit neighborhoods |
| B10 | hP: hexagonal primitive | a = b; alpha = beta = 90 degrees; gamma = 120 degrees | Standard and equivalent signed/permuted bases; multiple c/a ratios |
| B11 | hR: rhombohedral | Primitive: equal lengths, equal angles; 0 < alpha < 120 degrees | Rhombohedral primitive and R-centered hexagonal; obverse/reverse settings |
| B12 | cP: cubic primitive | a = b = c; all angles 90 degrees | Standard, rotated, reflected, and sheared bases |
| B13 | cI: cubic body-centered | Cubic metric plus I centering | Conventional and primitive |
| B14 | cF: cubic face-centered | Cubic metric plus F centering | Conventional and primitive |

For hR, avoid accidentally selecting higher-symmetry special angles in the generic seed; include those angles separately as intentional limits. Hexagonal close-packed structures add a two-site motif to a hexagonal lattice; they are useful material fixtures, not a fifteenth Bravais type.

A generic metric generator may construct

\[
G=\begin{pmatrix}
a^2&ab\cos\gamma&ac\cos\beta\\
ab\cos\gamma&b^2&bc\cos\alpha\\
ac\cos\beta&bc\cos\alpha&c^2
\end{pmatrix},\qquad HH^T=G.
\]

Check positive definiteness before taking a Cholesky factor. Independently sampling three angles without this check can generate an impossible cell. For generic stress geometry, sample positive singular values and orthogonal factors directly instead. A geometry fixture's label identifies its seed family; arbitrary strains or partial periodicity need not preserve that three-dimensional Bravais classification.

### 6.2 Centering translations and primitive transformations

Include `(0,0,0)` in every centering set. Additional conventional fractional positions are:

| Centering | Additional translations |
|---|---|
| P | None |
| C | `(1/2,1/2,0)` |
| I | `(1/2,1/2,1/2)` |
| F | `(0,1/2,1/2)`, `(1/2,0,1/2)`, `(1/2,1/2,0)` |
| R, hexagonal obverse | `(2/3,1/3,1/3)`, `(1/3,2/3,2/3)` |

With row-vector cells, the following choices define `H_primitive = T @ H_conventional`:

```text
P: T = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
C: T = [[1/2, 1/2, 0], [-1/2, 1/2, 0], [0, 0, 1]]
I: T = [[-1/2, 1/2, 1/2], [1/2, -1/2, 1/2], [1/2, 1/2, -1/2]]
F: T = [[0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]]
R: T = [[2/3, 1/3, 1/3], [-1/3, 1/3, 1/3], [-1/3, -2/3, 1/3]]
```

Their determinants are respectively `1`, `1/2`, `1/2`, `1/4`, and `1/3`. These transformations MUST be tested using exact rational matrices and physical point-set mappings. Do not change the cell and leave an incompatible motif untouched. For arbitrary motifs, construct equivalent primitive/conventional structures using explicit image/site provenance rather than guessing a site correspondence. Symmetry detection is a diagnostic for unperturbed catalog seeds, not the ground truth for a randomly decorated or strained crystal.

### 6.3 Required geometry and position variants

| Axis of variation | Required examples and purpose |
|---|---|
| Periodicity | All eight Boolean masks; rank-0 molecule, rank-1 wire, rank-2 slab, rank-3 bulk |
| Basis representation | Signed permutations, arbitrary rotations, determinant of either sign, unimodular integer shears, reduced/non-reduced forms |
| Cell size and anisotropy | Log-spaced length scales; aspect ratios 1, 10, 100, and 10,000 in resource-controlled cases; physically thin cells |
| Conditioning | Well-conditioned, moderately skew, highly skew, near dependent; record singular values and condition estimates; exact rank-deficient failures |
| Cutoff versus geometry | Below/equal/above each periodic cell edge; larger than the longest edge; below/above face spacings and analytic shells; image shifts beyond ±1, ±2, and many repeats; mandatory Section 6.6 regressions |
| Atom representatives | In-cell, on faces/edges/corners, immediately adjacent representable values, negative fractional coordinates, individual integer translations up to checked wrap limits |
| Position distribution | Uniform, clustered, voids, two dense clusters, surface layers, chains, coincident atoms, near-coincident distinct atoms, heterogeneous motifs |
| Nonperiodic directions | Zero and dependent inactive cell rows; enormous vacuum; arbitrary finite inactive rows; changes to inactive rows must not create images |
| Batch composition | Empty structures between nonempty ones, mixed periodicity, mixed geometry/size, repeated structures, one large structure mixed with many small ones |
| Limits and errors | Nonfinite input, nonpositive cutoff, malformed batch pointers, duplicate distributed IDs, overflow, exhausted image/output/workspace budgets |

Use fixed sample bins for condition estimates, for example below `10^2`, `10^2–10^6`, and adversarial higher-conditioning cases. These are test strata, not hard mathematical support cutoffs. Separate a genuinely dense lattice requiring many physical neighbors from a poor basis of an otherwise ordinary lattice. The latter should motivate basis reduction; the former has inherently large output.

The deterministic atom-count set MUST include `0, 1, 2, 31, 32, 33, 127, 128, 255, 256, 257`, plus representative larger systems. This exercises empty/small inputs, warp boundaries, and the current CUDA algorithm crossover without making those thresholds permanent public behavior.

### 6.4 Metamorphic relations

These tests verify relationships between physically equivalent inputs, rather than only comparing two implementations.

| Transformation | Required expected relation |
|---|---|
| Atom permutation | Remap IDs, then recanonicalize half edges; full physical graph unchanged |
| Common Cartesian translation | Same keys and displacements, subject to represented-input rounding rules |
| Orthogonal rotation/reflection | Displacements rotate; distances and physical graph remain invariant |
| Positive uniform scaling | Scale positions, cell, and cutoff together; keys unchanged |
| Individual periodic translation `r_i' = r_i + m_i H` | `S' = S + m_i - m_j` for the corresponding edge |
| Unimodular basis change `H' = U H` with positions unchanged | `S' = S U^{-1}`; verify exact integer maps |
| Supercell of index m | Map primitive site/image provenance to supercell site/image provenance; full edge count multiplies by m for equivalent fully periodic material |
| Batch packing/unpacking | Concatenated single-structure results equal a batched call after offset remapping |
| Full/half conversion | The union of half edges and their reversals equals the full graph; zero self counted once |
| GPU count/rank permutation | Shard union is unchanged; ownership and local storage may change |
| Internal algorithm/screening | Robust brute force, cell lists, distributed modes, and safe screens have identical canonical keys |

Arbitrary floating-point rotations/translations can change represented coordinates near a cutoff. Use exactly representable transformations, such as safe powers-of-two scaling and signed permutations, for unconditional key equality. For general transforms, certify a margin from the cutoff or compare each transformed input to its own exact oracle. Do not blame rounding for an unexplained mismatch.

For partial PBC, only a basis transformation preserving the periodic translation subgroup is an equivalence. Applying an arbitrary 3D unimodular matrix and keeping the old Boolean mask is generally not equivalent. Likewise, primitive/conventional cells with the same three Boolean flags need not describe equivalent partially periodic systems. They remain separate correctness cases unless an explicit subgroup mapping is supplied.

### 6.5 Fixture format and reproducibility

Every generated case MUST carry a stable ID, seed, generator version, seed Bravais type, transformation provenance, original and cast dtype, PBC, cutoff, options, resource estimates, and oracle/version information. Store arrays losslessly as binary arrays plus checksums or hexadecimal floating representations. Decimal JSON output must not silently round away an adversarial boundary.

Freeze a small licensed real-material corpus locally, including representative existing Matbench cases, crystals with multi-atom motifs, slabs, wires, and molecular batches. Test execution MUST NOT require downloading changing external data. Synthetic coverage supplies geometry completeness; real material fixtures supply representative integration workloads.

### 6.6 Mandatory distant-image and large-cutoff regressions

`PIMG-001`–`PIMG-010` jointly qualify `GEO-ALL-IMAGES` and `GEO-UNRESTRICTED-CUTOFF`. Input cell vectors are rows. Unless a row says otherwise, positions are one atom at the origin, PBC is `(True,True,True)`, and expected counts are for `half_list=False, include_self=False`. All rational constants below are exactly representable in FP32 and FP64.

| Test ID | Input / parameterization | Required result or assertion |
|---|---|---|
| `PIMG-001` | `H = I`, `r_c = 5/2` | Exactly **80** edges and **54** keys with `max(abs(S)) > 1`. The shell counts at squared distance `1,2,3,4,5,6` are `6,12,8,6,24,24`. Include `(±2,0,0)` and signed permutations of `(2,1,1)`; exclude `(2,2,0)`. Half-list count is 40; enabling zero-shift self adds one in either mode. |
| `PIMG-002` | `H = I`, `r_c = 5/2`, all eight PBC masks | With `k` active axes, full counts for `k=0,1,2,3` are **0,4,20,80**. All inactive shift components remain zero. Half counts are `0,2,10,40`; self inclusion adds one. This exercises all placements of the periodic axes, not just one mask per rank. |
| `PIMG-003` | `H = diag(1,2,4)`, `r_c = 21/4` | The cutoff exceeds **every** cell edge. Exactly **76** full edges, 38 half edges, and maximum absolute shift components `(5,2,1)`. Include `(5,0,0)`, `(0,2,0)`, `(0,0,1)` and reversals; exclude `(0,0,2)`. Compare every key to the exact oracle. |
| `PIMG-004` | One active periodic unit vector, other rows zero; all three active-axis placements; `r_c = m + 1/2`, `m in {2,4,8,32}` | Exactly `2m` full edges: shifts `±1,...,±m` on the active axis, no others. Half count is `m`. With self, add one. A fixed `[-1,1]`, `[-2,2]`, or other unjustified finite shell fails. The `m=32` case remains only 64 output edges. |
| `PIMG-005` | `H = [[4,0,0],[28,1/4,0],[0,0,4]]`, `r_c = 3/8` | Exactly **2** full edges at shifts `(-7,1,0)` and `(7,-1,0)`; half keeps `(-7,1,0)`. The cutoff is smaller than every edge, but the valid images are far away in integer-index space. Repeat with exact signed permutations and the equivalent reduced basis; map shifts back before comparison. |
| `PIMG-006` | `H = I`, atoms at `(0,0,0)` and `(3/4,0,0)`, `r_c = 5/2` | Exactly **298** full edges, 149 half edges; 80 self-images per atom and 69 images in each cross-atom direction. Require `(i=0,j=1,S=(-3,0,0))`, whose displacement is `(-9/4,0,0)`, and its reversal. Self inclusion adds two. Repeat after individual translations `m_0=(13,-5,0)`, `m_1=(-17,7,0)`, with `S'=S+m_i-m_j`; counts are unchanged and original-basis keys match exactly. |
| `PIMG-007` | `H = I`; sweep `r_c = 1/2,1,3/2,2,5/2,7/2`; reuse a persistent plan when supported | Full counts are **0,0,18,26,80,178**. Radius equality is valid input; equality to an edge/image distance excludes only that distance shell. At `r_c=2`, `(±2,0,0)` and axis permutations are absent. At its immediate successor they appear; at its predecessor they do not. Use predecessor/successor in the tested coordinate dtype, promoted exactly to the Python cutoff, and adjudicate robust decisions with exact arithmetic. Increasing/decreasing the cutoff must invalidate cached range/halo/capacity decisions. |
| `PIMG-008` | Distribute the fixtures above, especially `PIMG-001`, `003`, `004`, `005`, and `006`, over 1, 2, 3, and 4 ranks | Replicated and spatial shard unions equal the complete robust/exact key arrays. Include empty ranks, rank permutations, noncontiguous global IDs, subdomains thinner than the cutoff, and halos spanning multiple periodic repeats. Distinct images sent to the same peer or originating from the same owner MUST survive deduplication. No edge/shift cap is introduced by partitioning or communication. |
| `PIMG-009` | Run every enabled safe scalar/integer/Tensor Core screen on `PIMG-001`–`007`; add local-quantization-boundary variants | Identical robust keys, including large original-basis shifts and cutoff-boundary cases. Error bounds cover actual image magnitudes and the full expanded search radius. A fallback is acceptable only when explicit and reported; a native low-precision rejection or clamped radius is not. Confirm the intended screen executes on at least one distant-image and one above-longest-edge fixture; fallback-only runs do not qualify that screen. |
| `PIMG-010` | Set deliberately inadequate image, target-node, output-edge, and halo-memory budgets; then rerun bounded fixtures with adequate budgets | Return either a complete streamed/retried graph or a named checked resource error, never a partial result. Under adequate budgets the ordinary bounded fixtures MUST succeed. Diagnostics identify the exhausted resource, not an allegedly invalid `cutoff >= cell_edge`. A truncated graph passing a count-only or set-only comparison is a failed test. |

For `PIMG-001`–`007`, exhaust full/half and self options and verify duplicate-free full keys, displacement/shift reconstruction, reversal, and half/full reconstruction. The table counts apply before self inclusion; add `N` zero-shift self keys when requested. Do not delete all `i == j` keys: most of these fixtures deliberately test periodic self-images. Counts are quick analytic checks; expected key arrays from the independent exact oracle remain authoritative. Roundoff-sensitive variants retain the native/robust distinction in Section 3.4. Base in-cell, margin-separated fixtures MUST pass both native and robust paths. The individually translated variant of `PIMG-006` is mandatory in robust mode; any retained, previously documented native explicit-cell-list restriction on unwrapped representatives must be recorded as native compatibility behavior, not used to waive the base distant-image or large-cutoff fixtures.

**All-Bravais coverage:** For every bounded unperturbed primitive/conventional `B01`–`B14` seed representation, include target radius ratios `r_c / L_max = 1/2, 1, 5/4, 5/2`, where `L_max` is the longest active cell edge, and include exact cutoff-equality tests using representable axis-aligned fixtures. Record ratios against each active edge and dual plane spacing. Use modest nondegenerate seeds for the mandatory above-longest-edge cases; extreme-conditioning/resource tests are a separate stratum, not an excuse to skip that category. Cover all eight PBC masks over the Bravais corpus; when no axis is periodic, use the fixture's recorded reference length only as a scale, not as a periodicity constraint. Fully cross the small `PIMG-002` mask fixture, rather than relying exclusively on a covering array. For general non-axis-aligned cells, an edge norm need not be representable as a floating-point cutoff. Record realized ratios after freezing the input dtype; a nominal ratio of one is a near-edge case, not an exact-equality assertion. Reserve equality assertions for fixtures whose represented squared edge length equals the represented cutoff squared under exact adjudication.

**No fixed-shell oracle:** The independent oracle MUST derive complete integer bounds from Section 4.2, not copy a finite shell from the table. `PIMG-004` is parameterized to expose fixed-range implementations; the proof of Section 4.1 remains required because no finite list of shift magnitudes establishes an unbounded geometry contract.

## 7. Single-device refactor before distribution

Introduce shared internal components without rewriting every existing backend at once:

```text
ValidatedInput -> PeriodicGeometry -> CandidatePlan
                                      |
                              owned/source subset
                                      |
                         explicit target-image buffer
                                      |
                       candidate generation and screening
                                      |
                       shared final edge predicate/policy
                                      |
                    count -> int64 scan -> checked allocation
                                      |
                              fill -> output mapping
```

The reusable local CUDA kernel MUST accept a source subset and explicit target images. Target-image counts and storage MUST be geometry-/budget-derived, not bounded to 26 neighboring cells, 27 images, or one image per atom. Above-edge cutoffs and the distant shifts in Section 6.6 MUST pass forced cell-list and brute-force paths with adequate budgets. Its input contract distinguishes an ordinary primary-cell atom list from an already expanded target-image list. Ghost buffers MUST NOT be passed into a normal PBC image-expanding search as though they were fresh primary atoms.

Use a structure-of-arrays or comparably coalesced representation for target identity, original position, image/wrap information, and ownership. Start with count/scan/fill for predictable memory safety. Cache per-source counts or resolved boundary decisions so count and fill agree. Growable capacity buffers may be added later, but overflow MUST trigger a complete retry or an error, never silent truncation.

Benchmark dense linked bins against sorted occupied-bin ranges or a sparse hash grid. Prefer an occupied-bin representation for sparse/slab/vacuum cases if measurements support it. This is a performance choice behind the same candidate-completeness contract. Materializing `N * all_global_images` nodes is not required: stream image tiles or generate only relevant target images when memory would be excessive.

A persistent plan MAY cache immutable cell metadata, bin workspace, and allocations. It MUST invalidate on cell, PBC, cutoff, dtype, device, partition, or relevant input changes. Tensor pointer identity is not proof that its contents are unchanged. Use immutable snapshots or explicit version/epoch ownership. Ordinary one-shot calls remain safe for caller-mutated inputs.

Neighbor-list reuse with a skin is optional follow-on work, not part of the first correctness guarantee. At fixed cell, a sufficient displacement criterion is twice the maximum certified atomic displacement below the skin; the list must be built at `cutoff + skin`. Cell deformation or image-representative changes need an additional proof or mandatory rebuild. Do not reuse a stale list merely because atom count is unchanged.

## 8. Multi-GPU architecture

### 8.1 Deliver three distinct modes

| Mode | Data placement | Main benefit | Limitation |
|---|---|---|---|
| Independent batches | Each complete structure belongs to one GPU | Throughput for many structures; minimal communication | Cannot split one oversized structure |
| Replicated targets, sharded sources | All targets on every GPU; unique owned source subset | Simple correctness baseline and possible compute speedup | Input memory is still replicated; not aggregate-memory scaling |
| Spatial domain decomposition | Each atom has one owner; only required images are ghosted | True single-structure capacity and scalable search | Halo exchange, ownership, imbalance, and geometry are more complex |

Release these as distinguishable capabilities. Merely running the existing function on two copies of a tensor is not completion of the single-structure multi-GPU requirement. The replicated mode is a valuable validation stage and optional workload choice, but MUST NOT be advertised as spatial decomposition.

### 8.2 Runtime and process model

Use one process per GPU for the initial distributed implementation and accept a caller-created process group. PyTorch documents exclusive GPU access per NCCL process; NCCL point-to-point operations require matched counts/types and compatible communication ordering [E3, E4]. The library MUST NOT initialize a process group, spawn workers, modify global CUDA settings, or select devices implicitly in the existing local API.

Each process explicitly selects its device before plan creation. Replicated metadata—cell, PBC, cutoff, semantic version, precision policy—MUST agree across ranks. Validate using a small metadata exchange or digest plus full diagnostic path. Support a communicator subgroup rather than assuming the global world group. A distributed build is collective across that group, including empty ranks.

Transport is an interface with count exchange, typed payload exchange, completion/error handling, and ownership reduction. Implement NCCL-backed transport first; keep geometry and ownership independent of the transport implementation. Do not assume NVLink, peer access between every pair, or uniform GPU memory/performance. Capability checks and benchmarks must include PCIe-only systems.

### 8.3 Independent-batch distribution

Provide explicit utilities for sharding whole structures, preserving each structure's global ID and original atom index mapping, and collecting results only on request. Applications already using one worker per GPU can simply call the unchanged local function on their local batch.

The optional batch scheduler SHOULD estimate cost from the selected algorithm, periodic-image count, atom count, and expected output density, not atom count alone. An initial greedy weighted assignment is sufficient. Record imbalance and transfers separately from kernel time. A very large single structure must be handed to the single-structure distributed plan or left as a documented batch-mode limitation, not silently split without halos.

### 8.4 Stable atom ownership

A physical atom has a unique nonnegative int64 `global_id`, an owner rank, and an owner-local slot. Global IDs need not be contiguous. They MUST be stable under migration and independent of rank number. Duplicate IDs are invalid; validation must scale without requiring all IDs on every rank.

A ghost is identified by `(global_id, internal_image_shift)` relative to the plan's documented wrapped representation. Different images of one ID are different ghosts. Duplicate communication paths to the same image are coalesced, but distinct image shifts are never collapsed. Ghost records preserve enough authoritative coordinates and integer counters to reconstruct the public shift and exact represented-input displacement.

For the full list, the rank owning source `i` emits all outgoing `(i,j,S)` edges and no other rank emits them. For half-lists, apply the global-ID canonical rule before emission. Do not use rank ordering, local slots, or arrival order as the canonical pair order.

### 8.5 Spatial coordinates and partitioning for arbitrary PBC

For full PBC, an invertible basis `T` may initially equal `H`. For partial PBC, build an invertible coordinate basis `T` by retaining the active periodic rows and completing them with independent, preferably orthogonal-complement directions. Track the permutation/mapping to original axes. This completion is an internal coordinate system; it does not add physical periodicity or alter the user cell.

Set \(u=rT^{-1}\). Wrap only the active periodic coordinates. Nonperiodic coordinate extents come from the finite atom cloud, not arbitrary inactive cell lengths. Partition the working coordinate region into disjoint half-open boxes \(\Omega_p\), with deterministic boundary ownership and an explicit rule for the final upper boundary. Certify ambiguous transformed coordinates before ownership; inconsistent rounding must not give an atom two owners or none.

Start with a rectilinear grid selected from geometry, atom distribution, and GPU count. Use the physical domain metric, not raw fractional lengths, when choosing splits. Load-balance using candidate/edge work and memory pressure; atom count alone may not represent clustered workloads. Repartition only at controlled epochs and return the migration map to the caller.

### 8.6 Complete halos: a conservative construction

Let \(C=T^{-1}\). For any source \(x\) and target image \(y\) with \(\|y-x\|_2<R\),

\[
|(y-x)C_{:,a}|\le R\|C_{:,a}\|_2.
\]

Therefore the rectangular coordinate expansion

\[
\boxed{\Omega_p^{+}=\Omega_p\oplus\prod_a[-R\|C_{:,a}\|_2,\;R\|C_{:,a}\|_2]}
\]

contains every target image required by sources in \(\Omega_p\). Use certified upper bounds and include wrapping/quantization uncertainty. Send each atom image whose transformed coordinates lie in this expanded region. Over-inclusion is safe; omission is not.

This is a bounding box for the physical Minkowski dilation, not an assertion that fractional-coordinate distance is Euclidean. A later exact metric-aware box-distance test MAY tighten it. In a skew metric, componentwise clamping of fractional coordinates is not generally the closest Cartesian point to a box.

Enumerate **all** periodic translations that intersect the expanded domain. The halo may span several domain layers, several periodic images, or every rank. A hard-coded one-layer/26-peer/27-image rule is prohibited. There is no requirement that the halo radius be smaller than a unit-cell edge or a partition width. The same physical target may need many shifts on the same destination rank; deduplicate by the complete atom-image key, not atom ID, owner rank, destination rank, or wrapped coordinates alone. `PIMG-008` explicitly checks both large-cutoff and skew-cell distant-image cases. Small domains relative to cutoff are valid but communication-heavy. Nonperiodic directions generate no periodic translations.

The proof of completeness is direct: every valid edge has exactly one source owner; its target image lies in that owner's expanded domain; therefore the target arrives or is local; the complete local candidate search and final predicate retain it. Ownership and ghost deduplication provide uniqueness. Test both properties independently.

### 8.7 Communication and execution sequence

For a build epoch, the required logical sequence is:

```text
validate collective metadata and input epochs
  -> establish/migrate unique source ownership
  -> compute image-aware send lists
  -> exchange payload sizes
  -> allocate checked receive buffers
  -> issue consistently ordered payload exchanges
  -> search certified interior sources while communication proceeds, when profitable
  -> wait for receive completion on the consuming CUDA stream
  -> search boundary sources with local + ghost targets
  -> resolve ambiguous predicates
  -> scan counts, allocate, fill, and map original IDs/shifts
  -> publish result and completion state
```

Use explicit stream/event dependencies for buffer production, communication, and consumption. Source buffers MUST remain alive until sends complete; receive buffers until consumer work completes. The implementation MUST work on nondefault caller streams. Avoid device-wide synchronization where an event or stream dependency suffices, but do not remove required synchronization to improve a benchmark.

Counts and payload ordering MUST agree across peers, including zero-length messages. Group mutually dependent send/receive operations according to the transport contract [E4]. Internal collective phases require deterministic ordering even when ranks have different local work. Add timeout tests, injected validation failures, and cancellation/error diagnostics before release.

Use the reusable source-subset/target-image kernel. Never re-expand ghosts using the ordinary PBC search. Full output and physical pair metadata stay sharded by default. Gathering is a separate operation with an explicit destination, memory preflight, and measured communication cost.

### 8.8 Memory and scaling contract

For rank p, account separately for

\[
M_p=M_{\rm owned,p}+M_{\rm ghosts,p}+M_{\rm edges,p}+M_{\rm bins,p}+M_{\rm workspace,p}+M_{\rm transport,p}.
\]

The spatial path MUST NOT contain an unconditional all-gather of all positions, all target images, or all output edges. Small replicated geometry/partition metadata is permitted. A root-input convenience helper may exist, but the core distribution interface MUST accept already sharded input so a structure larger than one GPU can be processed without first fitting on GPU 0.

Expected near-linear scaling applies only to favorable bounded-density, bounded-halo workloads. Output itself costs at least O(E), and pathological cells or huge cutoffs can make E enormous. Conservative halos can also approach replication. Report these effects explicitly and select a smaller number of active GPUs or another strategy only through a documented plan—not by changing the physical cutoff.

## 9. Public API and distributed result contract

### 9.1 Entry points

Keep the current `tonari.neighbor_list` signature and behavior, with only the additive `precision` keyword described in Section 3.4. Importing Tonari for NumPy/CPU use MUST NOT initialize CUDA or require a working distributed environment.

Introduce `tonari.distributed` as an explicit optional module. The following is the required interface shape; concrete classes are new proposed APIs, not functions available in the audited repository:

```python
from tonari.distributed import DistributedNeighborPlan

# The application has already selected the rank's CUDA device and created group.
plan = DistributedNeighborPlan(
    group=group,
    cell=cell,
    pbc=pbc,
    cutoff=cutoff,
    mode="spatial",             # "replicated" or "spatial"
    precision="robust",         # required for the initial distributed release
)

# Each rank supplies an arbitrary initial shard, not a full replicated structure.
owned = plan.distribute(local_positions, global_ids)

result = plan.build(
    owned,
    quantities="ijSD",
    half_list=False,
    include_self=False,
    sorted=False,
    deterministic=False,
)

# Explicit and optional; memory/communication cost is not hidden in build().
# merged = result.gather(destination="cpu", root=0)
```

Initial `DistributedNeighborPlan` handles one physical structure per communicator group; independent-batch utilities handle multiple complete structures across GPUs. Concurrent groups may process different large structures. Sharing a communicator between multiple structures in one spatial build is a later extension with an explicit batch/global-ID namespace, not an implied first-release feature.

`plan.distribute` is collective and returns owned positions, stable IDs, and a reversible migration map. `plan.build` validates epochs and ownership for current positions; moved atoms are migrated before searching. Callers MUST use returned mappings rather than assume that their input order still matches owner-local slots. The implementation may offer a one-shot helper, but it must use the same ownership engine.

### 9.2 Result schema

| Field or concept | Meaning and invariant |
|---|---|
| Selected `i`, `j`, `P` | Global atom IDs, not local coordinate-array indices |
| Selected `S` | int32 shifts in the original input basis and original representative convention |
| Selected `D`, `d` | Input-dtype geometry for fixed topology; subject to the gradient contract below |
| `owned_global_ids` | Ordered source-row identities, including atoms with zero neighbors |
| `row_ptr` | Optional/available int64 CSR offsets of length `N_owned + 1`; total equals local E |
| `source_local`, `target_local` | Explicit indices into the owned source layout and target buffer; not interchangeable with global IDs |
| Target ownership map | Target global ID, owner rank, owner slot, internal image, and authoritative original-coordinate provenance |
| Migration map / epoch | Maps distributed layouts back to the caller's input shards; rejects stale buffers and stale ownership references |
| Diagnostics | Local/global counts, halo size, selected algorithm, fallback reasons, certification/exact-resolution counts, resource high-water marks |

When CSR is requested, source grouping is performed even if ordinary tuple outputs were otherwise unordered. Expose that cost. Determinism concerns key order; it does not promise reproducible floating-point reductions in downstream applications.

The local function continues to return a tuple in requested quantity order, including repeated quantity characters. The distributed function returns a result object because its identities, ownership, and communication context cannot be expressed safely by pretending global IDs are local array indices.

### 9.3 Lifecycle, streams, and asynchronous execution

Plan ownership of communicators is borrowed: closing a plan frees its buffers and waits for its own outstanding work but does not destroy the application's process group. Define whether each method is host-blocking or returns a completion handle. The first implementation may block to obtain dynamic edge counts; this is a performance property to measure, not an undocumented synchronization guarantee.

Automatic CUDA graph capture is not part of the first release. A later fixed-capacity path may support it only after overflow, communication, and exact-resolution behavior are specified. A dynamic-allocation path must not claim capture safety.

Concurrent plans MUST have independent workspaces, stream dependencies, and message ordering contexts. Thread safety and process safety require tests; no global mutable scratch buffers. A plan must detect metadata changes instead of reusing geometry solely because a tensor has the same address.

## 10. Differentiability and downstream integration

The existing local API computes geometry from original Torch tensors and supports differentiation for fixed neighbor identities [R2]. Preserve that behavior; the distributed expansion MUST NOT silently degrade it.

The first internal replicated/spatial prototypes may return topology only. A prototype MUST raise a clear error when differentiable distributed `D`/`d` is requested before the backward path exists. Such a prototype is not the final feature-parity release.

For an edge with fixed \(S\),

\[
\frac{\partial D_k}{\partial r_{j,\ell}}=\delta_{k\ell},\quad
\frac{\partial D_k}{\partial r_{i,\ell}}=-\delta_{k\ell},\quad
\frac{\partial D_k}{\partial H_{a\ell}}=S_a\delta_{k\ell}.
\]

Implement differentiable migration and ghost-coordinate exchange: the backward operation sums every ghost-coordinate contribution to its true owner, then reverses migration to the original input-shard layout. Multiple physical images contribute separately and then sum to their shared atom. Communication-path deduplication must not remove legitimate gradient contributions.

Cell tensors are replicated inputs. Define their default gradients as the rank-local contributions from that rank's emitted edges; provide an explicit SUM reduction helper for a shared global cell parameter. Test the sum against a single-device global-loss gradient. Do not hide an all-reduce that is then applied a second time by DDP, or silently average when the mathematical contract requires a sum.

Test distributed differentiation with a sum of rank-local scalar losses, compare owner/input-shard position gradients to a single-device calculation, and compare the sum of cell-gradient contributions. Include periodic self-images: their position contribution cancels, but their cell contribution need not. Test half and full lists separately; downstream energy weighting is not automatically changed by selecting a half-list.

Use `gradcheck` on small FP64 fixtures away from neighbor-set changes. Norm derivatives at zero distance require an explicit test and documented framework behavior; they must not be used to infer differentiability of the discrete search. Finite-difference fixtures must not accidentally cross a cutoff.

A distributed neighbor graph is not, by itself, a distributed GNN or force engine. Expose the target-owner map and row layout so consumers can exchange features or reduce forces correctly. Feature halos, force/energy conventions, and application-specific reductions remain caller responsibilities unless separately implemented.

## 11. Safe low- and mixed-precision acceleration

### 11.1 Separation of precision roles

| Quantity | Initial robust policy | Experimental freedom |
|---|---|---|
| Authoritative positions/cell | Preserve supplied represented values; promote as required | Never replace master data with a lossy copy |
| Duals, wrapping, image/halo bounds | Certified FP64 or higher arithmetic | Lower precision only with a full outward-error proof |
| Global IDs, shifts, counts, offsets | Exact checked integers | Compact local storage after explicit range checks |
| Candidate coordinates | Accurate Cartesian values initially | Local FP32/FP16 or integer quantization with certified enclosures |
| Candidate screening | Conservative inclusion/rejection | Scalar or tiled Tensor Core filters with validated error bounds |
| Final edge identity | Shared robust predicate | No approximate acceptance or rejection |
| Returned geometry | Input dtype, original-tensor provenance | Internal screening precision does not change output/autograd dtype |

Low-precision input acceptance, such as accepting FP16 positions as authoritative API input, is not part of this project. It is different from internal low-precision acceleration and would require a separate compatibility decision.

### 11.2 A conservative error model

Let the true represented-input displacement be \(D\), and an approximate screened displacement be \(\widetilde D\), with a certified bound

\[
\|D-\widetilde D\|_2\le\epsilon_D.
\]

The bound must include position quantization, local-origin subtraction, scaling/reconstruction, integer-shift conversion, cell quantization if any, and arithmetic. For componentwise coordinate/cell error bounds, one sufficient component bound is

\[
|D_k-\widetilde D_k|\le
\eta_{i,k}+\eta_{j,k}+\sum_a |S_a|\eta_{H,a,k}+\eta_{\mathrm{arith},k}.
\]

The `|S_a|` factors are the actual shifts of the evaluated representation, with any exact basis/representative mapping accounted for; they MUST NOT be replaced by an assumed bound of one. `PIMG-005`, `006`, and `009` explicitly test large image magnitudes.

Combine component bounds into an outward norm bound. Keeping the authoritative cell unquantized avoids the potentially large `|S| * cell_error` term, but arithmetic and shift conversion still require treatment.

The reverse triangle inequality gives

\[
\big|\|D\|_2-\|\widetilde D\|_2\big|\le\epsilon_D.
\]

Thus an approximate coordinate search must cover a radius of at least `cutoff + epsilon_D`, with outward arithmetic. This enlargement must appear wherever the approximate coordinates can affect exclusion: bins, bin stencils, bounding boxes, halos, and pair screens. It is not sufficient to add a tolerance only to the last comparison.

If \(\widehat q\) approximates \(\|\widetilde D\|^2\), with arithmetic error bound \(\epsilon_q\), a conservative bound is

\[
|q-\widehat q|\le
E=\epsilon_q+2\|\widetilde D\|_2\epsilon_D+\epsilon_D^2.
\]

Use an upper enclosure for the norm in this expression. Build an outward interval \([q^-,q^+]\) and a cutoff-square interval \([c^-,c^+]\). The safe decisions are:

```text
if q_minus >= c_plus: reject
elif q_plus < c_minus: accept
else: resolve using the shared robust predicate
```

The first mixed implementation SHOULD only use certified rejection and re-evaluate every survivor with the robust predicate. Certified early acceptance may be enabled after independent validation. Any overflow, unhandled subnormal, unavailable bound, or excessively wide interval triggers the robust path—not an optimistic decision.

### 11.3 Local coordinates before lower precision

Quantize relative to a cell/bin/tile-local origin with an explicit scale. Global coordinates far from zero can lose the entire local separation in a low-precision conversion. Source and target representations may have different origins only if their origin difference is retained accurately in displacement reconstruction.

Prefer exact powers-of-two scales when practical. Record conversion mode and absolute reconstruction-error bounds, not merely the storage dtype. Stochastic rounding is not needed for this library and MUST NOT be introduced into a production identity decision without a deterministic conservative enclosure.

Do not globally enable fast math or modify PyTorch/cuBLAS TF32 settings. Any specialized kernel or library handle must declare its own arithmetic policy and leave application-global settings unchanged. Source-level reassociation and fused operations must be reflected in the proof and build configuration [E5, E7].

### 11.4 Experimental API and fallback policy

Expose experiments under `tonari.experimental`, separate from the default local function:

```python
from tonari.experimental import neighbor_list as experimental_neighbor_list

result = experimental_neighbor_list(
    quantities, positions, cell, pbc, cutoff, batch_ptr,
    screening="fp32_safe",     # alternatives defined by completed experiments
    fallback="robust",         # or "error" to require the requested screen
    # existing pair/order/algorithm options remain available
)
```

This entry point always targets `precision="robust"`. Initial named screens are `fp32_safe`, `fp16_safe`, `tensor_int8_safe`, and, only after certification, `tensor_fp_safe`. `fallback="robust"` permits an unsupported or unprofitable screen to use the robust baseline and records the reason in diagnostics; `fallback="error"` rejects instead. It never falls back to approximate or native semantics. An explicitly forced search algorithm remains forced; screening fallback does not override the existing algorithm-selection contract.

Distributed plans may later accept the same screening configuration, but authoritative halo payloads remain uncompressed initially. Lossy communication compression is a separate experiment requiring halo-error propagation and authoritative values for final predicates/gradients.

## 12. Tensor Core experimental workstream

### 12.1 Why a benchmark, not a promised win

For a tile of source coordinates `X` and target-image coordinates `Y`, the algebraic identity

\[
Q=\operatorname{rowNorm2}(X)\mathbf1^T+
\mathbf1\operatorname{rowNorm2}(Y)^T-2XY^T
\]

can map dot products to matrix-multiply hardware. However, the inner dimension is only three. Packing, tile padding, low occupancy, cancellation in the norm identity, candidate over-inclusion, refinement, and output writes may outweigh arithmetic savings.

Restrict such tiles to already conservative neighboring-bin/tile pairs or to the legitimate small-structure brute-force regime. MUST NOT replace a bounded-density cell-list search with a global dense `N x N` distance matrix and call that an acceleration. The benchmark must include packing, padding, screening, refinement, and memory traffic, not only GEMM time.

### 12.2 Floating Tensor Core certification is instruction-specific

NVIDIA's PTX documentation leaves accumulation order, rounding, and subnormal handling unspecified for several floating MMA variants; some instructions also have conversion behavior different from an ordinary scalar round-to-nearest conversion [E7]. Consequently, a scalar FP32 `gamma_n` bound MUST NOT be applied blindly to a Tensor Core instruction.

For a floating Tensor Core screen, specify the exact instruction family, operand conversion, accumulator type, architecture range, compiler flags, subnormal policy, and worst-case enclosure. Certify the contract from guaranteed behavior, not only empirical error samples. Test interval coverage against exact values, but recognize that testing alone is not the proof.

Until that enclosure exists, floating Tensor Core output may be used only as an advisory scheduling signal that cannot omit candidates, or in an explicitly non-production approximation experiment. A user-selected safe mode MUST NOT depend on an uncertified floating Tensor Core rejection. This gate can legitimately produce a no-go result for a particular format or architecture.

### 12.3 Integer Tensor Core alternative

An especially useful experiment is block-local signed-int8 quantization with exact integer dot products and a geometric quantization envelope. For a source/target tile in a common local frame,

\[
x\approx o+h q_x,\qquad y\approx o+h q_y,
\]

where the integer components lie in `[-127,127]`. With correctly bounded nearest quantization and exact ideal origin/scale, each point has per-component error at most `h/2`; the displacement error is at most `sqrt(3) * h`. In practice, add certified origin/scale/conversion errors.

The integer squared difference

\[
\|q_x-q_y\|^2=\|q_x\|^2+\|q_y\|^2-2q_xq_y^T
\]

can be formed exactly. In three dimensions its maximum is `3 * 254^2 = 193548`, well within int32. Zero padding MUST actually be zero, and every accumulator/reconstruction bound must be checked. PTX integer MMA supports int32 accumulation but overflow can saturate or wrap depending on modifiers; neither is a substitute for a no-overflow proof [E7].

This route offers a clearer safety argument than assuming floating MMA error behavior. It still may be slower because quantization, common-frame packing, padding, and refinement cost time. Measure it without presuming that integer tensor throughput is the limiting factor.

### 12.4 Experiment order and decisions

| Experiment | Question | Promotion requirement |
|---|---|---|
| P1: FP64 geometry + FP32 scalar screen | Can most candidates be rejected more cheaply with few ambiguous cases? | Certified candidate completeness and exact robust key equality |
| P2: local FP16 storage + scalar FP32 screen | Does reduced bandwidth beat conversion and widened candidate counts? | Same guarantees, including all quantization/reconstruction errors |
| P3: integer Tensor Core tile screen | Can exact integer dot products plus quantization bounds pay for packing? | No-overflow proof, conservative geometric envelope, end-to-end speedup |
| P4: floating FP16/BF16/TF32 Tensor Core screen | Is there a certifiable and profitable instruction-specific path? | Documented enclosure before correctness-affecting rejection |
| P5: more aggressive formats/communication compression | Is a narrower format useful after earlier approaches? | Separate proposal; not required for the initial release |

For each experiment publish the hypothesis, tested workloads, precision contract, candidate inflation, ambiguous/refinement fraction, packing time, bandwidth, output equality, peak memory, and final keep/drop decision. Research completion requires an evidence-based report, not a production kernel regardless of outcome.

## 13. Test execution, CI, and release gates

### 13.1 Layered suite

| Suite | Contents | Execution policy |
|---|---|---|
| Contract/unit | Identity, reversal, half policy, shifts, exact cutoff, integer bounds, reference adapters | Every PR; CPU available without CUDA |
| Deterministic geometry | Every Bravais type, primitive/conventional mappings, all eight PBC masks, representative variants | Every PR in a bounded covering set; no named category omitted |
| Distant images / unrestricted cutoff | `PIMG-001`–`007`, including cutoff above every edge and shifts outside the first shell; `PIMG-010` resource safety | Analytic CPU core every PR; required single-GPU and distributed/precision extensions under Section 13.4; no blanket skip or expected-failure waiver |
| Backend parity | NumPy/Torch CPU/CUDA, native regressions, robust brute/cell/auto, pair options, dtypes | CPU per PR; required GPU jobs for affected/release gates |
| Property/adversarial | Continuous metrics, unimodular shears, representatives, boundary shells, metamorphic checks | Nightly seeded campaigns; minimized failures promoted to deterministic suite |
| Distributed | 1, 2, 3, 4 ranks; 8 when available; empty ranks, N < rank count, rank permutations, partial PBC, multi-image halos | Required multi-GPU qualification; selected 2-GPU cases per relevant PR |
| Gradient | Local and distributed position/cell gradients; migration; repeated images | Required before geometry/autograd feature-parity release |
| Precision | Error-interval containment and exact robust key equality for every enabled screen | Required on each supported architecture/compute mode |
| Runtime/safety | Nondefault streams, concurrent plans, allocator reuse, malformed inputs, failed ranks/timeouts, native sanitizers | Nightly/release with targeted PR cases |
| Performance | Stable microbenchmarks and complete API/distributed timings | Dedicated controlled hardware, not noisy ordinary unit-test workers |

Use a covering-array approach for the broad product of Bravais type, representation, PBC, dtype, algorithm, backend, and pair options; the nightly suite explores more combinations. Small analytic/identity tests SHOULD exhaust all pair options. Do not force one enormous Cartesian-product suite into every PR and then disable whole categories because it is slow.

Hardware-unavailable skips are visible infrastructure outcomes, not passing GPU release gates. CPU-only wheels/builds still require their own tests. Untrusted PR code must not run on privileged production GPU infrastructure without appropriate isolation.

### 13.2 Distributed adversarial cases

Mandatory cases include sources exactly on partition boundaries; corners shared by multiple domains; periodic edges crossing a global boundary; a cutoff spanning multiple rank layers; repeated periodic images of one target; domains thinner than the cutoff; one rank with no owned atoms; highly uneven density; noncontiguous global IDs; migration after motion; changed cell/PBC/cutoff epochs; local validation failure before a collective; and zero-length messages.

Compare gathered small-case shard unions against the single-device robust/exact reference, but do not use gathering inside the production search. For capacity-scale tests, verify global count/hash summaries, sampled exact subproblems with complete neighborhoods, and structural invariants; a hash is an additional check, not a substitute for exact comparisons on small cases.

### 13.3 Definition of correctness completion

Production geometry/multi-GPU completion requires zero missing keys, zero extra keys, zero duplicate keys, correct original-basis shifts, strict boundary decisions in robust mode, complete ownership/halo invariants, and documented floating-output accuracy. “99.99% recall,” agreeing neighbor counts, or matching a distance histogram is not sufficient.

Every bug discovered during fuzzing or benchmarking MUST become a minimized immutable regression fixture. Expected output changes require a written contract-level explanation. An agent MUST NOT modify the oracle, loosen tolerances, add blanket xfails, or disable a geometry family simply to make its implementation pass.

### 13.4 Binding execution and mutation gates for both geometry requirements

| Gate | Required executions and evidence |
|---|---|
| `GEO-ALL-IMAGES` | Pass the exact key/count assertions in `PIMG-001`–`007`, including at least 54 outside-first-shell keys for the cubic radius-2.5 fixture, a shift magnitude of 32 in the wire, and `(-7,1,0)` in the small-cutoff skew fixture. Record maximum absolute public shifts and outside-first-shell key counts. |
| `GEO-UNRESTRICTED-CUTOFF` | Pass cutoff equality and the above-longest-edge cases in `PIMG-001`, `003`, and `007`, plus each Bravais seed's large-radius coverage. No input rejection, radius clamp, or graph change is justified by an edge-length ratio. |
| Local paths | Run NumPy CPU, Torch CPU, and Torch CUDA; FP32/FP64 inputs; explicit `brute_force`, explicit `cell_list`, and `auto`; full/half and self options on the small fixtures. Margin-separated cases also pass `native`; exact-boundary guarantees follow robust semantics. Log the selected algorithm; an `auto` fallback does not qualify forced cell-list coverage. |
| Real cell-list dispatch | One-atom cases alone do not exercise all automatic dispatch regimes. Add bounded multi-atom/supercell variants at `N=255,256,257` and above the measured auto crossover. Force each kernel at least once on both an above-longest-edge case and a case containing shifts outside `[-1,1]^3`. Compare to a complete oracle with a cutoff margin or exact small-case adjudication. |
| Distribution and gradients | Run `PIMG-008` with 1,2,3,4 ranks, including empty ranks and multiple shifts of one target per peer; extend T13 gradient comparisons to distant-image edges. Require both replicated and spatial implementations; independent-batch mapping also preserves the full per-structure image graph. |
| Precision | Run `PIMG-009` for every advertised safe backend/architecture, including actual-screen execution diagnostics. A disabled/no-go experimental backend does not block the production release; an enabled backend cannot waive either geometry condition. |
| Resource behavior | Run `PIMG-010`; no silently truncated image/edge/halo list is accepted. The modest exact fixtures must succeed with adequate budgets. Report actual demand and resource limit on expected failure. |
| CI / release | The analytic CPU core runs per PR; relevant CUDA/distributed/precision jobs are mandatory before the affected feature is qualified. Missing hardware is unfulfilled evidence, not a successful skip. T16 archives fixture hashes, full key comparisons, selected paths, counts, and requirement-to-test coverage. |

The mutation suite MUST independently kill implementations that (a) clamp any periodic image component to `[-1,1]`; (b) use only the primary cell plus 26 adjacent cells; (c) replace that clamp by a fixed `[-2,2]` range; (d) reject or clamp `r_c >= min_edge`, `r_c >= max_edge`, or a half-edge threshold; (e) keep only the nearest image per atom pair; (f) deduplicate ghosts by atom ID alone; or (g) retain only one periodic image per peer. Geometry/oracle tests target (a)–(e), and distributed transport tests additionally target (f)–(g). Detection must identify missing/extra/duplicate keys or an unjustified exception, rather than merely observing a timing change.

Per-test summaries MUST report the requirement IDs, input radius, active edge lengths, PBC mask, maximum required shift components, observed versus expected key counts, outside-first-shell count when applicable, algorithm, precision/screening path, and rank count. Machine-readable pass status for both requirements is part of stable-release evidence. Neither requirement may be weakened to make a benchmark faster.

## 14. Performance methodology and decision thresholds

### 14.1 Workloads and timing boundaries

Maintain separate families: small molecular batches; mixed periodic crystal batches; homogeneous large bulk; skew/poor-basis bulk; slabs/wires with vacuum; clustered/heterogeneous systems; and large cutoffs with many images. Scale atom count and output count independently when possible. Use the existing benchmark corpus as a baseline, not as the entire representativeness argument [R1].

Large-cutoff benchmarks MUST include radii above the longest periodic edge and image-range growth beyond the adjacent shell. Separate unavoidable output/halo growth from candidate-enumeration overhead; do not enforce favorable scaling targets by reducing the physical cutoff or omitting distant images.

For each configuration report both device-stage time and complete API wall time. Complete timings include validation, metadata preparation, data redistribution when required, image/halo generation, communication, scans/allocations, searches, exact fallback, geometry output, and requested sorting. Data loading from disk is separate. State whether initial host/device transfer and optional final gathering are included; provide a transfer-inclusive result as well as resident-data steady state where relevant.

Use warmups, synchronized timing boundaries, enough independent repetitions to estimate variability, and rotated/interleaved baseline order. For distributed timings use the maximum rank completion time, not the mean rank time. Record GPU models, topology, driver, toolkit, PyTorch, compiler flags, power/clock policy, CPU, thread counts, and commit. Do not compare different precision contracts without labeling them.

### 14.2 Required metrics

Measure atoms and emitted edges per second; candidate tests per emitted edge; metadata/packing/search/refinement/output time; halo atoms/images per owned atom; bytes exchanged; rank imbalance; exact-predicate fraction; dense/sparse-bin occupancy; peak memory by category; host synchronization count; and integer/resource fallbacks.

For fixed total problem size, report strong-scaling speedup and efficiency

\[
S_G=T_1/T_G,\qquad \eta_G=S_G/G.
\]

For weak scaling, increase problem volume/atoms per GPU consistently, hold density and cutoff fixed, and report halo/output growth. Independent-batch scaling and spatial single-structure scaling MUST be separate plots/tables. Run at least one truly sharded problem exceeding a single GPU's usable memory before claiming aggregate-memory capacity.

### 14.3 Proposed gates, not measured promises

The following are starting acceptance policies to ratify against hardware noise in T00. They are targets, not claims about Tonari's future performance.

| Change | Proposed gate |
|---|---|
| Shared refactor, legacy native path | No more than 5% geometric-mean slowdown on the agreed resident-data suite; investigate any representative regression above 10% with uncertainty estimates |
| Spatial multi-GPU | Correctness and capacity first; target at least 60% parallel efficiency on two GPUs and 50% on four for designated large, balanced, sufficiently low-halo workloads |
| Safe precision mode | At least 15% complete-search speedup on two predeclared representative workloads versus the same robust semantic baseline; no more than 5% regression in the workload bucket where automatic selection enables it |
| Automatic algorithm/screen selection | Selection must include metadata/packing/transfer/refinement costs and use measured dispatch regions; preserve an explicit override and report fallback reasons |

Do not apply the multi-GPU targets to tiny systems or high-halo cases where communication dominates. Publish such cases rather than excluding them from reports. Tensor Core promotion is based on

\[
T_{\rm preparation}+T_{\rm packing}+T_{\rm screen}+T_{\rm refinement}
+T_{\rm communication}+T_{\rm output}+T_{\rm synchronization}
<T_{\rm same\ contract\ baseline},
\]

not peak advertised FLOPS or the timing of a matrix multiplication alone.


## 15. Implementation work breakdown
Each task below is an implementation/review unit, not a promise that it fits in one PR. Split large tasks into small PRs while retaining the acceptance criteria. The companion JSON contains the same IDs, dependencies, owner roles, proposed paths, and explicit acceptance conditions. All tasks are **planned**, not completed. Revision 1.1 adds requirement IDs `GEO-ALL-IMAGES` and `GEO-UNRESTRICTED-CUTOFF`, regression specifications `PIMG-001`–`PIMG-010`, and corresponding acceptance criteria to the companion JSON without renumbering tasks or changing their dependencies. Sections 3.6, 6.6, and 13.4 bind every affected task.
| ID | Deliverable | Dependencies | Primary owner |
|---|---|---|---|
| T00 | Freeze baseline and ratify numerical/API compatibility | None | maintainer + numerical reviewer |
| T01 | Implement source-audited pymatgen reference adapter | T00 | independent oracle owner |
| T02 | Implement independent exact rational oracle | T00 | independent numerical test owner |
| T03 | Build Bravais, metamorphic and adversarial fixture system | T01, T02 | test infrastructure owner |
| T04 | Add certified active-subspace geometry and image bounds | T00, T02 | numerical geometry owner |
| T05 | Implement shared robust cutoff predicate | T00, T02 | numerical predicate owner |
| T06 | Refactor source-subset and explicit target-image kernels | T04, T05 | CUDA kernel owner |
| T07 | Integrate robust local API and backend qualification | T03, T06 | local integration owner |
| T08 | Deliver independent-batch multi-GPU utilities | T00, T03 | batch distribution owner |
| T09 | Implement explicit distributed API and transport lifecycle | T00 | distributed runtime owner |
| T10 | Implement replicated-target source-sharded reference mode | T06, T07, T09 | distributed integration owner |
| T11 | Implement spatial ownership and certified halo planning | T04, T09 | distributed geometry owner |
| T12 | Integrate spatial halos, migration and sharded-capacity execution | T10, T11 | distributed integration owner |
| T13 | Implement differentiable migration and ghost geometry | T12 | distributed autograd owner |
| T14 | Evaluate safe scalar mixed-precision screening | T07 | precision experiment owner |
| T15 | Evaluate integer and floating Tensor Core screens | T14 | Tensor Core experiment owner + numerical reviewer |
| T16 | Qualify CI, numerical proofs, runtime and performance | T03, T07, T08, T12, T13 | release qualification owner |
| T17 | Publish stable API, limitations, migration guide and release evidence | T16 | maintainer + documentation owner |

### 15.1 Dependency strategy and parallel work

The critical production chain is `T00 -> independent oracles/geometry/predicates -> T06/T07 -> T10 -> T12 -> T13 -> T16 -> T17`. Spatial halo planning T11 can proceed alongside replicated integration once its geometry/runtime prerequisites exist. Independent-batch utilities T08 can ship separately. Precision work T14/T15 branches from the qualified local robust implementation and MUST NOT block a correct stable multi-GPU release.

The independent oracle owner SHOULD not reuse the kernel author's candidate-enumeration code. Numerical geometry, predicate, distributed runtime, and CUDA owners can work concurrently behind approved interfaces. Shared files such as `pair_policy.h`, `geometry.h`, and public API types require one coordinating owner to avoid incompatible simultaneous rewrites.

### 15.2 Repository organization

Retain existing tests and local frontends. Proposed additions are:

```text
docs/design/tonari-expansion.md
docs/design/adr-precision-contract.md
docs/distributed.md
docs/precision.md
docs/experiments/
tests/reference/
tests/geometry/
tests/distributed/
tests/precision/
tests/support/pymatgen_reference.py
tests/support/exact_reference.py
tests/support/lattice_fixtures.py
src/tonari/distributed/
src/tonari/experimental/
csrc/core/distance_predicate.h
csrc/core/geometry_bounds.h
csrc/distributed/
benchmarks/distributed_batches.py
benchmarks/distributed_spatial.py
benchmarks/precision.py
```

These are proposed locations, not assertions that the files already exist. New runtime dependencies, including an arbitrary-precision package or communication binding, require review for licensing, packaging, supported platforms, and CPU-only import behavior. Pymatgen and heavyweight fixture-generation tools SHOULD be test/development dependencies, not production neighbor-search dependencies.

## 16. Coding-agent operating rules and final acceptance

### 16.1 Required PR evidence

Every implementation PR MUST identify its task ID and design sections, list changed interfaces, include deterministic tests, explain its correctness argument, report relevant before/after performance, and name any new limit or fallback. A PR changing pruning needs an explicit statement of why every valid candidate still reaches the final predicate. A PR changing integer types needs a range proof. A distributed PR needs a buffer-lifetime and collective-ordering explanation.

No agent may change the default precision, strict cutoff, half orientation, output identity convention, supported PBC subgroup, dependency policy, or distributed reduction convention without an approved architecture decision record. Test oracles are specification infrastructure, not implementation knobs. Review oracle changes independently from the implementation being tested.

An optimization must retain a known-correct selectable baseline until its replacement has passed qualification. Do not bundle an oracle rewrite, major kernel rewrite, and new distributed algorithm into one unreviewable change. Prefer a proof/test PR followed by an implementation PR and a benchmark report.

### 16.2 Proof-obligation register

| Obligation | Owner | Required evidence |
|---|---|---|
| Every valid periodic image is enumerated | Numerical geometry | Active-subspace derivation, outward-bound implementation, independent exact tests; `GEO-ALL-IMAGES`, including shifts ±32 and skew-basis shifts ±7 |
| The cutoff has no cell-edge or minimum-image precondition | Geometry/API/reference | `GEO-UNRESTRICTED-CUTOFF`; equality and above-longest-edge fixtures, no-clamping mutations, all-Bravais radius coverage |
| Every valid candidate survives bins/boxes/screens | CUDA/precision | Geometric and arithmetic bound for each rejection stage |
| Exactly one owner exists per physical atom | Distributed partition | Half-open partition rule, certified boundaries, migration/ID tests |
| Every source receives every required target image | Distributed halo | Complete domain-expansion/image-range proof and thin-domain/multi-layer tests |
| Every final edge is emitted exactly once | Kernel/distributed | Source ownership, image deduplication, canonical half policy, shard-union tests |
| Public shifts retain original meaning | Integration | Exact representative/basis maps and metamorphic tests |
| Count equals fill and allocations cannot overflow | Kernel/runtime | Shared decisions, checked integer products/scans, adversarial resource tests |
| Safe low precision equals robust topology | Precision/numerical | Certified enclosures, exact containment tests, full key equality |
| Distributed geometry preserves gradients | Autograd | Migration/ghost adjoints and single-device gradient comparisons |

### 16.3 Release checklist

The stable production release is complete only when T16/T17 document that all production tasks' acceptance criteria are met. Both `GEO-ALL-IMAGES` and `GEO-UNRESTRICTED-CUTOFF` MUST have passing Section 13.4 evidence, including relevant local and multi-GPU executions of Section 6.6. Resource-budget exceptions do not excuse failure on the bounded adequate-budget regressions. In particular, require the pinned baseline and contract; independently checked pymatgen adapter; exact oracle and all Bravais/PBC categories; robust local backend parity; distinct batch/replicated/spatial capability documentation; correct multi-layer periodic halos; checked global identity/memory behavior; sharded-capacity demonstration; explicit stream/error semantics; and distributed geometry/autograd parity.

Experimental completion is separate: T14/T15 must produce reproducible reports, even if the decision is not to ship a precision backend. A successful floating Tensor Core microbenchmark does not bypass the certification gate. An unsupported experimental format must remain unavailable in safe production selection.

The final evidence bundle SHOULD contain machine-readable test summaries, fixture hashes, dependency/build lockfiles, numerical proof reviews, multi-GPU topology information, complete benchmark tables with variability, exact-fallback/halo diagnostics, and known limitations. A missing hardware run remains a missing qualification item rather than a paper success.

### 16.4 Risk register and mitigations

| Risk | Mitigation / decision rule |
|---|---|
| Pymatgen and Tonari disagree at cutoff or self identities | Semantic adapter, pinned source audit, exact oracle; never broaden the physical cutoff to match |
| Existing/native numerical behavior changes accidentally | Preserve a separate native default and audited regression corpus; robust is opt-in |
| Skew bases explode image ranges | Certified bounds, optional periodic-subspace basis reduction, streamed images, explicit resource budgets |
| Sparse vacuum explodes dense-bin memory | Occupied-bin alternatives and geometry-aware decomposition; preserve full search inclusion |
| A halo rule assumes only adjacent ranks/images | Dual-norm expansion and complete integer translation ranges; mandatory `PIMG-008` distant-image and above-edge-cutoff tests |
| An implementation assumes the cutoff is below a cell edge or only checks 26 neighboring cells | `GEO-ALL-IMAGES` / `GEO-UNRESTRICTED-CUTOFF`, exact-count regressions, forced-path checks, and fixed-shell/cutoff-clamp mutations |
| Multi-GPU code silently replicates the whole problem | Memory-category accounting and an over-single-GPU-capacity sharded-input test |
| Count/fill diverge on numerical ambiguity | Shared resolved predicates or retained decision bits; immutable build inputs |
| NCCL ordering or buffer lifetime causes hangs/races | Explicit phases, count agreement, events/lifetimes, empty-rank and injected-error tests |
| Ghost coordinates detach from autograd | Required differentiable migration/reverse exchange; prototype errors rather than silent detachment |
| FP32/FP16 screening drops an edge early | Outward error budgets at every pruning step and robust final predicates |
| Tensor Core arithmetic lacks a certified bound | Integer-screen alternative, advisory-only use, or explicit no-go; no empirical-only safety claim |
| Optimization improves kernels but worsens total time | Complete API/distributed benchmark gates including packing, communication, and output |

## 17. Source register

Repository observations are tied to the audited commit, not to a moving branch. External documentation was checked on 2026-10-05. Documentation labels are not a claim that those exact dependency builds were installed or tested for this design.

### 17.1 Repository sources

Repository base: `https://github.com/wenyan4work/tonari`  
Pinned commit: `803aec8a89ce7269f0b80f66ddfc4f408a99d88a`

| Reference | Pinned repository path | What it supports |
|---|---|---|
| R1 | `README.md` | Existing API, packaging, CPU/CUDA support, benchmark workload descriptions |
| R2 | `src/tonari/api.py` | Row-cell convention, strict cutoff, pair identity, output dtypes, partial PBC, local differentiation |
| R3 | `csrc/core/pair_policy.h` | Zero-self policy and exact canonical half orientation |
| R4 | `csrc/core/geometry.cpp` | Active-subspace construction, dual-based image bounds, image/resource limits |
| R5 | `csrc/torch/bindings_cuda.cpp` | Host metadata transfers, dtype casts, scheduling and indexing constraints |
| R6 | `csrc/torch/neighbors_cuda.cu` | CUDA wrapping, original-vector predicate, pair count/write design |
| R7 | `csrc/torch/neighbors_cell_cuda.cu` | Cartesian bins, explicit image nodes, conservative-path/fallback concerns |
| R8 | `tests/support/reference.py` | Existing Torch reference and its shared enumeration strategy |
| R9 | `docs/algorithm-selection.md` | Algorithm selection, forced-algorithm versus auto fallback contract |

A pinned file URL is formed as `https://github.com/wenyan4work/tonari/blob/803aec8a89ce7269f0b80f66ddfc4f408a99d88a/<path>`.

### 17.2 External primary sources

| Reference | Primary source | Relevance |
|---|---|---|
| E1 | IUCr Online Dictionary: `https://dictionary.iucr.org/Bravais_lattice` and `https://dictionary.iucr.org/Bravais_arithmetic_class` | Bravais types as classes; 14 three-dimensional types |
| E2 | Pymatgen core API: `https://pymatgen.org/pymatgen.core.html` | `get_neighbor_list`, returned offsets, numerical tolerance and self-exclusion |
| E3 | PyTorch distributed documentation: `https://docs.pytorch.org/docs/2.14/distributed.html` | Explicit process groups, NCCL process/device considerations and distributed operations |
| E4 | NVIDIA NCCL point-to-point communication: `https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html` | Matching send/receive contracts and grouped communication |
| E5 | NVIDIA floating-point guidance: `https://docs.nvidia.com/cuda/floating-point/index.html` | Rounding, fused operations, numerical reproducibility considerations |
| E6 | J. R. Shewchuk, robust predicates: `https://www.cs.cmu.edu/~quake/robust.html` | Adaptive exact-predicate design pattern, not a distance-predicate implementation |
| E7 | NVIDIA PTX ISA: `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html` | Instruction-specific MMA precision, unspecified rounding/order/subnormals, integer overflow behavior |

The new equations, contracts, architecture choices, task decomposition, and proposed performance gates in this document are design recommendations and derivations. They are not claims that the cited projects already implement the proposed Tonari expansion.
