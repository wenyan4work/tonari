"""Pymatgen Cartesian-candidate adapter for bounded external cross-checks.

The pinned extension is a useful independent cross-check, not a certified
oracle: it uses floating inverses, wrapping, spatial bins and distance tests.
We conservatively inflate its query radius then resolve returned candidates by
exact represented-input arithmetic. Explicit checks reject badly conditioned or
large searches rather than claiming complete coverage outside the tested range.

The pinned pymatgen-core v2026.9.23 optimization/neighbors.pyx and
core/structure.py show that the extension tests squared distance against r*r + tol,
returns target image offsets corrected for target wrapping, and its min_r
recursion filters by a rounded distance. We pass min_r=0 and pad r directly;
a positive tol also protects its floating Cartesian bin boundaries.
"""

from __future__ import annotations

from fractions import Fraction
from math import ceil, isfinite, prod

import numpy as np


class PymatgenReferenceUnsupported(RuntimeError):
    """The external adapter cannot responsibly adjudicate this input."""


def _complete_cell(cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Replace only inactive rows by a scaled orthonormal complement."""
    active = np.flatnonzero(pbc)
    if not len(active):
        return np.eye(3, dtype=np.float64)
    periodic = np.asarray(cell[active], dtype=np.float64)
    _, singular, vh = np.linalg.svd(periodic, full_matrices=True)
    if singular[-1] <= 0 or not np.isfinite(singular).all():
        raise PymatgenReferenceUnsupported("active periodic rows are rank deficient")
    if singular[-1] < singular[0] / 100_000:
        raise PymatgenReferenceUnsupported(
            "active periodic basis is too ill-conditioned"
        )
    completed = np.array(cell, dtype=np.float64, copy=True)
    for index, axis in enumerate(np.flatnonzero(~pbc)):
        completed[axis] = vh[len(active) + index] * singular[0]
    return completed


def _query_parameters(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    max_images: int,
) -> tuple[float, float, np.ndarray]:
    if (
        cutoff < np.sqrt(np.finfo(np.float64).tiny)
        or cutoff > np.sqrt(np.finfo(np.float64).max) / 2
    ):
        raise PymatgenReferenceUnsupported("external squared-distance scale is unsafe")
    completed = _complete_cell(cell, pbc)
    # The external inverse and reciprocal basis form unscaled 3x3 cofactors and
    # determinants, so even a well-conditioned uniformly scaled matrix can
    # underflow or overflow there. Limit this test adapter to a safe exponent
    # range; cases outside it remain the exact oracle's responsibility.
    cell_scale = float(np.max(np.abs(completed)))
    if cell_scale < 1e-90 or cell_scale > 1e90:
        raise PymatgenReferenceUnsupported("external cell scale is unsafe")
    singular = np.linalg.svd(completed, compute_uv=False)
    condition = float(singular[0] / singular[-1])
    if not isfinite(condition) or condition > 100_000:
        raise PymatgenReferenceUnsupported("completed cell is too ill-conditioned")
    inverse = np.linalg.inv(completed)
    frac = positions @ inverse
    if not np.isfinite(frac).all() or (np.abs(frac) > 1_000_000).any():
        raise PymatgenReferenceUnsupported(
            "fractional representatives exceed safe external range"
        )
    dual_norm = np.linalg.norm(inverse, axis=0)
    if not np.isfinite(dual_norm).all():
        raise PymatgenReferenceUnsupported("external reciprocal lengths overflow")
    scale = max(
        float(np.max(np.abs(positions))),
        float(np.max(np.abs(completed))),
        cutoff,
        float(np.finfo(np.float64).tiny),
    )
    fractional_scale = max(
        1.0, float(np.max(np.abs(frac))), cutoff * float(max(dual_norm))
    )
    padding = 4096 * np.finfo(np.float64).eps * scale * fractional_scale * condition
    query_radius = float(np.nextafter(cutoff + padding, np.inf))
    if not isfinite(query_radius) or query_radius > 2 * cutoff:
        raise PymatgenReferenceUnsupported(
            "padding is too large to qualify the requested cutoff"
        )
    # Pymatgen's get_max_rep uses r + 0.15 in Cartesian units even when r is
    # small; using only r here could underestimate external enumeration hugely.
    repetitions = (query_radius + 0.15) * dual_norm
    if not np.isfinite(repetitions).all():
        raise PymatgenReferenceUnsupported("external image range overflows")
    bounds = [
        ceil(float(frac[:, axis].max() + ceil(float(repetitions[axis])) + 2))
        - int(np.floor(float(frac[:, axis].min() - ceil(float(repetitions[axis])) - 2)))
        if pbc[axis]
        else 1
        for axis in range(3)
    ]
    estimated = prod(bounds) * len(positions)
    if estimated > max_images:
        raise PymatgenReferenceUnsupported(
            f"external candidate image budget exceeded: estimated {estimated}, limit {max_images}"
        )
    # The upstream source computes ncube = ceil((valid_max-valid_min)/ledge).
    # A tol=0 query in the pinned extension missed edges and segfaulted near
    # radius 2; rounding a boundary point into bin 2 when the box rounds down
    # to two bins is a possible cause. Use positive tol and a substantial
    # represented margin from each integer bin count.
    external_tol = max(query_radius, 0.1) * 1e-8
    side = max(query_radius, 0.1)
    for _ in range(32):
        if external_tol > query_radius * 0.01:
            raise PymatgenReferenceUnsupported(
                "bin-stability tolerance exceeds cutoff budget"
            )
        low = (positions.min(axis=0) - query_radius) - external_tol
        high = (positions.max(axis=0) + query_radius) + external_tol
        cube_extents = (high - low) / side
        # Large center coordinates can make the index subtraction much less
        # accurate than the bin count itself, even if its fractional part is
        # well separated from an integer.
        coordinate_scale = np.maximum(np.abs(low), np.abs(high)) / side
        margin = 256 * np.finfo(np.float64).eps * (1 + cube_extents + coordinate_scale)
        if np.isfinite(cube_extents).all() and np.all(
            np.abs(cube_extents - np.rint(cube_extents)) > margin
        ):
            break
        external_tol *= 2
    else:
        raise PymatgenReferenceUnsupported(
            "cannot stabilize external Cartesian bin boundaries"
        )
    # The external linked-cell index allocates a 27-entry neighbor table for
    # every Cartesian bin in the whole center bounding box.
    if (
        not np.isfinite(cube_extents).all()
        or prod(ceil(float(x)) + 2 for x in cube_extents) > max_images
    ):
        raise PymatgenReferenceUnsupported("external Cartesian bin budget exceeded")
    if estimated * len(positions) > max_images:
        raise PymatgenReferenceUnsupported("external output budget exceeded")
    return query_radius, external_tol, completed


def _within_cutoff(
    positions: np.ndarray,
    cell: np.ndarray,
    i: int,
    j: int,
    shift: tuple[int, int, int],
    cutoff: Fraction,
) -> bool:
    distance_squared = Fraction()
    for cart in range(3):
        component = Fraction.from_float(
            float(positions[j, cart])
        ) - Fraction.from_float(float(positions[i, cart]))
        component += sum(
            (
                shift[axis] * Fraction.from_float(float(cell[axis, cart]))
                for axis in range(3)
            ),
            Fraction(),
        )
        distance_squared += component * component
    return distance_squared < cutoff * cutoff


def pymatgen_neighbor_list(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    batch_ptr: np.ndarray | None = None,
    *,
    half_list: bool = False,
    include_self: bool = False,
    max_images: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate-filtered original-basis keys for bounded fixtures.

    The arrays are assumed frozen in the same dtype as the tested input. They
    are promoted to double only for the external call; final topology uses the
    exact represented input values and the binary64 cutoff. A named unsupported
    error means this approximate reference cannot decide that fixture.
    """
    from pymatgen.optimization.neighbors import find_points_in_spheres

    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or positions.dtype not in (np.float32, np.float64)
    ):
        raise ValueError(
            "positions must have shape (N, 3) and float32 or float64 dtype"
        )
    if cell.dtype != positions.dtype or pbc.dtype != np.bool_:
        raise ValueError("cell must match positions dtype and pbc must be bool")
    if batch_ptr is None:
        if cell.shape != (3, 3) or pbc.shape != (3,):
            raise ValueError("single cell and pbc shapes must be (3, 3) and (3,)")
        cell, pbc = cell[None], pbc[None]
        batch_ptr = np.array([0, len(positions)], dtype=np.int64)
    if batch_ptr.ndim != 1 or not len(batch_ptr) or batch_ptr.dtype != np.int64:
        raise ValueError("batch_ptr must be a nonempty int64 vector")
    if cell.shape != (len(batch_ptr) - 1, 3, 3) or pbc.shape != (len(batch_ptr) - 1, 3):
        raise ValueError("cell/pbc batch shapes do not match batch_ptr")
    if (
        batch_ptr[0] != 0
        or batch_ptr[-1] != len(positions)
        or (batch_ptr[1:] < batch_ptr[:-1]).any()
    ):
        raise ValueError("invalid batch_ptr boundaries")
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("positions and cell must be finite")
    cutoff = float(cutoff)
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    if (
        isinstance(max_images, bool)
        or not isinstance(max_images, int)
        or max_images <= 0
        or max_images > 2_000_000
    ):
        raise ValueError("max_images must be an integer in [1, 2000000]")
    radius = Fraction.from_float(cutoff)
    keys: set[tuple[int, int, int, int, int]] = set()
    for batch in range(len(batch_ptr) - 1):
        first, last = int(batch_ptr[batch]), int(batch_ptr[batch + 1])
        if first == last:
            continue
        points = np.ascontiguousarray(positions[first:last], dtype=np.float64)
        periodic = np.ascontiguousarray(pbc[batch], dtype=np.int64)
        query_radius, external_tol, reference_cell = _query_parameters(
            points, cell[batch], pbc[batch], cutoff, max_images
        )
        sources, targets, offsets, _ = find_points_in_spheres(
            points,
            points,
            query_radius,
            periodic,
            np.ascontiguousarray(reference_cell),
            tol=external_tol,
            min_r=0.0,
        )
        for source, target, offset in zip(sources, targets, offsets, strict=True):
            if (
                not np.isfinite(offset).all()
                or not np.equal(offset, np.rint(offset)).all()
            ):
                raise PymatgenReferenceUnsupported(
                    "external search returned nonintegral image offsets"
                )
            shift = tuple(int(x) for x in offset)
            if any(shift[a] and not pbc[batch, a] for a in range(3)):
                raise PymatgenReferenceUnsupported(
                    "external search returned an inactive image shift"
                )
            i, j = first + int(source), first + int(target)
            key = (i, j, *shift)
            reverse = (j, i, *(-s for s in shift))
            if key == reverse and not include_self:
                continue
            if half_list and key > reverse:
                continue
            if not _within_cutoff(positions, cell[batch], i, j, shift, radius):
                continue
            if any(x < -(2**31) or x >= 2**31 for x in shift):
                raise OverflowError(
                    "external search returned a required shift outside int32"
                )
            if key in keys:
                raise PymatgenReferenceUnsupported(
                    "external search returned a duplicate atom-image key"
                )
            keys.add(key)
    ordered = sorted(keys)
    return (
        np.asarray([key[:2] for key in ordered], dtype=np.int64).reshape(-1, 2),
        np.asarray([key[2:] for key in ordered], dtype=np.int32).reshape(-1, 3),
    )
