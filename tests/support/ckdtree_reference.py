"""Independent translated-image SciPy cKDTree verification reference."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from tests.support.clouds import validate_case


def _inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Small Gauss-Jordan solve in exact arithmetic (at most 3 by 3)."""
    n = len(matrix)
    rows = [
        [*row, *(Fraction(i == j) for j in range(n))] for i, row in enumerate(matrix)
    ]
    for j in range(n):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        if pivot is None:
            raise ValueError("active periodic cell rows must be linearly independent")
        rows[j], rows[pivot] = rows[pivot], rows[j]
        divisor = rows[j][j]
        rows[j] = [v / divisor for v in rows[j]]
        for i in range(n):
            if i != j:
                multiple = rows[i][j]
                rows[i] = [
                    a - multiple * b for a, b in zip(rows[i], rows[j], strict=True)
                ]
    return [row[n:] for row in rows]


def translation_limits(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray, cutoff: float
) -> list[int]:
    """Complete, conservative global shift bounds from an exact active dual.

    A B = I implies |S_a| <= sum_c (span_c + cutoff) |B_ca|.
    Cartesian spans bound every pair difference; L1 bounds the dual column norm.
    Taking the exact floor includes the strict-cutoff boundary as a candidate.
    """
    if len(positions) == 0:
        return [0, 0, 0]
    active = np.flatnonzero(pbc)
    a = [[Fraction(float(v)) for v in cell[i]] for i in active]
    gram = [[sum(x * y for x, y in zip(u, v, strict=True)) for v in a] for u in a]
    inverse = _inverse(gram)
    limits = [0, 0, 0]
    spans = [
        Fraction(float(positions[:, c].max())) - Fraction(float(positions[:, c].min()))
        for c in range(3)
    ]
    for j, axis in enumerate(active):
        dual = [sum(a[i][c] * inverse[i][j] for i in range(len(a))) for c in range(3)]
        upper = sum(
            (span + Fraction(cutoff)) * abs(b)
            for span, b in zip(spans, dual, strict=True)
        )
        limits[axis] = upper.numerator // upper.denominator
    return limits


def _exact_inside(
    positions: np.ndarray,
    cell: np.ndarray,
    i: int,
    j: int,
    shift: tuple[int, ...],
    cutoff: float,
) -> bool:
    displacement = [
        Fraction(float(positions[j, c]))
        - Fraction(float(positions[i, c]))
        + sum(s * Fraction(float(cell[a, c])) for a, s in enumerate(shift))
        for c in range(3)
    ]
    return sum(v * v for v in displacement) < Fraction(cutoff) ** 2


def ckdtree_reference(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    *,
    half_list: bool = False,
    include_self: bool = False,
    max_shifts: int = 100_000,
    max_candidates: int = 5_000_000,
    chunk_size: int = 2048,
    workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Return independent full (i,j,Sx,Sy,Sz) keys and work diagnostics.

    One tree stores original positions. For each translation S, query sources
    at r_i - S H. Never use cKDTree.boxsize for a skew Cartesian metric.
    Budgets fail explicitly rather than clipping image ranges or edge degrees.
    """
    from scipy.spatial import cKDTree

    validate_case(positions, cell, pbc, cutoff)
    if min(max_shifts, max_candidates, chunk_size) < 1 or workers == 0 or workers < -1:
        raise ValueError(
            "reference budgets/chunk-size must be positive; workers is -1 or positive"
        )
    limits = translation_limits(positions, cell, pbc, cutoff)
    shifts = math.prod(2 * limit + 1 for limit in limits)
    if shifts > max_shifts:
        raise ValueError(
            f"reference needs {shifts} lattice translations; --max-reference-shifts={max_shifts}"
        )
    if max(limits) > np.iinfo(np.int64).max:
        raise ValueError("reference shift range exceeds int64")
    diagnostics = {
        "shift_limits": limits,
        "translations": shifts,
        "candidates": 0,
        "exact_boundary_checks": 0,
    }
    if len(positions) == 0:
        return np.empty((0, 5), dtype=np.int64), diagnostics
    positions = positions.astype(np.float64)
    cell = cell.astype(np.float64)
    tree = cKDTree(positions)
    parts = []
    eps = np.finfo(np.float64).eps
    position_magnitude = float(np.max(np.abs(positions)))
    for shift in itertools.product(*(range(-v, v + 1) for v in limits)):
        shift_array = np.asarray(shift, dtype=np.int64)
        translation = shift_array @ cell
        magnitude = (
            position_magnitude
            + float(np.sum(np.abs(shift_array) @ np.abs(cell)))
            + cutoff
        )
        radius = cutoff + 64 * eps * max(1.0, magnitude)
        if not math.isfinite(radius) or not np.isfinite(translation).all():
            raise ValueError("reference query magnitude exceeds floating-point range")
        for start in range(0, len(positions), chunk_size):
            stop = min(start + chunk_size, len(positions))
            queries = positions[start:stop] - translation
            lengths = tree.query_ball_point(
                queries, radius, eps=0, workers=workers, return_length=True
            )
            count = sum(map(int, lengths))
            diagnostics["candidates"] += count
            if diagnostics["candidates"] > max_candidates:
                raise ValueError(
                    f"reference candidate budget exceeded ({max_candidates}); increase --max-reference-candidates"
                )
            if count == 0:
                continue
            neighbors = tree.query_ball_point(queries, radius, eps=0, workers=workers)
            i = np.repeat(np.arange(start, stop), lengths)
            j = np.concatenate(neighbors).astype(np.int64)
            delta = positions[j] - positions[i] + translation
            with np.errstate(over="ignore", under="ignore"):
                squared = np.einsum("ij,ij->i", delta, delta)
                scale = (
                    np.abs(positions[j])
                    + np.abs(positions[i])
                    + np.abs(shift_array) @ np.abs(cell)
                )
                error = (
                    128 * eps * (np.einsum("ij,ij->i", scale, scale) + cutoff * cutoff)
                )
                uncertain = np.abs(squared - cutoff * cutoff) <= np.maximum(
                    error, np.nextafter(0.0, 1.0)
                )
            if not np.isfinite(squared).all() or not np.isfinite(error).all():
                raise ValueError(
                    "reference squared-distance range overflow; rescale the case"
                )
            inside = squared < cutoff * cutoff
            for index in np.flatnonzero(uncertain):
                inside[index] = _exact_inside(
                    positions, cell, int(i[index]), int(j[index]), shift, cutoff
                )
            diagnostics["exact_boundary_checks"] += int(uncertain.sum())
            if not include_self and not any(shift):
                inside &= i != j
            if half_list:
                negative_shift = next((s < 0 for s in shift if s), True)
                inside &= (i < j) | ((i == j) & negative_shift)
            if inside.any():
                parts.append(
                    np.column_stack(
                        (
                            i[inside],
                            j[inside],
                            np.broadcast_to(shift_array, (int(inside.sum()), 3)),
                        )
                    )
                )
    return np.concatenate(parts) if parts else np.empty(
        (0, 5), dtype=np.int64
    ), diagnostics
