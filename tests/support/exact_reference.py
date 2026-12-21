"""Independent exact topology oracle for small represented-input fixtures.

This deliberately slow test helper performs no wrapping and does not depend on
Tonari's geometry, candidate generation, or cutoff code.  Its finite candidate
bounds follow from A B = I: for d = r_j - r_i and a valid shift n,
|(d B)_a + n_a| < cutoff * ||B[:, a]||_2 <= cutoff * ||B[:, a]||_1.
All of these operations, including floor and ceiling, are rational and exact.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import ceil, floor, isfinite, prod

import numpy as np


class OracleResourceError(RuntimeError):
    """A fixture exceeded an explicit exact-oracle resource budget."""


def _fraction(value: float | np.floating) -> Fraction:
    return Fraction.from_float(float(value))


def _right_inverse(active: list[list[Fraction]]) -> list[list[Fraction]]:
    """Compute A.T @ inverse(A @ A.T), entirely in rational arithmetic."""
    rank = len(active)
    gram = [
        [
            sum((a * b for a, b in zip(row, other, strict=True)), Fraction())
            for other in active
        ]
        for row in active
    ]
    augmented = [
        row + [Fraction(int(i == j)) for j in range(rank)] for i, row in enumerate(gram)
    ]
    for col in range(rank):
        pivot = next((row for row in range(col, rank) if augmented[row][col]), None)
        if pivot is None:
            raise ValueError(
                "active periodic cell vectors must be linearly independent"
            )
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        augmented[col] = [value / divisor for value in augmented[col]]
        for row in range(rank):
            if row != col:
                factor = augmented[row][col]
                augmented[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(
                        augmented[row], augmented[col], strict=True
                    )
                ]
    inverse = [row[rank:] for row in augmented]
    return [
        [
            sum((active[i][cart] * inverse[i][j] for i in range(rank)), Fraction())
            for j in range(rank)
        ]
        for cart in range(3)
    ]


def exact_neighbor_list(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    batch_ptr: np.ndarray | None = None,
    *,
    half_list: bool = False,
    include_self: bool = False,
    max_candidates: int = 1_000_000,
    max_edges: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact represented-input pair and shift arrays for small fixtures.

    ``max_candidates`` bounds the total pair/image combinations enumerated;
    ``max_edges`` bounds emitted edges. Exceeding either raises before returning
    any arrays. Public shifts are checked against the int32 output contract.
    """
    if (
        not isinstance(positions, np.ndarray)
        or positions.ndim != 2
        or positions.shape[1] != 3
    ):
        raise ValueError("positions must have shape (N, 3)")
    if positions.dtype not in (np.float32, np.float64):
        raise ValueError("positions must have float32 or float64 dtype")
    if not isinstance(cell, np.ndarray) or cell.dtype != positions.dtype:
        raise ValueError("cell and positions must have the same floating dtype")
    if not isinstance(pbc, np.ndarray) or pbc.dtype != np.bool_:
        raise ValueError("pbc must have bool dtype")
    if batch_ptr is None:
        if cell.shape != (3, 3) or pbc.shape != (3,):
            raise ValueError(
                "single-structure cell and pbc must have shapes (3, 3) and (3,)"
            )
        cell, pbc = cell[None], pbc[None]
        batch_ptr = np.array([0, len(positions)], dtype=np.int64)
    if (
        not isinstance(batch_ptr, np.ndarray)
        or batch_ptr.dtype != np.int64
        or batch_ptr.ndim != 1
        or len(batch_ptr) == 0
    ):
        raise ValueError("batch_ptr must have dtype int64 and shape (B + 1,)")
    batch_count = len(batch_ptr) - 1
    if cell.shape != (batch_count, 3, 3) or pbc.shape != (batch_count, 3):
        raise ValueError("batched cell and pbc have incompatible shapes")
    if (
        batch_ptr[0] != 0
        or batch_ptr[-1] != len(positions)
        or np.any(batch_ptr[1:] < batch_ptr[:-1])
    ):
        raise ValueError("invalid batch_ptr boundaries")
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("positions and cell must contain only finite values")
    cutoff = float(cutoff)
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    if any(
        isinstance(n, bool) or not isinstance(n, int) or n < 0
        for n in (max_candidates, max_edges)
    ):
        raise ValueError("oracle budgets must be nonnegative integers")

    radius = _fraction(cutoff)
    radius_squared = radius * radius
    rational_positions = [[_fraction(x) for x in row] for row in positions]
    pairs: list[tuple[int, int]] = []
    shifts: list[tuple[int, int, int]] = []
    candidate_count = 0
    shift_min, shift_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    for batch in range(batch_count):
        start, stop = int(batch_ptr[batch]), int(batch_ptr[batch + 1])
        rational_cell = [[_fraction(x) for x in row] for row in cell[batch]]
        active_axes = [axis for axis in range(3) if pbc[batch, axis]]
        active_cell = [rational_cell[axis] for axis in active_axes]
        dual = _right_inverse(active_cell) if active_axes else []
        if start == stop:
            continue
        reaches = [
            radius * sum((abs(dual[cart][col]) for cart in range(3)), Fraction())
            for col in range(len(active_axes))
        ]
        for i in range(start, stop):
            for j in range(start, stop):
                if half_list and i > j:
                    continue
                delta = [
                    rational_positions[j][cart] - rational_positions[i][cart]
                    for cart in range(3)
                ]
                ranges = [range(1) for _ in range(3)]
                for col, axis in enumerate(active_axes):
                    z = sum(
                        (delta[cart] * dual[cart][col] for cart in range(3)), Fraction()
                    )
                    ranges[axis] = range(
                        ceil(-z - reaches[col]), floor(-z + reaches[col]) + 1
                    )
                # Avoid len(range): exact bounds can exceed Py_ssize_t even
                # when the configured candidate budget is tiny.
                count = prod(max(0, r.stop - r.start) for r in ranges)
                if count > max_candidates - candidate_count:
                    raise OracleResourceError(
                        f"oracle candidate budget exceeded: need at least {candidate_count + count}, limit {max_candidates}"
                    )
                candidate_count += count
                for shift in product(*ranges):
                    key = (i, j, *shift)
                    reverse = (j, i, *(-x for x in shift))
                    if key == reverse and not include_self:
                        continue
                    if half_list and key > reverse:
                        continue
                    displacement = [
                        delta[cart]
                        + sum(
                            (
                                shift[axis] * rational_cell[axis][cart]
                                for axis in range(3)
                            ),
                            Fraction(),
                        )
                        for cart in range(3)
                    ]
                    if sum((d * d for d in displacement), Fraction()) >= radius_squared:
                        continue
                    if any(
                        component < shift_min or component > shift_max
                        for component in shift
                    ):
                        raise OverflowError("oracle output shift exceeds int32 range")
                    if len(pairs) >= max_edges:
                        raise OracleResourceError(
                            f"oracle edge budget exceeded: limit {max_edges}"
                        )
                    pairs.append((i, j))
                    shifts.append(shift)
    return (
        np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        np.asarray(shifts, dtype=np.int32).reshape(-1, 3),
    )
