"""Cartesian point-cloud fixtures and independent translated-image cKDTree reference."""

from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def cell_from_parameters(lengths: list[float], angles: list[float]) -> np.ndarray:
    """Construct row vectors from a,b,c and alpha(b,c), beta(a,c), gamma(a,b)."""
    a, b, c = np.asarray(lengths, dtype=float)
    if not np.all(np.isfinite(lengths)) or min(lengths) <= 0:
        raise ValueError("cell lengths must be finite and positive")
    if not np.all(np.isfinite(angles)) or not all(0 < v < 180 for v in angles):
        raise ValueError("cell angles must be finite and strictly between 0 and 180")
    alpha, beta, gamma = np.deg2rad(angles)
    x = math.cos(beta)
    y = (math.cos(alpha) - x * math.cos(gamma)) / math.sin(gamma)
    z2 = 1 - x * x - y * y
    if z2 <= 0:
        raise ValueError("angles do not define a nonsingular triclinic cell")
    return np.array(
        [
            [a, 0, 0],
            [b * math.cos(gamma), b * math.sin(gamma), 0],
            [c * x, c * y, c * math.sqrt(z2)],
        ]
    )


def generate_cloud(
    count: int,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    distribution: str = "uniform",
    seed: int = 42,
    location: float = 0.5,
    scale: float = 0.15,
    log_mean: float = -1.0,
    log_sigma: float = 0.5,
    clusters: int = 8,
    cluster_width: float = 0.04,
    wrap_periodic: bool = True,
    dtype: str = "float64",
) -> np.ndarray:
    """Deterministically generate Cartesian points; scales are fractional units."""
    if count < 0 or seed < 0 or clusters < 1:
        raise ValueError("count/seed must be nonnegative and clusters must be positive")
    if not all(
        math.isfinite(v) for v in (location, scale, log_mean, log_sigma, cluster_width)
    ):
        raise ValueError("distribution parameters must be finite")
    if min(scale, log_sigma, cluster_width) <= 0:
        raise ValueError("scale, log-sigma and cluster-width must be positive")
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        fractional = rng.uniform(0, 1, (count, 3))
    elif distribution == "normal":
        fractional = rng.normal(location, scale, (count, 3))
    elif distribution == "lognormal":
        fractional = rng.lognormal(log_mean, log_sigma, (count, 3))
    elif distribution == "clusters":
        centers = rng.uniform(0, 1, (clusters, 3))
        labels = rng.integers(clusters, size=count)
        fractional = centers[labels] + rng.normal(0, cluster_width, (count, 3))
    else:
        raise ValueError(f"unknown distribution: {distribution}")
    if not np.isfinite(fractional).all():
        raise ValueError("distribution overflowed; reduce its parameters")
    if wrap_periodic:
        fractional[:, pbc] %= 1
    positions = np.ascontiguousarray(fractional @ cell, dtype=dtype)
    if not np.isfinite(positions).all():
        raise ValueError("Cartesian positions overflowed in the requested dtype")
    return positions


def validate_case(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray, cutoff: float
) -> None:
    if positions.ndim != 2 or positions.shape[1] != 3 or cell.shape != (3, 3):
        raise ValueError("positions must have shape (N,3) and cell (3,3)")
    if (
        positions.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or cell.dtype != positions.dtype
    ):
        raise ValueError("positions and cell must share float32 or float64 dtype")
    if pbc.shape != (3,) or pbc.dtype != np.bool_:
        raise ValueError("pbc must be a boolean array of shape (3,)")
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("positions and cell must be finite")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")


def _inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Small Gauss-Jordan solve in exact arithmetic (at most 3 by 3)."""
    n = len(matrix)
    rows = [
        row[:] + [Fraction(i == j) for j in range(n)] for i, row in enumerate(matrix)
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


def canonical_keys(keys: np.ndarray) -> np.ndarray:
    keys = np.asarray(keys, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] not in (5, 6):
        raise ValueError("edge keys must have shape (E,5) or (E,6)")
    return keys[np.lexsort(keys[:, ::-1].T)]


def compare_keys(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Compare full image identities and independently detect duplicate rows."""
    actual, expected = canonical_keys(actual), canonical_keys(expected)
    width = actual.shape[1]
    if width != expected.shape[1]:
        raise ValueError("actual and expected edge keys must have the same width")
    duplicates = int(np.all(actual[1:] == actual[:-1], axis=1).sum())
    reference_duplicates = int(np.all(expected[1:] == expected[:-1], axis=1).sum())
    missing = extra = np.empty((0, width), dtype=np.int64)
    if not np.array_equal(actual, expected):
        row_type = np.dtype([(f"k{i}", np.int64) for i in range(width)])
        actual_rows = np.ascontiguousarray(actual).view(row_type).ravel()
        expected_rows = np.ascontiguousarray(expected).view(row_type).ravel()
        missing = (
            np.setdiff1d(expected_rows, actual_rows).view(np.int64).reshape(-1, width)
        )
        extra = (
            np.setdiff1d(actual_rows, expected_rows).view(np.int64).reshape(-1, width)
        )
    return {
        "passed": not (
            len(missing) or len(extra) or duplicates or reference_duplicates
        ),
        "expected_edges": len(expected),
        "actual_edges": len(actual),
        "missing": len(missing),
        "extra": len(extra),
        "duplicates": duplicates,
        "reference_duplicates": reference_duplicates,
        "missing_examples": missing[:5].tolist(),
        "extra_examples": extra[:5].tolist(),
    }


def save_case(
    path: Path,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    metadata: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            positions=positions,
            cell=cell,
            pbc=pbc,
            cutoff=cutoff,
            metadata=json.dumps(metadata),
        )


def load_case(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict]:
    with np.load(path, allow_pickle=False) as case:
        positions, cell, pbc = (
            case[name].copy() for name in ("positions", "cell", "pbc")
        )
        cutoff = float(case["cutoff"])
        metadata = json.loads(str(case["metadata"]))
    validate_case(positions, cell, pbc, cutoff)
    return positions, cell, pbc, cutoff, metadata
