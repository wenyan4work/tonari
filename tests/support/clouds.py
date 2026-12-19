"""Cartesian point-cloud fixtures and NPZ replay helpers for tests and benchmarks."""

from __future__ import annotations

import json
import math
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
