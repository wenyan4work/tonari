r"""Generate, benchmark and independently check a reusable neighbor-search case.

Install Tonari and SciPy first (SciPy is the only extra reference dependency).
From the repository root, for example::

    python -m examples.point_cloud --points 10000 --distribution uniform
    python -m examples.point_cloud --distribution clusters --clusters 8 \
        --lengths 20 18 16 --angles 75 85 65 --pbc 110 --save-case cloud.npz
    python -m examples.point_cloud --load-case cloud.npz --algorithm cell_list \
        --backend torch --device cuda:0 --repeats 31 --report timing.json
    python -m examples.point_cloud --points 2000 --distribution lognormal \
        --cell 8 0 0 3 7 0 1 2 6 --pbc 101 --seed 42

Distributions are sampled in fractional coordinates, then multiplied by the
row-vector cell. Normal/lognormal coordinates are unbounded on nonperiodic axes;
periodic coordinates are wrapped modulo one unless --no-wrap-periodic is used.
Wrapping folds the distribution; it is not rejection sampling or clipping.
Saved NPZ cases preserve the actual dtype-rounded arrays for later replay.

The CPU cKDTree reference queries lattice translations explicitly, so it retains
multiple images, distant shifts, and partial PBC in a triclinic cell. Translation
bounds use small exact rational solves independent of Tonari. Tree queries are
padded for floating-point roundoff, then filtered by strict squared distance;
near-boundary candidates are resolved with Fraction arithmetic. This practical
reference is not a certified implementation of SciPy's floating-point tree.
Native Tonari FP32/FP64 evaluation can disagree at exact/near cutoff boundaries;
any such mismatch is reported as a failure, never hidden by a tolerance.

Timings cover complete resident-input neighbor_list('ijS', ...) calls, including
output allocation and (for CUDA) completion, excluding input transfer, generation,
verification, sorting and file I/O. Raw timings and environment are retained in
--report. Reference time is a separate one-shot CPU check, not a speedup claim.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import subprocess
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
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
    if keys.ndim != 2 or keys.shape[1] != 5:
        raise ValueError("edge keys must have shape (E,5)")
    return keys[np.lexsort(keys[:, ::-1].T)]


def compare_keys(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Compare full image identities and independently detect duplicate rows."""
    actual, expected = canonical_keys(actual), canonical_keys(expected)
    duplicates = int(np.all(actual[1:] == actual[:-1], axis=1).sum())
    reference_duplicates = int(np.all(expected[1:] == expected[:-1], axis=1).sum())
    row_type = np.dtype([(f"k{i}", np.int64) for i in range(5)])
    actual_rows = np.ascontiguousarray(actual).view(row_type).ravel()
    expected_rows = np.ascontiguousarray(expected).view(row_type).ravel()
    missing = np.setdiff1d(expected_rows, actual_rows)
    extra = np.setdiff1d(actual_rows, expected_rows)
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
        "missing_examples": missing[:5].view(np.int64).reshape(-1, 5).tolist(),
        "extra_examples": extra[:5].view(np.int64).reshape(-1, 5).tolist(),
    }


def benchmark(
    call: Callable,
    synchronize: Callable,
    warmup_seconds: float,
    warmup_calls: int,
    repeats: int,
) -> tuple[tuple, dict]:
    if (
        not math.isfinite(warmup_seconds)
        or warmup_seconds < 0
        or warmup_calls < 1
        or repeats < 1
    ):
        raise ValueError(
            "warmup-seconds must be nonnegative; warmup-calls/repeats must be positive"
        )
    synchronize()
    start, count = time.perf_counter(), 0
    while count < warmup_calls or time.perf_counter() - start < warmup_seconds:
        output = call()
        synchronize()
        del output
        count += 1
    samples = []
    for repeat in range(repeats):
        synchronize()
        start_ns = time.perf_counter_ns()
        output = call()
        synchronize()
        samples.append((time.perf_counter_ns() - start_ns) / 1e6)
        if repeat != repeats - 1:
            del output
    p10, p90 = np.percentile(samples, [10, 90])
    median = float(np.median(samples))
    if repeats < 5 or (p90 - p10) > 0.2 * median:
        warnings.warn(
            "Timing samples are few or variable; increase warmup/repeats and control CPU/GPU load.",
            stacklevel=2,
        )
    return output, {
        "warmup_calls": count,
        "samples_ms": samples,
        "median_ms": median,
        "minimum_ms": min(samples),
        "p10_ms": float(p10),
        "p90_ms": float(p90),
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


def environment_info() -> dict:
    """Record implementation and hardware provenance."""
    import tonari

    info = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "tonari": tonari.__version__,
        "tonari_path": str(Path(tonari.__file__).resolve()),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        info["cpu"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            info["cpu"],
        )
    try:
        from tonari import _build_info
    except ImportError:
        info["build"] = None
    else:
        info["build"] = {
            name: getattr(_build_info, name)
            for name in dir(_build_info)
            if name.startswith("BUILD_")
        }
    try:
        root = Path(__file__).resolve().parents[1]
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        info.update(
            example_repository_revision=revision.stdout.strip(),
            example_repository_dirty=bool(status.stdout),
        )
    except (OSError, subprocess.CalledProcessError):
        info.update(example_repository_revision=None, example_repository_dirty=None)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--points", type=int, default=10000)
    parser.add_argument(
        "--distribution",
        choices=["uniform", "normal", "lognormal", "clusters"],
        default="uniform",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--location",
        type=float,
        default=0.5,
        help="normal mean in fractional coordinates",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.15,
        help="normal standard deviation in fractional coordinates",
    )
    parser.add_argument("--log-mean", type=float, default=-1)
    parser.add_argument("--log-sigma", type=float, default=0.5)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument(
        "--cluster-width",
        type=float,
        default=0.04,
        help="cluster standard deviation in fractional coordinates",
    )
    parser.add_argument(
        "--wrap-periodic", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--lengths", type=float, nargs=3, metavar=("A", "B", "C"))
    parser.add_argument(
        "--angles",
        type=float,
        nargs=3,
        metavar=("ALPHA", "BETA", "GAMMA"),
        help="degrees; defaults to 90 90 90",
    )
    parser.add_argument(
        "--cell", type=float, nargs=9, help="nine Cartesian entries in row-vector order"
    )
    parser.add_argument(
        "--pbc",
        choices=["0", "1", "2", "3"] + [f"{i:03b}" for i in range(8)],
        default="111",
        help="bit mask, or 0/1/2/3 periodic rows (none/x/xy/xyz)",
    )
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument(
        "--cutoff",
        type=float,
        help="defaults to saved value, or 1.0 for generated cases",
    )
    parser.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    parser.add_argument(
        "--device", default="cpu", help="cpu or CUDA device, e.g. cuda:0; Torch only"
    )
    parser.add_argument(
        "--algorithm", choices=["auto", "brute_force", "cell_list"], default="auto"
    )
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--half-list", action="store_true")
    parser.add_argument("--include-self", action="store_true")
    parser.add_argument("--warmup-seconds", type=float, default=0.5)
    parser.add_argument("--warmup-calls", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--reference-workers", type=int, default=1)
    parser.add_argument("--max-reference-shifts", type=int, default=100000)
    parser.add_argument("--max-reference-candidates", type=int, default=5000000)
    parser.add_argument("--query-chunk", type=int, default=2048)
    parser.add_argument(
        "--save-case",
        type=Path,
        help="save actual arrays; refuses to overwrite an existing file",
    )
    parser.add_argument(
        "--load-case",
        type=Path,
        help="replay arrays/cell/PBC/dtype; generation options are ignored",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="optional JSON report including raw samples and verification",
    )
    args = parser.parse_args()
    try:
        if args.load_case:
            positions, cell, pbc, saved_cutoff, generation = load_case(args.load_case)
            cutoff = saved_cutoff if args.cutoff is None else args.cutoff
        else:
            if args.cell and (args.lengths or args.angles):
                raise ValueError("use --cell or --lengths/--angles, not both")
            cell = (
                np.asarray(args.cell, dtype=args.dtype).reshape(3, 3)
                if args.cell
                else cell_from_parameters(
                    args.lengths or [20, 20, 20], args.angles or [90, 90, 90]
                ).astype(args.dtype)
            )
            mask = {"0": "000", "1": "100", "2": "110", "3": "111"}.get(
                args.pbc, args.pbc
            )
            pbc = np.array([v == "1" for v in mask])
            generation = {
                key: getattr(args, key)
                for key in (
                    "distribution",
                    "seed",
                    "location",
                    "scale",
                    "log_mean",
                    "log_sigma",
                    "clusters",
                    "cluster_width",
                    "wrap_periodic",
                    "dtype",
                )
            }
            positions = generate_cloud(args.points, cell, pbc, **generation)
            cutoff = args.cutoff if args.cutoff is not None else 1.0
        validate_case(positions, cell, pbc, cutoff)
        if args.save_case:
            save_case(args.save_case, positions, cell, pbc, cutoff, generation)
        import scipy

        from tonari import neighbor_list

        def synchronize():
            pass

        environment = environment_info()
        inputs = (positions, cell, pbc)
        if args.backend == "torch":
            import torch

            device = torch.device(args.device)
            if device.type not in ("cpu", "cuda"):
                raise ValueError("this example supports CPU or CUDA devices")
            inputs = tuple(torch.as_tensor(v, device=device) for v in inputs)
            if device.type == "cuda":

                def synchronize():
                    torch.cuda.synchronize(device)

                environment["gpu"] = torch.cuda.get_device_name(device)
            environment.update(torch=torch.__version__, cuda=torch.version.cuda)
        elif args.device != "cpu":
            raise ValueError("NumPy backend requires --device cpu")

        def call():
            return neighbor_list(
                "ijS",
                *inputs,
                cutoff,
                algorithm=args.algorithm,
                cpu_threads=args.cpu_threads,
                half_list=args.half_list,
                include_self=args.include_self,
            )

        print(
            f"{len(positions)} points; {args.backend}/{args.device}; {positions.dtype}; PBC={pbc.astype(int).tolist()}; cutoff={cutoff}",
            flush=True,
        )
        output, timing = benchmark(
            call, synchronize, args.warmup_seconds, args.warmup_calls, args.repeats
        )
        arrays = (
            [v.detach().cpu().numpy() for v in output]
            if args.backend == "torch"
            else output
        )
        actual = np.column_stack(arrays)
        print(
            f"Tonari: {len(actual)} edges, median {timing['median_ms']:.3f} ms, P10/P90 {timing['p10_ms']:.3f}/{timing['p90_ms']:.3f} ms; verifying...",
            flush=True,
        )
        started = time.perf_counter()
        expected, diagnostics = ckdtree_reference(
            positions,
            cell,
            pbc,
            cutoff,
            half_list=args.half_list,
            include_self=args.include_self,
            max_shifts=args.max_reference_shifts,
            max_candidates=args.max_reference_candidates,
            chunk_size=args.query_chunk,
            workers=args.reference_workers,
        )
        reference_ms = (time.perf_counter() - started) * 1000
        verification = compare_keys(actual, expected)
        print(
            f"Reference: {reference_ms:.3f} ms; {diagnostics['translations']} translations, "
            f"{diagnostics['candidates']} candidates",
            flush=True,
        )
        environment["scipy"] = scipy.__version__
        report = {
            "generation": generation,
            "case": {
                "points": len(positions),
                "cell": cell.tolist(),
                "pbc": pbc.tolist(),
                "dtype": str(positions.dtype),
                "cutoff": cutoff,
                "loaded_from": str(args.load_case) if args.load_case else None,
            },
            "run": {
                "backend": args.backend,
                "device": args.device,
                "algorithm_requested": args.algorithm,
                "cpu_threads": args.cpu_threads,
                "half_list": args.half_list,
                "include_self": args.include_self,
                "quantities": "ijS",
                "timing_scope": "resident-input public call through completion; generation, transfer and verification excluded",
                "warmup_seconds": args.warmup_seconds,
                "repeats": args.repeats,
            },
            "environment": environment,
            "tonari_timing": timing,
            "reference": {
                **diagnostics,
                "wall_ms": reference_ms,
                "workers": args.reference_workers,
            },
            "verification": verification,
        }
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(verification, indent=2))
        return 0 if verification["passed"] else 1
    except (ValueError, RuntimeError, ImportError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
