"""Measure and verify the local Python CPU and CUDA neighbor searches."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np

from benchmarks.memory import (
    DEFAULT_SCALE_SIZES,
    check_memory,
    estimate_ckdtree_host_bytes,
    estimate_cloud_host_bytes,
    estimate_cpu_host_bytes,
    estimate_cuda_memory_bytes,
    is_oom_error,
)
from tests.support.ckdtree_reference import ckdtree_reference
from tests.support.clouds import (
    canonical_keys,
    compare_keys,
    generate_cloud,
    load_case,
    validate_case,
)
from tests.support.pymatgen_reference import pymatgen_neighbor_list
from tonari import NeighborList, SearchBudget, cuda_enabled, neighbor_list

DEFAULT_SIZES = DEFAULT_SCALE_SIZES
DEFAULT_THREADS = (1, 4)
WORKLOADS = {
    "nonperiodic": ((6, 0, 0), (0, 6, 0), (0, 0, 6)),
    "skew-periodic": ((6, 0, 0), (2, 6, 0), (1, 1, 6)),
}
DIAGNOSTICS = (
    "brute_force_sources",
    "cell_list_sources",
    "tensor_core_sources",
    "candidates",
    "exact_resolutions",
    "images",
    "target_nodes",
    "device_storage_bytes",
    "device_source_bytes",
    "gpu_search_ns",
)


@dataclass(frozen=True)
class Case:
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    cutoff: float

    def inputs(self) -> dict:
        return {
            "points": len(self.positions),
            "dtype": str(self.positions.dtype),
            "cell": self.cell.tolist(),
            "pbc": self.pbc.tolist(),
            "cutoff": self.cutoff,
        }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--sizes", type=int, nargs="+", help="atom counts for a sweep")
    cases.add_argument("--points", type=int, help="atom count for a single cloud")
    cases.add_argument("--input", type=Path, help="replay a saved point-cloud NPZ")
    generated = parser.add_argument_group("generated cloud options")
    generated.add_argument("--workload", choices=tuple(WORKLOADS))
    generated.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        help="position dtype (default: float64)",
    )
    generated.add_argument("--seed", type=int, help="random seed (default: 42)")
    generated.add_argument("--cutoff", type=float, help="search cutoff (default: 1.0)")
    parser.add_argument(
        "--reference", choices=("ckdtree", "pymatgen", "both"), default="ckdtree"
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--threads", type=int, nargs="+", help="CPU thread counts (default: 1 4)"
    )
    parser.add_argument("--device", type=int, help="CUDA device index (default: 0)")
    parser.add_argument(
        "--algorithm",
        choices=("auto", "brute_force", "cell_list", "experimental_tensor_core"),
        default="auto",
    )
    parser.add_argument("--half-list", action="store_true")
    parser.add_argument("--include-self", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--host-memory-gib",
        type=float,
        help="override detected host memory limit in GiB (for OOM testing)",
    )
    parser.add_argument(
        "--gpu-memory-gib",
        type=float,
        help="override detected GPU memory limit in GiB (for OOM testing)",
    )
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if (args.sizes and min(args.sizes) < 1) or (
        args.points is not None and args.points < 1
    ):
        parser.error("generated clouds must have a positive atom count")
    if (args.seed is not None and args.seed < 0) or (
        args.cutoff is not None and (not math.isfinite(args.cutoff) or args.cutoff <= 0)
    ):
        parser.error("seed must be nonnegative and cutoff must be finite and positive")
    if args.threads and min(args.threads) < 1:
        parser.error("thread counts must be positive")
    if args.backend == "cuda" and args.threads is not None:
        parser.error("--threads requires --backend cpu")
    if args.device is not None and (args.backend != "cuda" or args.device < 0):
        parser.error("--device requires --backend cuda and a nonnegative device index")
    if args.algorithm == "experimental_tensor_core" and args.backend != "cuda":
        parser.error("--algorithm experimental_tensor_core requires --backend cuda")
    if args.input is not None and any(
        value is not None
        for value in (args.workload, args.dtype, args.seed, args.cutoff)
    ):
        parser.error(
            "--workload, --dtype, --seed, and --cutoff only apply to generated cases"
        )
    if args.reference != "ckdtree" and all(
        value is None for value in (args.sizes, args.points, args.input)
    ):
        parser.error("pymatgen requires explicit --sizes, --points, or --input")
    return args


def _case_specs(args: argparse.Namespace) -> Iterator[dict]:
    if args.input is not None:
        yield {"input": str(args.input)}
        return
    if args.points is not None:
        sizes = (args.points,)
        workloads = (args.workload or "skew-periodic",)
    else:
        sizes = args.sizes or DEFAULT_SIZES
        workloads = (args.workload,) if args.workload else tuple(WORKLOADS)
    for count in sizes:
        for workload in workloads:
            yield {
                "points": count,
                "workload": workload,
                "dtype": args.dtype or "float64",
                "seed": 42 if args.seed is None else args.seed,
                "cutoff": args.cutoff or 1.0,
            }


def _load_cloud(spec: dict) -> Case:
    if "input" in spec:
        positions, cell, pbc, cutoff, _ = load_case(Path(spec["input"]))
        return Case(positions, cell, pbc, cutoff)
    count, workload, dtype = spec["points"], spec["workload"], spec["dtype"]
    base_cell = np.asarray(WORKLOADS[workload], dtype=np.float64)
    pbc = np.full(3, workload == "skew-periodic", dtype=np.bool_)
    scale = (count / 128) ** (1 / 3)
    cell = (base_cell * scale).astype(dtype)
    positions = generate_cloud(count, cell, pbc, seed=spec["seed"], dtype=dtype)
    validate_case(positions, cell, pbc, spec["cutoff"])
    return Case(positions, cell, pbc, spec["cutoff"])


def _native_search(
    case: Case, settings: dict, policy: dict
) -> Callable[[], NeighborList]:
    n = len(case.positions)
    budget = SearchBudget(
        images=max(1 << 24, 1024),
        nodes=max(1 << 22, n * 8),
        edges=max(1 << 26, n * 64),
    )
    return partial(
        neighbor_list,
        case.positions,
        case.cutoff,
        cell=case.cell,
        pbc=case.pbc,
        vectors=True,
        distances=False,
        budget=budget,
        **settings,
        **policy,
    )


def _single_structure(keys: np.ndarray) -> np.ndarray:
    return np.column_stack((np.zeros(len(keys), dtype=np.int64), keys))


def _native_keys(output: NeighborList) -> np.ndarray:
    return np.column_stack(
        (output.structure, output.source, output.target, output.shifts)
    )


def _read_output(name: str, output) -> tuple[np.ndarray, dict]:
    if name == "tonari":
        if output.vectors is None or output.vectors.shape != (len(output), 3):
            raise ValueError(
                f"expected vectors of shape {(len(output), 3)}, got {None if output.vectors is None else output.vectors.shape}"
            )
        diagnostics = {
            field: getattr(output.diagnostics, field) for field in DIAGNOSTICS
        }
        return _native_keys(output), diagnostics
    if name == "ckdtree":
        keys, diagnostics = output
        return _single_structure(keys), diagnostics
    pairs, shifts = output
    return _single_structure(np.column_stack((pairs, shifts))), {}


def _key_issues(keys: np.ndarray) -> dict:
    if keys.ndim != 2 or keys.shape[1] != 6 or keys.dtype.kind != "i":
        raise ValueError("topology must contain six signed integer columns")
    invalid_structures = keys[:, 0] != 0
    sorted_keys = canonical_keys(keys)
    return {
        "invalid_structure_ids": int(invalid_structures.sum()),
        "invalid_structure_examples": keys[invalid_structures][:5].tolist(),
        "duplicates": int(np.all(sorted_keys[1:] == sorted_keys[:-1], axis=1).sum()),
    }


def _error(exc: Exception, **details) -> dict:
    return {"type": type(exc).__name__, "message": str(exc), **details}


def _timing(samples: list[float | None], atoms: int, edges: int | None) -> dict:
    elapsed = [sample for sample in samples if sample is not None]
    middle = median(elapsed) if elapsed else None
    q1, _, q3 = (
        quantiles(elapsed, n=4, method="inclusive")
        if len(elapsed) > 1
        else [middle] * 3
    )
    return {
        "samples_seconds": samples,
        "median_seconds": middle,
        "iqr_seconds": q3 - q1 if middle is not None else None,
        "atoms_per_second": atoms / middle if middle else None,
        "edges_per_second": edges / middle if middle and edges is not None else None,
    }


def _measure(
    calls: dict[str, Callable],
    points: int,
    warmups: int,
    repeats: int,
) -> tuple[dict, dict, str]:
    methods = tuple(calls)
    samples = {name: [] for name in methods}
    measurements = {name: [] for name in methods}
    errors = {name: [] for name in methods}
    comparisons = {name: [] for name in methods if name != "tonari"}

    for phase, rounds in (("warmup", warmups), ("measurement", repeats)):
        for index in range(rounds):
            keys = {}
            offset = index % len(methods)
            for name in methods[offset:] + methods[:offset]:
                elapsed = None
                try:
                    if phase == "warmup":
                        calls[name]()
                        continue
                    start = perf_counter_ns()
                    output = calls[name]()
                    stop = perf_counter_ns()
                    elapsed = (stop - start) / 1e9
                    topology, diagnostics = _read_output(name, output)
                    del output
                    issues = _key_issues(topology)
                    keys[name] = topology
                    measurements[name].append(
                        {
                            "repetition": index + 1,
                            "edges": len(topology),
                            **issues,
                            "diagnostics": diagnostics,
                        }
                    )
                except Exception as exc:
                    errors[name].append(_error(exc, phase=phase, repetition=index + 1))
                if phase == "measurement":
                    samples[name].append(elapsed)

            if phase == "measurement":
                for name, checks in comparisons.items():
                    result = {"passed": False, "status": "incomplete"}
                    if "tonari" in keys and name in keys:
                        try:
                            result = compare_keys(keys["tonari"], keys[name])
                        except Exception as exc:
                            result["error"] = _error(exc, phase="comparison")
                        else:
                            result["status"] = (
                                "passed" if result["passed"] else "failed"
                            )
                    checks.append({"repetition": index + 1, **result})

    reports = {}
    for name in methods:
        successful = measurements[name]
        edge_counts = [result["edges"] for result in successful]
        issues = any(
            result["invalid_structure_ids"] or result["duplicates"]
            for result in successful
        )
        reports[name] = {
            **_timing(
                samples[name], points, median(edge_counts) if edge_counts else None
            ),
            "measurements": successful,
            "errors": errors[name],
            "status": "failed"
            if issues
            else "incomplete"
            if errors[name]
            else "passed",
        }
        if name == "tonari":
            step3_secs = [
                m["diagnostics"]["gpu_search_ns"] / 1e9
                for m in successful
                if m["diagnostics"].get("gpu_search_ns", 0) > 0
            ]
            if step3_secs:
                s3_med = median(step3_secs)
                s3_q1, _, s3_q3 = (
                    quantiles(step3_secs, n=4, method="inclusive")
                    if len(step3_secs) > 1
                    else [s3_med] * 3
                )
                reports[name]["step3_samples_seconds"] = step3_secs
                reports[name]["step3_median_seconds"] = s3_med
                reports[name]["step3_iqr_seconds"] = s3_q3 - s3_q1
    statuses = {report["status"] for report in reports.values()}
    statuses.update(
        check["status"] for checks in comparisons.values() for check in checks
    )
    status = (
        "failed"
        if "failed" in statuses
        else "incomplete"
        if "incomplete" in statuses
        else "passed"
    )
    return reports, comparisons, status


def _estimate_compare_memory(
    points: int,
    *,
    periodic: bool,
    dtype: str,
    settings: dict,
    reference: str,
) -> tuple[int, int]:
    est_nodes = math.ceil(points * (1.95 if periodic else 1.0))
    est_edges = math.ceil(points * 3.0)
    if settings["backend"] == "cuda":
        need_host, need_gpu = estimate_cuda_memory_bytes(
            points,
            estimated_nodes=est_nodes,
            estimated_edges=est_edges,
            vectors=True,
            dtype=dtype,
        )
    else:
        need_host = estimate_cpu_host_bytes(
            points,
            estimated_nodes=est_nodes,
            estimated_edges=est_edges,
            vectors=True,
            dtype=dtype,
        )
        need_gpu = 0
    if reference in ("ckdtree", "both"):
        need_host = max(
            need_host,
            estimate_ckdtree_host_bytes(points, estimated_edges=est_edges),
        )
    return need_host, need_gpu


def _benchmark(
    case: Case,
    spec: dict,
    settings: dict,
    policy: dict,
    args: argparse.Namespace,
    *,
    host_limit: int | None = None,
    gpu_limit: int | None = None,
) -> dict:
    need_host, need_gpu = _estimate_compare_memory(
        len(case.positions),
        periodic=bool(case.pbc.any()),
        dtype=str(case.positions.dtype),
        settings=settings,
        reference=args.reference,
    )
    remaining_host = (
        max(0, host_limit - case.positions.nbytes) if host_limit is not None else None
    )
    oom = check_memory(
        need_host,
        need_gpu=need_gpu,
        device=settings.get("device", 0),
        host_available_bytes=remaining_host,
        gpu_available_bytes=gpu_limit,
    )
    if oom is not None:
        kind, reason = oom
        return {
            "case": {**spec, **case.inputs()},
            "tonari_settings": settings,
            "status": "oom",
            "oom_kind": kind,
            "oom_reason": reason,
        }
    inputs = (case.positions, case.cell, case.pbc, case.cutoff)
    calls = {"tonari": _native_search(case, settings, policy)}
    if args.reference in ("ckdtree", "both"):
        calls["ckdtree"] = partial(
            ckdtree_reference,
            *inputs,
            max_candidates=max(5_000_000, len(case.positions) * 512),
            **policy,
        )
    if args.reference in ("pymatgen", "both"):
        calls["pymatgen"] = partial(pymatgen_neighbor_list, *inputs, **policy)
    methods, comparisons, status = _measure(
        calls, len(case.positions), args.warmup, args.repeats
    )
    return {
        "case": {**spec, **case.inputs()},
        "tonari_settings": settings,
        "methods": methods,
        "comparisons": comparisons,
        "status": status,
    }


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.backend == "cuda":
        settings = [
            {"backend": "cuda", "device": args.device or 0, "algorithm": args.algorithm}
        ]
    else:
        settings = [
            {"backend": "cpu", "threads": count, "algorithm": args.algorithm}
            for count in dict.fromkeys(args.threads or DEFAULT_THREADS)
        ]
    policy = {"half_list": args.half_list, "include_self": args.include_self}
    host_limit = (
        int(args.host_memory_gib * (1024**3))
        if args.host_memory_gib is not None
        else None
    )
    gpu_limit = (
        int(args.gpu_memory_gib * (1024**3))
        if args.gpu_memory_gib is not None
        else None
    )
    rows = []
    for spec in _case_specs(args):
        gc.collect()
        if "points" in spec:
            cloud_bytes = estimate_cloud_host_bytes(spec["points"], spec["dtype"])
            oom = check_memory(cloud_bytes, host_available_bytes=host_limit)
            if oom is not None:
                kind, reason = oom
                rows.extend(
                    {
                        "case": spec,
                        "tonari_settings": config,
                        "status": "oom",
                        "oom_kind": kind,
                        "oom_reason": reason,
                    }
                    for config in settings
                )
                continue
        try:
            case = _load_cloud(spec)
        except Exception as exc:
            if is_oom_error(exc):
                rows.extend(
                    {
                        "case": spec,
                        "tonari_settings": config,
                        "status": "oom",
                        "oom_kind": "host",
                        "oom_reason": str(exc) or "host memory exhausted",
                    }
                    for config in settings
                )
            else:
                rows.extend(
                    {
                        "case": spec,
                        "tonari_settings": config,
                        "status": "incomplete",
                        "error": _error(exc, phase="input"),
                    }
                    for config in settings
                )
        else:
            rows.extend(
                _benchmark(
                    case,
                    spec,
                    config,
                    policy,
                    args,
                    host_limit=host_limit,
                    gpu_limit=gpu_limit,
                )
                for config in settings
            )
            del case
            gc.collect()

    passed = all(row["status"] in ("passed", "oom") for row in rows)
    report = {
        "versions": {
            "python": platform.python_version(),
            **{
                name: _version(name)
                for name in ("tonari", "numpy", "scipy", "pymatgen", "pymatgen-core")
            },
        },
        "execution": {
            "platform": platform.platform(),
            "cuda_enabled": cuda_enabled,
            "reference": args.reference,
            "ckdtree_workers": 1,
            "vectors": True,
            "warmups": args.warmup,
            "repeats": args.repeats,
            **policy,
        },
        "rows": rows,
        "passed": passed,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
