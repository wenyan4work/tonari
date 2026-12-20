"""Complete performance and scaling benchmark suite for Tonari (pure-CUDA, GPU-resident).

Monitors performance and verifies exact full-key correctness across:
- point counts N as powers of 2 from 65,536 (2^16) to 65,536 * 1024 (2^26),
- point distributions (uniform, clustered, normal, unwrapped multi-cell),
- unit cell shapes and partial periodicity (0P, 1P wire, 2P slab, anisotropic,
  skew triclinic, heavily skewed non-reduced triclinic), and
- search parameters (cutoffs, multi-image r_c > L, FP32/FP64, half_list,
  include_self, vectors/distances, ordering, and algorithms).

Automatically skips and marks benchmarks as OOM when host RAM or GPU VRAM
is insufficient.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from typing import Literal

import numpy as np

from benchmarks.memory import (
    ALL_SCALE_SIZES,
    DEFAULT_SCALE_SIZES,
    MAX_SCALE_POINTS,
    MIN_SCALE_POINTS,
    available_gpu_memory_bytes,
    available_host_memory_bytes,
    check_memory,
    estimate_ckdtree_host_bytes,
    estimate_cloud_host_bytes,
    estimate_cuda_memory_bytes,
    format_bytes,
    gpu_device_info,
    is_oom_error,
)
from tests.support.ckdtree_reference import ckdtree_reference
from tests.support.clouds import compare_keys, generate_cloud
from tonari import NeighborList, SearchBudget, neighbor_list, to_device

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
class Scenario:
    group: str
    name: str
    points: int
    base_cell: tuple[tuple[float, float, float], ...]
    pbc: tuple[bool, bool, bool]
    cutoff: float = 1.0
    dtype: Literal["float32", "float64"] = "float64"
    distribution: Literal["uniform", "normal", "clusters"] = "uniform"
    wrap_periodic: bool = True
    scale: float = 0.15
    clusters: int = 8
    cluster_width: float = 0.05
    scale_mode: Literal["isotropic", "slab_fixed_x", "none"] = "isotropic"
    half_list: bool = False
    include_self: bool = False
    vectors: bool = True
    distances: bool = False
    ordering: Literal["unspecified", "source", "lexicographic"] = "unspecified"
    algorithm: Literal["auto", "brute_force", "cell_list"] = "auto"
    tensor_core: bool = False
    quadratic: bool = False
    seed: int = 42


CUBIC_CELL = ((6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, 0.0, 6.0))
WIRE_CELL = ((6.0, 1.0, 0.5), (0.0, 6.0, 0.0), (0.0, 0.0, 6.0))
SLAB_CELL = ((6.0, 0.0, 0.0), (2.0, 6.0, 0.5), (0.0, 0.0, 6.0))
ANISO_CELL = ((3.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, 0.0, 12.0))
SKEW_CELL = ((6.0, 0.0, 0.0), (2.0, 6.0, 0.0), (1.0, 1.0, 6.0))
HIGH_SKEW_CELL = ((6.0, 0.0, 0.0), (12.0, 4.0, 0.0), (6.0, 3.0, 6.0))
# Fixed short x-axis (L_x = 1.5 < cutoff = 2.0) forces multi-image shifts
# outside [-1, 1]^3 while y/z scale with sqrt(N) to maintain constant density.
MULTI_IMAGE_CELL = ((1.5, 0.0, 0.0), (0.5, 6.0, 0.0), (0.25, 0.25, 6.0))


def build_scenarios(
    profile: Literal["quick", "standard", "full"] = "standard",
    *,
    include_tensor_core: bool = True,
) -> list[Scenario]:
    """Return structured benchmark scenarios with N as powers of 2 in [65536, 65536*1024]."""
    if profile == "quick":
        scaling_sizes: tuple[int, ...] = (MIN_SCALE_POINTS,)
        mid_n = MIN_SCALE_POINTS
        algo_n = MIN_SCALE_POINTS
        include_brute_force = False
    elif profile == "standard":
        scaling_sizes = DEFAULT_SCALE_SIZES
        mid_n = MIN_SCALE_POINTS
        algo_n = MIN_SCALE_POINTS
        include_brute_force = True
    else:
        scaling_sizes = ALL_SCALE_SIZES
        mid_n = MIN_SCALE_POINTS * 4
        algo_n = MIN_SCALE_POINTS
        include_brute_force = True

    scenarios: list[Scenario] = []

    # 1. Fixed-density scaling with point count (mix of half_list=False and half_list=True).
    for n in scaling_sizes:
        scenarios.append(
            Scenario(
                "scaling",
                f"nonperiodic-N{n}",
                n,
                CUBIC_CELL,
                (False, False, False),
                half_list=False,
            )
        )
        scenarios.append(
            Scenario(
                "scaling",
                f"skew3p-N{n}",
                n,
                SKEW_CELL,
                (True, True, True),
                half_list=False,
            )
        )
        scenarios.append(
            Scenario(
                "scaling",
                f"skew3p-half-N{n}",
                n,
                SKEW_CELL,
                (True, True, True),
                half_list=True,
            )
        )

    # 2. Point distribution sensitivity (mix of half_list=False and half_list=True).
    scenarios.extend(
        [
            Scenario(
                "distribution",
                f"uniform-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                distribution="uniform",
                half_list=False,
            ),
            Scenario(
                "distribution",
                f"clustered-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                distribution="clusters",
                clusters=64,
                cluster_width=0.04,
                half_list=True,
            ),
            Scenario(
                "distribution",
                f"normal-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                distribution="normal",
                scale=0.2,
                half_list=False,
            ),
            Scenario(
                "distribution",
                f"unwrapped-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                distribution="normal",
                scale=0.35,
                wrap_periodic=False,
                half_list=True,
            ),
        ]
    )

    # 3. Unit cell shape & partial periodicity (0P / 1P / 2P / 3P, mixed half_list).
    scenarios.extend(
        [
            Scenario(
                "cell_shape",
                f"cubic-0p-N{mid_n}",
                mid_n,
                CUBIC_CELL,
                (False, False, False),
                half_list=False,
            ),
            Scenario(
                "cell_shape",
                f"wire-1p-N{mid_n}",
                mid_n,
                WIRE_CELL,
                (True, False, False),
                half_list=True,
            ),
            Scenario(
                "cell_shape",
                f"slab-2p-N{mid_n}",
                mid_n,
                SLAB_CELL,
                (True, True, False),
                half_list=False,
            ),
            Scenario(
                "cell_shape",
                f"anisotropic-3p-N{mid_n}",
                mid_n,
                ANISO_CELL,
                (True, True, True),
                half_list=True,
            ),
            Scenario(
                "cell_shape",
                f"skew-3p-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                half_list=False,
            ),
            Scenario(
                "cell_shape",
                f"high-skew-nonreduced-3p-N{mid_n}",
                mid_n,
                HIGH_SKEW_CELL,
                (True, True, True),
                half_list=True,
            ),
        ]
    )

    # 4. Search parameters: cutoffs, multi-image r_c > L, FP32, options.
    scenarios.extend(
        [
            Scenario(
                "search_params",
                f"cutoff-0.75-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                cutoff=0.75,
                half_list=True,
            ),
            Scenario(
                "search_params",
                f"cutoff-1.75-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                cutoff=1.75,
                half_list=False,
            ),
            Scenario(
                "search_params",
                f"multi-image-rc-gt-L-N{mid_n}",
                mid_n,
                MULTI_IMAGE_CELL,
                (True, True, True),
                cutoff=2.0,
                scale_mode="slab_fixed_x",
                half_list=False,
            ),
            Scenario(
                "search_params",
                f"fp32-skew-3p-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                dtype="float32",
                half_list=False,
            ),
            Scenario(
                "search_params",
                f"half-self-skew-3p-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                half_list=True,
                include_self=True,
            ),
            Scenario(
                "search_params",
                f"vectors-distances-lex-N{mid_n}",
                mid_n,
                SKEW_CELL,
                (True, True, True),
                half_list=False,
                vectors=True,
                distances=True,
                ordering="lexicographic",
            ),
        ]
    )

    # 5. Algorithms comparison at N = algo_n (mixed half_list).
    scenarios.append(
        Scenario(
            "algorithms",
            f"cell-list-N{algo_n}",
            algo_n,
            SKEW_CELL,
            (True, True, True),
            algorithm="cell_list",
            half_list=False,
        )
    )
    if include_brute_force:
        scenarios.append(
            Scenario(
                "algorithms",
                f"brute-force-N{algo_n}",
                algo_n,
                CUBIC_CELL,
                (False, False, False),
                algorithm="brute_force",
                half_list=True,
                quadratic=True,
            )
        )
    if include_tensor_core:
        scenarios.extend(
            [
                Scenario(
                    "algorithms",
                    f"cell-list-tc-fp64-N{algo_n}",
                    algo_n,
                    SKEW_CELL,
                    (True, True, True),
                    dtype="float64",
                    algorithm="cell_list",
                    tensor_core=True,
                    half_list=False,
                ),
                Scenario(
                    "algorithms",
                    f"cell-list-tc-fp32-half-N{algo_n}",
                    algo_n,
                    SKEW_CELL,
                    (True, True, True),
                    dtype="float32",
                    algorithm="cell_list",
                    tensor_core=True,
                    half_list=True,
                ),
                Scenario(
                    "algorithms",
                    f"nonperiodic-tc-N{algo_n}",
                    algo_n,
                    CUBIC_CELL,
                    (False, False, False),
                    algorithm="auto",
                    tensor_core=True,
                    half_list=True,
                ),
            ]
        )
        if include_brute_force:
            scenarios.append(
                Scenario(
                    "algorithms",
                    f"brute-force-tc-N{algo_n}",
                    algo_n,
                    CUBIC_CELL,
                    (False, False, False),
                    algorithm="brute_force",
                    tensor_core=True,
                    half_list=True,
                    quadratic=True,
                )
            )
    return scenarios


def materialize_scenario(
    scenario: Scenario,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic (positions, cell, pbc) arrays for a scenario."""
    base = np.asarray(scenario.base_cell, dtype=np.float64)
    if scenario.scale_mode == "isotropic":
        vol_ratio = abs(float(np.linalg.det(base))) / 216.0
        scale = (scenario.points / (128.0 * vol_ratio)) ** (1.0 / 3.0)
        cell = (base * scale).astype(scenario.dtype)
    elif scenario.scale_mode == "slab_fixed_x":
        target_vol = scenario.points * (216.0 / 128.0)
        base_vol = abs(float(np.linalg.det(base)))
        yz_scale = math.sqrt(target_vol / base_vol)
        scaled = base.copy()
        scaled[1, 1:] *= yz_scale
        scaled[2, 1:] *= yz_scale
        cell = scaled.astype(scenario.dtype)
    else:
        cell = base.astype(scenario.dtype)
    pbc = np.asarray(scenario.pbc, dtype=np.bool_)
    positions = generate_cloud(
        scenario.points,
        cell,
        pbc,
        distribution=scenario.distribution,
        seed=scenario.seed,
        scale=scenario.scale,
        clusters=scenario.clusters,
        cluster_width=scenario.cluster_width,
        wrap_periodic=scenario.wrap_periodic,
        dtype=scenario.dtype,
    )
    return positions, cell, pbc


def _estimate_workload(scenario: Scenario) -> tuple[int, int]:
    """Conservatively estimate (target_nodes, edges) for budget and memory checks."""
    pbc_count = sum(scenario.pbc)
    if scenario.scale_mode == "slab_fixed_x" or "high-skew" in scenario.name:
        node_factor = 3.0
    elif pbc_count == 0:
        node_factor = 1.0
    elif pbc_count == 1:
        node_factor = 1.25
    elif pbc_count == 2:
        node_factor = 1.55
    else:
        node_factor = 1.95
    est_nodes = math.ceil(scenario.points * node_factor)

    # Constant physical density is 128 / 216 atoms per unit volume.
    sphere_vol = (4.0 / 3.0) * math.pi * (scenario.cutoff**3)
    avg_deg = max(3.0, sphere_vol * (128.0 / 216.0) * 1.15)
    if scenario.distribution == "clusters":
        avg_deg *= 12.0
    elif scenario.distribution == "normal" and scenario.wrap_periodic:
        avg_deg *= 3.0
    if scenario.half_list:
        avg_deg *= 0.55
    est_edges = math.ceil(scenario.points * avg_deg)
    return est_nodes, est_edges


def _budget_for(est_nodes: int, est_edges: int) -> SearchBudget:
    return SearchBudget(
        images=max(1 << 24, 1024),
        nodes=max(1 << 22, est_nodes * 4),
        edges=max(1 << 26, est_edges * 4),
    )


def _oom_entry(kind: str, reason: str) -> dict:
    return {
        "status": "oom",
        "oom_kind": kind,
        "oom_reason": reason,
        "median_ms": None,
    }


def _oom_kind_from_error(exc: BaseException, *, is_cuda: bool) -> str:
    msg = str(exc).lower()
    if (
        is_cuda
        and ("cuda" in msg or "gpu" in msg or "device" in msg)
        and "host" not in msg
    ):
        return "gpu"
    return "host"


def _time_call(
    fn, warmup: int, repeats: int
) -> tuple[object, list[float], list[float]]:
    last = None
    for _ in range(warmup):
        last = fn()
    samples: list[float] = []
    step3_samples: list[float] = []
    for _ in range(repeats):
        t0 = perf_counter_ns()
        last = fn()
        t1 = perf_counter_ns()
        samples.append((t1 - t0) / 1e9)
        if isinstance(last, NeighborList) and last.diagnostics.gpu_search_ns > 0:
            step3_samples.append(last.diagnostics.gpu_search_ns / 1e9)
    return last, samples, step3_samples


def _summary(samples: list[float], atoms: int, edges: int) -> dict:
    med = median(samples)
    q1, _, q3 = (
        quantiles(samples, n=4, method="inclusive") if len(samples) > 1 else [med] * 3
    )
    return {
        "status": "passed",
        "median_ms": med * 1e3,
        "iqr_ms": (q3 - q1) * 1e3,
        "atoms_per_second": atoms / med if med > 0 else None,
        "edges_per_second": edges / med if med > 0 else None,
    }


def _keys_from_result(result: NeighborList) -> np.ndarray:
    return np.column_stack((result.source, result.target, result.shifts))


def run_suite(
    *,
    profile: Literal["quick", "standard", "full"] = "standard",
    groups: tuple[str, ...] | None = None,
    dtype: Literal["float32", "float64"] | None = None,
    tensor_core: bool | None = None,
    device: int = 0,
    warmup: int = 1,
    repeats: int = 5,
    verify: bool = True,
    max_verify_points: int | None = None,
    host_memory_limit_bytes: int | None = None,
    gpu_memory_limit_bytes: int | None = None,
    memory_safety_fraction: float = 0.80,
) -> dict:
    """Execute the pure-CUDA GPU-resident benchmark suite with OOM detection."""
    scenarios = build_scenarios(profile, include_tensor_core=True)
    if groups:
        allowed = set(groups)
        scenarios = [s for s in scenarios if s.group in allowed]
    if dtype is not None:
        scenarios = [replace(s, dtype=dtype) for s in scenarios]
    if tensor_core is not None:
        scenarios = [replace(s, tensor_core=tensor_core) for s in scenarios]

    initial_host_bytes = (
        available_host_memory_bytes()
        if host_memory_limit_bytes is None
        else host_memory_limit_bytes
    )
    initial_gpu_bytes = (
        available_gpu_memory_bytes(device)
        if gpu_memory_limit_bytes is None
        else gpu_memory_limit_bytes
    )
    gpu_info = gpu_device_info(device)

    rows: list[dict] = []
    all_passed = True
    oom_skipped = 0

    for scenario in scenarios:
        est_nodes, est_edges = _estimate_workload(scenario)
        budget = _budget_for(est_nodes, est_edges)
        configs: list[tuple[str, dict]] = [("cuda", {"device": device})]

        row: dict = {
            "group": scenario.group,
            "name": scenario.name,
            "points": scenario.points,
            "dtype": scenario.dtype,
            "pbc": list(scenario.pbc),
            "cutoff": scenario.cutoff,
            "distribution": scenario.distribution,
            "wrapped": scenario.wrap_periodic,
            "half_list": scenario.half_list,
            "include_self": scenario.include_self,
            "vectors": scenario.vectors,
            "distances": scenario.distances,
            "ordering": scenario.ordering,
            "algorithm": scenario.algorithm,
            "tensor_core": scenario.tensor_core,
            "edges": None,
            "ckdtree": None,
            "results": {},
            "verified": None,
            "status": "passed",
        }

        gc.collect()
        cloud_bytes = estimate_cloud_host_bytes(scenario.points, scenario.dtype)
        cloud_oom = check_memory(
            cloud_bytes,
            safety_fraction=memory_safety_fraction,
            host_available_bytes=host_memory_limit_bytes,
        )
        if cloud_oom is not None:
            kind, reason = cloud_oom
            if verify:
                row["ckdtree"] = _oom_entry(kind, reason)
            for label, _ in configs:
                row["results"][label] = _oom_entry(kind, reason)
                oom_skipped += 1
            row["status"] = "oom"
            rows.append(row)
            continue

        try:
            positions, cell, pbc = materialize_scenario(scenario)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            reason = str(exc) or "point cloud allocation failed"
            if verify:
                row["ckdtree"] = _oom_entry("host", reason)
            for label, _ in configs:
                row["results"][label] = _oom_entry("host", reason)
                oom_skipped += 1
            row["status"] = "oom"
            gc.collect()
            rows.append(row)
            continue

        held_host_bytes = positions.nbytes

        def _remaining_host(held: int = 0) -> int | None:
            if host_memory_limit_bytes is not None:
                return max(0, host_memory_limit_bytes - held)
            return None

        ref_keys = None
        ref_stats = None
        should_verify = verify and (
            max_verify_points is None or scenario.points <= max_verify_points
        )
        if should_verify:
            gc.collect()
            need_ck = estimate_ckdtree_host_bytes(
                scenario.points, estimated_edges=est_edges
            )
            ck_oom = check_memory(
                need_ck,
                safety_fraction=memory_safety_fraction,
                host_available_bytes=_remaining_host(held_host_bytes),
            )
            if ck_oom is not None:
                row["ckdtree"] = _oom_entry(*ck_oom)
            else:
                ck_warmup = (
                    0
                    if (scenario.points >= 262_144 or scenario.quadratic or warmup == 0)
                    else 1
                )
                ck_repeats = (
                    1
                    if (scenario.points >= 262_144 or scenario.quadratic)
                    else min(3, repeats)
                )
                try:
                    ref_output, ref_samples, _ = _time_call(
                        lambda p=positions, c=cell, m=pbc, sc=scenario, e=est_edges: (
                            ckdtree_reference(
                                p,
                                c,
                                m,
                                sc.cutoff,
                                half_list=sc.half_list,
                                include_self=sc.include_self,
                                max_candidates=max(5_000_000, sc.points * 512, e * 16),
                            )
                        ),
                        warmup=ck_warmup,
                        repeats=ck_repeats,
                    )
                    ref_keys, _ = ref_output
                    del ref_output
                    ref_stats = _summary(ref_samples, scenario.points, len(ref_keys))
                    row["ckdtree"] = ref_stats
                    row["edges"] = len(ref_keys)
                    held_host_bytes += ref_keys.nbytes
                except Exception as exc:
                    if not is_oom_error(exc):
                        raise
                    row["ckdtree"] = _oom_entry("host", str(exc) or "cKDTree OOM")
                    ref_keys = None
                    gc.collect()

        any_ran = False
        any_oom = False
        row_verified: bool | None = True if ref_keys is not None else None

        for label, backend_kwargs in configs:
            gc.collect()
            need_host, need_gpu = estimate_cuda_memory_bytes(
                scenario.points,
                estimated_nodes=est_nodes,
                estimated_edges=est_edges,
                vectors=scenario.vectors,
                distances=scenario.distances,
                dtype=scenario.dtype,
                resident=True,
            )

            oom = check_memory(
                need_host,
                need_gpu=need_gpu,
                device=device,
                safety_fraction=memory_safety_fraction,
                host_available_bytes=_remaining_host(held_host_bytes),
                gpu_available_bytes=gpu_memory_limit_bytes,
            )
            if oom is not None:
                row["results"][label] = _oom_entry(*oom)
                oom_skipped += 1
                any_oom = True
                continue

            def _run_search(
                kw=backend_kwargs,
                p=positions,
                c=cell,
                m=pbc,
                sc=scenario,
                b=budget,
            ) -> NeighborList:
                dev = kw["device"]
                # Step 2: H2D upload
                d_pos = to_device(p, device=dev)
                # Steps 3 & 4: GPU-resident search returning GPU-resident results
                d_out = neighbor_list(
                    d_pos,
                    sc.cutoff,
                    cell=c,
                    pbc=m,
                    algorithm=sc.algorithm,
                    tensor_core=sc.tensor_core,
                    half_list=sc.half_list,
                    include_self=sc.include_self,
                    vectors=sc.vectors,
                    distances=sc.distances,
                    ordering=sc.ordering,
                    budget=b,
                    device=dev,
                )
                if not d_out.is_device:
                    raise RuntimeError(
                        "CUDA benchmark did not execute in GPU-resident mode"
                    )
                # Step 5: D2H copy back to host
                host_out = d_out.to_host()
                del d_out, d_pos
                return host_out

            try:
                out, samples, step3_samples = _time_call(
                    _run_search,
                    warmup=warmup,
                    repeats=repeats,
                )
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                kind = _oom_kind_from_error(exc, is_cuda=True)
                row["results"][label] = _oom_entry(kind, str(exc) or f"{kind} OOM")
                oom_skipped += 1
                any_oom = True
                gc.collect()
                continue

            if not isinstance(out, NeighborList):
                raise TypeError(f"expected NeighborList result, got {type(out)!r}")
            if scenario.vectors and (
                out.vectors is None
                or out.vectors.shape != (len(out), 3)
                or out.vectors.dtype != positions.dtype
            ):
                raise ValueError(
                    f"expected vectors of shape {(len(out), 3)} and dtype {positions.dtype}, "
                    f"got {None if out.vectors is None else (out.vectors.shape, out.vectors.dtype)}"
                )
            any_ran = True
            if row["edges"] is None:
                row["edges"] = len(out)
            stats = _summary(samples, scenario.points, len(out))
            stats["residency"] = "device"
            if step3_samples:
                s3_med = median(step3_samples)
                s3_q1, _, s3_q3 = (
                    quantiles(step3_samples, n=4, method="inclusive")
                    if len(step3_samples) > 1
                    else [s3_med] * 3
                )
                stats["step3_median_ms"] = s3_med * 1e3
                stats["step3_iqr_ms"] = (s3_q3 - s3_q1) * 1e3
                stats["step3_atoms_per_second"] = (
                    scenario.points / s3_med if s3_med > 0 else None
                )
                stats["step3_edges_per_second"] = (
                    len(out) / s3_med if s3_med > 0 else None
                )
            stats["diagnostics"] = {
                field: getattr(out.diagnostics, field) for field in DIAGNOSTICS
            }
            if ref_stats is not None:
                stats["speedup_vs_ckdtree"] = (
                    ref_stats["median_ms"] / stats["median_ms"]
                    if stats["median_ms"] > 0
                    else None
                )
            if ref_keys is not None:
                try:
                    cmp = compare_keys(_keys_from_result(out), ref_keys)
                    vec_ok = True
                    vec_max_err = 0.0
                    if cmp["passed"] and scenario.vectors and len(out) > 0:
                        expected_vec = (
                            positions[out.target].astype(np.float64)
                            - positions[out.source].astype(np.float64)
                            + out.shifts.astype(np.float64) @ cell.astype(np.float64)
                        )
                        vec_max_err = float(
                            np.max(
                                np.abs(out.vectors.astype(np.float64) - expected_vec)
                            )
                        )
                        tol = (1e-4 if positions.dtype == np.float32 else 1e-11) * max(
                            1.0, scenario.cutoff
                        )
                        vec_ok = vec_max_err <= tol
                except Exception as exc:
                    if not is_oom_error(exc):
                        raise
                    stats["verified"] = None
                    stats["verify_oom"] = str(exc)
                    if row_verified is True:
                        row_verified = None
                else:
                    passed_verify = bool(cmp["passed"]) and vec_ok
                    stats["verified"] = passed_verify
                    if not passed_verify:
                        row_verified = False
                        all_passed = False
                        stats["status"] = "failed"
                        stats["mismatch"] = (
                            cmp
                            if not cmp["passed"]
                            else {"vector_max_error": vec_max_err}
                        )
            del out
            if scenario.points >= 262_144:
                gc.collect()
            row["results"][label] = stats

        row["verified"] = row_verified
        if row_verified is False:
            row["status"] = "failed"
        elif not any_ran and any_oom:
            row["status"] = "oom"
        elif any_oom:
            row["status"] = "partial_oom"

        del positions
        if ref_keys is not None:
            del ref_keys
        gc.collect()
        rows.append(row)

    def _pkg(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "profile": profile,
        "points_range": [MIN_SCALE_POINTS, MAX_SCALE_POINTS],
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "passed": all_passed,
        "oom_skipped": oom_skipped,
        "summary": _summarize_rows(rows),
        "config": {
            "groups": list(groups) if groups else None,
            "dtype_override": dtype,
            "tensor_core_override": tensor_core,
            "device": device,
            "warmup": warmup,
            "repeats": repeats,
            "verify": verify,
            "max_verify_points": max_verify_points,
            "residency": "device",
            "vectors": True,
        },
        "platform": platform.platform(),
        "hardware": {
            "gpu_name": gpu_info["name"],
            "gpu_total_bytes": gpu_info["total_memory_bytes"],
            "gpu_driver_version": gpu_info["driver_version"],
        },
        "memory": {
            "host_available_bytes": initial_host_bytes,
            "gpu_available_bytes": initial_gpu_bytes,
            "safety_fraction": memory_safety_fraction,
        },
        "versions": {
            "python": platform.python_version(),
            "tonari": _pkg("tonari"),
            "numpy": _pkg("numpy"),
            "scipy": _pkg("scipy"),
        },
        "rows": rows,
    }


MARKDOWN_RESULT_COLUMNS: tuple[tuple[str, Literal["left", "right"]], ...] = (
    ("Scenario", "left"),
    ("Dtype", "left"),
    ("N", "right"),
    ("PBC", "left"),
    ("Cutoff", "right"),
    ("Distribution", "left"),
    ("Half", "left"),
    ("Options", "left"),
    ("Algorithm", "left"),
    ("TC", "left"),
    ("Edges", "right"),
    ("CUDA e2e (ms)", "right"),
    ("CUDA Step 3 (ms)", "right"),
    ("e2e (M atoms/s)", "right"),
    ("Step 3 (M atoms/s)", "right"),
    ("Step 3 (M edges/s)", "right"),
    ("cKDTree (ms)", "right"),
    ("Speedup (e2e)", "right"),
    ("Status", "left"),
)

MARKDOWN_DETAIL_COLUMNS: tuple[tuple[str, Literal["left", "right"]], ...] = (
    ("Group", "left"),
    ("Scenario", "left"),
    ("Dtype", "left"),
    ("N", "right"),
    ("Component", "left"),
    ("Status", "left"),
    ("Detail", "left"),
)


def _summarize_rows(rows: list[dict]) -> dict[str, int]:
    total = len(rows)
    passed = 0
    verified = 0
    unverified = 0
    oom = 0
    failed = 0
    for row in rows:
        status = row.get("status")
        if status == "failed":
            failed += 1
        elif status == "oom":
            oom += 1
        else:
            passed += 1
            if row.get("verified") is True:
                verified += 1
            else:
                unverified += 1
    return {
        "total": total,
        "passed": passed,
        "verified": verified,
        "unverified": unverified,
        "oom": oom,
        "failed": failed,
    }


def _escape_md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip() or "-"


def _format_markdown_grid(
    columns: tuple[tuple[str, Literal["left", "right"]], ...],
    rows: list[list[str]],
) -> list[str]:
    headers = [title for title, _ in columns]
    alignments = [align for _, align in columns]
    cleaned_rows = [[_escape_md_cell(cell) for cell in row] for row in rows]
    widths = [
        max(len(headers[i]), 3, *(len(row[i]) for row in cleaned_rows))
        for i in range(len(columns))
    ]

    def _pad(text: str, width: int, align: Literal["left", "right"]) -> str:
        return text.rjust(width) if align == "right" else text.ljust(width)

    header_line = (
        "| "
        + " | ".join(
            _pad(headers[i], widths[i], alignments[i]) for i in range(len(columns))
        )
        + " |"
    )
    sep_line = (
        "| "
        + " | ".join(
            ("-" * (widths[i] - 1) + ":")
            if alignments[i] == "right"
            else (":" + "-" * (widths[i] - 1))
            for i in range(len(columns))
        )
        + " |"
    )
    lines = [header_line, sep_line]
    for row in cleaned_rows:
        lines.append(
            "| "
            + " | ".join(
                _pad(row[i], widths[i], alignments[i]) for i in range(len(columns))
            )
            + " |"
        )
    return lines


def _format_int(value: int | None) -> str:
    return "-" if value is None else f"{int(value):,}"


def _format_float(value: float | None, *, decimals: int, suffix: str = "") -> str:
    if value is None:
        return "-"
    num = float(value)
    if not math.isfinite(num):
        return f"inf{suffix}" if num > 0 else "-"
    return f"{num:,.{decimals}f}{suffix}"


def _format_millions(value: float | None) -> str:
    if value is None:
        return "-"
    num = float(value)
    if not math.isfinite(num):
        return "inf" if num > 0 else "-"
    return f"{num / 1e6:,.1f}"


def _format_pbc(pbc: list[bool] | tuple[bool, ...] | None) -> str:
    if pbc is None:
        return "-"
    flags = [bool(flag) for flag in pbc]
    count = sum(flags)
    if flags == [False, False, False]:
        return "0P"
    if flags == [True, False, False]:
        return "1P"
    if flags == [True, True, False]:
        return "2P"
    if flags == [True, True, True]:
        return "3P"
    axes = "".join(axis for axis, flag in zip("xyz", flags, strict=False) if flag)
    return f"{count}P({axes})"


def _format_distribution(row: dict) -> str:
    dist = str(row.get("distribution", "-"))
    if row.get("wrapped") is False:
        return f"{dist} (unwrapped)"
    return dist


def _format_options(row: dict) -> str:
    parts: list[str] = []
    if row.get("vectors", True):
        parts.append("vec")
    if row.get("distances", False):
        parts.append("dist")
    if row.get("include_self", False):
        parts.append("self")
    ordering = row.get("ordering", "unspecified")
    if ordering == "lexicographic":
        parts.append("lex")
    elif ordering == "source":
        parts.append("src")
    elif ordering not in (None, "unspecified"):
        parts.append(str(ordering))
    return ",".join(parts) if parts else "-"


def _format_oom_status(entry: dict) -> str:
    kind = entry.get("oom_kind")
    return f"OOM ({kind})" if kind else "OOM"


def _format_row_status(row: dict, cuda: dict | None) -> str:
    if cuda is None:
        return str(row.get("status", "-"))
    if cuda.get("status") == "oom":
        return _format_oom_status(cuda)
    if (
        cuda.get("status") == "failed"
        or row.get("verified") is False
        or cuda.get("verified") is False
    ):
        return "FAIL"
    if row.get("verified") is True or cuda.get("verified") is True:
        return "verified"
    return "unverified"


def _format_mismatch_detail(mismatch: object) -> str:
    if not isinstance(mismatch, dict):
        return "verification mismatch"
    if "vector_max_error" in mismatch:
        err = mismatch["vector_max_error"]
        return f"vector_max_error={float(err):.3e}"
    summary_parts: list[str] = []
    for key in (
        "missing",
        "extra",
        "duplicates",
        "actual_count",
        "expected_count",
    ):
        if key in mismatch:
            value = mismatch[key]
            if isinstance(value, list):
                summary_parts.append(f"{key}={len(value)}")
            else:
                summary_parts.append(f"{key}={value}")
    if summary_parts:
        return ", ".join(summary_parts)
    return str(mismatch)


def _format_result_row(row: dict) -> list[str]:
    cuda = row.get("results", {}).get("cuda")
    ck = row.get("ckdtree")

    cuda_ran = (
        cuda is not None
        and cuda.get("status") != "oom"
        and cuda.get("median_ms") is not None
    )
    e2e_ms = _format_float(cuda.get("median_ms"), decimals=3) if cuda_ran else "-"
    step3_ms = (
        _format_float(cuda.get("step3_median_ms"), decimals=3) if cuda_ran else "-"
    )
    e2e_atoms = _format_millions(cuda.get("atoms_per_second")) if cuda_ran else "-"
    step3_atoms = (
        _format_millions(cuda.get("step3_atoms_per_second")) if cuda_ran else "-"
    )
    step3_edges = (
        _format_millions(cuda.get("step3_edges_per_second")) if cuda_ran else "-"
    )

    if ck is None:
        ck_text = "-"
    elif ck.get("status") == "oom":
        ck_text = _format_oom_status(ck)
    else:
        ck_text = _format_float(ck.get("median_ms"), decimals=2)

    speedup = None
    if cuda_ran:
        speedup = cuda.get("speedup_vs_ckdtree")
        if (
            speedup is None
            and ck is not None
            and ck.get("status") != "oom"
            and ck.get("median_ms") is not None
            and cuda["median_ms"] > 0
        ):
            speedup = ck["median_ms"] / cuda["median_ms"]
    speedup_text = _format_float(speedup, decimals=2, suffix="x")

    return [
        str(row.get("name", "-")),
        str(row.get("dtype", "-")),
        _format_int(row.get("points")),
        _format_pbc(row.get("pbc")),
        _format_float(row.get("cutoff"), decimals=2),
        _format_distribution(row),
        "yes" if row.get("half_list") else "no",
        _format_options(row),
        str(row.get("algorithm", "-")),
        "yes" if row.get("tensor_core") else "no",
        _format_int(row.get("edges")),
        e2e_ms,
        step3_ms,
        e2e_atoms,
        step3_atoms,
        step3_edges,
        ck_text,
        speedup_text,
        _format_row_status(row, cuda),
    ]


def _collect_detail_rows(report: dict) -> list[list[str]]:
    details: list[list[str]] = []
    for row in report.get("rows", []):
        group = str(row.get("group", "-"))
        name = str(row.get("name", "-"))
        dtype = str(row.get("dtype", "-"))
        points = _format_int(row.get("points"))
        cuda = row.get("results", {}).get("cuda")
        ck = row.get("ckdtree")

        cuda_oom = cuda is not None and cuda.get("status") == "oom"
        ck_oom = ck is not None and ck.get("status") == "oom"
        same_oom = (
            cuda_oom
            and ck_oom
            and cuda.get("oom_kind") == ck.get("oom_kind")
            and cuda.get("oom_reason") == ck.get("oom_reason")
        )

        if same_oom:
            details.append(
                [
                    group,
                    name,
                    dtype,
                    points,
                    "cuda, ckdtree",
                    _format_oom_status(cuda),
                    str(cuda.get("oom_reason") or "out of memory"),
                ]
            )
            continue

        if cuda_oom:
            details.append(
                [
                    group,
                    name,
                    dtype,
                    points,
                    "cuda",
                    _format_oom_status(cuda),
                    str(cuda.get("oom_reason") or "out of memory"),
                ]
            )
        elif cuda is not None and (
            cuda.get("status") == "failed"
            or row.get("verified") is False
            or cuda.get("verified") is False
        ):
            details.append(
                [
                    group,
                    name,
                    dtype,
                    points,
                    "cuda",
                    "FAIL",
                    _format_mismatch_detail(cuda.get("mismatch")),
                ]
            )

        if cuda is not None and cuda.get("verify_oom"):
            details.append(
                [
                    group,
                    name,
                    dtype,
                    points,
                    "verify",
                    "OOM (host)",
                    str(cuda["verify_oom"]),
                ]
            )

        if ck_oom:
            details.append(
                [
                    group,
                    name,
                    dtype,
                    points,
                    "ckdtree",
                    _format_oom_status(ck),
                    str(ck.get("oom_reason") or "out of memory"),
                ]
            )
    return details


def format_markdown_table(report: dict) -> str:
    """Format benchmark result rows as fixed-column Markdown tables grouped by dimension."""
    rows = report.get("rows", [])
    if not rows:
        return "No benchmark cases were run.\n"

    seen_groups: list[str] = []
    for row in rows:
        group = row["group"]
        if group not in seen_groups:
            seen_groups.append(group)

    lines: list[str] = []
    for idx, group in enumerate(seen_groups):
        if idx > 0:
            lines.append("")
        group_rows = [r for r in rows if r["group"] == group]
        lines.append(f"### {group}")
        lines.append("")
        table_rows = [_format_result_row(r) for r in group_rows]
        lines.extend(_format_markdown_grid(MARKDOWN_RESULT_COLUMNS, table_rows))
    return "\n".join(lines) + "\n"


def format_markdown_report(report: dict) -> str:
    """Format a complete, fixed-format human-readable Markdown benchmark report."""
    config = report.get("config") or {}
    memory = report.get("memory") or {}
    versions = report.get("versions") or {}
    hardware = report.get("hardware") or {}
    summary = _summarize_rows(report.get("rows", []))

    dtype_override = config.get("dtype_override")
    precision_text = (
        str(dtype_override) if dtype_override is not None else "scenario defaults"
    )
    tc_override = config.get("tensor_core_override")
    tc_text = (
        ("enabled" if tc_override else "disabled")
        if tc_override is not None
        else "scenario defaults"
    )

    if "verify" not in config:
        verify_text = "-"
    elif not config["verify"]:
        verify_text = "disabled"
    elif config.get("max_verify_points") is not None:
        verify_text = f"enabled (max N = {_format_int(config['max_verify_points'])})"
    else:
        verify_text = "enabled (all N)"

    if "warmup" in config and "repeats" in config:
        timing_text = f"warmup={config['warmup']}, repeats={config['repeats']}"
    else:
        timing_text = "-"

    points_range = report.get("points_range")
    if isinstance(points_range, list | tuple) and len(points_range) == 2:
        range_text = f"{_format_int(points_range[0])} .. {_format_int(points_range[1])}"
    else:
        range_text = "-"

    device_idx = config.get("device", 0)
    gpu_parts: list[str] = []
    if hardware.get("gpu_name"):
        gpu_parts.append(str(hardware["gpu_name"]))
    if hardware.get("gpu_total_bytes") is not None:
        gpu_parts.append(format_bytes(int(hardware["gpu_total_bytes"])))
    if hardware.get("gpu_driver_version"):
        gpu_parts.append(f"driver {hardware['gpu_driver_version']}")
    device_text = (
        f"{device_idx} ({', '.join(gpu_parts)})" if gpu_parts else str(device_idx)
    )

    host_avail = memory.get("host_available_bytes")
    gpu_avail = memory.get("gpu_available_bytes")
    safety = memory.get("safety_fraction")
    host_str = format_bytes(int(host_avail)) if host_avail is not None else "unknown"
    gpu_str = format_bytes(int(gpu_avail)) if gpu_avail is not None else "unknown"
    safety_str = f"{round(float(safety) * 100)}%" if safety is not None else "-"
    memory_text = f"host={host_str}, gpu={gpu_str} (safety={safety_str})"

    version_parts = [
        f"{pkg}={versions[pkg]}"
        for pkg in ("tonari", "python", "numpy", "scipy")
        if versions.get(pkg) is not None
    ]
    versions_text = ", ".join(version_parts) if version_parts else "-"

    metadata_rows = [
        ["Profile", str(report.get("profile", "-"))],
        ["Overall Status", "PASSED" if report.get("passed") else "FAILED"],
        ["Timestamp (UTC)", str(report.get("timestamp_utc") or "-")],
        ["Precision Override", precision_text],
        ["Tensor Core Override", tc_text],
        [
            "Residency",
            "device (GPU-resident; e2e = H2D + search + D2H, Step 3 = gpu_search_ns)",
        ],
        ["Vectors", "enabled" if config.get("vectors", True) else "disabled"],
        ["Timing", timing_text],
        ["Verification", verify_text],
        ["Points Range", range_text],
        ["Device", device_text],
        ["Platform", str(report.get("platform") or "-")],
        ["Memory Headroom", memory_text],
        ["Versions", versions_text],
    ]

    summary_columns: tuple[tuple[str, Literal["left", "right"]], ...] = (
        ("Total Cases", "right"),
        ("Passed", "right"),
        ("Verified", "right"),
        ("Unverified", "right"),
        ("OOM Skipped", "right"),
        ("Failed", "right"),
    )
    summary_rows = [
        [
            _format_int(summary["total"]),
            _format_int(summary["passed"]),
            _format_int(summary["verified"]),
            _format_int(summary["unverified"]),
            _format_int(summary["oom"]),
            _format_int(summary["failed"]),
        ]
    ]

    lines: list[str] = [
        "# Tonari Benchmark Suite Report",
        "",
        "## Run Metadata",
        "",
        *_format_markdown_grid(
            (("Field", "left"), ("Value", "left")),
            metadata_rows,
        ),
        "",
        "## Summary",
        "",
        *_format_markdown_grid(summary_columns, summary_rows),
        "",
        "## Benchmark Results",
        "",
        format_markdown_table(report).rstrip("\n"),
        "",
        "## OOM and Failure Details",
        "",
    ]

    detail_rows = _collect_detail_rows(report)
    if detail_rows:
        lines.extend(_format_markdown_grid(MARKDOWN_DETAIL_COLUMNS, detail_rows))
    else:
        lines.append("None.")

    return "\n".join(lines) + "\n"


def default_markdown_output_path(json_path: Path) -> Path:
    """Return the companion fixed-format Markdown path for a JSON report path."""
    if json_path.suffix.lower() == ".md":
        return json_path.with_name(f"{json_path.stem}.report.md")
    return json_path.with_suffix(".md")


def write_report_files(
    report: dict,
    *,
    json_path: Path | None = None,
    markdown_path: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Write JSON and/or fixed-format Markdown reports and return written paths.

    When ``json_path`` is set without an explicit ``markdown_path``, a sibling
    fixed-format Markdown file is written automatically.
    """
    resolved_md = (
        markdown_path
        if markdown_path is not None
        else (
            default_markdown_output_path(json_path) if json_path is not None else None
        )
    )
    if (
        json_path is not None
        and resolved_md is not None
        and json_path.resolve() == resolved_md.resolve()
    ):
        raise ValueError("markdown output path must differ from JSON output path")
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if resolved_md is not None:
        resolved_md.parent.mkdir(parents=True, exist_ok=True)
        resolved_md.write_text(format_markdown_report(report), encoding="utf-8")
    return json_path, resolved_md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("quick", "standard", "full"), default="standard"
    )
    parser.add_argument("--groups", nargs="+", help="subset of scenario groups")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        help="override dtype for all scenarios (default: scenario defaults)",
    )
    parser.add_argument(
        "--tensor-core",
        action="store_true",
        help="enable Tensor Core mode across all scenarios",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--max-verify-points",
        type=int,
        help="skip cKDTree reference above this N while still benchmarking Tonari",
    )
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
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "write JSON report to file and automatically write a sibling "
            "fixed-format Markdown report (override path with --markdown-output)"
        ),
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="write fixed-format Markdown report to file",
    )
    args = parser.parse_args(argv)

    if (
        args.output is not None
        and args.markdown_output is not None
        and args.output.resolve() == args.markdown_output.resolve()
    ):
        parser.error("--markdown-output must differ from --output")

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

    report = run_suite(
        profile=args.profile,
        groups=tuple(args.groups) if args.groups else None,
        dtype=args.dtype,
        tensor_core=True if args.tensor_core else None,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
        verify=not args.no_verify,
        max_verify_points=args.max_verify_points,
        host_memory_limit_bytes=host_limit,
        gpu_memory_limit_bytes=gpu_limit,
    )
    write_report_files(
        report,
        json_path=args.output,
        markdown_path=args.markdown_output,
    )
    print(format_markdown_report(report), end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
