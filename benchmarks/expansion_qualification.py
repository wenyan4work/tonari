"""Reproducible CPU qualification with machine-readable geometry evidence.

Run with ``BUILD_CUDA=0 uv run --locked --no-sync python -m
benchmarks.expansion_qualification --native-sanitizers``. Tests never download
fixtures. An optional ``--baseline-path`` names a separately built package named
``baseline`` exposing the original neighbor_list, for paired native timings.
This is CPU evidence only; it does not qualify a GPU provider or safe screen.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ("GEO-ALL-IMAGES", "GEO-UNRESTRICTED-CUTOFF")


def _run(
    command: list[str], directory: Path, environment: dict[str, str], name: str
) -> dict[str, Any]:
    start = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (directory / f"{name}.log").write_text(result.stdout, encoding="utf-8")
    print(result.stdout, end="", flush=True)
    return {
        "command": command,
        "status": "passed" if result.returncode == 0 else "failed",
        "exit_code": result.returncode,
        "elapsed_seconds": time.perf_counter() - start,
        "log": str(directory / f"{name}.log"),
    }


def _junit(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cases = []
    totals = {"passed": 0, "failed": 0, "skipped": 0}
    for item in ET.parse(path).getroot().iter("testcase"):
        status = (
            "failed"
            if item.find("failure") is not None or item.find("error") is not None
            else "skipped"
            if item.find("skipped") is not None
            else "passed"
        )
        totals[status] += 1
        properties = {
            p.attrib["name"]: p.attrib.get("value", "")
            for p in item.findall("./properties/property")
        }
        if "requirement_ids" in properties:
            cases.append(
                {
                    "test": f"{item.get('classname')}::{item.get('name')}",
                    "status": status,
                    "properties": properties,
                }
            )
    return cases, totals


def _native_comparison(path: Path) -> dict[str, Any]:
    import numpy as np
    import torch

    from tonari import neighbor_list

    sys.path.insert(0, str(path))
    baseline = importlib.import_module("baseline")
    previous_affinity = (
        os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    )
    previous_threads = torch.get_num_threads()
    if previous_affinity:
        os.sched_setaffinity(0, {min(previous_affinity)})
    torch.set_num_threads(1)
    records = []
    generator = np.random.default_rng(843)
    try:
        for ecosystem in ("numpy", "torch"):
            for dtype in (np.float32, np.float64):
                for count, periodic in ((16, False), (256, True), (1024, True)):
                    positions = (
                        generator.random((count, 3)) * (16 if periodic else 2)
                    ).astype(dtype)
                    cell = (np.eye(3) * 16).astype(dtype)
                    flags = np.array([periodic] * 3)
                    args: tuple[Any, ...] = (positions, cell, flags, 1.0)
                    if ecosystem == "torch":
                        args = tuple(
                            torch.from_numpy(value)
                            if isinstance(value, np.ndarray)
                            else value
                            for value in args
                        )
                    for algorithm in ("brute_force", "cell_list", "auto"):

                        def before() -> tuple[Any, ...]:
                            return baseline.neighbor_list(
                                "PS", *args, algorithm=algorithm
                            )

                        def after() -> tuple[Any, ...]:
                            return neighbor_list("PS", *args, algorithm=algorithm)

                        def keys(output: tuple[Any, ...]) -> list[tuple[int, ...]]:
                            pairs, shifts = output
                            if ecosystem == "torch":
                                pairs, shifts = pairs.numpy(), shifts.numpy()
                            values = [
                                tuple(map(int, row))
                                for row in np.column_stack((pairs, shifts))
                            ]
                            if len(values) != len(set(values)):
                                raise AssertionError("duplicate native baseline key")
                            return sorted(values)

                        if keys(before()) != keys(after()):
                            raise AssertionError("native baseline full keys changed")
                        for _ in range(3):
                            before()
                            after()
                        start = time.perf_counter()
                        before()
                        duration = time.perf_counter() - start
                        iterations = max(
                            1, min(1000, math.ceil(0.02 / max(duration, 1e-7)))
                        )
                        old, new = [], []
                        for repetition in range(7):
                            order = (
                                ((before, old), (after, new))
                                if repetition % 2 == 0
                                else ((after, new), (before, old))
                            )
                            for operation, values in order:
                                start = time.perf_counter()
                                for _ in range(iterations):
                                    operation()
                                values.append(
                                    (time.perf_counter() - start) / iterations
                                )
                        ratio = statistics.median(new) / statistics.median(old)
                        records.append(
                            {
                                "ecosystem": ecosystem,
                                "dtype": np.dtype(dtype).name,
                                "atoms": count,
                                "algorithm": algorithm,
                                "iterations": iterations,
                                "before_seconds": old,
                                "after_seconds": new,
                                "median_ratio": ratio,
                                "full_keys": "passed",
                            }
                        )
    finally:
        torch.set_num_threads(previous_threads)
        if previous_affinity:
            os.sched_setaffinity(0, previous_affinity)
    mean = math.exp(statistics.mean(math.log(row["median_ratio"]) for row in records))
    return {
        "status": "passed" if mean <= 1.05 else "failed",
        "geometric_mean_ratio": mean,
        "threshold": 1.05,
        "affinity": [min(previous_affinity)] if previous_affinity else None,
        "cpu_threads": 1,
        "investigate_above_10_percent": [
            row for row in records if row["median_ratio"] > 1.1
        ],
        "cases": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/expansion-cpu/qualification.json"
    )
    parser.add_argument("--native-sanitizers", action="store_true")
    parser.add_argument("--baseline-path", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    guard = output.parent / "tonari_expansion_cpu_guard.py"
    guard.write_text(
        "def pytest_configure(config):\n    import torch\n    def forbidden():\n        raise AssertionError('CPU qualification attempted a CUDA probe')\n    torch.cuda.is_available = forbidden\n",
        encoding="utf-8",
    )
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(output.parent), str(ROOT), environment.get("PYTHONPATH", ""))
    )
    environment["PYTEST_PLUGINS"] = "tonari_expansion_cpu_guard"
    junit = output.with_suffix(".xml")
    pytest = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-m",
            "not cuda",
            "-o",
            "junit_family=xunit1",
            f"--junitxml={junit}",
        ],
        output.parent,
        environment,
        "pytest",
    )
    cases, totals = _junit(junit) if junit.exists() else ([], {})
    archive = json.loads(
        (ROOT / "tests/data/geometry/cases.json").read_text(encoding="utf-8")
    )
    expected_fixtures = {case["id"] for case in archive["cases"]}
    passed_fixtures = {
        case["properties"].get("fixture_id")
        for case in cases
        if case["status"] == "passed"
    }
    missing_fixtures = sorted(expected_fixtures - passed_fixtures)
    distributed_ranks = {
        int(case["properties"]["rank_count"])
        for case in cases
        if "PIMG-008" in case["properties"].get("requirement_ids", "")
        and case["status"] == "passed"
    }
    regressions = {}
    for index in range(1, 11):
        identifier = f"PIMG-{index:03}"
        matching = [
            case
            for case in cases
            if identifier in case["properties"].get("fixture_id", "")
            or identifier in case["properties"].get("requirement_ids", "")
        ]
        regressions[identifier] = {
            "status": "not_run"
            if index == 9
            else "passed"
            if matching and all(case["status"] == "passed" for case in matching)
            else "failed",
            "cases": len(matching),
            "reason": "no optional safe precision backend enabled"
            if index == 9
            else "",
        }
    report: dict[str, Any] = {
        "schema_version": 1,
        "scope": "CPU only; GPU qualification excluded by user instruction",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": {
            name: version(name)
            for name in (
                "tonari",
                "numpy",
                "torch",
                "pymatgen",
                "pymatgen-core",
                "pytest",
            )
        },
        "pytest": pytest,
        "totals": totals,
        "regressions": regressions,
        "requirements": {
            identifier: {
                "status": "passed"
                if pytest["status"] == "passed"
                and not missing_fixtures
                and distributed_ranks >= {1, 2, 3, 4}
                and all(
                    regressions[f"PIMG-{index:03}"]["status"] == "passed"
                    for index in (*range(1, 9), 10)
                )
                else "failed"
            }
            for identifier in GEOMETRY
        },
        "fixture_archive": "tests/data/geometry/cases.json",
        "fixture_coverage": {
            "expected": len(expected_fixtures),
            "missing": missing_fixtures,
            "distributed_ranks": sorted(distributed_ranks),
        },
        "cases": cases,
        "cuda": {
            "status": "not_run",
            "reason": "CPU-only instruction; device mask empty and controller probes forbidden",
        },
    }
    if args.native_sanitizers:
        binary = output.parent / "check-partition-sanitized"
        compile_command = [
            "g++",
            "-std=c++20",
            "-O1",
            "-g",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I",
            "csrc/core",
            "tests/native/check_partition.cpp",
            "csrc/core/robust_partition.cpp",
            "csrc/core/robust_geometry.cpp",
            "-o",
            str(binary),
        ]
        build = _run(compile_command, output.parent, environment, "native-build")
        report["native_build"] = build
        if build["status"] == "passed":
            environment["ASAN_OPTIONS"] = "detect_leaks=0"
            report["native_sanitizers"] = _run(
                [str(binary)], output.parent, environment, "native-sanitizers"
            )
    if args.baseline_path:
        report["native_performance"] = _native_comparison(args.baseline_path.resolve())
    passed = pytest["status"] == "passed" and all(
        value["status"] == "passed" for value in report["requirements"].values()
    )
    for field in ("native_build", "native_sanitizers", "native_performance"):
        passed &= report.get(field, {}).get("status", "passed") == "passed"
    report["status"] = "passed" if passed else "failed"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"CPU qualification {report['status']}: {output}", flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
