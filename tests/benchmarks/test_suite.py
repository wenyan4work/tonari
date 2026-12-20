from __future__ import annotations

import pytest

from benchmarks.memory import (
    ALL_SCALE_SIZES,
    MAX_SCALE_POINTS,
    MIN_SCALE_POINTS,
    is_oom_error,
)
from benchmarks.suite import (
    build_scenarios,
    format_markdown_table,
    materialize_scenario,
    run_suite,
)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def test_suite_scenarios_cover_all_dimensions_and_scale_range() -> None:
    for profile in ("quick", "standard", "full"):
        scenarios = build_scenarios(profile, include_tensor_core=True)
        assert any(s.half_list for s in scenarios), profile
        assert any(not s.half_list for s in scenarios), profile
        for scenario in scenarios:
            assert _is_power_of_two(scenario.points), scenario.name
            assert MIN_SCALE_POINTS <= scenario.points <= MAX_SCALE_POINTS, (
                scenario.name
            )
            assert scenario.vectors, scenario.name

    standard = build_scenarios("standard", include_tensor_core=True)
    standard_scaling = {s.points for s in standard if s.group == "scaling"}
    assert MIN_SCALE_POINTS in standard_scaling
    assert MAX_SCALE_POINTS in standard_scaling

    full = build_scenarios("full", include_tensor_core=True)
    full_scaling = sorted({s.points for s in full if s.group == "scaling"})
    assert full_scaling == list(ALL_SCALE_SIZES)

    groups = {s.group for s in standard}
    assert groups == {
        "scaling",
        "distribution",
        "cell_shape",
        "search_params",
        "algorithms",
    }
    distributions = {s.distribution for s in standard}
    assert distributions == {"uniform", "clusters", "normal"}
    assert any(not s.wrap_periodic for s in standard)
    assert any(s.dtype == "float32" for s in standard)
    assert any(s.dtype == "float64" for s in standard)
    assert any(s.scale_mode == "slab_fixed_x" and s.cutoff > 1.5 for s in standard)
    pbc_counts = {sum(s.pbc) for s in standard}
    assert pbc_counts == {0, 1, 2, 3}

    for scenario in build_scenarios("quick")[:4]:
        positions, cell, pbc = materialize_scenario(scenario)
        assert positions.shape == (scenario.points, 3)
        assert cell.shape == (3, 3)
        assert pbc.shape == (3,)


def test_is_oom_error_recognizes_cuda_host_and_device_errors() -> None:
    assert is_oom_error(
        RuntimeError("resource limit exceeded: CUDA host output allocation")
    )
    assert is_oom_error(
        RuntimeError("resource limit exceeded: CUDA host metadata allocation")
    )
    assert is_oom_error(RuntimeError("allocate CUDA search buffer: out of memory"))
    assert not is_oom_error(RuntimeError("resource limit exceeded: output edges"))


def test_suite_skips_and_marks_host_oom() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling",),
        warmup=0,
        repeats=1,
        verify=True,
        host_memory_limit_bytes=1024,
    )
    assert report["passed"]
    assert report["oom_skipped"] == len(report["rows"])
    for row in report["rows"]:
        assert row["status"] == "oom"
        assert row["ckdtree"]["status"] == "oom"
        assert row["results"]["cuda"]["status"] == "oom"
        assert row["results"]["cuda"]["oom_kind"] == "host"
    table = format_markdown_table(report)
    assert "OOM (host)" in table


def test_suite_skips_and_marks_gpu_oom() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling",),
        warmup=0,
        repeats=1,
        verify=False,
        gpu_memory_limit_bytes=1024,
    )
    assert report["passed"]
    assert report["oom_skipped"] == len(report["rows"])
    for row in report["rows"]:
        assert row["status"] == "oom"
        assert row["results"]["cuda"]["status"] == "oom"
        assert row["results"]["cuda"]["oom_kind"] == "gpu"
    table = format_markdown_table(report)
    assert "OOM (gpu)" in table


@pytest.mark.benchmark
def test_benchmark_suite_cuda_resident() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling", "algorithms"),
        warmup=0,
        repeats=1,
        verify=True,
    )
    assert report["passed"]
    assert any(row["half_list"] for row in report["rows"])
    assert any(not row["half_list"] for row in report["rows"])
    for row in report["rows"]:
        cuda_res = row["results"]["cuda"]
        assert cuda_res["status"] == "passed"
        assert cuda_res["residency"] == "device"
        assert cuda_res["step3_median_ms"] > 0
        assert cuda_res["diagnostics"]["gpu_search_ns"] > 0
    table = format_markdown_table(report)
    assert "experimental-tc" in table
    assert "cuda (e2e)" in table
    assert "cuda (step3)" in table
    assert "| Half |" in table
