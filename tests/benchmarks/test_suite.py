from __future__ import annotations

import pytest

from benchmarks.memory import ALL_SCALE_SIZES, MAX_SCALE_POINTS, MIN_SCALE_POINTS
from benchmarks.suite import (
    build_scenarios,
    format_markdown_table,
    materialize_scenario,
    run_suite,
)
from tonari import cuda_enabled


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def test_suite_scenarios_cover_all_dimensions_and_scale_range() -> None:
    for profile in ("quick", "standard", "full"):
        scenarios = build_scenarios(profile, include_tensor_core=True)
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


def test_suite_skips_and_marks_host_oom() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling",),
        cpu_threads=(1,),
        run_cuda=False,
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
        assert row["results"]["cpu_1t"]["status"] == "oom"
        assert row["results"]["cpu_1t"]["oom_kind"] == "host"
    table = format_markdown_table(report)
    assert "OOM (host)" in table


@pytest.mark.cuda
@pytest.mark.skipif(not cuda_enabled, reason="built without CUDA")
def test_suite_skips_and_marks_gpu_oom() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling",),
        cpu_threads=(),
        run_cuda=True,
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
def test_benchmark_suite_cpu() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling", "cell_shape"),
        cpu_threads=(1, 4),
        run_cuda=False,
        warmup=0,
        repeats=1,
        verify=True,
    )
    assert report["passed"]
    table = format_markdown_table(report)
    assert "### scaling" in table
    assert "### cell_shape" in table


@pytest.mark.benchmark
@pytest.mark.cuda
@pytest.mark.skipif(not cuda_enabled, reason="built without CUDA")
def test_benchmark_suite_cuda() -> None:
    report = run_suite(
        profile="quick",
        groups=("scaling", "algorithms"),
        cpu_threads=(),
        run_cuda=True,
        warmup=0,
        repeats=1,
        verify=True,
    )
    assert report["passed"]
    for row in report["rows"]:
        cuda_res = row["results"]["cuda"]
        assert cuda_res["status"] == "passed"
        assert cuda_res["step3_median_ms"] > 0
        assert cuda_res["diagnostics"]["gpu_search_ns"] > 0
    table = format_markdown_table(report)
    assert "experimental-tc" in table
    assert "cuda (e2e)" in table
    assert "cuda (step3)" in table
