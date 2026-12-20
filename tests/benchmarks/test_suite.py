from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.memory import (
    ALL_SCALE_SIZES,
    MAX_SCALE_POINTS,
    MIN_SCALE_POINTS,
    is_oom_error,
)
from benchmarks.suite import (
    MARKDOWN_RESULT_COLUMNS,
    build_scenarios,
    default_markdown_output_path,
    format_markdown_report,
    format_markdown_table,
    main,
    materialize_scenario,
    run_suite,
    write_report_files,
)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _table_headers(markdown: str) -> list[list[str]]:
    headers: list[list[str]] = []
    lines = markdown.splitlines()
    for idx, line in enumerate(lines[:-1]):
        if (line.startswith("| ") and lines[idx + 1].startswith("| :")) or (
            line.startswith("| ") and lines[idx + 1].startswith("| -")
        ):
            headers.append([cell.strip() for cell in line.strip("|").split("|")])
    return headers


def test_suite_scenarios_cover_all_dimensions_and_scale_range() -> None:
    for profile in ("quick", "standard", "full"):
        scenarios = build_scenarios(profile, include_tensor_core=True)
        assert any(s.half_list for s in scenarios), profile
        assert any(not s.half_list for s in scenarios), profile
        assert any(s.tensor_core and s.dtype == "float32" for s in scenarios), profile
        assert any(s.tensor_core and s.dtype == "float64" for s in scenarios), profile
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
    assert report["summary"] == {
        "total": len(report["rows"]),
        "passed": 0,
        "verified": 0,
        "unverified": 0,
        "oom": len(report["rows"]),
        "failed": 0,
    }
    for row in report["rows"]:
        assert row["status"] == "oom"
        assert row["ckdtree"]["status"] == "oom"
        assert row["results"]["cuda"]["status"] == "oom"
        assert row["results"]["cuda"]["oom_kind"] == "host"
    table = format_markdown_table(report)
    assert "OOM (host)" in table
    md = format_markdown_report(report)
    assert "# Tonari Benchmark Suite Report" in md
    assert "## Run Metadata" in md
    assert "## Summary" in md
    assert "## Benchmark Results" in md
    assert "## OOM and Failure Details" in md
    assert "cuda, ckdtree" in md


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
    expected_cols = [col for col, _ in MARKDOWN_RESULT_COLUMNS]
    assert _table_headers(table) == [expected_cols]


def test_default_markdown_output_path() -> None:
    assert default_markdown_output_path(Path("out/bench.json")) == Path("out/bench.md")
    assert default_markdown_output_path(Path("out/bench")) == Path("out/bench.md")
    assert default_markdown_output_path(Path("out/bench.md")) == Path(
        "out/bench.report.md"
    )


def test_fixed_format_markdown_report_handles_mixed_outcomes_and_legacy_json() -> None:
    legacy_report = {
        "profile": "quick",
        "points_range": [65536, 67108864],
        "passed": False,
        "oom_skipped": 1,
        "platform": "Linux-test",
        "memory": {
            "host_available_bytes": 16 * 1024**3,
            "gpu_available_bytes": 8 * 1024**3,
            "safety_fraction": 0.8,
        },
        "versions": {"python": "3.12.0", "tonari": "0.1.0"},
        "rows": [
            {
                "group": "scaling",
                "name": "nonperiodic-N65536",
                "points": 65536,
                "dtype": "float64",
                "pbc": [False, False, False],
                "cutoff": 1.0,
                "distribution": "uniform",
                "wrapped": True,
                "half_list": False,
                "algorithm": "auto",
                "edges": 159254,
                "ckdtree": {
                    "status": "passed",
                    "median_ms": 165.48,
                },
                "results": {
                    "cuda": {
                        "status": "passed",
                        "median_ms": 0.524,
                        "step3_median_ms": 0.169,
                        "atoms_per_second": 125_000_000.0,
                        "step3_atoms_per_second": 388_100_000.0,
                        "step3_edges_per_second": 943_100_000.0,
                        "speedup_vs_ckdtree": 315.80,
                        "verified": True,
                    }
                },
                "verified": True,
                "status": "passed",
            },
            {
                "group": "scaling",
                "name": "skew3p-N65536",
                "points": 65536,
                "dtype": "float32",
                "pbc": [True, True, True],
                "cutoff": 1.0,
                "distribution": "normal",
                "wrapped": False,
                "half_list": True,
                "include_self": True,
                "vectors": True,
                "distances": True,
                "ordering": "lexicographic",
                "algorithm": "cell_list",
                "edges": 81523,
                "ckdtree": {
                    "status": "oom",
                    "oom_kind": "host",
                    "oom_reason": "cKDTree host OOM",
                    "median_ms": None,
                },
                "results": {
                    "cuda": {
                        "status": "passed",
                        "median_ms": 0.410,
                        "step3_median_ms": 0.205,
                        "atoms_per_second": 159_800_000.0,
                        "step3_atoms_per_second": 319_700_000.0,
                        "step3_edges_per_second": 397_700_000.0,
                        "verified": None,
                    }
                },
                "verified": None,
                "status": "passed",
            },
            {
                "group": "algorithms",
                "name": "bad-case-N65536",
                "points": 65536,
                "dtype": "float64",
                "pbc": [False, True, False],
                "cutoff": 1.5,
                "distribution": "clusters",
                "wrapped": True,
                "half_list": False,
                "algorithm": "cell_list",
                "tensor_core": True,
                "edges": 1000,
                "ckdtree": {"status": "passed", "median_ms": 100.0},
                "results": {
                    "cuda": {
                        "status": "failed",
                        "median_ms": 1.0,
                        "step3_median_ms": 0.5,
                        "atoms_per_second": 65_536_000.0,
                        "step3_atoms_per_second": 131_072_000.0,
                        "step3_edges_per_second": 2_000_000.0,
                        "verified": False,
                        "mismatch": {"missing": [[0, 1, 0, 0, 0]], "extra": []},
                    }
                },
                "verified": False,
                "status": "failed",
            },
            {
                "group": "algorithms",
                "name": "oom-case-N65536",
                "points": 65536,
                "dtype": "float64",
                "pbc": [True, False, False],
                "cutoff": 1.0,
                "distribution": "uniform",
                "wrapped": True,
                "half_list": True,
                "algorithm": "brute_force",
                "edges": None,
                "ckdtree": None,
                "results": {
                    "cuda": {
                        "status": "oom",
                        "oom_kind": "gpu",
                        "oom_reason": "out of VRAM | detail",
                        "median_ms": None,
                    }
                },
                "verified": None,
                "status": "oom",
            },
        ],
    }

    md = format_markdown_report(legacy_report)
    assert md.endswith("\n")
    assert "| Overall Status       | FAILED" in md
    assert "normal (unwrapped)" in md
    assert "vec,dist,self,lex" in md
    assert "1P(y)" in md
    assert "315.80x" in md
    assert "OOM (host)" in md
    assert "OOM (gpu)" in md
    assert "FAIL" in md
    assert "missing=1, extra=0" in md
    assert r"out of VRAM \| detail" in md

    expected_cols = [col for col, _ in MARKDOWN_RESULT_COLUMNS]
    table = format_markdown_table(legacy_report)
    assert _table_headers(table) == [expected_cols, expected_cols]


def test_cli_generates_json_and_companion_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    json_out = tmp_path / "results" / "bench.json"
    rc = main(
        [
            "--profile",
            "quick",
            "--groups",
            "scaling",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--no-verify",
            "--host-memory-gib",
            "0.000001",
            "--output",
            str(json_out),
        ]
    )
    assert rc == 0
    md_out = tmp_path / "results" / "bench.md"
    assert json_out.is_file()
    assert md_out.is_file()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    md_text = md_out.read_text(encoding="utf-8")
    assert md_text == format_markdown_report(data)
    assert capsys.readouterr().out == md_text


def test_cli_markdown_output_override_and_standalone(tmp_path: Path) -> None:
    json_out = tmp_path / "bench.json"
    custom_md = tmp_path / "custom" / "summary.md"
    rc = main(
        [
            "--profile",
            "quick",
            "--groups",
            "scaling",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--no-verify",
            "--host-memory-gib",
            "0.000001",
            "--output",
            str(json_out),
            "--markdown-output",
            str(custom_md),
        ]
    )
    assert rc == 0
    assert json_out.is_file()
    assert custom_md.is_file()
    assert not (tmp_path / "bench.md").exists()

    only_md = tmp_path / "only.md"
    rc = main(
        [
            "--profile",
            "quick",
            "--groups",
            "scaling",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--no-verify",
            "--host-memory-gib",
            "0.000001",
            "--markdown-output",
            str(only_md),
        ]
    )
    assert rc == 0
    assert only_md.is_file()

    with pytest.raises(SystemExit) as excinfo:
        main(["--output", str(json_out), "--markdown-output", str(json_out)])
    assert excinfo.value.code == 2

    with pytest.raises(ValueError, match="differ"):
        write_report_files({}, json_path=json_out, markdown_path=json_out)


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
    assert any(row["tensor_core"] for row in report["rows"])
    for row in report["rows"]:
        cuda_res = row["results"]["cuda"]
        assert cuda_res["status"] == "passed"
        assert cuda_res["residency"] == "device"
        assert cuda_res["step3_median_ms"] > 0
        assert cuda_res["diagnostics"]["gpu_search_ns"] > 0
        if row["tensor_core"]:
            assert cuda_res["diagnostics"]["tensor_core_sources"] == row["points"]
        else:
            assert cuda_res["diagnostics"]["tensor_core_sources"] == 0
    md = format_markdown_report(report)
    assert "# Tonari Benchmark Suite Report" in md
    assert "cell-list-tc-fp64" in md
    assert "cell-list-tc-fp32-half" in md
    assert "CUDA e2e (ms)" in md
    assert "CUDA Step 3 (ms)" in md
    assert "| Half |" in md
    assert "| TC  |" in md or "| TC |" in md
    assert "## OOM and Failure Details\n\nNone.\n" in md
