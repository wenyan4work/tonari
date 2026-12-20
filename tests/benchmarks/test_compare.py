from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from benchmarks import compare
from tests.support.clouds import save_case
from tonari import to_device


@pytest.fixture
def skew_case(tmp_path):
    positions = np.array([[0, 0, 0], [0, 0, 0], [0.75, 0, 0]], dtype=np.float32)
    cell = np.array([[1, 0, 0], [0.5, 1, 0.25], [0, 0, 2]], dtype=np.float32)
    periodic = np.array([True, True, False])
    path = tmp_path / "cloud.npz"
    save_case(path, positions, cell, periodic, 2.25, {})
    return path


def _report(capsys, *args):
    status = compare.main([*args, "--warmup", "0", "--repeats", "2"])
    return status, json.loads(capsys.readouterr().out)


def test_compare_replays_skew_periodic_fp32_with_both_references(skew_case, capsys):
    status, report = _report(
        capsys,
        "--input",
        str(skew_case),
        "--reference",
        "both",
        "--half-list",
        "--include-self",
    )
    assert status == 0
    assert report["passed"]
    assert report["versions"]["scipy"]
    assert report["versions"]["pymatgen-core"]
    assert report["execution"]["half_list"] and report["execution"]["include_self"]
    assert report["execution"]["vectors"]
    assert report["execution"]["residency"] == "device"
    (row,) = report["rows"]
    assert row["case"]["dtype"] == "float32"
    assert row["case"]["pbc"] == [True, True, False]
    assert row["case"]["input"] == str(skew_case)
    assert row["case"]["cutoff"] == 2.25
    assert set(row["methods"]) == {"tonari", "ckdtree", "pymatgen"}
    for method in row["methods"].values():
        assert method["status"] == "passed"
        assert len(method["samples_seconds"]) == 2
        assert method["median_seconds"] > 0
        assert method["iqr_seconds"] >= 0
        assert method["atoms_per_second"] > 0
        assert method["edges_per_second"] > 0
    assert row["methods"]["tonari"]["step3_median_seconds"] > 0
    assert row["methods"]["tonari"]["step3_atoms_per_second"] > 0
    assert row["methods"]["tonari"]["step3_edges_per_second"] > 0
    for checks in row["comparisons"].values():
        assert len(checks) == 2
        assert all(check["passed"] and check["actual_edges"] > 0 for check in checks)
    assert row["methods"]["tonari"]["measurements"][0]["diagnostics"]["candidates"] > 0


@pytest.mark.parametrize(("field", "column"), [("structure", 0), ("shifts", 3)])
def test_compare_checks_full_keys_in_every_repetition(
    field, column, skew_case, monkeypatch, capsys
):
    original = compare.neighbor_list
    calls = 0

    def wrong_first_key(positions, *args, **kwargs):
        nonlocal calls
        result = original(positions, *args, **kwargs)
        if len(positions) == 3:
            calls += 1
            if calls == 1:
                values = getattr(result, field).to_numpy().copy()
                values.flat[0] = 99
                return replace(result, **{field: to_device(values, device=0)})
        return result

    monkeypatch.setattr(compare, "neighbor_list", wrong_first_key)
    status, report = _report(capsys, "--input", str(skew_case))
    (row,) = report["rows"]
    first, second = row["comparisons"]["ckdtree"]
    assert status == 1
    assert row["status"] == "failed"
    assert first["actual_edges"] == first["expected_edges"]
    assert first["missing"] == first["extra"] == 1
    missing, extra = first["missing_examples"][0], first["extra_examples"][0]
    assert len(missing) == len(extra) == 6
    assert extra == [
        99 if index == column else value for index, value in enumerate(missing)
    ]
    assert second["passed"]
    assert row["methods"]["tonari"]["measurements"][0]["invalid_structure_ids"] == (
        field == "structure"
    )


def test_compare_reports_duplicate_reference_keys(skew_case, monkeypatch, capsys):
    original = compare.ckdtree_reference

    def duplicate_key(*args, **kwargs):
        keys, diagnostics = original(*args, **kwargs)
        return np.concatenate((keys, keys[:1])), diagnostics

    monkeypatch.setattr(compare, "ckdtree_reference", duplicate_key)
    status, report = _report(capsys, "--input", str(skew_case))
    (row,) = report["rows"]
    first = row["comparisons"]["ckdtree"][0]
    assert status == 1
    assert first["missing"] == first["extra"] == 0
    assert first["reference_duplicates"] == 1
    assert row["methods"]["ckdtree"]["measurements"][0]["duplicates"] == 1


@pytest.mark.parametrize(
    ("method", "function", "limit", "message"),
    [
        ("ckdtree", "ckdtree_reference", {"max_shifts": 1}, "lattice translations"),
        ("pymatgen", "pymatgen_neighbor_list", {"max_images": 1}, "image budget"),
    ],
)
def test_reference_limit_leaves_report_incomplete(
    method, function, limit, message, skew_case, monkeypatch, capsys
):
    monkeypatch.setattr(compare, function, partial(getattr(compare, function), **limit))
    status, report = _report(capsys, "--input", str(skew_case), "--reference", "both")
    (row,) = report["rows"]
    assert status == 1
    assert row["status"] == "incomplete"
    assert row["methods"][method]["samples_seconds"] == [None, None]
    assert message in row["methods"][method]["errors"][0]["message"]
    assert row["comparisons"][method][0]["status"] == "incomplete"
    assert row["methods"]["tonari"]["status"] == "passed"
    other = "pymatgen" if method == "ckdtree" else "ckdtree"
    assert row["comparisons"][other][0]["status"] == "passed"


def test_sweep_continues_after_reference_limit(monkeypatch, capsys):
    monkeypatch.setattr(
        compare, "ckdtree_reference", partial(compare.ckdtree_reference, max_shifts=1)
    )
    status, report = _report(capsys, "--sizes", "8", "16")
    assert status == 1
    assert [row["status"] for row in report["rows"]] == [
        "passed",
        "incomplete",
        "passed",
        "incomplete",
    ]


def test_sweep_records_comparison_exception_and_continues(monkeypatch, capsys):
    original = compare.compare_keys
    first = True

    def compare_after_error(*args, **kwargs):
        nonlocal first
        if first:
            first = False
            raise MemoryError("comparison allocation failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(compare, "compare_keys", compare_after_error)
    status, report = _report(capsys, "--sizes", "8", "16", "--workload", "nonperiodic")
    assert status == 1
    first_row, second_row = report["rows"]
    assert first_row["status"] == "incomplete"
    first_check, later_check = first_row["comparisons"]["ckdtree"]
    assert first_check["error"]["type"] == "MemoryError"
    assert later_check["passed"]
    assert second_row["status"] == "passed"


def test_cloud_generation_is_deterministic_and_scales_at_fixed_density():
    args = compare._parse_args(
        ["--sizes", "8", "64", "--seed", "12", "--dtype", "float32"]
    )
    specs = list(compare._case_specs(args))
    for spec in specs:
        first = compare._load_cloud(spec)
        second = compare._load_cloud(spec)
        altered = compare._load_cloud({**spec, "seed": 13})
        np.testing.assert_array_equal(first.positions, second.positions)
        assert not np.array_equal(first.positions, altered.positions)
        assert first.positions.dtype == np.float32
        assert first.pbc.tolist() == [spec["workload"] == "skew-periodic"] * 3
    for small, large in zip(specs[:2], specs[2:], strict=True):
        np.testing.assert_array_equal(
            2 * compare._load_cloud(small).cell, compare._load_cloud(large).cell
        )


def test_single_cloud_uses_cuda_resident_mode(capsys):
    status = compare.main(["--points", "8", "--warmup", "0", "--repeats", "1"])
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert report["execution"]["residency"] == "device"
    assert len(report["rows"]) == 1
    assert report["rows"][0]["case"]["points"] == 8
    assert report["rows"][0]["tonari_settings"]["device"] == 0


def test_measurement_order_rotates_after_warmup(skew_case, monkeypatch, capsys):
    order = []
    for name in ("neighbor_list", "ckdtree_reference", "pymatgen_neighbor_list"):
        original = getattr(compare, name)

        def record(positions, *args, name=name, original=original, **kwargs):
            if len(positions) == 3:
                order.append(name)
            return original(positions, *args, **kwargs)

        monkeypatch.setattr(compare, name, record)

    status = compare.main(
        [
            "--input",
            str(skew_case),
            "--reference",
            "both",
            "--repeats",
            "3",
        ]
    )
    assert status == 0
    assert order == [
        "neighbor_list",
        "ckdtree_reference",
        "pymatgen_neighbor_list",
        "neighbor_list",
        "ckdtree_reference",
        "pymatgen_neighbor_list",
        "ckdtree_reference",
        "pymatgen_neighbor_list",
        "neighbor_list",
        "pymatgen_neighbor_list",
        "neighbor_list",
        "ckdtree_reference",
    ]
    assert json.loads(capsys.readouterr().out)["execution"]["warmups"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--points", "4", "--sizes", "8"],
        ["--points", "0"],
        ["--sizes", "0"],
        ["--reference", "both"],
        ["--device", "-1"],
        ["--repeats", "0"],
        ["--input", "cloud.npz", "--cutoff", "1"],
        ["--input", "cloud.npz", "--seed", "42"],
        ["--input", "cloud.npz", "--dtype", "float64"],
    ],
)
def test_cli_rejects_incompatible_options(args):
    with pytest.raises(SystemExit) as exc_info:
        compare.main(args)
    assert exc_info.value.code == 2


def test_compare_default_sizes_and_oom_skip(capsys):
    assert compare.DEFAULT_SIZES[0] == 65_536
    assert compare.DEFAULT_SIZES[-1] == 65_536 * 1024
    assert all(n > 0 and (n & (n - 1)) == 0 for n in compare.DEFAULT_SIZES)

    status = compare.main(
        [
            "--sizes",
            "65536",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--host-memory-gib",
            "0.0001",
        ]
    )
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"]
    assert len(report["rows"]) == 2
    assert all(
        row["status"] == "oom" and row["oom_kind"] == "host" for row in report["rows"]
    )
