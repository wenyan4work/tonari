from __future__ import annotations

import json

import numpy as np

from benchmarks import compare
from examples.point_cloud import save_case


def test_compare_replays_skew_periodic_case_against_both_references(tmp_path, capsys):
    positions = np.array([[0, 0, 0], [0, 0, 0], [0.75, 0, 0]], dtype=np.float32)
    cell = np.array([[1, 0, 0], [0.5, 1, 0.25], [0, 0, 2]], dtype=np.float32)
    periodic = np.array([True, True, False])
    case = tmp_path / "cloud.npz"
    save_case(case, positions, cell, periodic, 2.25, {})
    status = compare.main(
        ["--input", str(case), "--warmup", "0", "--repeats", "2", "--include-self"]
    )
    report = json.loads(capsys.readouterr().out)

    assert status == 0
    assert report["passed"]
    assert report["case"]["dtype"] == "float32"
    assert report["case"]["pbc"] == periodic.tolist()
    assert set(report["references"]) == {"ckdtree", "pymatgen"}
    for reference in report["references"].values():
        assert reference["verification"]["passed"]
        assert reference["verification"]["actual_edges"] > 0
        assert len(reference["samples_seconds"]) == 2


def test_compare_reports_duplicate_reference_keys(monkeypatch, capsys):
    keys = np.zeros((2, 5), dtype=np.int64)
    monkeypatch.setattr(
        compare, "ckdtree_reference", lambda *args, **kwargs: (keys, {})
    )
    status = compare.main(
        ["--reference", "ckdtree", "--points", "1", "--warmup", "0", "--repeats", "1"]
    )
    report = json.loads(capsys.readouterr().out)

    assert status == 1
    assert report["references"]["ckdtree"]["verification"]["reference_duplicates"] == 1
