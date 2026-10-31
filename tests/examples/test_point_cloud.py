from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pytest

from examples.point_cloud import (
    benchmark,
    canonical_keys,
    cell_from_parameters,
    ckdtree_reference,
    compare_keys,
    generate_cloud,
    load_case,
    main,
    save_case,
)
from tonari import neighbor_list


def brute_keys(positions, cell, pbc, cutoff, half_list=False, include_self=False):
    # Bounded independent test enumeration; these modest test geometries need
    # at most four images. The example reference itself never uses a fixed shell.
    keys = []
    axes = [range(-4, 5) if axis else [0] for axis in pbc]
    for shift in itertools.product(*axes):
        for i, source in enumerate(positions):
            for j, target in enumerate(positions):
                if i == j and not any(shift) and not include_self:
                    continue
                key = (i, j, *shift)
                reverse = (j, i, *(-s for s in shift))
                if half_list and key > reverse:
                    continue
                delta = target - source + np.array(shift) @ cell
                if delta @ delta < cutoff**2:
                    keys.append(key)
    return np.array(keys, dtype=np.int64).reshape(-1, 5)


@pytest.mark.parametrize("mask", list(itertools.product([False, True], repeat=3)))
@pytest.mark.parametrize(
    "half_list,include_self", list(itertools.product([False, True], repeat=2))
)
def test_analytic_multi_image_masks(mask, half_list, include_self):
    positions, cell, pbc = np.zeros((1, 3)), np.eye(3), np.array(mask)
    keys, info = ckdtree_reference(
        positions, cell, pbc, 2.5, half_list=half_list, include_self=include_self
    )
    count = [0, 4, 20, 80][sum(mask)] // (2 if half_list else 1) + include_self
    assert len(keys) == count
    assert not keys[:, 2:][:, ~pbc].any()
    actual = np.column_stack(
        neighbor_list(
            "ijS",
            positions,
            cell,
            pbc,
            2.5,
            half_list=half_list,
            include_self=include_self,
        )
    )
    assert compare_keys(actual, keys)["passed"]
    assert info["shift_limits"] == [2 if periodic else 0 for periodic in mask]


def test_skew_cell_distant_images_and_many_repeat_wire():
    cell = np.array([[4, 0, 0], [28, 0.25, 0], [0, 0, 4]])
    keys, _ = ckdtree_reference(np.zeros((1, 3)), cell, np.ones(3, dtype=bool), 0.375)
    np.testing.assert_array_equal(
        canonical_keys(keys), [[0, 0, -7, 1, 0], [0, 0, 7, -1, 0]]
    )
    wire = np.diag([0.0, 1.0, 0.0])
    keys, _ = ckdtree_reference(
        np.zeros((1, 3)), wire, np.array([False, True, False]), 32.5
    )
    assert len(keys) == 64
    assert np.max(np.abs(keys[:, 3])) == 32


@pytest.mark.parametrize("mask", list(itertools.product([False, True], repeat=3)))
@pytest.mark.parametrize(
    "half_list,include_self", list(itertools.product([False, True], repeat=2))
)
def test_triclinic_against_independent_brute_force(mask, half_list, include_self):
    cell = np.array([[2, 0, 0], [0.5, 1.5, 0], [0.25, -0.5, 1.25]])
    positions = np.array([[0, 0, 0], [0, 0, 0], [0.5, 0.125, 0.25], [1.875, 0, 0]])
    pbc = np.array(mask)
    reference, _ = ckdtree_reference(
        positions,
        cell,
        pbc,
        0.75,
        half_list=half_list,
        include_self=include_self,
        chunk_size=2,
    )
    expected = brute_keys(positions, cell, pbc, 0.75, half_list, include_self)
    assert compare_keys(reference, expected)["passed"]


@pytest.mark.parametrize(
    "cutoff,count", [(np.nextafter(1.0, 0.0), 0), (1.0, 0), (np.nextafter(1.0, 2.0), 2)]
)
def test_exact_cutoff_resolution(cutoff, count):
    keys, info = ckdtree_reference(
        np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.eye(3), np.zeros(3, dtype=bool), cutoff
    )
    assert len(keys) == count
    assert info["exact_boundary_checks"] >= 2


@pytest.mark.parametrize("distribution", ["uniform", "normal", "lognormal", "clusters"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
def test_generated_clouds_match_tonari(distribution, dtype, algorithm):
    cell = cell_from_parameters([4, 5, 6], [75, 85, 65]).astype(dtype)
    pbc = np.array([True, False, True])
    positions = generate_cloud(60, cell, pbc, distribution=distribution, dtype=dtype)
    np.testing.assert_array_equal(
        positions, generate_cloud(60, cell, pbc, distribution=distribution, dtype=dtype)
    )
    reference, _ = ckdtree_reference(positions, cell, pbc, 0.625)
    actual = np.column_stack(
        neighbor_list("ijS", positions, cell, pbc, 0.625, algorithm=algorithm)
    )
    assert compare_keys(actual, reference)["passed"]


def test_only_periodic_axes_are_wrapped():
    cell, pbc = np.eye(3), np.array([True, False, False])
    points = generate_cloud(100, cell, pbc, distribution="normal", scale=10)
    assert np.all((points[:, 0] >= 0) & (points[:, 0] < 1))
    assert np.any((points[:, 1:] < 0) | (points[:, 1:] > 1))
    unwrapped = generate_cloud(
        100, cell, pbc, distribution="normal", scale=10, wrap_periodic=False
    )
    np.testing.assert_allclose(unwrapped[:, 0] % 1, points[:, 0])
    np.testing.assert_array_equal(unwrapped[:, 1:], points[:, 1:])


def test_original_representative_shifts():
    cell, pbc = np.eye(3), np.ones(3, dtype=bool)
    points = np.array([[0.0, 0, 0], [0.75, 0, 0]])
    expected, _ = ckdtree_reference(points, cell, pbc, 2.5)
    moves = np.array([[13, -5, 0], [-17, 7, 0]])
    translated, _ = ckdtree_reference(points + moves, cell, pbc, 2.5)
    expected[:, 2:] += moves[expected[:, 0]] - moves[expected[:, 1]]
    assert len(translated) == 298
    assert compare_keys(translated, expected)["passed"]


def test_empty_cloud_and_explicit_reference_budgets():
    keys, _ = ckdtree_reference(np.empty((0, 3)), np.eye(3), np.zeros(3, dtype=bool), 1)
    assert keys.shape == (0, 5)
    keys, _ = ckdtree_reference(
        np.empty((0, 3)), np.zeros((3, 3)), np.ones(3, dtype=bool), 1
    )
    assert keys.shape == (0, 5)
    with pytest.raises(ValueError, match="lattice translations"):
        ckdtree_reference(
            np.zeros((1, 3)), np.eye(3), np.ones(3, dtype=bool), 2.5, max_shifts=1
        )
    with pytest.raises(ValueError, match="candidate budget"):
        ckdtree_reference(
            np.zeros((5, 3)), np.eye(3), np.zeros(3, dtype=bool), 1, max_candidates=2
        )
    with pytest.raises(ValueError, match="linearly independent"):
        ckdtree_reference(np.zeros((1, 3)), np.zeros((3, 3)), np.ones(3, dtype=bool), 1)


def test_full_key_comparison_detects_duplicates_and_equal_count_errors():
    expected = np.array([[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
    actual = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0]])
    result = compare_keys(actual, expected)
    assert not result["passed"] and result["duplicates"] == 1 and result["missing"] == 1
    actual[1] = [1, 0, 1, 0, 0]
    result = compare_keys(actual, expected)
    assert not result["passed"] and result["extra"] == result["missing"] == 1


def test_case_round_trip_preserves_actual_arrays(tmp_path):
    cell, pbc = np.eye(3, dtype=np.float32), np.array([False, True, False])
    points = generate_cloud(10, cell, pbc, dtype="float32")
    path = tmp_path / "case.npz"
    save_case(path, points, cell, pbc, 0.25, {"seed": 42})
    loaded = load_case(path)
    for expected, actual in zip((points, cell, pbc), loaded[:3], strict=True):
        np.testing.assert_array_equal(expected, actual)
        assert expected.dtype == actual.dtype
    assert loaded[3:] == (0.25, {"seed": 42})
    with pytest.raises(FileExistsError):
        save_case(path, points, cell, pbc, 0.25, {})


def test_cli_save_replay_and_report(tmp_path, monkeypatch):
    path, report = tmp_path / "case.npz", tmp_path / "report.json"
    common = ["point_cloud", "--warmup-seconds", "0", "--repeats", "5"]
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + [
            "--points",
            "40",
            "--distribution",
            "clusters",
            "--lengths",
            "4",
            "5",
            "6",
            "--angles",
            "75",
            "85",
            "65",
            "--pbc",
            "101",
            "--save-case",
            str(path),
            "--report",
            str(report),
        ],
    )
    assert main() == 0
    first = json.loads(report.read_text())
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + [
            "--load-case",
            str(path),
            "--backend",
            "torch",
            "--algorithm",
            "brute_force",
            "--report",
            str(report),
        ],
    )
    assert main() == 0
    second = json.loads(report.read_text())
    assert first["verification"] == second["verification"]
    assert second["verification"]["passed"]
    assert second["environment"]["tonari"]
    assert second["environment"]["cpu"]
    assert len(second["tonari_timing"]["samples_ms"]) == 5


@pytest.mark.cuda
@pytest.mark.skipif("not torch.cuda.is_available()", reason="CUDA is unavailable")
def test_torch_cuda_example(tmp_path, monkeypatch):
    report = tmp_path / "cuda.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "point_cloud",
            "--points",
            "60",
            "--backend",
            "torch",
            "--device",
            "cuda:0",
            "--pbc",
            "101",
            "--warmup-seconds",
            "0",
            "--repeats",
            "5",
            "--report",
            str(report),
        ],
    )
    assert main() == 0
    assert json.loads(report.read_text())["verification"]["passed"]


@pytest.mark.parametrize(
    "lengths,angles",
    [([0, 1, 1], [90, 90, 90]), ([1, 1, 1], [0, 90, 90]), ([1, 1, 1], [10, 10, 170])],
)
def test_invalid_cell_parameters(lengths, angles):
    with pytest.raises(ValueError):
        cell_from_parameters(lengths, angles)


def test_benchmark_warms_and_completes_each_call():
    calls = []

    def call():
        calls.append("call")
        return (len(calls),)

    def sync():
        calls.append("sync")

    with pytest.warns(UserWarning, match="samples are few"):
        result, info = benchmark(call, sync, 0, 3, 2)
    assert calls.count("call") == 5
    assert info["warmup_calls"] == 3 and len(info["samples_ms"]) == 2
    assert calls[-1] == "sync" and result[0] == len(calls) - 1
