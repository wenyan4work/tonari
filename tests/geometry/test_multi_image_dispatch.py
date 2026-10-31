from __future__ import annotations

from collections.abc import Callable
from itertools import product

import numpy as np
import pytest
import torch

from tests.support.exact_reference import exact_neighbor_list
from tonari import neighbor_list
from tonari._extensions import load_numpy_cpu


def _rows(
    pairs: np.ndarray | torch.Tensor, shifts: np.ndarray | torch.Tensor
) -> np.ndarray:
    if isinstance(pairs, torch.Tensor):
        pairs = pairs.detach().numpy()
    if isinstance(shifts, torch.Tensor):
        shifts = shifts.detach().numpy()
    assert pairs.dtype == np.int64 and shifts.dtype == np.int32
    assert pairs.shape == (len(shifts), 2) and shifts.shape == (len(pairs), 3)
    joined = np.column_stack((pairs, shifts))
    assert len(np.unique(joined, axis=0)) == len(joined), (
        "duplicate full atom-image key"
    )
    if len(joined):
        joined = joined[np.lexsort(tuple(joined[:, i] for i in reversed(range(5))))]
    return joined


def _expected_wire(
    count: int, radius: float, half: bool, include_self: bool
) -> np.ndarray:
    bound = int(np.ceil(radius)) - 1
    shifts = (
        range(-bound, 1 if include_self else 0) if half else range(-bound, bound + 1)
    )
    return np.asarray(
        [(i, i, x, 0, 0) for i in range(count) for x in shifts if x or include_self],
        dtype=np.int64,
    ).reshape(-1, 5)


def _record(
    record_property: Callable[[str, object], None],
    *,
    count: int,
    radius: float,
    half: bool,
    include_self: bool,
    precision: str,
    algorithm: str,
    ecosystem: str,
    dtype: type,
    expected: np.ndarray,
    actual: np.ndarray,
    selected: str,
) -> None:
    outside = int(np.count_nonzero(np.max(np.abs(actual[:, 2:]), axis=1) > 1))
    fields: dict[str, object] = {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF,PIMG-004",
        "radius": radius,
        "num_atoms": count,
        "dtype": dtype.__name__,
        "ecosystem": ecosystem,
        "half_list": half,
        "include_self": include_self,
        "rank_count": 1,
        "screening_path": "none",
        "active_edge_lengths": "[1.0]",
        "pbc_mask": "[true,false,false]",
        "max_public_shift": str(np.max(np.abs(expected[:, 2:]), axis=0).tolist()),
        "expected_keys": len(expected),
        "observed_keys": len(actual),
        "outside_first_shell": outside,
        "requested_algorithm": algorithm,
        "observed_algorithm": selected,
        "precision": precision,
        "status": "passed",
    }
    for key, value in fields.items():
        record_property(key, value)


@pytest.mark.parametrize("count", [255, 256, 257, 513])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ecosystem", ["numpy", "torch"])
@pytest.mark.parametrize("precision", ["native", "robust"])
@pytest.mark.parametrize("algorithm", ["auto", "brute_force", "cell_list"])
@pytest.mark.parametrize("half,include_self", list(product((False, True), repeat=2)))
def test_large_periodic_images_run_all_cpu_paths(
    count: int,
    dtype: type,
    ecosystem: str,
    precision: str,
    algorithm: str,
    half: bool,
    include_self: bool,
    record_property: Callable[[str, object], None],
) -> None:
    # One periodic unit vector and widely separated atoms make the complete
    # graph analytic, including every self-image and no cross-atom edge.
    positions = np.zeros((count, 3), dtype=dtype)
    positions[:, 1] = np.arange(count, dtype=dtype) * 10
    cell = np.diag(np.array([1, 0, 0], dtype=dtype))
    pbc = np.array([True, False, False])
    args = (positions, cell, pbc)
    if ecosystem == "torch":
        args = tuple(torch.from_numpy(x) for x in args)
    result = neighbor_list(
        "PS",
        *args,
        2.5,
        precision=precision,
        algorithm=algorithm,
        half_list=half,
        include_self=include_self,
    )
    actual = _rows(*result)
    expected = _expected_wire(count, 2.5, half, include_self)
    np.testing.assert_array_equal(actual, expected)
    selected = "not exposed by native/Torch binding"
    if precision == "robust":
        pairs, shifts, stats = load_numpy_cpu().neighbor_list(
            positions,
            np.array([0, count], dtype=np.int64),
            cell[None],
            pbc[None],
            2.5,
            half,
            include_self,
            algorithm,
            1,
            "robust",
            diagnostics=True,
        )
        np.testing.assert_array_equal(_rows(pairs, shifts), expected)
        selected = "cell_list" if stats["cell_list_sources"] else "brute_force"
        if algorithm in ("cell_list", "auto"):
            assert stats["cell_list_sources"] == count
            assert stats["brute_force_sources"] == 0
        else:
            assert stats["brute_force_sources"] == count
            assert stats["cell_list_sources"] == 0
    _record(
        record_property,
        count=count,
        radius=2.5,
        half=half,
        include_self=include_self,
        precision=precision,
        algorithm=algorithm,
        ecosystem=ecosystem,
        dtype=dtype,
        expected=expected,
        actual=actual,
        selected=selected,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ecosystem", ["numpy", "torch"])
@pytest.mark.parametrize("precision", ["native", "robust"])
@pytest.mark.parametrize("algorithm", ["auto", "brute_force", "cell_list"])
@pytest.mark.parametrize("half,include_self", list(product((False, True), repeat=2)))
def test_multiple_atoms_require_shift_32(
    dtype: type,
    ecosystem: str,
    precision: str,
    algorithm: str,
    half: bool,
    include_self: bool,
    record_property: Callable[[str, object], None],
) -> None:
    positions = np.zeros((3, 3), dtype=dtype)
    positions[:, 1] = np.arange(3, dtype=dtype) * 100
    cell = np.diag(np.array([1, 0, 0], dtype=dtype))
    pbc = np.array([True, False, False])
    args = (positions, cell, pbc)
    if ecosystem == "torch":
        args = tuple(torch.from_numpy(x) for x in args)
    actual = _rows(
        *neighbor_list(
            "PS",
            *args,
            32.5,
            precision=precision,
            algorithm=algorithm,
            half_list=half,
            include_self=include_self,
        )
    )
    expected = _expected_wire(3, 32.5, half, include_self)
    np.testing.assert_array_equal(actual, expected)
    selected = f"explicit {algorithm}" if algorithm != "auto" else "auto not exposed"
    if precision == "robust":
        pairs, shifts, stats = load_numpy_cpu().neighbor_list(
            positions,
            np.array([0, 3], dtype=np.int64),
            cell[None],
            pbc[None],
            32.5,
            half,
            include_self,
            algorithm,
            1,
            "robust",
            diagnostics=True,
        )
        np.testing.assert_array_equal(_rows(pairs, shifts), expected)
        selected = "cell_list" if stats["cell_list_sources"] else "brute_force"
        expected_path = "cell_list" if algorithm == "cell_list" else "brute_force"
        assert selected == expected_path
        assert stats[f"{expected_path}_sources"] == 3
    _record(
        record_property,
        count=3,
        radius=32.5,
        half=half,
        include_self=include_self,
        precision=precision,
        algorithm=algorithm,
        ecosystem=ecosystem,
        dtype=dtype,
        expected=expected,
        actual=actual,
        selected=selected,
    )


def _keys(rows: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(map(int, row)) for row in rows}


def _require_graph(
    actual: Callable[[], tuple[np.ndarray, np.ndarray]], expected: set[tuple[int, ...]]
) -> None:
    try:
        pairs, shifts = actual()
    except Exception as exc:
        raise AssertionError(f"unjustified exception for valid cutoff: {exc}") from exc
    observed = _keys(_rows(pairs, shifts))
    missing, extra = expected - observed, observed - expected
    assert not missing and not extra, (
        f"missing={sorted(missing)}, extra={sorted(extra)}"
    )


def test_full_keys_kill_fixed_shell_and_cutoff_mutants(
    record_property: Callable[[str, object], None],
) -> None:
    positions = np.zeros((1, 3))
    cell = np.eye(3)
    pbc = np.ones(3, dtype=bool)
    cutoff = 2.5
    baseline = neighbor_list("PS", positions, cell, pbc, cutoff, precision="robust")
    reference = exact_neighbor_list(positions, cell, pbc, cutoff)
    expected = _keys(_rows(*reference))
    assert (
        len(expected) == 80
        and sum(max(map(abs, key[2:])) > 1 for key in expected) == 54
    )
    _require_graph(lambda: baseline, expected)

    def shell(limit: int) -> tuple[np.ndarray, np.ndarray]:
        pairs, shifts = baseline
        keep = np.max(np.abs(shifts), axis=1) <= limit
        return pairs[keep], shifts[keep]

    # Mutants (a) [-1,1] and (b) primary plus 26 adjacent cells are the same
    # restricted translation set in this fully periodic cubic fixture.
    mutants = {
        "fixed-component-shell": lambda: shell(1),
        "26-adjacent-cells": lambda: shell(1),
    }
    for name, mutant in mutants.items():
        with pytest.raises(AssertionError, match="missing=") as failure:
            _require_graph(mutant, expected)
        assert "missing=" in str(failure.value), name
    # Mutant (e) retains only the nearest target image per atom pair.
    pairs, shifts = baseline
    distance = np.sum(shifts.astype(np.int64) ** 2, axis=1)
    nearest = np.flatnonzero(distance == distance.min())[:1]
    with pytest.raises(AssertionError, match="missing="):
        _require_graph(lambda: (pairs[nearest], shifts[nearest]), expected)

    # Mutant (d) rejects or clamps at the shortest, longest, or half-edge
    # thresholds. Distinct edge lengths make min-edge and max-edge cases
    # independently observable rather than relying on a cubic coincidence.
    anisotropic = np.diag([1.0, 2.0, 4.0])
    radius = 5.25
    physical = neighbor_list(
        "PS", positions, anisotropic, pbc, radius, precision="robust"
    )
    physical_expected = _keys(
        _rows(*exact_neighbor_list(positions, anisotropic, pbc, radius))
    )
    assert len(physical_expected) == 76
    _require_graph(lambda: physical, physical_expected)
    for boundary in (0.5, 1.0, 2.0, 4.0):

        def reject(boundary: float = boundary) -> tuple[np.ndarray, np.ndarray]:
            if radius >= boundary:
                raise ValueError("mutated cutoff-to-edge precondition")
            return physical

        with pytest.raises(AssertionError, match="unjustified exception"):
            _require_graph(reject, physical_expected)
        with pytest.raises(AssertionError, match="missing="):
            _require_graph(
                lambda boundary=boundary: neighbor_list(
                    "PS", positions, anisotropic, pbc, boundary, precision="robust"
                ),
                physical_expected,
            )

    wire = np.diag([1.0, 0, 0])
    wire_pbc = np.array([True, False, False])
    far = neighbor_list("PS", positions, wire, wire_pbc, 32.5, precision="robust")
    far_expected = _keys(_rows(*exact_neighbor_list(positions, wire, wire_pbc, 32.5)))
    assert (0, 0, 32, 0, 0) in far_expected and (0, 0, -32, 0, 0) in far_expected
    _require_graph(lambda: far, far_expected)
    limited = np.max(np.abs(far[1]), axis=1) <= 2
    with pytest.raises(AssertionError, match="missing="):
        _require_graph(lambda: (far[0][limited], far[1][limited]), far_expected)
    for name, value in {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF,PIMG-001,PIMG-003,PIMG-004",
        "radius": "2.5,5.25,32.5",
        "active_edge_lengths": "[1,1,1];[1,2,4];[1]",
        "pbc_mask": "[true,true,true];[true,true,true];[true,false,false]",
        "max_public_shift": "[2,2,2];[5,2,1];[32,0,0]",
        "expected_keys": "80,76,64",
        "observed_keys": f"{len(expected)},{len(physical_expected)},{len(far_expected)}",
        "outside_first_shell": f"54,{sum(max(map(abs, key[2:])) > 1 for key in physical_expected)},62",
        "requested_algorithm": "auto",
        "observed_algorithm": "mutation test uses complete oracle-key comparisons",
        "precision": "robust",
        "screening_path": "none",
        "rank_count": 1,
        "mutations": "fixed-shell-1,26-cells,fixed-shell-2,edge-reject,edge-clamp,nearest-only",
    }.items():
        record_property(name, value)
