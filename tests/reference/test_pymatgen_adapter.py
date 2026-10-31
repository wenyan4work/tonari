from __future__ import annotations

from importlib.metadata import version
from itertools import product

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.optimization import neighbors

from tests.support.exact_reference import exact_neighbor_list
from tests.support.pymatgen_reference import (
    PymatgenReferenceUnsupported,
    _complete_cell,
    pymatgen_neighbor_list,
)


def _keys(output: tuple[np.ndarray, np.ndarray]) -> list[tuple[int, ...]]:
    pairs, shifts = output
    assert pairs.dtype == np.int64 and pairs.shape == (len(shifts), 2)
    assert shifts.dtype == np.int32 and shifts.shape == (len(pairs), 3)
    rows = sorted(
        tuple(int(x) for x in row) for row in np.column_stack((pairs, shifts))
    )
    assert len(rows) == len(set(rows)), "duplicate full atom-image keys"
    return rows


def _compare(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray, cutoff: float
) -> None:
    for half, onsite in product((False, True), repeat=2):
        expected = _keys(
            exact_neighbor_list(
                positions, cell, pbc, cutoff, half_list=half, include_self=onsite
            )
        )
        actual = _keys(
            pymatgen_neighbor_list(
                positions, cell, pbc, cutoff, half_list=half, include_self=onsite
            )
        )
        assert actual == expected
        for i, j, x, y, z in actual:
            assert all(pbc[a] or (x, y, z)[a] == 0 for a in range(3))
            if half:
                assert (i, j, x, y, z) <= (j, i, -x, -y, -z)


def test_pinned_reference_versions() -> None:
    assert version("pymatgen") == "2026.9.24"
    assert version("pymatgen-core") == "2026.9.23"
    assert version("numpy")
    assert version("scipy")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mask", list(product((False, True), repeat=3)))
def test_pimg_001_002_all_masks(dtype: type, mask: tuple[bool, bool, bool]) -> None:
    positions, cell, pbc = (
        np.zeros((1, 3), dtype=dtype),
        np.eye(3, dtype=dtype),
        np.array(mask),
    )
    full = _keys(pymatgen_neighbor_list(positions, cell, pbc, 2.5))
    assert len(full) == [0, 4, 20, 80][sum(mask)]
    if all(mask):
        assert sum(max(map(abs, row[2:])) > 1 for row in full) == 54
    _compare(positions, cell, pbc, 2.5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_003_anisotropic(dtype: type) -> None:
    positions = np.zeros((1, 3), dtype=dtype)
    cell = np.diag(np.array([1, 2, 4], dtype=dtype))
    pbc = np.ones(3, dtype=bool)
    assert len(_keys(pymatgen_neighbor_list(positions, cell, pbc, 5.25))) == 76
    _compare(positions, cell, pbc, 5.25)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis,m", list(product(range(3), (2, 4, 8, 32))))
def test_pimg_004_wire_and_singular_inactive_cell(
    dtype: type, axis: int, m: int
) -> None:
    positions = np.zeros((1, 3), dtype=dtype)
    cell = np.zeros((3, 3), dtype=dtype)
    cell[axis, axis] = 1
    pbc = np.eye(3, dtype=bool)[axis]
    keys = _keys(pymatgen_neighbor_list(positions, cell, pbc, m + 0.5))
    assert len(keys) == 2 * m
    assert max(abs(k[2 + axis]) for k in keys) == m
    _compare(positions, cell, pbc, m + 0.5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_005_skew(dtype: type) -> None:
    positions = np.zeros((1, 3), dtype=dtype)
    cell = np.array([[4, 0, 0], [28, 0.25, 0], [0, 0, 4]], dtype=dtype)
    pbc = np.ones(3, dtype=bool)
    assert _keys(pymatgen_neighbor_list(positions, cell, pbc, 0.375)) == [
        (0, 0, -7, 1, 0),
        (0, 0, 7, -1, 0),
    ]
    _compare(positions, cell, pbc, 0.375)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("translated", [False, True])
def test_pimg_006_distinct_original_representatives(
    dtype: type, translated: bool
) -> None:
    positions = np.array([[0, 0, 0], [0.75, 0, 0]], dtype=dtype)
    if translated:
        positions += np.array([[13, -5, 0], [-17, 7, 0]], dtype=dtype)
    cell, pbc = np.eye(3, dtype=dtype), np.ones(3, dtype=bool)
    assert len(_keys(pymatgen_neighbor_list(positions, cell, pbc, 2.5))) == 298
    _compare(positions, cell, pbc, 2.5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_007_sweep_and_binary_boundaries(dtype: type) -> None:
    positions, cell, pbc = (
        np.zeros((1, 3), dtype=dtype),
        np.eye(3, dtype=dtype),
        np.ones(3, dtype=bool),
    )
    for cutoff, count in (
        (0.5, 0),
        (1.0, 0),
        (1.5, 18),
        (2.0, 26),
        (2.5, 80),
        (3.5, 178),
    ):
        assert len(_keys(pymatgen_neighbor_list(positions, cell, pbc, cutoff))) == count
        _compare(positions, cell, pbc, cutoff)
    for cutoff in (
        np.nextafter(dtype(2), dtype(0)),
        dtype(2),
        np.nextafter(dtype(2), dtype(3)),
    ):
        keys = _keys(pymatgen_neighbor_list(positions, cell, pbc, float(cutoff)))
        assert ((0, 0, 2, 0, 0) in keys) == (cutoff > 2)
        assert keys == _keys(exact_neighbor_list(positions, cell, pbc, float(cutoff)))


def test_coincident_distinct_atoms_strict_boundary_and_sign() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cell = np.diag([3.0, 0.0, 0.0])
    pbc = np.array([True, False, False])
    for cutoff in (np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0)):
        _compare(positions, cell, pbc, cutoff)
    assert _keys(pymatgen_neighbor_list(positions, cell, pbc, 1.0)) == [
        (0, 1, 0, 0, 0),
        (1, 0, 0, 0, 0),
    ]
    positions = np.array([[0.0, 0.0, 0.0], [2.75, 0.0, 0.0]])
    assert _keys(pymatgen_neighbor_list(positions, cell, pbc, 0.5)) == [
        (0, 1, -1, 0, 0),
        (1, 0, 1, 0, 0),
    ]


def test_batch_and_inactive_rows_do_not_change_topology() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.0]])
    cell = np.stack((np.zeros((3, 3)), np.eye(3), np.diag([0.0, 1.0, 0.0])))
    pbc = np.array([[False] * 3, [False] * 3, [False, True, False]])
    ptr = np.array([0, 2, 2, 3], dtype=np.int64)
    actual = _keys(pymatgen_neighbor_list(positions, cell, pbc, 1.5, ptr))
    assert actual == _keys(exact_neighbor_list(positions, cell, pbc, 1.5, ptr))
    altered = cell.copy()
    altered[2, 0] = [10.0, 10.0, 10.0]
    altered[2, 2] = altered[2, 1]
    assert _keys(pymatgen_neighbor_list(positions, altered, pbc, 1.5, ptr)) == actual
    completed = _complete_cell(altered[2], pbc[2])
    np.testing.assert_array_equal(completed[1], altered[2, 1])
    assert np.linalg.det(completed) != 0


def test_candidate_duplicates_are_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    original = neighbors.find_points_in_spheres

    def duplicate(*args: object, **kwargs: object) -> tuple[np.ndarray, ...]:
        values = original(*args, **kwargs)
        return tuple(np.concatenate((x, x[:1])) for x in values)

    monkeypatch.setattr(neighbors, "find_points_in_spheres", duplicate)
    with pytest.raises(PymatgenReferenceUnsupported, match="duplicate"):
        pymatgen_neighbor_list(np.zeros((1, 3)), np.eye(3), np.ones(3, dtype=bool), 2.5)


def test_resource_and_condition_limits_are_explicit() -> None:
    positions = np.zeros((1, 3))
    pbc = np.ones(3, dtype=bool)
    with pytest.raises(PymatgenReferenceUnsupported, match="budget"):
        pymatgen_neighbor_list(positions, np.eye(3), pbc, 2.5, max_images=10)
    with pytest.raises(PymatgenReferenceUnsupported, match="condition"):
        pymatgen_neighbor_list(positions, np.diag([1.0, 1.0, 1e-8]), pbc, 1.0)


def test_structure_neighbor_list_integration() -> None:
    cell = np.eye(3) * 4.0
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    structure = Structure(
        Lattice(cell, pbc=(True, True, True)),
        ["H", "He"],
        positions,
        coords_are_cartesian=True,
        to_unit_cell=False,
    )
    sources, targets, images, _ = structure.get_neighbor_list(
        1.0, numerical_tol=1e-8, exclude_self=False
    )
    structure_keys = sorted(
        (int(i), int(j), *(int(x) for x in s))
        for i, j, s in zip(sources, targets, images, strict=True)
    )
    assert structure_keys == _keys(
        pymatgen_neighbor_list(
            positions, cell, np.ones(3, dtype=bool), 1.0, include_self=True
        )
    )


def test_external_squared_tolerance_and_min_radius_behavior() -> None:
    lattice = np.eye(3)
    periodic = np.zeros(3, dtype=np.int64)
    centers = np.zeros((1, 3))
    # 1.0001^2 < 1^2 + .001, while 1.001^2 > 1^2 + .001.
    points = np.array([[1.0001, 0, 0], [1.001, 0, 0]])
    _, indexes, _, _ = neighbors.find_points_in_spheres(
        points, centers, 1.0, periodic, lattice, tol=0.001, min_r=0.0
    )
    assert indexes.tolist() == [0]
    points = np.array([[0.502, 0, 0]])
    direct = neighbors.find_points_in_spheres(
        points, centers, 0.5, periodic, lattice, tol=0.01, min_r=0.0
    )
    recursive = neighbors.find_points_in_spheres(
        points, centers, 0.5, periodic, lattice, tol=0.01, min_r=1.0
    )
    assert direct[1].tolist() == [0]
    assert recursive[1].tolist() == []


def test_float64_successor_uses_stable_external_bin_layout() -> None:
    # A tol=0 query at this radius previously corrupted memory in core 2026.9.23
    # due to the external Cartesian bin boundary calculation. Never invoke the
    # unsafe zero-tolerance variant in this regression.
    positions = np.zeros((1, 3))
    cell = np.eye(3)
    pbc = np.ones(3, dtype=bool)
    radius = np.nextafter(2.0, np.inf)
    expected = _keys(exact_neighbor_list(positions, cell, pbc, radius))
    assert len(expected) == 32
    for _ in range(10):
        assert _keys(pymatgen_neighbor_list(positions, cell, pbc, radius)) == expected


def test_uniform_extreme_cell_scale_is_explicitly_unsupported() -> None:
    positions = np.zeros((1, 3))
    for scale in (1e-100, 1e100):
        with pytest.raises(PymatgenReferenceUnsupported, match="cell scale"):
            pymatgen_neighbor_list(
                positions, scale * np.eye(3), np.ones(3, dtype=bool), scale
            )
