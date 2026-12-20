"""Full-corpus and live-reference verification of Tonari pure-CUDA neighbor search."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from tests.support.ckdtree_reference import ckdtree_reference
from tests.support.clouds import compare_keys, generate_cloud
from tests.support.frozen_fixtures import FrozenCase, read_archive
from tests.support.pymatgen_reference import pymatgen_neighbor_list
from tonari import DeviceArray, NeighborList, neighbor_list, to_device

CASES = read_archive()


def _rows(result: NeighborList) -> list[tuple[int, ...]]:
    return [
        (int(s), int(i), int(j), int(x), int(y), int(z))
        for s, i, j, x, y, z in zip(
            result.structure,
            result.source,
            result.target,
            *result.shifts.T,
            strict=True,
        )
    ]


def _check_geometry(case: FrozenCase, result: NeighborList) -> None:
    assert result.vectors is not None and result.distances is not None
    assert result.vectors.dtype == result.distances.dtype == case.positions.dtype
    assert result.vectors.shape == (len(result), 3)
    assert result.distances.shape == (len(result),)
    eps = float(np.finfo(case.positions.dtype).eps)
    tiny = float(np.finfo(case.positions.dtype).smallest_subnormal)
    for row in range(len(result)):
        src = int(result.source[row])
        dst = int(result.target[row])
        shift = tuple(int(v) for v in result.shifts[row])
        exact_vec = []
        for axis in range(3):
            comp = Fraction.from_float(
                float(case.positions[dst, axis])
            ) - Fraction.from_float(float(case.positions[src, axis]))
            for lattice_axis in range(3):
                if shift[lattice_axis]:
                    comp += shift[lattice_axis] * Fraction.from_float(
                        float(case.cell[lattice_axis, axis])
                    )
            exact_vec.append(float(comp))
        for axis in range(3):
            tol = 16.0 * (abs(exact_vec[axis]) * eps + tiny)
            assert abs(float(result.vectors[row, axis]) - exact_vec[axis]) <= tol
        expected_dist = math.hypot(*exact_vec)
        dist_tol = 16.0 * (expected_dist * eps + tiny)
        assert abs(float(result.distances[row]) - expected_dist) <= dist_tol


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("tensor_core", [False, True])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_cuda_matches_all_frozen_cases(
    case: FrozenCase, algorithm: str, tensor_core: bool
) -> None:
    request_geometry = case.id.startswith(("PIMG-005", "PIMG-006", "filter-"))
    result = neighbor_list(
        case.positions,
        case.cutoff,
        cell=case.cell,
        pbc=case.pbc,
        algorithm=algorithm,
        tensor_core=tensor_core,
        ordering="lexicographic",
        vectors=request_geometry,
        distances=request_geometry,
    )
    observed = _rows(result)
    assert len(observed) == len(set(observed)), f"duplicate keys in {case.id}"
    assert observed == [(0, *key) for key in case.keys]
    assert result.diagnostics.tensor_core_sources == (
        len(case.positions) if tensor_core else 0
    )
    if request_geometry:
        _check_geometry(case, result)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "pbc",
    [
        (False, False, False),
        (True, False, False),
        (False, True, True),
        (True, True, True),
    ],
)
@pytest.mark.parametrize(
    ("half_list", "include_self"), list(product((False, True), repeat=2))
)
def test_cuda_host_and_resident_match_pymatgen_and_ckdtree_on_skew_clouds(
    dtype: type[np.float32 | np.float64],
    pbc: tuple[bool, bool, bool],
    half_list: bool,
    include_self: bool,
) -> None:
    # Unreduced skewed triclinic cell with unwrapped coordinates outside [0, 1).
    cell = np.array(
        [[2.25, 0.0, 0.0], [3.5, 1.75, 0.0], [-1.25, 0.75, 2.0]], dtype=dtype
    )
    flags = np.array(pbc, dtype=bool)
    dtype_name = np.dtype(dtype).name
    positions = generate_cloud(
        18,
        cell,
        flags,
        distribution="normal",
        scale=0.6,
        wrap_periodic=False,
        seed=17,
        dtype=dtype_name,
    )
    cutoff = 2.6

    host_res = neighbor_list(
        positions,
        cutoff,
        cell=cell,
        pbc=flags,
        algorithm="auto",
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert not host_res.is_device

    d_pos = to_device(positions, device=0)
    assert isinstance(d_pos, DeviceArray)
    assert d_pos.shape == positions.shape
    assert d_pos.dtype == positions.dtype
    assert d_pos.device == 0

    d_res = neighbor_list(
        d_pos,
        cutoff,
        cell=cell,
        pbc=flags,
        device=0,
        algorithm="auto",
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert d_res.is_device
    assert isinstance(d_res.source, DeviceArray)
    assert isinstance(d_res.target, DeviceArray)
    assert isinstance(d_res.shifts, DeviceArray)
    assert isinstance(d_res.vectors, DeviceArray)
    assert isinstance(d_res.distances, DeviceArray)
    assert d_res.diagnostics.gpu_search_ns > 0

    # Verify third-party __cuda_array_interface__ view interop.
    class _ExternalCudaView:
        def __init__(self, inner):
            self.__cuda_array_interface__ = inner.__cuda_array_interface__

    d_res_ext = neighbor_list(
        _ExternalCudaView(d_pos),
        cutoff,
        cell=cell,
        pbc=flags,
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        ordering="lexicographic",
    )
    assert d_res_ext.is_device

    res_from_dev = d_res.to_host()
    res_from_ext = d_res_ext.to_host()
    assert not res_from_dev.is_device
    assert _rows(host_res) == _rows(res_from_dev) == _rows(res_from_ext)
    tol = 1e-4 if dtype is np.float32 else 1e-11
    np.testing.assert_allclose(
        res_from_dev.vectors, host_res.vectors, atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        res_from_dev.distances, host_res.distances, atol=tol, rtol=tol
    )

    actual = np.column_stack((host_res.source, host_res.target, host_res.shifts))
    ck_keys, _ = ckdtree_reference(
        positions, cell, flags, cutoff, half_list=half_list, include_self=include_self
    )
    pmg_pairs, pmg_shifts = pymatgen_neighbor_list(
        positions, cell, flags, cutoff, half_list=half_list, include_self=include_self
    )
    pmg_keys = np.column_stack((pmg_pairs, pmg_shifts))
    assert compare_keys(actual, ck_keys)["passed"]
    assert compare_keys(actual, pmg_keys)["passed"]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("tensor_core", [False, True])
@pytest.mark.parametrize("half_list", [False, True])
def test_cuda_gpu_resident_0p_modes(
    dtype: str, algorithm: str, tensor_core: bool, half_list: bool
) -> None:
    np_dtype = np.float32 if dtype == "float32" else np.float64
    cell = np.eye(3, dtype=np_dtype) * 6.0
    flags = np.array([False, False, False], dtype=bool)
    positions = generate_cloud(
        300, cell, flags, distribution="uniform", seed=99, dtype=dtype
    )
    d_pos = to_device(positions, device=0)
    d_res = neighbor_list(
        d_pos,
        1.25,
        cell=cell,
        pbc=flags,
        algorithm=algorithm,
        tensor_core=tensor_core,
        half_list=half_list,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert d_res.is_device
    assert d_res.diagnostics.tensor_core_sources == (
        len(positions) if tensor_core else 0
    )
    res_dev = d_res.to_host()
    res_host = neighbor_list(
        positions,
        1.25,
        cell=cell,
        pbc=flags,
        algorithm="cell_list",
        tensor_core=False,
        half_list=half_list,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert _rows(res_dev) == _rows(res_host)
    tol = 1e-4 if np_dtype is np.float32 else 1e-11
    np.testing.assert_allclose(res_dev.vectors, res_host.vectors, atol=tol, rtol=tol)
    np.testing.assert_allclose(
        res_dev.distances, res_host.distances, atol=tol, rtol=tol
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("algorithm", ["auto", "brute_force", "cell_list"])
@pytest.mark.parametrize("tensor_core", [False, True])
def test_cuda_gpu_resident_extreme_exponents(
    dtype: type[np.float32 | np.float64], algorithm: str, tensor_core: bool
) -> None:
    denorm_min = dtype(np.nextafter(dtype(0), dtype(1)))
    max_val = dtype(np.finfo(dtype).max)
    expected_inside = [(0, 0, 1, 0, 0, 0), (0, 1, 0, 0, 0, 0)]

    for extreme in (denorm_min, max_val):
        cutoff = float(extreme)
        boundary = np.array([[0, 0, 0], [extreme, 0, 0]], dtype=dtype)
        d_boundary = to_device(boundary, device=0)
        dev_eq = neighbor_list(
            d_boundary,
            cutoff,
            algorithm=algorithm,
            tensor_core=tensor_core,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        host_eq = neighbor_list(
            boundary,
            cutoff,
            algorithm=algorithm,
            tensor_core=tensor_core,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        assert dev_eq.is_device
        assert _rows(dev_eq.to_host()) == _rows(host_eq) == []

        inside_coord = dtype(np.nextafter(extreme, dtype(0)))
        inside = np.array([[0, 0, 0], [inside_coord, 0, 0]], dtype=dtype)
        d_inside = to_device(inside, device=0)
        dev_in = neighbor_list(
            d_inside,
            cutoff,
            algorithm=algorithm,
            tensor_core=tensor_core,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        host_in = neighbor_list(
            inside,
            cutoff,
            algorithm=algorithm,
            tensor_core=tensor_core,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        assert dev_in.is_device
        res_dev = dev_in.to_host()
        assert _rows(res_dev) == _rows(host_in) == expected_inside
        assert res_dev.vectors is not None and res_dev.distances is not None
        assert res_dev.vectors.dtype == res_dev.distances.dtype == dtype
        expected_vecs = np.array(
            [[inside_coord, 0, 0], [-inside_coord, 0, 0]], dtype=dtype
        )
        expected_dists = np.array([inside_coord, inside_coord], dtype=dtype)
        np.testing.assert_array_equal(res_dev.vectors, expected_vecs)
        np.testing.assert_array_equal(res_dev.distances, expected_dists)
        np.testing.assert_array_equal(res_dev.vectors, host_in.vectors)
        np.testing.assert_array_equal(res_dev.distances, host_in.distances)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("algorithm", ["auto", "brute_force", "cell_list"])
@pytest.mark.parametrize("tensor_core", [False, True])
def test_cuda_gpu_resident_cancellation_2p62(
    dtype: type[np.float32 | np.float64], algorithm: str, tensor_core: bool
) -> None:
    width = dtype(2.0**62)
    positions = np.array([[0.25, 0.0, 0.0], [width, 0.0, 0.0]], dtype=dtype)
    cell = np.diag(np.array([width, 0.0, 0.0], dtype=dtype))
    pbc = np.array([True, False, False], dtype=bool)
    d_pos = to_device(positions, device=0)

    dev_eq = neighbor_list(
        d_pos,
        0.25,
        cell=cell,
        pbc=pbc,
        algorithm=algorithm,
        tensor_core=tensor_core,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    host_eq = neighbor_list(
        positions,
        0.25,
        cell=cell,
        pbc=pbc,
        algorithm=algorithm,
        tensor_core=tensor_core,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert dev_eq.is_device
    assert _rows(dev_eq.to_host()) == _rows(host_eq) == []

    for half_list in (False, True):
        dev_in = neighbor_list(
            d_pos,
            0.5,
            cell=cell,
            pbc=pbc,
            algorithm=algorithm,
            tensor_core=tensor_core,
            half_list=half_list,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        host_in = neighbor_list(
            positions,
            0.5,
            cell=cell,
            pbc=pbc,
            algorithm=algorithm,
            tensor_core=tensor_core,
            half_list=half_list,
            vectors=True,
            distances=True,
            ordering="lexicographic",
        )
        assert dev_in.is_device
        res_dev = dev_in.to_host()
        expected_keys = (
            [(0, 0, 1, -1, 0, 0)]
            if half_list
            else [(0, 0, 1, -1, 0, 0), (0, 1, 0, 1, 0, 0)]
        )
        expected_vecs = (
            np.array([[-0.25, 0.0, 0.0]], dtype=dtype)
            if half_list
            else np.array([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=dtype)
        )
        expected_dists = np.full(len(expected_keys), 0.25, dtype=dtype)
        assert _rows(res_dev) == _rows(host_in) == expected_keys
        assert res_dev.vectors is not None and res_dev.distances is not None
        assert res_dev.vectors.dtype == res_dev.distances.dtype == dtype
        np.testing.assert_array_equal(res_dev.vectors, expected_vecs)
        np.testing.assert_array_equal(res_dev.distances, expected_dists)
        np.testing.assert_array_equal(res_dev.vectors, host_in.vectors)
        np.testing.assert_array_equal(res_dev.distances, host_in.distances)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("algorithm", ["auto", "cell_list", "brute_force"])
@pytest.mark.parametrize(
    "pbc",
    [(True, False, False), (True, True, False), (True, True, True)],
)
@pytest.mark.parametrize(
    ("half_list", "include_self"), list(product((False, True), repeat=2))
)
def test_cuda_gpu_resident_periodic_tensor_core(
    dtype: type[np.float32 | np.float64],
    algorithm: str,
    pbc: tuple[bool, bool, bool],
    half_list: bool,
    include_self: bool,
) -> None:
    # Test both small multi-image unwrapped cells and >256-atom brick-tiled cell-list cells.
    n_atoms = 16 if algorithm == "brute_force" else 300
    base = np.array([[1.25, 0.0, 0.0], [2.25, 1.5, 0.0], [-0.75, 0.5, 1.75]])
    scale_f = 1.0 if n_atoms == 16 else 2.5
    cell = (base * scale_f).astype(dtype)
    flags = np.array(pbc, dtype=bool)
    positions = generate_cloud(
        n_atoms,
        cell,
        flags,
        distribution="normal",
        scale=0.6,
        wrap_periodic=False,
        seed=23,
        dtype=np.dtype(dtype).name,
    )
    cutoff = 2.25 if n_atoms == 16 else 1.35

    d_pos = to_device(positions, device=0)
    d_res = neighbor_list(
        d_pos,
        cutoff,
        cell=cell,
        pbc=flags,
        algorithm=algorithm,
        tensor_core=True,
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert d_res.is_device
    assert isinstance(d_res.vectors, DeviceArray)
    assert isinstance(d_res.distances, DeviceArray)
    assert d_res.diagnostics.tensor_core_sources == len(positions)
    assert d_res.diagnostics.gpu_search_ns > 0

    host_tc = neighbor_list(
        positions,
        cutoff,
        cell=cell,
        pbc=flags,
        algorithm=algorithm,
        tensor_core=True,
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    host_ref = neighbor_list(
        positions,
        cutoff,
        cell=cell,
        pbc=flags,
        algorithm="auto",
        tensor_core=False,
        half_list=half_list,
        include_self=include_self,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    res_dev = d_res.to_host()
    assert _rows(res_dev) == _rows(host_tc) == _rows(host_ref)
    assert len(res_dev) > 0
    if all(pbc) and n_atoms == 16:
        assert int(np.max(np.abs(res_dev.shifts))) > 1
    tol = 1e-4 if dtype is np.float32 else 1e-11
    np.testing.assert_allclose(res_dev.vectors, host_ref.vectors, atol=tol, rtol=tol)
    np.testing.assert_allclose(
        res_dev.distances, host_ref.distances, atol=tol, rtol=tol
    )
