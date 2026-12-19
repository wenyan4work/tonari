"""Full-corpus and live-reference verification of Tonari Python backends."""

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
from tonari import NeighborList, cuda_enabled, neighbor_list

CASES = read_archive()
BACKENDS = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not cuda_enabled, reason="built without CUDA"),
        ],
    ),
]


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


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_backend_matches_all_frozen_cases(
    case: FrozenCase, backend: str, algorithm: str
) -> None:
    request_geometry = case.id.startswith(("PIMG-005", "PIMG-006", "filter-"))
    result = neighbor_list(
        case.positions,
        case.cutoff,
        cell=case.cell,
        pbc=case.pbc,
        backend=backend,
        algorithm=algorithm,
        ordering="lexicographic",
        vectors=request_geometry,
        distances=request_geometry,
    )
    observed = _rows(result)
    assert len(observed) == len(set(observed)), f"duplicate keys in {case.id}"
    assert observed == [(0, *key) for key in case.keys]
    if request_geometry:
        _check_geometry(case, result)


@pytest.mark.parametrize("backend", BACKENDS)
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
def test_backend_matches_pymatgen_and_ckdtree_on_skew_clouds(
    backend: str,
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
    result = neighbor_list(
        positions,
        cutoff,
        cell=cell,
        pbc=flags,
        backend=backend,
        algorithm="auto",
        half_list=half_list,
        include_self=include_self,
        ordering="lexicographic",
    )
    actual = np.column_stack((result.source, result.target, result.shifts))
    ck_keys, _ = ckdtree_reference(
        positions, cell, flags, cutoff, half_list=half_list, include_self=include_self
    )
    pmg_pairs, pmg_shifts = pymatgen_neighbor_list(
        positions, cell, flags, cutoff, half_list=half_list, include_self=include_self
    )
    pmg_keys = np.column_stack((pmg_pairs, pmg_shifts))
    assert compare_keys(actual, ck_keys)["passed"]
    assert compare_keys(actual, pmg_keys)["passed"]


@pytest.mark.cuda
@pytest.mark.skipif(not cuda_enabled, reason="built without CUDA")
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_cuda_experimental_tensor_core_matches_all_frozen_cases(
    case: FrozenCase,
) -> None:
    request_geometry = case.id.startswith(("PIMG-005", "PIMG-006", "filter-"))
    result = neighbor_list(
        case.positions,
        case.cutoff,
        cell=case.cell,
        pbc=case.pbc,
        backend="cuda",
        algorithm="experimental_tensor_core",
        ordering="lexicographic",
        vectors=request_geometry,
        distances=request_geometry,
    )
    observed = _rows(result)
    assert len(observed) == len(set(observed)), f"duplicate keys in {case.id}"
    assert observed == [(0, *key) for key in case.keys]
    assert result.diagnostics.tensor_core_sources == len(case.positions)
    if request_geometry:
        _check_geometry(case, result)
