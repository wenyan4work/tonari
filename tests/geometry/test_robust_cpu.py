from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import product

import numpy as np
import pytest
import torch

from tests.support.exact_reference import exact_neighbor_list
from tonari import neighbor_list
from tonari._extensions import load_numpy_cpu


def keys(pairs: np.ndarray, shifts: np.ndarray) -> set[tuple[int, ...]]:
    rows = [tuple(map(int, row)) for row in np.column_stack((pairs, shifts))]
    assert len(rows) == len(set(rows)), "duplicate full atom-image keys"
    return set(rows)


CASES = [f"mask-{i}" for i in range(8)] + [
    "anisotropic",
    "wire-0",
    "wire-1",
    "wire-2",
    "skew",
    "two-atoms",
    "translated",
]


@lru_cache(maxsize=None)
def fixture(case: str, dtype: type) -> tuple:
    positions = np.zeros((1, 3), dtype=dtype)
    cell = np.eye(3, dtype=dtype)
    pbc = np.ones(3, dtype=np.bool_)
    cutoff = 2.5
    if case.startswith("mask-"):
        pbc = np.array(list(product((False, True), repeat=3))[int(case[-1])])
    elif case == "anisotropic":
        cell = np.diag(np.array([1, 2, 4], dtype=dtype))
        cutoff = 5.25
    elif case.startswith("wire-"):
        axis = int(case[-1])
        cell[:] = 0
        cell[axis, axis] = 1
        pbc[:] = False
        pbc[axis] = True
        cutoff = 32.5
    elif case == "skew":
        cell = np.array([[4, 0, 0], [28, 0.25, 0], [0, 0, 4]], dtype=dtype)
        cutoff = 0.375
    else:
        positions = np.array([[0, 0, 0], [0.75, 0, 0]], dtype=dtype)
        if case == "translated":
            positions += np.array([[13, -5, 0], [-17, 7, 0]], dtype=dtype)
    expected = keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    return positions, cell, pbc, cutoff, expected


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ecosystem", ["numpy", "torch"])
@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("half,self", list(product((False, True), repeat=2)))
def test_distant_images_all_policies(
    case: str, dtype: type, ecosystem: str, algorithm: str, half: bool, self: bool
) -> None:
    positions, cell, pbc, cutoff, full = fixture(case, dtype)
    expected = full | (
        {(i, i, 0, 0, 0) for i in range(len(positions))} if self else set()
    )
    if half:
        expected = {k for k in expected if k <= (k[1], k[0], *(-s for s in k[2:]))}
    args = (positions, cell, pbc)
    if ecosystem == "torch":
        args = tuple(torch.from_numpy(a) for a in args)
    result = neighbor_list(
        "PSDDijd",
        *args,
        cutoff,
        precision="robust",
        algorithm=algorithm,
        half_list=half,
        include_self=self,
        sorted=True,
    )
    assert result[2] is result[3]
    if ecosystem == "torch":
        result = tuple(a.numpy() for a in result)
    pairs, shifts, displacement, repeated, source, target, distances = result
    assert keys(pairs, shifts) == expected
    assert np.all(pairs[:-1, 0] <= pairs[1:, 0])
    np.testing.assert_array_equal(displacement, repeated)
    assert displacement.dtype == dtype and distances.dtype == dtype
    np.testing.assert_array_equal(source, pairs[:, 0])
    np.testing.assert_array_equal(target, pairs[:, 1])
    np.testing.assert_allclose(
        displacement, positions[target] - positions[source] + shifts @ cell
    )
    np.testing.assert_allclose(distances, np.linalg.norm(displacement, axis=1))


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_distant_image_compatibility(algorithm: str, dtype: type) -> None:
    for case in CASES[:-1]:
        positions, cell, pbc, cutoff, expected = fixture(case, dtype)
        assert (
            keys(
                *neighbor_list("PS", positions, cell, pbc, cutoff, algorithm=algorithm)
            )
            == expected
        )


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list"])
@pytest.mark.parametrize("ecosystem", ["numpy", "torch"])
def test_binary64_cutoff_is_not_rounded_to_float32(
    algorithm: str, ecosystem: str
) -> None:
    args = (
        np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
        np.zeros((3, 3), dtype=np.float32),
        np.zeros(3, dtype=np.bool_),
    )
    if ecosystem == "torch":
        args = tuple(torch.from_numpy(a) for a in args)
    cutoff = np.nextafter(1.0, np.inf)
    native = neighbor_list("P", *args, cutoff, algorithm=algorithm)
    robust = neighbor_list("P", *args, cutoff, algorithm=algorithm, precision="robust")
    assert len(native[0]) == 0  # Frozen native FP32 compatibility behavior.
    assert len(robust[0]) == 2
    assert len(neighbor_list("P", *args, 1.0, precision="robust")[0]) == 0


@pytest.mark.parametrize(
    "cutoff", [0.5, 1, 1.5, 2, 2.5, 3.5, np.nextafter(2.0, np.inf)]
)
def test_cutoff_sweep(cutoff: float) -> None:
    positions = np.zeros((1, 3))
    cell = np.eye(3)
    pbc = np.ones(3, dtype=np.bool_)
    expected = keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    for algorithm in ("brute_force", "cell_list"):
        assert (
            keys(
                *neighbor_list(
                    "PS",
                    positions,
                    cell,
                    pbc,
                    cutoff,
                    precision="robust",
                    algorithm=algorithm,
                )
            )
            == expected
        )


def test_tiny_independent_periodic_cell() -> None:
    for scale in (1e-16, 1e-200, np.nextafter(0.0, 1.0)):
        positions = np.zeros((1, 3))
        cell = np.zeros((3, 3))
        cell[1, 0] = scale
        pbc = np.array([False, True, False])
        expected = keys(*exact_neighbor_list(positions, cell, pbc, scale * 2))
        for algorithm in ("brute_force", "cell_list"):
            actual = neighbor_list(
                "PS",
                positions,
                cell,
                pbc,
                scale * 2,
                precision="robust",
                algorithm=algorithm,
            )
            assert keys(*actual) == expected


@pytest.mark.parametrize("count", [255, 256, 257, 513])
def test_real_cell_list_execution_and_sparse_space(count: int) -> None:
    positions = np.zeros((count, 3))
    positions[:, 0] = np.arange(count) * 10000.0
    cell = np.zeros((1, 3, 3))
    pbc = np.zeros((1, 3), dtype=np.bool_)
    ptr = np.array([0, count], dtype=np.int64)
    backend = load_numpy_cpu()
    for algorithm in ("brute_force", "cell_list", "auto"):
        pairs, shifts, stats = backend.neighbor_list(
            positions,
            ptr,
            cell,
            pbc,
            1.0,
            False,
            False,
            algorithm,
            2,
            "robust",
            diagnostics=True,
        )
        assert keys(pairs, shifts) == set()
        if algorithm != "brute_force":
            assert stats["cell_list_sources"] == count
            assert stats["brute_force_sources"] == 0
            assert stats["candidates"] == 0
        else:
            assert stats["brute_force_sources"] == count
            assert stats["candidates"] == count * (count - 1)


@pytest.mark.parametrize(
    "budget,limit", [("max_images", 1), ("max_nodes", 1), ("max_edges", 79)]
)
def test_checked_budget_failure_and_adequate_retry(
    budget: str, limit: int, record_property: Callable[[str, object], None]
) -> None:
    backend = load_numpy_cpu()
    args = (
        np.zeros((1, 3)),
        np.array([0, 1], dtype=np.int64),
        np.eye(3)[None],
        np.ones((1, 3), dtype=np.bool_),
        2.5,
        False,
        False,
        "cell_list",
        4,
        "robust",
    )
    with pytest.raises(RuntimeError, match="resource limit exceeded"):
        backend.neighbor_list(*args, **{budget: limit})
    pairs, shifts, stats = backend.neighbor_list(*args, diagnostics=True)
    assert len(keys(pairs, shifts)) == 80
    assert stats["cell_list_sources"] == 1
    for name, value in {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF,PIMG-010",
        "fixture_id": f"PIMG-010-{budget}",
        "radius": 2.5,
        "pbc_mask": "[true,true,true]",
        "active_edge_lengths": "[1,1,1]",
        "max_public_shift": "[2,2,2]",
        "outside_first_shell": 54,
        "expected_keys": 80,
        "observed_keys": len(pairs),
        "resource_limit": limit,
        "adequate_resource_demand": stats[
            {"max_images": "images", "max_nodes": "target_nodes", "max_edges": "edges"}[
                budget
            ]
        ],
        "observed_algorithm": "cell_list",
        "precision": "robust",
        "dtype": "float64",
        "rank_count": 1,
        "status": "passed",
    }.items():
        record_property(name, value)


def test_exact_boundary_resolution_is_executed() -> None:
    backend = load_numpy_cpu()
    positions = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    pairs, shifts, stats = backend.neighbor_list(
        positions,
        np.array([0, 2], dtype=np.int64),
        np.zeros((1, 3, 3)),
        np.zeros((1, 3), dtype=np.bool_),
        1.0,
        False,
        False,
        "brute_force",
        1,
        "robust",
        diagnostics=True,
    )
    assert keys(pairs, shifts) == set()
    assert stats["exact_resolutions"] == 2


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list"])
def test_robust_geometry_remains_differentiable(algorithm: str) -> None:
    positions = torch.tensor(
        [[0.1, 0.2, 0.3], [0.75, 0.2, 0.3]], dtype=torch.float64, requires_grad=True
    )
    cell = torch.eye(3, dtype=torch.float64, requires_grad=True)
    pbc = torch.ones(3, dtype=torch.bool)

    def geometry(
        positions: torch.Tensor, cell: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        pairs, shifts, vectors, lengths = neighbor_list(
            "PSDd", positions, cell, pbc, 1.2, algorithm=algorithm, precision="robust"
        )
        # Candidate-bin order may change under a finite-difference perturbation.
        # Align the same fixed identities before comparing their derivatives.
        order = sorted(
            range(len(pairs)),
            key=lambda i: (*pairs[i].tolist(), *shifts[i].tolist()),
        )
        return vectors[order], lengths[order]

    assert torch.autograd.gradcheck(geometry, (positions, cell))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("threads", [1, 4])
def test_subnormals_survive_ambient_flush_mode(dtype: type, threads: int) -> None:
    integer_dtype = np.uint32 if dtype is np.float32 else np.uint64
    tiny = np.array([1], dtype=integer_dtype).view(dtype)[0]
    positions = np.zeros((129, 3), dtype=dtype)
    positions[1:, 0] = tiny
    cell = np.zeros((3, 3), dtype=dtype)
    pbc = np.zeros(3, dtype=np.bool_)
    cutoff = float(tiny) / 2 if dtype is np.float32 else float(tiny)
    wanted = keys(
        *neighbor_list("PS", positions, cell, pbc, cutoff, precision="robust")
    )
    probe = np.array([1], dtype=np.uint32).view(np.float32)
    was_flushing = bool((probe * np.float32(1)).view(np.uint32)[0] == 0)
    assert torch.set_flush_denormal(True)
    try:
        for algorithm in ("brute_force", "cell_list"):
            output = neighbor_list(
                "PS",
                positions,
                cell,
                pbc,
                cutoff,
                precision="robust",
                cpu_threads=threads,
                algorithm=algorithm,
            )
            assert keys(*output) == wanted
        # Search restores the caller's flush mode.
        assert (probe * np.float32(1)).view(np.uint32)[0] == 0
    finally:
        torch.set_flush_denormal(was_flushing)


def test_exact_extreme_exponents() -> None:
    for exponent in (-1074, -1022, -500, 0, 500, 1022):
        value = float.fromhex(f"0x1p{exponent}")
        positions = np.array([[value, 0, 0], [0, value, 0]])
        cell = np.zeros((3, 3))
        pbc = np.zeros(3, dtype=np.bool_)
        for radius in (value, value * 2, np.nextafter(value, np.inf)):
            expected = keys(*exact_neighbor_list(positions, cell, pbc, radius))
            assert (
                keys(
                    *neighbor_list(
                        "PS",
                        positions,
                        cell,
                        pbc,
                        radius,
                        precision="robust",
                        algorithm="brute_force",
                    )
                )
                == expected
            )


def test_parallel_edge_budget_is_shared() -> None:
    backend = load_numpy_cpu()
    count = 513
    with pytest.raises(RuntimeError, match="resource limit exceeded: output edges"):
        backend.neighbor_list(
            np.zeros((count, 3)),
            np.array([0, count], dtype=np.int64),
            np.zeros((1, 3, 3)),
            np.zeros((1, 3), dtype=np.bool_),
            1.0,
            False,
            False,
            "brute_force",
            4,
            "robust",
            max_edges=1,
        )


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list"])
def test_large_common_wraps_preserve_small_public_shifts(algorithm: str) -> None:
    positions = np.array([[1e15 + 13, -5, 0], [1e15 - 16.25, 7, 0]])
    cell = np.eye(3)
    pbc = np.ones(3, dtype=np.bool_)
    expected = keys(*exact_neighbor_list(positions, cell, pbc, 2.5))
    assert len(expected) == 298
    assert (
        keys(
            *neighbor_list(
                "PS", positions, cell, pbc, 2.5, algorithm=algorithm, precision="robust"
            )
        )
        == expected
    )


def test_required_public_shift_overflow_is_checked() -> None:
    positions = np.array([[0.0, 0, 0], [-(2.0**31) - 0.25, 0, 0]])
    cell = np.diag([1.0, 0, 0])
    pbc = np.array([True, False, False])
    for algorithm in ("brute_force", "cell_list"):
        with pytest.raises(RuntimeError, match="int32 output range"):
            neighbor_list(
                "PS", positions, cell, pbc, 0.5, algorithm=algorithm, precision="robust"
            )


def test_noncanonical_numpy_bool_bytes_are_logical_flags() -> None:
    pbc = np.array([255, 0, 2], dtype=np.uint8).view(np.bool_)
    positions = np.array([[1.25, 2.5, -0.75]])
    cell = np.eye(3)
    chart = load_numpy_cpu()._Partition(cell, pbc)
    wraps, _, _ = chart.transform(positions)
    np.testing.assert_array_equal(wraps, [[1, 0, -1]])
    assert keys(
        *neighbor_list("PS", positions, cell, pbc, 1.1, precision="robust")
    ) == keys(*exact_neighbor_list(positions, cell, pbc, 1.1))


@pytest.mark.parametrize(
    "invalid,error", [("fast", ValueError), (None, TypeError), (1, TypeError)]
)
def test_precision_validation(invalid: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="precision"):
        neighbor_list(
            "P",
            np.zeros((1, 3)),
            np.eye(3),
            np.ones(3, dtype=np.bool_),
            1,
            precision=invalid,
        )
