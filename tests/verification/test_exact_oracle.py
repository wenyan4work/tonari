from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from tests.support.exact_reference import OracleResourceError, exact_neighbor_list

Key = tuple[int, int, int, int, int]


def _keys(output: tuple[np.ndarray, np.ndarray]) -> set[Key]:
    pairs, shifts = output
    assert pairs.dtype == np.int64 and pairs.shape[1:] == (2,)
    assert shifts.dtype == np.int32 and shifts.shape == (len(pairs), 3)
    rows = [
        tuple(int(x) for x in row) for row in np.concatenate((pairs, shifts), axis=1)
    ]
    assert len(rows) == len(set(rows)), "duplicate atom-image identity"
    return set(rows)  # type: ignore[return-value]


def _reverse(key: Key) -> Key:
    i, j, x, y, z = key
    return j, i, -x, -y, -z


def _run_policies(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    expected: set[Key],
) -> None:
    n = len(positions)
    assert {_reverse(key) for key in expected} == expected
    self_keys = {(i, i, 0, 0, 0) for i in range(n)}
    for half, include_self in product((False, True), repeat=2):
        actual = _keys(
            exact_neighbor_list(
                positions, cell, pbc, cutoff, half_list=half, include_self=include_self
            )
        )
        wanted = expected | (self_keys if include_self else set())
        if half:
            wanted = {key for key in wanted if key <= _reverse(key)}
        assert actual == wanted
        if half:
            assert actual | {_reverse(key) for key in actual} == expected | (
                self_keys if include_self else set()
            )
        for i, j, x, y, z in actual:
            displacement = (
                positions[j].astype(np.float64)
                - positions[i]
                + np.array([x, y, z]) @ cell.astype(np.float64)
            )
            assert np.linalg.norm(displacement) < cutoff or (
                i == j and (x, y, z) == (0, 0, 0)
            )


def _single(dtype: type[np.float32 | np.float64]) -> np.ndarray:
    return np.zeros((1, 3), dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mask", list(product((False, True), repeat=3)))
def test_pimg_001_002_all_masks(dtype: type, mask: tuple[bool, bool, bool]) -> None:
    # Enumerate the small, analytic cubic shell independently of oracle bounds.
    shifts = [
        s
        for s in product(range(-2, 3), repeat=3)
        if all(mask[a] or s[a] == 0 for a in range(3))
        and 0 < sum(x * x for x in s) < 6.25
    ]
    expected = {(0, 0, *s) for s in shifts}
    assert len(expected) == [0, 4, 20, 80][sum(mask)]
    if all(mask):
        assert sum(max(map(abs, s)) > 1 for s in shifts) == 54
        assert [
            sum(sum(x * x for x in s) == q for s in shifts) for q in range(1, 7)
        ] == [6, 12, 8, 6, 24, 24]
        assert (0, 0, 2, 2, 0) not in expected
    _run_policies(_single(dtype), np.eye(3, dtype=dtype), np.array(mask), 2.5, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_003_anisotropic_above_all_edges(dtype: type) -> None:
    shifts = [
        s
        for s in product(range(-5, 6), range(-2, 3), range(-1, 2))
        if 0 < s[0] ** 2 + (2 * s[1]) ** 2 + (4 * s[2]) ** 2 < 5.25**2
    ]
    expected = {(0, 0, *s) for s in shifts}
    assert len(expected) == 76
    assert tuple(max(abs(s[a]) for s in shifts) for a in range(3)) == (5, 2, 1)
    _run_policies(
        _single(dtype),
        np.diag(np.array([1, 2, 4], dtype=dtype)),
        np.ones(3, dtype=bool),
        5.25,
        expected,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("m", [2, 4, 8, 32])
def test_pimg_004_unbounded_wire(dtype: type, axis: int, m: int) -> None:
    cell = np.zeros((3, 3), dtype=dtype)
    cell[axis, axis] = 1
    pbc = np.eye(3, dtype=bool)[axis]
    expected = set()
    for image in range(-m, m + 1):
        if image:
            shift = [0, 0, 0]
            shift[axis] = image
            expected.add((0, 0, *shift))
    assert len(expected) == 2 * m
    _run_policies(_single(dtype), cell, pbc, m + 0.5, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_005_skew_basis_and_exact_remapping(dtype: type) -> None:
    cell = np.array([[4, 0, 0], [28, 0.25, 0], [0, 0, 4]], dtype=dtype)
    pbc = np.ones(3, dtype=bool)
    expected = {(0, 0, -7, 1, 0), (0, 0, 7, -1, 0)}
    _run_policies(_single(dtype), cell, pbc, 0.375, expected)
    reduced = cell.copy()
    reduced[1] -= 7 * reduced[0]
    reduced_keys = _keys(exact_neighbor_list(_single(dtype), reduced, pbc, 0.375))
    assert {(i, j, x - 7 * y, y, z) for i, j, x, y, z in reduced_keys} == expected
    for permutation in ((1, 0, 2), (2, 1, 0)):
        permuted = cell[list(permutation)].copy()
        permuted[0] *= -1
        remapped = set()
        for i, j, *shift in _keys(
            exact_neighbor_list(_single(dtype), permuted, pbc, 0.375)
        ):
            old = [0, 0, 0]
            for axis, value in enumerate(shift):
                old[permutation[axis]] = value * (-1 if axis == 0 else 1)
            remapped.add((i, j, *old))
        assert remapped == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_006_original_representatives(dtype: type) -> None:
    positions = np.array([[0, 0, 0], [0.75, 0, 0]], dtype=dtype)
    cell = np.eye(3, dtype=dtype)
    pbc = np.ones(3, dtype=bool)
    # Multiply displacements by four: all arithmetic here is integer-exact.
    expected = set()
    for i, j in product(range(2), repeat=2):
        for x, y, z in product(range(-3, 4), repeat=3):
            if i == j and (x, y, z) == (0, 0, 0):
                continue
            if (3 * (j - i) + 4 * x) ** 2 + (4 * y) ** 2 + (4 * z) ** 2 < 100:
                expected.add((i, j, x, y, z))
    assert len(expected) == 298
    assert sum(i == j for i, j, *_ in expected) == 160
    assert (0, 1, -3, 0, 0) in expected
    _run_policies(positions, cell, pbc, 2.5, expected)
    translations = np.array([[13, -5, 0], [-17, 7, 0]])
    translated = positions + translations.astype(dtype)
    translated_expected = {
        (
            i,
            j,
            x + translations[i, 0] - translations[j, 0],
            y + translations[i, 1] - translations[j, 1],
            z + translations[i, 2] - translations[j, 2],
        )
        for i, j, x, y, z in expected
    }
    _run_policies(translated, cell, pbc, 2.5, translated_expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pimg_007_cutoff_sweep_and_adjacent_values(dtype: type) -> None:
    positions, cell, pbc = (
        _single(dtype),
        np.eye(3, dtype=dtype),
        np.ones(3, dtype=bool),
    )
    for radius, count in [
        (0.5, 0),
        (1.0, 0),
        (1.5, 18),
        (2.0, 26),
        (2.5, 80),
        (3.5, 178),
    ]:
        expected = {
            (0, 0, x, y, z)
            for x, y, z in product(range(-4, 5), repeat=3)
            if 0 < x * x + y * y + z * z < radius * radius
        }
        assert len(expected) == count
        _run_policies(positions, cell, pbc, radius, expected)
    for cutoff in (
        np.nextafter(dtype(2), dtype(0)),
        dtype(2),
        np.nextafter(dtype(2), dtype(3)),
    ):
        keys = _keys(exact_neighbor_list(positions, cell, pbc, float(cutoff)))
        assert ((0, 0, 2, 0, 0) in keys) == (cutoff > 2)


def test_exact_binary64_boundary_and_underflow() -> None:
    pbc = np.zeros(3, dtype=bool)
    cell = np.zeros((3, 3))
    # The second term vanishes when added in binary64, but is exact in the oracle.
    positions = np.array([[0, 0, 0], [1, 2**-27, 0]], dtype=np.float64)
    assert _keys(exact_neighbor_list(positions, cell, pbc, 1.0)) == set()
    assert (
        len(_keys(exact_neighbor_list(positions, cell, pbc, np.nextafter(1.0, 2.0))))
        == 2
    )
    # Squaring these represented numbers in binary64 underflows to zero.
    positions[1] = [2**-600, 0, 0]
    assert _keys(exact_neighbor_list(positions, cell, pbc, 2**-600)) == set()
    assert len(_keys(exact_neighbor_list(positions, cell, pbc, 2**-599))) == 2


def test_coincident_distinct_atoms_and_batches() -> None:
    positions = np.zeros((4, 3))
    cell = np.zeros((3, 3, 3))
    cell[2, 0, 0] = 1
    pbc = np.array([[False] * 3, [False] * 3, [True, False, False]])
    ptr = np.array([0, 2, 2, 4], dtype=np.int64)
    expected = {(0, 1, 0, 0, 0), (1, 0, 0, 0, 0), (2, 3, 0, 0, 0), (3, 2, 0, 0, 0)}
    assert _keys(exact_neighbor_list(positions, cell, pbc, 0.5, ptr)) == expected


def test_pimg_010_checked_budgets() -> None:
    args = (_single(np.float64), np.eye(3), np.ones(3, dtype=bool), 2.5)
    with pytest.raises(OracleResourceError, match="candidate budget"):
        exact_neighbor_list(*args, max_candidates=100)
    with pytest.raises(OracleResourceError, match="edge budget"):
        exact_neighbor_list(*args, max_edges=79)
    assert (
        len(_keys(exact_neighbor_list(*args, max_candidates=343, max_edges=80))) == 80
    )


def test_invalid_active_rank_and_empty_batch() -> None:
    cell = np.zeros((3, 3))
    pbc = np.array([True, True, False])
    with pytest.raises(ValueError, match="linearly independent"):
        exact_neighbor_list(_single(np.float64), cell, pbc, 1.0)
    with pytest.raises(ValueError, match="linearly independent"):
        exact_neighbor_list(np.empty((0, 3)), cell, pbc, 1.0)
    assert _keys(exact_neighbor_list(np.empty((0, 3)), np.eye(3), pbc, 1.0)) == set()


def test_unrepresentably_large_candidate_range_reports_resource_error() -> None:
    cell = np.diag([1e-300, 0.0, 0.0])
    with pytest.raises(OracleResourceError, match="candidate budget"):
        exact_neighbor_list(
            _single(np.float64), cell, np.array([True, False, False]), 1.0
        )


def test_required_shift_outside_output_range_is_explicit() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [2**31 + 1.0, 0.0, 0.0]])
    cell = np.diag([1.0, 0.0, 0.0])
    with pytest.raises(OverflowError, match="int32 range"):
        exact_neighbor_list(positions, cell, np.array([True, False, False]), 0.5)


def test_duplicate_and_fixed_shell_mutations_are_detected() -> None:
    args = (_single(np.float64), np.eye(3), np.ones(3, dtype=bool), 2.5)
    pairs, shifts = exact_neighbor_list(*args)
    complete = _keys((pairs, shifts))
    fixed_shell = {key for key in complete if max(map(abs, key[2:])) <= 1}
    assert len(complete - fixed_shell) == 54
    with pytest.raises(AssertionError, match="duplicate"):
        _keys(
            (np.concatenate((pairs, pairs[:1])), np.concatenate((shifts, shifts[:1])))
        )
    # A radius clamp loses the 54 distant images; a nearest-image-only search
    # loses every image of the atom when zero-shift self pairs are disabled.
    clamped = _keys(exact_neighbor_list(*args[:3], 1.0))
    assert complete - clamped == complete
    assert complete - set() == complete


def test_integer_shift_overflow_is_not_silently_wrapped() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [float(2**31 + 1), 0.0, 0.0]])
    cell = np.eye(3)
    pbc = np.array([True, False, False])
    with pytest.raises(OverflowError, match="int32"):
        exact_neighbor_list(positions, cell, pbc, 0.5)
