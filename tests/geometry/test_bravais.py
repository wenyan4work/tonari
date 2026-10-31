from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product
from typing import Literal

import numpy as np
import pytest
import torch

from tests.support.exact_reference import exact_neighbor_list
from tests.support.lattice_fixtures import (
    CENTERS,
    SEEDS,
    TRANSFORMS,
    BravaisSeed,
    conventional_variants,
)
from tests.support.reference import neighbor_list_reference
from tonari import neighbor_list


def _inverse(matrix: tuple[tuple[Fraction, ...], ...]) -> list[list[Fraction]]:
    size = len(matrix)
    rows = [
        list(row) + [Fraction(i == j) for j in range(size)]
        for i, row in enumerate(matrix)
    ]
    for col in range(size):
        pivot = next(i for i in range(col, size) if rows[i][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [v / divisor for v in rows[col]]
        for i in range(size):
            if i != col:
                factor = rows[i][col]
                rows[i] = [
                    x - factor * y for x, y in zip(rows[i], rows[col], strict=True)
                ]
    return [row[size:] for row in rows]


def _row_product(
    row: tuple[Fraction, ...],
    matrix: list[list[Fraction]] | tuple[tuple[Fraction, ...], ...],
) -> tuple[Fraction, ...]:
    return tuple(
        sum((row[i] * matrix[i][j] for i in range(3)), Fraction()) for j in range(3)
    )


def _keys(
    pairs: np.ndarray | torch.Tensor, shifts: np.ndarray | torch.Tensor
) -> list[tuple[int, ...]]:
    if isinstance(pairs, torch.Tensor):
        pairs = pairs.detach().numpy()
    if isinstance(shifts, torch.Tensor):
        shifts = shifts.detach().numpy()
    assert pairs.dtype == np.int64 and shifts.dtype == np.int32
    assert pairs.shape == (len(shifts), 2) and shifts.shape[1:] == (3,)
    rows = sorted(
        tuple(int(x) for x in row) for row in np.concatenate((pairs, shifts), axis=1)
    )
    assert len(rows) == len(set(rows)), "duplicate atom-image keys"
    return rows


def _case(
    seed: BravaisSeed, representation: Literal["conventional", "primitive"], dtype: type
) -> tuple[np.ndarray, np.ndarray]:
    return seed.structure(representation, dtype)


@pytest.mark.parametrize("centering", ["P", "C", "I", "F", "R"])
def test_centering_transform_exact_integer_bijection(centering: str) -> None:
    transform = TRANSFORMS[centering]
    centers = CENTERS[centering]
    inverse = _inverse(transform)
    # n @ T = s + c defines a one-to-one mapping from primitive integer shifts
    # to conventional integer shifts and centering sites (and conversely).
    for shift in product(range(-2, 3), repeat=3):
        physical = _row_product(tuple(Fraction(x) for x in shift), transform)
        fractions = tuple(x % 1 for x in physical)
        assert fractions in centers
        assert all((physical[i] - fractions[i]).denominator == 1 for i in range(3))
    for center in centers:
        for shift in product(range(-2, 3), repeat=3):
            coordinate = tuple(center[i] + shift[i] for i in range(3))
            primitive = _row_product(coordinate, inverse)
            assert all(value.denominator == 1 for value in primitive)
            assert _row_product(primitive, transform) == coordinate


def test_catalog_conventional_and_primitive_metrics() -> None:
    assert [seed.id for seed in SEEDS] == [f"B{i:02d}" for i in range(1, 15)]
    assert len({seed.lattice for seed in SEEDS}) == 14
    for seed in SEEDS:
        cell = np.asarray(seed.conventional_rows)
        assert np.linalg.det(cell) > 0
        gram = cell @ cell.T
        lengths = np.sqrt(np.diag(gram))
        if seed.id in {"B04", "B05", "B06", "B07", "B08", "B09", "B12", "B13", "B14"}:
            assert np.allclose(gram, np.diag(np.diag(gram)))
        if seed.id in {"B08", "B09", "B10", "B11", "B12", "B13", "B14"}:
            assert lengths[0] == pytest.approx(lengths[1])
        if seed.id in {"B12", "B13", "B14"}:
            assert lengths[0] == pytest.approx(lengths[2])
        if seed.id in {"B10", "B11"}:
            assert gram[0, 1] == pytest.approx(-lengths[0] * lengths[1] / 2)
        if seed.id == "B11":
            _, primitive = _case(seed, "primitive", np.float64)
            primitive_gram = primitive @ primitive.T
            assert np.allclose(np.diag(primitive_gram), primitive_gram[0, 0])
            assert np.allclose(
                primitive_gram[np.triu_indices(3, k=1)], primitive_gram[0, 1]
            )
        det = abs(np.linalg.det(np.asarray(TRANSFORMS[seed.centering], dtype=float)))
        assert det == pytest.approx(1 / len(CENTERS[seed.centering]))


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: seed.id)
@pytest.mark.parametrize("representation", ["conventional", "primitive"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ratio", [0.5, 1.0, 1.25, 2.5])
def test_bravais_full_periodic_above_edge(
    seed: BravaisSeed,
    representation: Literal["conventional", "primitive"],
    dtype: type,
    ratio: float,
) -> None:
    positions, cell = _case(seed, representation, dtype)
    pbc = np.ones(3, dtype=bool)
    edge_lengths = np.linalg.norm(cell.astype(np.float64), axis=1)
    cutoff = ratio * float(max(edge_lengths))
    plane_spacings = 1 / np.linalg.norm(np.linalg.inv(cell.astype(np.float64)), axis=0)
    assert np.all(plane_spacings > 0)
    exact = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    native_reference = _keys(
        *neighbor_list_reference(
            torch.from_numpy(positions),
            torch.from_numpy(cell[None]),
            torch.from_numpy(pbc[None]),
            cutoff,
            torch.tensor([0, len(positions)]),
        )
    )
    # Differences between native and exact are permitted only within a
    # roundoff envelope built from the represented inputs and all terms in D.
    # It is deliberately generous: each axis has several rounded products and
    # additions, and native wrapping can add and subtract position-sized terms.
    eps = Fraction.from_float(float(np.finfo(dtype).eps))
    cutoff_exact = Fraction.from_float(cutoff)
    for i, j, *shift in set(native_reference) ^ set(exact):
        delta = []
        scale = cutoff_exact**2
        for k in range(3):
            source = Fraction.from_float(float(positions[i, k]))
            target = Fraction.from_float(float(positions[j, k]))
            terms = [
                Fraction(int(shift[a])) * Fraction.from_float(float(cell[a, k]))
                for a in range(3)
            ]
            delta.append(target - source + sum(terms, Fraction()))
            scale += (abs(source) + abs(target) + sum(map(abs, terms), Fraction())) ** 2
        distance_error = abs(sum((x * x for x in delta), Fraction()) - cutoff_exact**2)
        assert distance_error <= 64 * eps * scale, (
            seed.id,
            representation,
            dtype,
            ratio,
            shift,
        )
    for precision, expected in (("robust", exact), ("native", native_reference)):
        for ecosystem, algorithm in product(
            ("numpy", "torch"), ("brute_force", "cell_list")
        ):
            arguments = (
                (positions, cell, pbc)
                if ecosystem == "numpy"
                else (
                    torch.from_numpy(positions),
                    torch.from_numpy(cell),
                    torch.from_numpy(pbc),
                )
            )
            actual = _keys(
                *neighbor_list(
                    "PS", *arguments, cutoff, algorithm=algorithm, precision=precision
                )
            )
            assert actual == expected, (
                seed.id,
                representation,
                str(dtype),
                ratio,
                tuple(edge_lengths),
                tuple(plane_spacings),
                cutoff,
                precision,
                ecosystem,
                algorithm,
                set(expected) - set(actual),
                set(actual) - set(expected),
            )


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: seed.id)
@pytest.mark.parametrize("mask", list(product((False, True), repeat=3)))
def test_bravais_all_pbc_masks(
    seed: BravaisSeed, mask: tuple[bool, bool, bool]
) -> None:
    # Partial periodicity is an independent geometry, not an assumed
    # conventional/primitive equivalence of periodic subgroups.
    positions, cell = _case(seed, "primitive", np.float64)
    pbc = np.array(mask, dtype=bool)
    active_lengths = np.linalg.norm(cell[pbc], axis=1)
    cutoff = 1.25 * (float(max(active_lengths)) if len(active_lengths) else 1.0)
    expected = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    for algorithm in ("brute_force", "cell_list"):
        actual = _keys(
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
        assert actual == expected
        assert all(all(mask[a] or key[2 + a] == 0 for a in range(3)) for key in actual)


@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: seed.id)
def test_unimodular_and_cartesian_maps(seed: BravaisSeed) -> None:
    positions, cell = _case(seed, "primitive", np.float64)
    pbc = np.ones(3, dtype=bool)
    cutoff = 1.137 * max(np.linalg.norm(cell, axis=1))
    base = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    # Integer shear on basis vectors: S' = S U^-1. One zero source site means
    # this compares full key arrays without coordinate-rounding dependencies.
    U = np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    inv = np.array([[1, -2, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    transformed = U @ cell
    # Input multiplication may round non-dyadic cells; check those represented
    # inputs with the exact oracle directly rather than claiming exact identity.
    transformed_expected = _keys(
        *exact_neighbor_list(positions, transformed, pbc, cutoff)
    )
    actual = _keys(
        *neighbor_list(
            "PS",
            positions,
            transformed,
            pbc,
            cutoff,
            precision="robust",
            algorithm="cell_list",
        )
    )
    assert actual == transformed_expected
    exact_shear = all(
        Fraction.from_float(float(transformed[i, j]))
        == sum(
            (int(U[i, k]) * Fraction.from_float(float(cell[k, j])) for k in range(3)),
            Fraction(),
        )
        for i, j in product(range(3), repeat=2)
    )
    if exact_shear:
        mapped = sorted(
            (i, j, *(np.array([x, y, z]) @ inv).tolist()) for i, j, x, y, z in base
        )
        assert transformed_expected == mapped
    reflection = np.diag([-1.0, 1.0, 1.0])
    reflected = cell @ reflection
    assert (
        _keys(
            *neighbor_list(
                "PS",
                positions @ reflection,
                reflected,
                pbc,
                cutoff,
                precision="robust",
                algorithm="cell_list",
            )
        )
        == base
    )
    assert (
        _keys(
            *neighbor_list(
                "PS",
                2 * positions,
                2 * cell,
                pbc,
                2 * cutoff,
                precision="robust",
                algorithm="brute_force",
            )
        )
        == base
    )


@pytest.mark.parametrize(
    "seed",
    [seed for seed in SEEDS if seed.id not in {"B10", "B11"}],
    ids=lambda seed: seed.id,
)
def test_representatives_permutation_translation_and_batch(seed: BravaisSeed) -> None:
    # Use dyadic metrics for unconditional represented-input equivalence.
    positions, cell = _case(seed, "conventional", np.float64)
    pbc = np.ones(3, dtype=bool)
    cutoff = 1.371 * max(np.linalg.norm(cell, axis=1))
    base = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    n = len(positions)
    order = np.arange(n - 1, -1, -1)
    inverse = np.argsort(order)
    permuted = positions[order]
    expected_permuted = sorted(
        (int(inverse[i]), int(inverse[j]), x, y, z) for i, j, x, y, z in base
    )
    assert (
        _keys(*neighbor_list("PS", permuted, cell, pbc, cutoff, precision="robust"))
        == expected_permuted
    )
    assert _keys(*exact_neighbor_list(permuted, cell, pbc, cutoff)) == expected_permuted

    translation = np.array([4.0, -8.0, 2.0])
    assert (
        _keys(
            *neighbor_list(
                "PS", positions + translation, cell, pbc, cutoff, precision="robust"
            )
        )
        == base
    )
    wraps = np.array([(i + 2, 1 - i, 2 * i - 3) for i in range(n)], dtype=np.int64)
    shifted = positions + wraps @ cell
    shifted_expected = sorted(
        (
            i,
            j,
            x + int(wraps[i, 0] - wraps[j, 0]),
            y + int(wraps[i, 1] - wraps[j, 1]),
            z + int(wraps[i, 2] - wraps[j, 2]),
        )
        for i, j, x, y, z in base
    )
    assert _keys(*exact_neighbor_list(shifted, cell, pbc, cutoff)) == shifted_expected
    assert (
        _keys(
            *neighbor_list(
                "PS",
                shifted,
                cell,
                pbc,
                cutoff,
                precision="robust",
                algorithm="cell_list",
            )
        )
        == shifted_expected
    )

    packed_positions = np.concatenate((positions, shifted))
    packed_cells = np.stack((cell, cell, cell))
    packed_pbc = np.stack((pbc, pbc, pbc))
    ptr = np.array([0, n, n, 2 * n], dtype=np.int64)
    packed_expected = sorted(
        base + [(i + n, j + n, x, y, z) for i, j, x, y, z in shifted_expected]
    )
    assert (
        _keys(
            *neighbor_list(
                "PS",
                packed_positions,
                packed_cells,
                packed_pbc,
                cutoff,
                ptr,
                precision="robust",
            )
        )
        == packed_expected
    )

    half = _keys(
        *neighbor_list(
            "PS", shifted, cell, pbc, cutoff, precision="robust", half_list=True
        )
    )
    assert half == sorted(
        key
        for key in shifted_expected
        if key <= (key[1], key[0], *(-v for v in key[2:]))
    )


@pytest.mark.parametrize(
    "seed_id,label,positions64,cell64",
    conventional_variants(),
    ids=lambda value: value if isinstance(value, str) else None,
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conventional_metric_and_basis_variants(
    seed_id: str, label: str, positions64: np.ndarray, cell64: np.ndarray, dtype: type
) -> None:
    positions = positions64.astype(dtype)
    cell = cell64.astype(dtype)
    pbc = np.ones(3, dtype=bool)
    cutoff = 1.137 * min(np.linalg.norm(cell.astype(np.float64), axis=1))
    expected = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    for algorithm in ("brute_force", "cell_list"):
        actual = _keys(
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
        assert actual == expected, (seed_id, label, dtype, algorithm)


def test_variant_labels_describe_the_metrics_and_centering() -> None:
    variants = {
        (seed, label): (sites, cell)
        for seed, label, sites, cell in conventional_variants()
    }
    for label, sign in (("acute", 1), ("obtuse", -1)):
        _, cell = variants[("B01", label)]
        gram = cell @ cell.T
        assert np.all(sign * gram[np.triu_indices(3, 1)] > 0)
    for label, unique in (("unique-a", 0), ("unique-b", 1), ("unique-c", 2)):
        _, cell = variants[("B02", f"{label}-+1")]
        gram = cell @ cell.T
        assert all(gram[unique, other] == 0 for other in range(3) if other != unique)
        other = [axis for axis in range(3) if axis != unique]
        assert gram[other[0], other[1]] != 0
    for family in ("B03", "B05"):
        for label, inactive in (("A", 0), ("B", 1), ("C", 2)):
            sites, cell = variants[(family, f"centering-{label}")]
            fractional = sites[1] @ np.linalg.inv(cell)
            assert fractional[inactive] == pytest.approx(0)
            assert sorted(fractional) == pytest.approx([0.0, 0.5, 0.5])
    obverse_sites, _ = SEEDS[10].structure("conventional", np.float64)
    reverse_sites, reverse_cell = variants[("B11", "reverse-centering")]
    assert np.array_equal(obverse_sites, reverse_sites)
    reverse_fractional = (reverse_sites @ np.linalg.inv(reverse_cell)) % 1
    expected_reverse = np.array(
        [[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 1 / 3], [2 / 3, 1 / 3, 2 / 3]]
    )
    assert np.allclose(reverse_fractional, expected_reverse)


@pytest.mark.parametrize(
    "seed",
    [seed for seed in SEEDS if seed.id not in {"B10", "B11"}],
    ids=lambda seed: seed.id,
)
def test_conventional_edges_map_to_primitive_images(seed: BravaisSeed) -> None:
    # Dyadic conventional cells and centering translations are exactly
    # representable, so every conventional edge maps to the same physical
    # primitive edge; each appears once per conventional source site.
    conventional_sites, conventional_cell = seed.structure("conventional", np.float64)
    primitive_sites, primitive_cell = seed.structure("primitive", np.float64)
    pbc = np.ones(3, dtype=bool)
    cutoff = 1.137 * float(max(np.linalg.norm(conventional_cell, axis=1)))
    conventional = _keys(
        *exact_neighbor_list(conventional_sites, conventional_cell, pbc, cutoff)
    )
    primitive = _keys(
        *exact_neighbor_list(primitive_sites, primitive_cell, pbc, cutoff)
    )
    transform_inverse = _inverse(TRANSFORMS[seed.centering])
    centers = CENTERS[seed.centering]
    counts: Counter[tuple[int, ...]] = Counter()
    for i, j, x, y, z in conventional:
        fractional = tuple(
            centers[j][k] - centers[i][k] + (x, y, z)[k] for k in range(3)
        )
        primitive_shift = _row_product(fractional, transform_inverse)
        assert all(x.denominator == 1 for x in primitive_shift)
        counts[(0, 0, *(int(x) for x in primitive_shift))] += 1
    assert set(counts) == set(primitive)
    assert set(counts.values()) == {len(centers)}


def test_native_fp32_monoclinic_edge_rounding_is_characterized() -> None:
    seed = SEEDS[1]
    positions, cell = seed.structure("conventional", np.float32)
    pbc = np.ones(3, dtype=bool)
    cutoff = float(max(np.linalg.norm(cell.astype(np.float64), axis=1)))
    native = _keys(
        *neighbor_list_reference(
            torch.from_numpy(positions),
            torch.from_numpy(cell[None]),
            torch.from_numpy(pbc[None]),
            cutoff,
            torch.tensor([0, len(positions)]),
        )
    )
    exact = _keys(*exact_neighbor_list(positions, cell, pbc, cutoff))
    # Binary64 cutoff is the represented norm rounded just above the exact
    # edge, while the FP32 squared-distance comparison rounds to equality.
    assert set(exact) - set(native) == {(0, 0, 0, 0, -1), (0, 0, 0, 0, 1)}
    assert not (set(native) - set(exact))
    for algorithm in ("brute_force", "cell_list"):
        assert (
            _keys(
                *neighbor_list(
                    "PS",
                    positions,
                    cell,
                    pbc,
                    cutoff,
                    precision="native",
                    algorithm=algorithm,
                )
            )
            == native
        )
        assert (
            _keys(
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
            == exact
        )


@pytest.mark.parametrize("count", [0, 1, 2, 31, 32, 33, 127, 128, 255, 256, 257, 513])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_atom_count_boundaries_with_analytic_pairs(count: int, dtype: type) -> None:
    positions = np.zeros((count, 3), dtype=dtype)
    positions[:, 0] = np.arange(count, dtype=dtype) // 2 * 2
    positions[1::2, 0] += 0.5
    cell = np.zeros((3, 3), dtype=dtype)
    pbc = np.zeros(3, dtype=bool)
    # Each pair lies at 1/2, while all other separations are at least 3/2.
    expected = sorted((i, i ^ 1, 0, 0, 0) for i in range(count) if (i ^ 1) < count)
    for precision, algorithm in product(
        ("native", "robust"), ("brute_force", "cell_list")
    ):
        pairs = neighbor_list(
            "PS", positions, cell, pbc, 0.75, precision=precision, algorithm=algorithm
        )
        assert _keys(*pairs) == expected
