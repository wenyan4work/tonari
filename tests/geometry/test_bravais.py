from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product
from typing import Literal

import numpy as np
import pytest

from tests.support.exact_reference import exact_neighbor_list
from tests.support.lattice_fixtures import (
    CENTERS,
    SEEDS,
    TRANSFORMS,
    BravaisSeed,
    conventional_variants,
)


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


def _keys(pairs: np.ndarray, shifts: np.ndarray) -> list[tuple[int, ...]]:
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
