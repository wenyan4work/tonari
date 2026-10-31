from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from tests.geometry.test_robust_cpu import keys
from tests.support.exact_reference import exact_neighbor_list
from tonari._extensions import load_numpy_cpu


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list", "auto"])
@pytest.mark.parametrize("half,self", list(product((False, True), repeat=2)))
def test_source_subset_explicit_targets_global_identity(
    algorithm: str, half: bool, self: bool
) -> None:
    positions = np.array([[13.0, -5, 0], [-16.25, 7, 0]])
    ids = np.array([91, 7], dtype=np.int64)
    wraps = np.floor(positions).astype(np.int64)
    cell = np.eye(3)
    full_pairs, full_shifts = exact_neighbor_list(
        positions, cell, np.ones(3, dtype=np.bool_), 2.5, include_self=self
    )
    expected = {
        (int(ids[i]), int(ids[j]), *map(int, s))
        for (i, j), s in zip(full_pairs, full_shifts, strict=True)
    }
    if half:
        expected = {k for k in expected if k <= (k[1], k[0], *(-s for s in k[2:]))}
    images = np.array(list(product(range(-3, 4), repeat=3)), dtype=np.int64)
    target_rows = np.tile(np.arange(2), len(images))
    target_images = np.repeat(images, 2, axis=0)
    backend = load_numpy_cpu()
    merged: set[tuple[int, ...]] = set()
    for source in range(2):
        pairs, shifts, stats = backend._search_images(
            positions[source : source + 1],
            ids[source : source + 1],
            wraps[source : source + 1],
            positions[target_rows],
            ids[target_rows],
            wraps[target_rows],
            target_images,
            cell,
            2.5,
            half,
            self,
            algorithm,
        )
        public_pairs = np.column_stack(
            (ids[source : source + 1][pairs[:, 0]], ids[target_rows][pairs[:, 1]])
        )
        local = keys(public_pairs, shifts)
        assert not merged.intersection(local)
        merged.update(local)
        if algorithm == "cell_list":
            assert stats["cell_list_sources"] == 1
    assert merged == expected


def test_explicit_images_are_not_expanded_again() -> None:
    pairs, shifts, _ = load_numpy_cpu()._search_images(
        np.zeros((1, 3)),
        np.array([8], dtype=np.int64),
        np.zeros((1, 3), dtype=np.int64),
        np.zeros((1, 3)),
        np.array([8], dtype=np.int64),
        np.zeros((1, 3), dtype=np.int64),
        np.array([[2, 0, 0]], dtype=np.int64),
        np.eye(3),
        3.5,
    )
    assert keys(pairs, shifts) == {(0, 0, 2, 0, 0)}


def test_duplicate_full_ghost_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate explicit target atom-image key"):
        load_numpy_cpu()._search_images(
            np.zeros((1, 3)),
            np.array([1], dtype=np.int64),
            np.zeros((1, 3), dtype=np.int64),
            np.zeros((2, 3)),
            np.array([1, 1], dtype=np.int64),
            np.zeros((2, 3), dtype=np.int64),
            np.array([[2, 0, 0], [2, 0, 0]], dtype=np.int64),
            np.eye(3),
            3.5,
        )
