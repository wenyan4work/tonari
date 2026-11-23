"""Freeze supplemental, independently generated cases for native CTest.

Run python -m scripts.freeze_native_fixtures from the repository root.
The canonical cases.json and its expected answers remain the primary archive.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import numpy as np

from examples.point_cloud import ckdtree_reference
from tests.support.exact_reference import exact_neighbor_list
from tests.support.lattice_fixtures import SEEDS

OUTPUT = (
    Path(__file__).resolve().parents[1] / "tests/data/geometry/native_supplement.txt"
)
FORMAT = "TONARI_NATIVE_FIXTURES 1"


def _record(
    name: str,
    dtype: type,
    positions: list[list[float]] | np.ndarray,
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
    cutoff: float,
    *,
    tree: bool = False,
) -> Iterator[str]:
    points = np.asarray(positions, dtype=dtype).reshape(-1, 3)
    cell = np.asarray(cell, dtype=dtype)
    flags = np.asarray(pbc, dtype=bool)
    if tree:
        keys, _ = ckdtree_reference(points, cell, flags, cutoff)
        oracle = "scipy-cKDTree-translated"
        if len(points) <= 16:
            pairs, shifts = exact_neighbor_list(points, cell, flags, cutoff)
            assert sorted(map(tuple, keys)) == sorted(
                map(tuple, np.column_stack((pairs, shifts)))
            )
    else:
        pairs, shifts = exact_neighbor_list(points, cell, flags, cutoff)
        keys = np.column_stack((pairs, shifts))
        oracle = "python-Fraction"
    rows = sorted(tuple(int(v) for v in row) for row in keys)
    if len(rows) != len(set(rows)):
        raise ValueError(f"duplicate atom-image key in {name}")

    yield f"{name} {np.dtype(dtype).name} {oracle} {cutoff.hex()} {len(points)}"
    yield " ".join(str(int(flag)) for flag in flags)
    for row in (*cell, *points):
        yield " ".join(float(x).hex() for x in row)
    yield str(len(rows))
    yield from (" ".join(map(str, row)) for row in rows)


def _cases() -> Iterator[str]:
    for dtype in (np.float32, np.float64):
        suffix = np.dtype(dtype).name
        no_periodicity = (False, False, False)
        wire_periodicity = (True, False, False)
        slab_periodicity = (True, True, False)
        cube_periodicity = (True, True, True)
        no_cell = np.zeros((3, 3))
        yield from _record(
            f"empty-singular-cell-{suffix}",
            dtype,
            [],
            no_cell,
            cube_periodicity,
            1.0,
        )
        skew = np.array([[4, 0, 0], [28, 0.25, 0], [0, 0, 4]], dtype=float)
        permuted = skew[[1, 2, 0]] * np.array([[-1], [1], [-1]])
        yield from _record(
            f"PIMG-005-signed-permuted-{suffix}",
            dtype,
            [[0, 0, 0]],
            permuted,
            cube_periodicity,
            0.375,
        )

        for label, radius in (
            ("below", math.nextafter(2.0, 0.0)),
            ("above", math.nextafter(2.0, math.inf)),
        ):
            yield from _record(
                f"PIMG-007-binary64-{label}-{suffix}",
                dtype,
                [[0, 0, 0]],
                np.eye(3),
                cube_periodicity,
                radius,
            )

        # Sparse point clouds with coincident atoms and margin-separated edges.
        # Each case has two tight neighbors per full three-atom cluster.
        for count in (32, 255, 256, 257, 513):
            atom = np.arange(count)
            cloud = np.zeros((count, 3))
            cloud[:, 0] = (atom // 3) * 4
            cloud[:, 1] = (atom // 15) * 0.5
            cloud[:, 2] = (atom % 3 == 2) * 0.25
            yield from _record(
                f"cloud-{count}-{suffix}",
                dtype,
                cloud,
                no_cell,
                no_periodicity,
                0.375,
                tree=True,
            )

        tilted = np.array([[1, 0.5, 0.25], [0.75, 1.25, 0.5], [0, 0, 0]])
        tilted_points = np.array(
            [[0.25, 0.125, 1], [-0.5, 0.75, 0], [2.5, -1, -0.5], [1, 0, 1]]
        )
        for label, flags in (("wire", wire_periodicity), ("slab", slab_periodicity)):
            yield from _record(
                f"tilted-{label}-{suffix}",
                dtype,
                tilted_points,
                tilted,
                flags,
                2.375,
                tree=True,
            )

        # Spread the eight masks over the Bravais corpus in addition to the
        # complete PBC coverage already frozen in the primary archive.
        for index, seed in enumerate(SEEDS):
            points, cell = seed.structure("conventional", dtype)
            mask = tuple(bool(index & (1 << axis)) for axis in range(3))
            cutoff = 1.25 * float(np.linalg.norm(cell.astype(float), axis=1).max())
            yield from _record(
                f"bravais-{seed.id}-partial-{suffix}", dtype, points, cell, mask, cutoff
            )

        for label, radius in (
            ("equal", 1.0),
            ("adjacent", math.nextafter(1.0, math.inf)),
        ):
            # At the binary64 successor q is strictly outside by 1/4 ulp,
            # even though outward rounded squared intervals overlap.
            yield from _record(
                f"filter-{label}-{suffix}",
                dtype,
                [[0, 0, 0], [1, 0 if label == "equal" else 3 * 2.0**-27, 0]],
                no_cell,
                no_periodicity,
                radius,
            )

        for label, radius in (("equal", 0.25), ("inside", 0.5)):
            yield from _record(
                f"filter-cancellation-{label}-{suffix}",
                dtype,
                [[0.25, 0, 0], [2.0**62, 0, 0]],
                np.diag([2.0**62, 0, 0]),
                wire_periodicity,
                radius,
            )

    for exponent, label in product((-900, 900), ("equal", "inside")):
        axis = math.ldexp(1.0, exponent)
        radius = axis if label == "equal" else math.nextafter(axis, math.inf)
        yield from _record(
            f"filter-exponent{exponent}-{label}-float64",
            np.float64,
            [[0, 0, 0], [axis, 0, 0]],
            np.zeros((3, 3)),
            (False, False, False),
            radius,
        )


def render() -> str:
    return "\n".join([FORMAT, *_cases()]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = render()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != generated:
            raise SystemExit(f"frozen fixture archive differs from generator: {OUTPUT}")
    else:
        OUTPUT.write_text(generated, encoding="utf-8")


if __name__ == "__main__":
    main()
