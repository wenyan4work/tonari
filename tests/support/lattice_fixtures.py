"""Reproducible Bravais-lattice seeds and exact centering transformations.

Cell vectors are rows. A conventional seed contains one site at each centering
translation; its primitive representation contains one site at the origin.
The non-dyadic hexagonal inputs are frozen to the requested NumPy dtype before
searches, so each represented geometry has its own exact-oracle answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import sqrt
from typing import Literal

import numpy as np

F = Fraction
RationalMatrix = tuple[tuple[Fraction, Fraction, Fraction], ...]
RationalVector = tuple[Fraction, Fraction, Fraction]
Centering = Literal["P", "C", "I", "F", "R"]

TRANSFORMS: dict[Centering, RationalMatrix] = {
    "P": ((F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(1))),
    "C": ((F(1, 2), F(1, 2), F(0)), (F(-1, 2), F(1, 2), F(0)), (F(0), F(0), F(1))),
    "I": (
        (F(-1, 2), F(1, 2), F(1, 2)),
        (F(1, 2), F(-1, 2), F(1, 2)),
        (F(1, 2), F(1, 2), F(-1, 2)),
    ),
    "F": ((F(0), F(1, 2), F(1, 2)), (F(1, 2), F(0), F(1, 2)), (F(1, 2), F(1, 2), F(0))),
    "R": (
        (F(2, 3), F(1, 3), F(1, 3)),
        (F(-1, 3), F(1, 3), F(1, 3)),
        (F(-1, 3), F(-2, 3), F(1, 3)),
    ),
}
ZERO = (F(0), F(0), F(0))
CENTERS: dict[Centering, tuple[RationalVector, ...]] = {
    "P": (ZERO,),
    "C": (ZERO, (F(1, 2), F(1, 2), F(0))),
    "I": (ZERO, (F(1, 2), F(1, 2), F(1, 2))),
    "F": (
        ZERO,
        (F(0), F(1, 2), F(1, 2)),
        (F(1, 2), F(0), F(1, 2)),
        (F(1, 2), F(1, 2), F(0)),
    ),
    "R": (ZERO, (F(2, 3), F(1, 3), F(1, 3)), (F(1, 3), F(2, 3), F(2, 3))),
}


@dataclass(frozen=True)
class BravaisSeed:
    id: str
    lattice: str
    centering: Centering
    conventional_rows: tuple[tuple[float, float, float], ...]
    version: int = 1

    def structure(
        self, representation: Literal["conventional", "primitive"], dtype: type
    ) -> tuple[np.ndarray, np.ndarray]:
        conventional = np.asarray(self.conventional_rows, dtype=np.float64)
        if representation == "conventional":
            centers = np.asarray(CENTERS[self.centering], dtype=np.float64)
            return (centers @ conventional).astype(dtype), conventional.astype(dtype)
        if representation == "primitive":
            transform = np.asarray(TRANSFORMS[self.centering], dtype=np.float64)
            return np.zeros((1, 3), dtype=dtype), (transform @ conventional).astype(
                dtype
            )
        raise ValueError("representation must be conventional or primitive")


def _diag(a: float, b: float, c: float) -> tuple[tuple[float, float, float], ...]:
    return ((a, 0.0, 0.0), (0.0, b, 0.0), (0.0, 0.0, c))


def _hexagonal(a: float, c: float) -> tuple[tuple[float, float, float], ...]:
    return ((a, 0.0, 0.0), (-a / 2, a * sqrt(3) / 2, 0.0), (0.0, 0.0, c))


SEEDS: tuple[BravaisSeed, ...] = (
    BravaisSeed(
        "B01", "aP", "P", ((2.0, 0.0, 0.0), (0.5, 2.25, 0.0), (-0.25, 0.5, 2.5))
    ),
    BravaisSeed(
        "B02", "mP", "P", ((2.0, 0.0, 0.0), (0.0, 2.25, 0.0), (0.75, 0.0, 2.5))
    ),
    BravaisSeed(
        "B03", "mC", "C", ((2.0, 0.0, 0.0), (0.0, 2.25, 0.0), (0.75, 0.0, 2.5))
    ),
    BravaisSeed("B04", "oP", "P", _diag(2.0, 2.25, 2.5)),
    BravaisSeed("B05", "oC", "C", _diag(2.0, 2.25, 2.5)),
    BravaisSeed("B06", "oI", "I", _diag(2.0, 2.25, 2.5)),
    BravaisSeed("B07", "oF", "F", _diag(2.0, 2.25, 2.5)),
    BravaisSeed("B08", "tP", "P", _diag(2.0, 2.0, 2.5)),
    BravaisSeed("B09", "tI", "I", _diag(2.0, 2.0, 2.5)),
    BravaisSeed("B10", "hP", "P", _hexagonal(2.0, 2.5)),
    BravaisSeed("B11", "hR", "R", _hexagonal(2.0, 2.5)),
    BravaisSeed("B12", "cP", "P", _diag(2.0, 2.0, 2.0)),
    BravaisSeed("B13", "cI", "I", _diag(2.0, 2.0, 2.0)),
    BravaisSeed("B14", "cF", "F", _diag(2.0, 2.0, 2.0)),
)


def conventional_variants() -> tuple[tuple[str, str, np.ndarray, np.ndarray], ...]:
    """Return named metric and basis variants with conventional-site provenance.

    Row permutations preserve the full periodic subgroup and leave Cartesian
    sites unchanged. They intentionally do not assert partial-PBC equivalence.
    """
    variants: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for seed in SEEDS:
        sites, cell = seed.structure("conventional", np.float64)
        if seed.id == "B01":
            acute = np.array([[2.0, 0.0, 0.0], [0.5, 2.25, 0.0], [0.25, 0.5, 2.5]])
            obtuse = np.array([[2.0, 0.0, 0.0], [-0.5, 2.25, 0.0], [-0.25, -0.5, 2.5]])
            shear = np.array([[1, 5, 0], [0, 1, 0], [0, 0, 1]])
            variants.extend(
                (
                    (seed.id, "acute", sites.copy(), acute),
                    (seed.id, "obtuse", sites.copy(), obtuse),
                    (seed.id, "sheared", sites.copy(), shear @ cell),
                )
            )
        if seed.id == "B02":
            for order, setting in [
                ((0, 1, 2), "unique-b"),
                ((1, 0, 2), "unique-a"),
                ((0, 2, 1), "unique-c"),
            ]:
                for sign in (-1, 1):
                    adjusted = cell.copy()
                    adjusted[2, 0] *= sign
                    variants.append(
                        (
                            seed.id,
                            f"{setting}-{sign:+}",
                            sites.copy(),
                            adjusted[list(order)],
                        )
                    )
        if seed.id in {"B03", "B05"}:
            for order, setting in [
                ((0, 1, 2), "C"),
                ((2, 1, 0), "A"),
                ((0, 2, 1), "B"),
            ]:
                variants.append(
                    (
                        seed.id,
                        f"centering-{setting}",
                        sites.copy(),
                        cell[list(order)].copy(),
                    )
                )
        if seed.id == "B04":
            variants.append(
                (seed.id, "anisotropic", sites.copy(), np.diag([1.0, 2.0, 4.0]))
            )
            variants.append(
                (seed.id, "axes-permuted", sites.copy(), cell[[2, 0, 1]].copy())
            )
        if seed.id in {"B08", "B09"}:
            for ratio in (0.75, 1 - 1 / 1024, 1 + 1 / 1024, 1.5):
                adjusted = cell.copy()
                adjusted[2, 2] = adjusted[0, 0] * ratio
                # Preserve the conventional centering in the modified cell.
                centers = np.asarray(CENTERS[seed.centering], dtype=np.float64)
                variants.append(
                    (seed.id, f"c-over-a-{ratio}", centers @ adjusted, adjusted)
                )
        if seed.id == "B10":
            for c in (1.5, 3.0):
                variants.append(
                    (
                        seed.id,
                        f"height-{c}",
                        sites.copy(),
                        np.asarray(_hexagonal(2.0, c)),
                    )
                )
            variants.append(
                (seed.id, "signed-permuted", sites.copy(), -cell[[1, 0, 2]])
            )
        if seed.id == "B11":
            variants.append(
                (seed.id, "reverse-centering", sites.copy(), cell[[1, 0, 2]].copy())
            )
        if seed.id == "B12":
            variants.append(
                (seed.id, "reflected", sites.copy(), cell @ np.diag([-1.0, 1.0, 1.0]))
            )
            variants.append(
                (
                    seed.id,
                    "sheared",
                    sites.copy(),
                    np.array([[1, 3, 0], [0, 1, 0], [0, 0, 1]]) @ cell,
                )
            )
    return tuple(variants)
