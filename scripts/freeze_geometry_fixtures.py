"""Generate the deterministic represented-input geometry fixture archive.

Run ``python -m scripts.freeze_geometry_fixtures`` at the repository root.
The exact oracle is used only while generating independently reviewable frozen
keys. No network access or production geometry code is used by this generator.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections.abc import Iterator
from fractions import Fraction
from importlib.metadata import version
from itertools import product
from math import ceil, floor, prod
from pathlib import Path
from typing import Any

import numpy as np

from tests.support.exact_reference import _right_inverse, exact_neighbor_list
from tests.support.lattice_fixtures import SEEDS

OUTPUT = Path(__file__).resolve().parents[1] / "tests/data/geometry/cases.json"
GENERATOR_VERSION = 2
ORACLE_CANDIDATE_BUDGET = 1_000_000
ORACLE_EDGE_BUDGET = 1_000_000


def _hex_array(value: np.ndarray) -> list[list[str]]:
    return [[float(item).hex() for item in row] for row in value]


def _candidate_demand(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray, cutoff: float
) -> int:
    """Exact pre-predicate demand from the independent rational pair bounds."""
    if len(positions) == 0:
        return 0
    axes = np.flatnonzero(pbc)
    active = [[Fraction.from_float(float(x)) for x in cell[a]] for a in axes]
    dual = _right_inverse(active) if len(axes) else []
    radius = Fraction.from_float(cutoff)
    reach = [
        radius * sum((abs(dual[c][a]) for c in range(3)), Fraction())
        for a in range(len(axes))
    ]
    rational = [[Fraction.from_float(float(x)) for x in row] for row in positions]
    demand = 0
    for source in rational:
        for target in rational:
            delta = [y - x for x, y in zip(source, target, strict=True)]
            widths = []
            for axis in range(len(axes)):
                z = sum((delta[c] * dual[c][axis] for c in range(3)), Fraction())
                widths.append(
                    max(0, floor(-z + reach[axis]) - ceil(-z - reach[axis]) + 1)
                )
            demand += prod(widths)
    return demand


def _case(
    case_id: str,
    seed_type: str,
    provenance: dict[str, Any],
    positions64: np.ndarray,
    cell64: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
    dtype: type,
) -> dict[str, Any]:
    positions = np.asarray(positions64, dtype=dtype)
    cell = np.asarray(cell64, dtype=dtype)
    pair, shift = exact_neighbor_list(
        positions,
        cell,
        pbc,
        cutoff,
        max_candidates=ORACLE_CANDIDATE_BUDGET,
        max_edges=ORACLE_EDGE_BUDGET,
    )
    keys = sorted(tuple(map(int, row)) for row in np.column_stack((pair, shift)))
    if len(keys) != len(set(keys)):
        raise AssertionError(f"exact oracle returned duplicates for {case_id}")
    return {
        "id": case_id,
        "seed": "deterministic-no-rng",
        "generator": {"name": "freeze_geometry_fixtures", "version": GENERATOR_VERSION},
        "seed_bravais_type": seed_type,
        "provenance": provenance,
        "original_dtype": "float64",
        "cast_dtype": np.dtype(dtype).name,
        "original_positions_hex": _hex_array(np.asarray(positions64, dtype=np.float64)),
        "original_cell_hex": _hex_array(np.asarray(cell64, dtype=np.float64)),
        "positions_hex": _hex_array(positions),
        "cell_hex": _hex_array(cell),
        "pbc": [bool(v) for v in pbc],
        "cutoff_hex": float(cutoff).hex(),
        "options": {"half_list": False, "include_self": False},
        "resources": {
            "estimator": "exact_pair_bounds_and_frozen_edge_storage",
            "candidate_bound": _candidate_demand(positions, cell, pbc, cutoff),
            "input_bytes": positions.nbytes + cell.nbytes + pbc.nbytes,
            "output_topology_bytes": pair.nbytes + shift.nbytes,
            "candidate_limit": ORACLE_CANDIDATE_BUDGET,
            "edge_limit": ORACLE_EDGE_BUDGET,
            "observed_edges": len(keys),
        },
        "oracle": {
            "kind": "python_fraction_exact_represented_input",
            "implementation": "tests.support.exact_reference:1",
            "python": platform.python_version(),
            "numpy": version("numpy"),
        },
        "keys": keys,
    }


def _bravais() -> Iterator[dict[str, Any]]:
    for seed, representation, dtype, ratio in product(
        SEEDS,
        ("conventional", "primitive"),
        (np.float32, np.float64),
        (0.5, 1.0, 1.25, 2.5),
    ):
        positions64, cell64 = seed.structure(representation, np.float64)
        cell = cell64.astype(dtype)
        longest = float(np.linalg.norm(cell.astype(np.float64), axis=1).max())
        cutoff = ratio * longest
        dtype_name = np.dtype(dtype).name
        yield _case(
            f"bravais-{seed.id}-{representation}-{dtype_name}-r{ratio:g}",
            seed.lattice,
            {
                "family": "bravais",
                "seed_id": seed.id,
                "representation": representation,
                "nominal_longest_edge_ratio": ratio,
                "realized_longest_edge_ratio_hex": float(cutoff / longest).hex(),
                "construction": "row-vector conventional cell and rational centering transform",
            },
            positions64,
            cell64,
            np.ones(3, dtype=bool),
            cutoff,
            dtype,
        )


def _pimg() -> Iterator[dict[str, Any]]:
    positions = np.zeros((1, 3))
    identity = np.eye(3)
    full = np.ones(3, dtype=bool)
    for dtype in (np.float32, np.float64):
        suffix = np.dtype(dtype).name

        def emit(
            case: str,
            variant: str,
            p: np.ndarray,
            c: np.ndarray,
            flags: np.ndarray,
            r: float,
            fixture_dtype: type = dtype,
            fixture_suffix: str = suffix,
        ) -> dict[str, Any]:
            return _case(
                f"{case}-{variant}-{fixture_suffix}",
                "not-applicable",
                {"family": "PIMG", "regression": case, "variant": variant},
                p,
                c,
                flags,
                r,
                fixture_dtype,
            )

        yield emit("PIMG-001", "cubic", positions, identity, full, 2.5)
        for mask in product((False, True), repeat=3):
            name = "mask" + "".join(str(int(x)) for x in mask)
            yield emit(
                "PIMG-002", name, positions, identity, np.array(mask, dtype=bool), 2.5
            )
        yield emit(
            "PIMG-003", "anisotropic", positions, np.diag([1.0, 2.0, 4.0]), full, 5.25
        )
        for axis, m in product(range(3), (2, 4, 8, 32)):
            cell = np.zeros((3, 3))
            cell[axis, axis] = 1.0
            flags = np.zeros(3, dtype=bool)
            flags[axis] = True
            yield emit("PIMG-004", f"axis{axis}-m{m}", positions, cell, flags, m + 0.5)
        skew = np.array([[4.0, 0.0, 0.0], [28.0, 0.25, 0.0], [0.0, 0.0, 4.0]])
        yield emit("PIMG-005", "skew", positions, skew, full, 0.375)
        reduced = skew.copy()
        reduced[1] -= 7 * reduced[0]
        yield emit("PIMG-005", "reduced", positions, reduced, full, 0.375)
        sites = np.array([[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]])
        yield emit("PIMG-006", "original", sites, identity, full, 2.5)
        translated = sites + np.array([[13.0, -5.0, 0.0], [-17.0, 7.0, 0.0]])
        yield emit("PIMG-006", "translated", translated, identity, full, 2.5)
        for r in (0.5, 1.0, 1.5, 2.0, 2.5, 3.5):
            yield emit("PIMG-007", f"r{r:g}", positions, identity, full, r)
        for label, r in (
            ("below", np.nextafter(dtype(2), dtype(0))),
            ("equal", dtype(2)),
            ("above", np.nextafter(dtype(2), dtype(3))),
        ):
            yield emit("PIMG-007", f"two-{label}", positions, identity, full, float(r))
        close = np.array([[0.0, 0.0, 0.0], [1.0, 2**-27, 0.0]])
        for label, r in (("equal", 1.0), ("above", np.nextafter(1.0, 2.0))):
            yield emit(
                "BOUNDARY",
                label,
                close,
                np.zeros((3, 3)),
                np.zeros(3, dtype=bool),
                float(r),
            )


def _edge_cases() -> Iterator[dict[str, Any]]:
    """Supplemental boundary, partial-PBC, and extreme-exponent fixtures."""
    no_pbc = np.zeros(3, dtype=bool)
    wire_pbc = np.array([True, False, False], dtype=bool)
    slab_pbc = np.array([True, True, False], dtype=bool)
    full_pbc = np.ones(3, dtype=bool)
    zero_cell = np.zeros((3, 3))
    eye_cell = np.eye(3)
    single = np.zeros((1, 3))
    skew = np.array([[4.0, 0.0, 0.0], [28.0, 0.25, 0.0], [0.0, 0.0, 4.0]])
    permuted = skew[[1, 2, 0]] * np.array([[-1.0], [1.0], [-1.0]])
    tilted = np.array([[1.0, 0.5, 0.25], [0.75, 1.25, 0.5], [0.0, 0.0, 0.0]])
    tilted_points = np.array(
        [[0.25, 0.125, 1.0], [-0.5, 0.75, 0.0], [2.5, -1.0, -0.5], [1.0, 0.0, 1.0]]
    )

    for dtype in (np.float32, np.float64):
        suffix = np.dtype(dtype).name

        def emit(
            case_id: str,
            seed_type: str,
            variant: str,
            p: np.ndarray,
            c: np.ndarray,
            flags: np.ndarray,
            r: float,
            fixture_dtype: type = dtype,
        ) -> dict[str, Any]:
            return _case(
                case_id,
                seed_type,
                {"family": "edge", "variant": variant},
                p,
                c,
                flags,
                r,
                fixture_dtype,
            )

        yield emit(
            f"empty-singular-cell-{suffix}",
            "not-applicable",
            "empty-singular-cell",
            np.empty((0, 3)),
            zero_cell,
            full_pbc,
            1.0,
        )
        yield emit(
            f"PIMG-005-signed-permuted-{suffix}",
            "not-applicable",
            "signed-permuted-skew",
            single,
            permuted,
            full_pbc,
            0.375,
        )
        for label, radius in (
            ("below", math.nextafter(2.0, 0.0)),
            ("above", math.nextafter(2.0, math.inf)),
        ):
            yield emit(
                f"PIMG-007-binary64-{label}-{suffix}",
                "not-applicable",
                f"binary64-{label}",
                single,
                eye_cell,
                full_pbc,
                radius,
            )
        for label, flags in (("wire", wire_pbc), ("slab", slab_pbc)):
            yield emit(
                f"tilted-{label}-{suffix}",
                "not-applicable",
                f"tilted-{label}",
                tilted_points,
                tilted,
                flags,
                2.375,
            )
        for index, seed in enumerate(SEEDS):
            positions64, cell64 = seed.structure("conventional", np.float64)
            cell = cell64.astype(dtype)
            mask = np.array(
                [bool(index & (1 << axis)) for axis in range(3)], dtype=bool
            )
            cutoff = 1.25 * float(np.linalg.norm(cell.astype(np.float64), axis=1).max())
            yield emit(
                f"bravais-{seed.id}-partial-{suffix}",
                seed.lattice,
                f"partial-{seed.id}",
                positions64,
                cell64,
                mask,
                cutoff,
            )
        for label, radius in (
            ("equal", 1.0),
            ("adjacent", math.nextafter(1.0, math.inf)),
        ):
            yield emit(
                f"filter-{label}-{suffix}",
                "not-applicable",
                f"filter-{label}",
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0 if label == "equal" else 3 * 2.0**-27, 0.0],
                    ]
                ),
                zero_cell,
                no_pbc,
                radius,
            )
        for label, radius in (("equal", 0.25), ("inside", 0.5)):
            yield emit(
                f"filter-cancellation-{label}-{suffix}",
                "not-applicable",
                f"filter-cancellation-{label}",
                np.array([[0.25, 0.0, 0.0], [2.0**62, 0.0, 0.0]]),
                np.diag([2.0**62, 0.0, 0.0]),
                wire_pbc,
                radius,
            )

    for exponent, label in product((-900, 900), ("equal", "inside")):
        axis = math.ldexp(1.0, exponent)
        radius = axis if label == "equal" else math.nextafter(axis, math.inf)
        yield _case(
            f"filter-exponent{exponent}-{label}-float64",
            "not-applicable",
            {"family": "edge", "variant": f"filter-exponent{exponent}-{label}"},
            np.array([[0.0, 0.0, 0.0], [axis, 0.0, 0.0]]),
            zero_cell,
            no_pbc,
            radius,
            np.float64,
        )


def _material_cases(records: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Freeze raw hex-encoded structures with caller-supplied source provenance."""
    for record in records:
        provenance = dict(record["provenance"])
        if not all(provenance.get(key) for key in ("source", "license", "source_id")):
            raise ValueError(
                "material provenance requires source, license, and source_id"
            )
        provenance["family"] = "material"
        provenance["external_id"] = record["id"]
        positions = np.asarray(
            [[float.fromhex(x) for x in row] for row in record["positions_hex"]],
            dtype=np.float64,
        )
        cell = np.asarray(
            [[float.fromhex(x) for x in row] for row in record["cell_hex"]],
            dtype=np.float64,
        )
        pbc = np.asarray(record["pbc"], dtype=bool)
        cutoff = float.fromhex(record["cutoff_hex"])
        for dtype in (np.float32, np.float64):
            yield _case(
                f"material-{record['id']}-{np.dtype(dtype).name}",
                record.get("seed_bravais_type", "unclassified-source-material"),
                provenance,
                positions,
                cell,
                pbc,
                cutoff,
                dtype,
            )


def _existing_material_records() -> list[dict[str, Any]]:
    """Keep archived real source inputs available without downloading again."""
    if not OUTPUT.exists():
        return []
    archive = json.loads(OUTPUT.read_text(encoding="utf-8"))
    records = []
    for case in archive["cases"]:
        provenance = case["provenance"]
        if provenance["family"] != "material" or case["cast_dtype"] != "float64":
            continue
        records.append(
            {
                "id": provenance["external_id"],
                "seed_bravais_type": case["seed_bravais_type"],
                "provenance": provenance,
                "positions_hex": case["original_positions_hex"],
                "cell_hex": case["original_cell_hex"],
                "pbc": case["pbc"],
                "cutoff_hex": case["cutoff_hex"],
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--materials", type=Path, help="read hex-encoded source records from JSON"
    )
    args = parser.parse_args()
    records = (
        json.loads(args.materials.read_text(encoding="utf-8"))
        if args.materials
        else _existing_material_records()
    )
    if not isinstance(records, list):
        raise TypeError("material source must be a JSON list of records")
    cases = [*_bravais(), *_pimg(), *_edge_cases(), *_material_cases(records)]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate fixture IDs")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as file:
        file.write('{"schema_version":1,"cases":[\n')
        for i, case in enumerate(cases):
            if i:
                file.write(",\n")
            file.write(json.dumps(case, separators=(",", ":"), ensure_ascii=True))
        file.write("\n]}\n")


if __name__ == "__main__":
    main()
