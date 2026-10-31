from __future__ import annotations

import json
from collections.abc import Callable
from itertools import product

import numpy as np
import pytest
import torch

from scripts.freeze_geometry_fixtures import (
    _bravais,
    _existing_material_records,
    _material_cases,
    _pimg,
)
from tests.support.exact_reference import exact_neighbor_list
from tests.support.frozen_fixtures import FrozenCase, read_archive
from tests.support.pymatgen_reference import pymatgen_neighbor_list
from tonari import neighbor_list

CASES = read_archive()


def _keys(
    output: tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor],
) -> tuple[tuple[int, ...], ...]:
    pairs, shifts = output
    if isinstance(pairs, torch.Tensor):
        assert isinstance(shifts, torch.Tensor)
        pairs, shifts = pairs.numpy(), shifts.numpy()
    assert pairs.dtype == np.int64 and shifts.dtype == np.int32
    assert pairs.shape == (len(shifts), 2) and shifts.shape == (len(pairs), 3)
    rows = tuple(
        sorted(tuple(int(x) for x in row) for row in np.column_stack((pairs, shifts)))
    )
    assert len(rows) == len(set(rows)), "duplicate full atom-image keys"
    return rows


def _assert_keys(
    output: tuple[np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor],
    expected: tuple[tuple[int, ...], ...],
) -> None:
    actual = _keys(output)
    assert actual == expected, (
        "missing",
        set(expected) - set(actual),
        "extra",
        set(actual) - set(expected),
    )


def test_frozen_catalog_metadata_and_coverage() -> None:
    assert len(CASES) >= 286
    bravais = [
        case for case in CASES if case.metadata["provenance"]["family"] == "bravais"
    ]
    assert len(bravais) == 14 * 2 * 2 * 4
    actual = {
        (
            case.metadata["provenance"]["seed_id"],
            case.metadata["provenance"]["representation"],
            case.metadata["cast_dtype"],
            case.metadata["provenance"]["nominal_longest_edge_ratio"],
        )
        for case in bravais
    }
    assert actual == set(
        product(
            (f"B{i:02}" for i in range(1, 15)),
            ("conventional", "primitive"),
            ("float32", "float64"),
            (0.5, 1.0, 1.25, 2.5),
        )
    )
    for case in CASES:
        record = case.metadata
        assert (
            record["seed"] and record["generator"]["version"] and record["provenance"]
        )
        assert record["seed_bravais_type"] and record["original_dtype"] == "float64"
        assert record["options"] == {"half_list": False, "include_self": False}
        assert (
            record["resources"]["estimator"]
            == "exact_pair_bounds_and_frozen_edge_storage"
        )
        assert (
            len(case.keys)
            <= record["resources"]["candidate_bound"]
            <= record["resources"]["candidate_limit"]
        )
        assert record["resources"]["output_topology_bytes"] == 28 * len(case.keys)
        assert record["resources"]["observed_edges"] == len(case.keys)
        assert record["oracle"]["kind"] == "python_fraction_exact_represented_input"
    pimg = [case for case in CASES if case.metadata["provenance"]["family"] == "PIMG"]
    assert {case.metadata["provenance"]["regression"] for case in pimg} >= {
        f"PIMG-00{i}" for i in range(1, 8)
    }
    masks = {
        tuple(case.pbc)
        for case in pimg
        if case.metadata["provenance"]["regression"] == "PIMG-002"
    }
    assert masks == set(product((False, True), repeat=3))
    assert all(
        any(case.id == f"PIMG-004-axis{axis}-m32-{dtype}" for case in CASES)
        for axis, dtype in product(range(3), ("float32", "float64"))
    )
    assert all(
        any(case.id == f"PIMG-006-translated-{dtype}" for case in CASES)
        for dtype in ("float32", "float64")
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_frozen_exact_roundtrip_and_cpu(
    case: FrozenCase, record_property: Callable[[str, object], None]
) -> None:
    active = case.cell[case.pbc].astype(np.float64)
    shifts = [key[2:] for key in case.keys]
    spacings = (
        (1 / np.linalg.norm(np.linalg.pinv(active), axis=0)).tolist()
        if len(active)
        else []
    )
    for name, value in {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF",
        "fixture_id": case.id,
        "cutoff_hex": case.cutoff.hex(),
        "active_edge_lengths": repr(np.linalg.norm(active, axis=1).tolist()),
        "active_plane_spacings": repr(spacings),
        "pbc": "".join(str(int(flag)) for flag in case.pbc),
        "max_shift_components": repr(
            tuple(max((abs(s[a]) for s in shifts), default=0) for a in range(3))
        ),
        "expected_key_count": len(case.keys),
        "outside_first_shell_count": sum(max(map(abs, s)) > 1 for s in shifts),
        "dtype": str(case.positions.dtype),
        "precision": "robust",
        "algorithms": "brute_force,cell_list",
        "ecosystems": "numpy,torch",
        "screening_path": "none",
        "rank_count": 1,
    }.items():
        record_property(name, value)
    record = case.metadata
    for array, original_name, frozen_name in (
        (case.positions, "original_positions_hex", "positions_hex"),
        (case.cell, "original_cell_hex", "cell_hex"),
    ):
        original = np.array(
            [[float.fromhex(x) for x in row] for row in record[original_name]],
            dtype=np.float64,
        ).reshape(array.shape)
        integer_dtype = np.uint32 if array.dtype == np.float32 else np.uint64
        np.testing.assert_array_equal(
            original.astype(array.dtype).view(integer_dtype), array.view(integer_dtype)
        )
        decoded = np.array(
            [[float.fromhex(x) for x in row] for row in record[frozen_name]],
            dtype=np.float64,
        ).reshape(array.shape)
        np.testing.assert_array_equal(
            decoded.astype(array.dtype).view(integer_dtype), array.view(integer_dtype)
        )
    assert case.cutoff.hex() == record["cutoff_hex"]
    _assert_keys(
        exact_neighbor_list(case.positions, case.cell, case.pbc, case.cutoff), case.keys
    )
    _assert_keys(
        pymatgen_neighbor_list(case.positions, case.cell, case.pbc, case.cutoff),
        case.keys,
    )
    for algorithm in ("brute_force", "cell_list"):
        for ecosystem in ("numpy", "torch"):
            args = (case.positions, case.cell, case.pbc)
            if ecosystem == "torch":
                args = tuple(torch.from_numpy(value) for value in args)
            output = neighbor_list(
                "PS", *args, case.cutoff, precision="robust", algorithm=algorithm
            )
            observed = _keys(output)
            record_property(
                f"observed_{ecosystem}_{algorithm}_key_count", len(observed)
            )
            assert observed == case.keys, (
                "missing",
                set(case.keys) - set(observed),
                "extra",
                set(observed) - set(case.keys),
            )


def test_frozen_batch_packing_with_empty_structure() -> None:
    cases = [
        next(case for case in CASES if case.id == f"PIMG-002-mask{mask}-float64")
        for mask in ("000", "100", "111")
    ]
    positions = np.concatenate([case.positions for case in cases])
    cell = np.stack([cases[0].cell, cases[0].cell, cases[1].cell, cases[2].cell])
    pbc = np.stack([cases[0].pbc, cases[0].pbc, cases[1].pbc, cases[2].pbc])
    ptr = np.array([0, 1, 1, 2, 3], dtype=np.int64)
    expected = tuple(
        sorted(
            (i + offset, j + offset, x, y, z)
            for offset, case in enumerate(cases)
            for i, j, x, y, z in case.keys
        )
    )
    _assert_keys(
        neighbor_list("PS", positions, cell, pbc, 2.5, ptr, precision="robust"),
        expected,
    )


def test_archive_detects_common_identity_mutations() -> None:
    full = next(case.keys for case in CASES if case.id == "PIMG-006-original-float64")

    def arrays(keys: tuple[tuple[int, ...], ...]) -> tuple[np.ndarray, np.ndarray]:
        result = np.asarray(keys, dtype=np.int64).reshape(-1, 5)
        return result[:, :2], result[:, 2:].astype(np.int32)

    _assert_keys(arrays(full), full)
    nearest_by_pair: dict[tuple[int, int], tuple[int, ...]] = {}
    for key in full:
        i, j, x, y, z = key
        displacement = np.array([0.75 * (j - i) + x, y, z])
        existing = nearest_by_pair.get((i, j))
        if existing is None:
            nearest_by_pair[(i, j)] = key
        else:
            _, _, ex, ey, ez = existing
            if displacement @ displacement < (0.75 * (j - i) + ex) ** 2 + ey**2 + ez**2:
                nearest_by_pair[(i, j)] = key
    mutations = [
        tuple((i, j, -x, -y, -z) for i, j, x, y, z in full),  # sign
        tuple(k for k in full if max(map(abs, k[2:])) <= 1),  # fixed shell
        tuple(k for k in full if k[0] != k[1]),  # drop all self images
        tuple(nearest_by_pair.values()),  # collapse to one image per atom pair
        tuple(k for k in full if k[2:] == (0, 0, 0)),  # cutoff clamp
        full[:-1],  # missing edge
    ]
    for mutated in mutations:
        with pytest.raises(AssertionError):
            _assert_keys(arrays(mutated), full)
    with pytest.raises(AssertionError, match="duplicate"):
        _assert_keys(arrays(full + (full[0],)), full)
    large = next(case for case in CASES if case.id == "PIMG-001-cubic-float64")
    clamped = next(case for case in CASES if case.id == "PIMG-007-r1-float64")
    with pytest.raises(AssertionError):
        _assert_keys(arrays(clamped.keys), large.keys)  # clamp radius to cell edge
    below = next(case for case in CASES if case.id == "PIMG-007-two-below-float64")
    equal = next(case for case in CASES if case.id == "PIMG-007-two-equal-float64")
    above = next(case for case in CASES if case.id == "PIMG-007-two-above-float64")
    assert below.keys == equal.keys
    with pytest.raises(AssertionError):
        _assert_keys(arrays(above.keys), equal.keys)  # <= instead of strict <


def test_generator_reproduces_frozen_records_without_writing() -> None:
    generated = json.loads(
        json.dumps(
            [*_bravais(), *_pimg(), *_material_cases(_existing_material_records())]
        )
    )
    archived = [case.metadata for case in CASES]
    assert len(generated) == len(archived)
    for fresh, original in zip(generated, archived, strict=True):
        # Recorded generation environment is evidence, not a demand that every
        # supported Python runtime report that same interpreter version.
        assert original["oracle"]["python"] and original["oracle"]["numpy"]
        fresh["oracle"]["python"] = original["oracle"]["python"]
        fresh["oracle"]["numpy"] = original["oracle"]["numpy"]
        assert fresh == original, original["id"]


def test_raw_material_loader_preserves_source_and_exact_values() -> None:
    from tests.support.frozen_fixtures import decode_case

    source = {
        "id": "loader-example",
        "seed_bravais_type": "cP",
        "provenance": {
            "source": "test",
            "source_id": "example",
            "license": "test-only",
        },
        "positions_hex": [[(0.0).hex(), (-0.0).hex(), (0.0).hex()]],
        "cell_hex": [
            [(1.0).hex(), (0.0).hex(), (0.0).hex()],
            [(0.0).hex(), (1.0).hex(), (0.0).hex()],
            [(0.0).hex(), (0.0).hex(), (1.0).hex()],
        ],
        "pbc": [True, True, True],
        "cutoff_hex": (1.5).hex(),
    }
    cases = [decode_case(record) for record in _material_cases([source])]
    assert {case.metadata["cast_dtype"] for case in cases} == {"float32", "float64"}
    for case in cases:
        assert case.metadata["provenance"]["source_id"] == "example"
        assert np.signbit(case.positions[0, 1])
        _assert_keys(
            exact_neighbor_list(case.positions, case.cell, case.pbc, case.cutoff),
            case.keys,
        )
    invalid = dict(source)
    invalid["provenance"] = {"source": "test"}
    with pytest.raises(ValueError, match="license"):
        list(_material_cases([invalid]))


def test_licensed_material_provenance_and_real_source_slots() -> None:
    materials = [
        case for case in CASES if case.metadata["provenance"]["family"] == "material"
    ]
    assert len(materials) == 16
    assert {case.metadata["provenance"]["kind"] for case in materials} == {
        "crystal",
        "slab-cutout",
        "wire-cutout",
        "molecular-fragment",
    }
    for case in materials:
        info = case.metadata["provenance"]
        assert (
            info["license"] == "MIT"
            and info["license_url"]
            and info["copyright_notice"]
        )
        assert (
            info["source"]
            and info["source_id"]
            and info["source_url"]
            and info["revision"]
        )
        if info["kind"] == "molecular-fragment":
            # The array is the original source structure's full composition;
            # source_atom_slots selects the two atoms in the unwrapped fragment.
            assert len(info["atomic_numbers"]) == 8
            slots = info["transformation"]["source_atom_slots"]
            assert len(slots) == len(case.positions) == 2
            assert all(0 <= slot < len(info["atomic_numbers"]) for slot in slots)
            assert not case.pbc.any()


def test_real_molecular_fragment_batch() -> None:
    molecules = [
        case
        for case in CASES
        if case.metadata["provenance"]["family"] == "material"
        and case.metadata["provenance"]["kind"] == "molecular-fragment"
        and case.metadata["cast_dtype"] == "float64"
    ]
    assert len(molecules) == 2
    positions = np.concatenate([case.positions for case in molecules])
    cells = np.stack([case.cell for case in molecules])
    pbc = np.stack([case.pbc for case in molecules])
    ptr = np.array([0, len(molecules[0].positions), len(positions)], dtype=np.int64)
    cutoff = max(case.cutoff for case in molecules)
    expected = []
    for offset, case in zip(ptr[:-1], molecules, strict=True):
        source = exact_neighbor_list(case.positions, case.cell, case.pbc, cutoff)
        rows = _keys(source)
        assert rows
        expected.extend(
            (i + int(offset), j + int(offset), x, y, z) for i, j, x, y, z in rows
        )
    for algorithm in ("brute_force", "cell_list"):
        _assert_keys(
            neighbor_list(
                "PS",
                positions,
                cells,
                pbc,
                cutoff,
                ptr,
                precision="robust",
                algorithm=algorithm,
            ),
            tuple(sorted(expected)),
        )
