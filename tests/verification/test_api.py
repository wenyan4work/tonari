from __future__ import annotations

import numpy as np
import pytest

from tests.support.frozen_fixtures import read_archive
from tonari import (
    DeviceArray,
    InputError,
    SearchBudget,
    SearchError,
    neighbor_list,
    to_device,
)

FROZEN = [
    case
    for case in read_archive()
    if case.id.startswith(("PIMG-005", "PIMG-006-translated", "PIMG-007-two"))
]


@pytest.mark.parametrize("algorithm", ["brute_force", "cell_list"])
@pytest.mark.parametrize("tensor_core", [False, True])
@pytest.mark.parametrize("case", FROZEN, ids=lambda case: case.id)
def test_frozen_atom_image_keys(case, algorithm, tensor_core):
    result = neighbor_list(
        case.positions,
        case.cutoff,
        cell=case.cell,
        pbc=case.pbc,
        algorithm=algorithm,
        tensor_core=tensor_core,
        ordering="lexicographic",
    )
    rows = list(
        zip(
            result.structure,
            result.source,
            result.target,
            *result.shifts.T,
            strict=True,
        )
    )
    assert len(rows) == len(set(rows))
    assert rows == [(0, *key) for key in case.keys]
    assert result.shifts.dtype == np.int32
    assert (
        result.structure.dtype == result.source.dtype == result.target.dtype == np.int64
    )
    assert result.vectors is result.distances is None
    assert result.diagnostics.candidates >= len(result)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("resident", [False, True])
def test_batch_empty_structure_and_output_geometry(dtype, resident):
    backing = np.array([0, 0.25, 5, 5.5], dtype=dtype)
    positions = np.zeros((4, 6), dtype=dtype)
    positions[:, 0] = backing
    pos_input = (
        to_device(positions[:, ::2], device=0) if resident else positions[:, ::2]
    )
    cells = np.stack(
        [
            np.eye(3, dtype=dtype),
            np.zeros((3, 3), dtype=dtype),
            np.eye(3, dtype=dtype),
        ]
    )
    raw = neighbor_list(
        pos_input,
        0.75,
        cell=cells,
        pbc=[[0, 0, 0], [1, 1, 1], [0, 0, 0]],
        batch_ptr=[0, 2, 2, 4],
        half_list=True,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert raw.is_device == resident
    result = raw.to_host()
    np.testing.assert_array_equal(result.structure, [0, 2])
    np.testing.assert_array_equal(result.source, [0, 2])
    np.testing.assert_array_equal(result.target, [1, 3])
    np.testing.assert_array_equal(result.shifts, np.zeros((2, 3), dtype=np.int32))
    np.testing.assert_array_equal(result.vectors, [[0.25, 0, 0], [0.5, 0, 0]])
    np.testing.assert_array_equal(result.distances, [0.25, 0.5])
    assert result.vectors.dtype == result.distances.dtype == dtype


@pytest.mark.parametrize("dtype", [">f4", ">f8"])
def test_inputs_are_normalized_for_native_alignment_and_byte_order(dtype):
    points = np.ndarray((2, 3), dtype=dtype, buffer=bytearray(49), offset=1)
    points[:] = [[0, 0, 0], [0.25, 0, 0]]
    result = neighbor_list(points, 0.5, distances=True)
    np.testing.assert_array_equal(result.distances, [0.25, 0.25])
    assert result.distances.dtype == np.dtype(dtype).newbyteorder("=")


@pytest.mark.parametrize("resident", [False, True])
def test_empty_batch_and_requested_empty_outputs(resident):
    empty_pos = np.empty((0, 3), dtype=np.float64)
    pos_input = to_device(empty_pos, device=0) if resident else empty_pos
    raw = neighbor_list(pos_input, 1.0, batch_ptr=[0], vectors=True, distances=True)
    assert raw.is_device == resident
    result = raw.to_host()
    assert len(result) == 0
    assert result.shifts.shape == result.vectors.shape == (0, 3)
    assert result.distances.shape == (0,)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_ptr": [0, 3]}, "end at N_total"),
        ({"batch_ptr": np.array([0, 2**63], dtype=np.uint64)}, "int64 range"),
        ({"pbc": [True, False, False]}, "requires a cell"),
        ({"pbc": [256, 0, 0]}, "zero or one"),
        ({"algorithm": "bogus"}, "algorithm"),
        ({"algorithm": "experimental_tensor_core"}, "algorithm"),
        ({"tensor_core": "yes"}, "tensor_core"),
        ({"ordering": "bogus"}, "ordering"),
        ({"device": -1}, "nonnegative CUDA device"),
    ],
)
def test_invalid_arguments(kwargs, message):
    with pytest.raises(InputError, match=message):
        neighbor_list([[0, 0, 0]], 1.0, **kwargs)


def test_precision_mismatch_is_rejected():
    p32 = np.zeros((2, 3), dtype=np.float32)
    p64 = np.zeros((2, 3), dtype=np.float64)
    c32 = np.eye(3, dtype=np.float32)
    c64 = np.eye(3, dtype=np.float64)
    with pytest.raises(InputError, match="cell dtype"):
        neighbor_list(p32, 1.0, cell=c64, pbc=[True, True, True])
    with pytest.raises(InputError, match="cell dtype"):
        neighbor_list(p64, 1.0, cell=c32, pbc=[True, True, True])
    with pytest.raises(InputError, match="cell dtype"):
        neighbor_list(
            p32, 1.0, cell=np.eye(3, dtype=np.float16), pbc=[True, True, True]
        )
    with pytest.raises(InputError, match="exact float32 precision"):
        neighbor_list(
            p32, 1.0, cell=np.diag([(1 << 24) + 1, 1, 1]), pbc=[True, True, True]
        )
    with pytest.raises(InputError, match="exact float64 precision"):
        neighbor_list(np.array([[0, 0, 0], [(1 << 53) + 1, 0, 0]], dtype=np.int64), 1.0)
    with pytest.raises(InputError, match="real scalar"):
        neighbor_list(p64, True)  # type: ignore[arg-type]
    # Exact small integral cells still convert cleanly to float32.
    result = neighbor_list(
        p32, 0.5, cell=np.eye(3, dtype=np.int32), pbc=[True, False, False]
    )
    assert len(result) == 2


def test_device_array_validation():
    d_pos = to_device(np.zeros((2, 3), dtype=np.float32), device=0)
    assert isinstance(d_pos, DeviceArray)
    with pytest.raises(InputError, match="not requested device"):
        neighbor_list(d_pos, 1.0, device=1)
    with pytest.raises(InputError, match="float32, float64, int64, or int32"):
        to_device(np.zeros((2, 3), dtype=np.float16), device=0)


def test_resource_error_and_retry():
    points = [[0, 0, 0], [0, 0, 0]]
    with pytest.raises(SearchError, match="output edges"):
        neighbor_list(points, 0.5, budget=SearchBudget(edges=1))
    assert len(neighbor_list(points, 0.5)) == 2
