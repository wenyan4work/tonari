from __future__ import annotations

import ctypes
import gc
import math
from fractions import Fraction

import numpy as np
import pytest

from tonari import InputError, SearchBudget, neighbor_list, to_device


def _edge_keys(result) -> list[tuple[int, int, int, int, int, int]]:
    return [
        (
            int(result.structure[i]),
            int(result.source[i]),
            int(result.target[i]),
            int(result.shifts[i, 0]),
            int(result.shifts[i, 1]),
            int(result.shifts[i, 2]),
        )
        for i in range(len(result))
    ]


def test_tc_s8_large_grid_coord_no_false_negatives():
    """Regression #1: INT8 Tensor Core cell-list must not drop edges across 2^k grid boundaries."""
    rng = np.random.default_rng(0)
    pts = np.zeros((2000, 3), dtype=np.float32)
    pts[0] = [45283.703125, 0.0, 0.0]
    pts[1] = [45283.875, 0.0, 0.0]
    pts[2:] = np.array([45283.7, 0.0, 0.0], dtype=np.float32) + rng.uniform(
        0.0, 0.1, (1998, 3)
    ).astype(np.float32)
    cutoff = 0.1718842

    ref = neighbor_list(
        pts, cutoff, algorithm="cell_list", tensor_core=False, ordering="lexicographic"
    )
    tc = neighbor_list(
        pts, cutoff, algorithm="cell_list", tensor_core=True, ordering="lexicographic"
    )
    assert len(tc) == len(ref)
    assert np.array_equal(tc.source, ref.source)
    assert np.array_equal(tc.target, ref.target)
    pairs = set(zip(tc.source.tolist(), tc.target.tolist(), strict=True))
    assert (0, 1) in pairs
    assert (1, 0) in pairs


@pytest.mark.parametrize("algorithm", ["auto", "cell_list", "brute_force"])
@pytest.mark.parametrize("tensor_core", [False, True])
@pytest.mark.parametrize("resident", [False, True])
def test_fp64_cancellation_vector_distance_within_16_eps(
    algorithm: str, tensor_core: bool, resident: bool
):
    """Regression #4: FP64 displacement and distance stay within 16 * eps under cancellation."""
    pos = np.array([[-1.0 - 2.0**-52, 0.0, 0.0], [126.0, 0.0, 0.0]], dtype=np.float64)
    cell = np.diag([126.0, 10.0, 10.0])
    inp = to_device(pos) if resident else pos
    res = neighbor_list(
        inp,
        2.0,
        cell=cell,
        pbc=[1, 0, 0],
        vectors=True,
        distances=True,
        algorithm=algorithm,
        tensor_core=tensor_core,
        ordering="lexicographic",
    )
    if resident:
        res = res.to_host()
    assert len(res) == 2
    eps = float(np.finfo(np.float64).eps)
    tiny = float(np.finfo(np.float64).smallest_subnormal)
    for row in range(len(res)):
        s, t = int(res.source[row]), int(res.target[row])
        sh = [int(v) for v in res.shifts[row]]
        exact_vec = []
        for axis in range(3):
            comp = Fraction.from_float(float(pos[t, axis])) - Fraction.from_float(
                float(pos[s, axis])
            )
            for la in range(3):
                if sh[la]:
                    comp += sh[la] * Fraction.from_float(float(cell[la, axis]))
            exact_vec.append(float(comp))
            tol = 16.0 * (abs(exact_vec[axis]) * eps + tiny)
            assert abs(float(res.vectors[row, axis]) - exact_vec[axis]) <= tol
        expected_dist = math.hypot(*exact_vec)
        assert abs(float(res.distances[row]) - expected_dist) <= 16.0 * (
            expected_dist * eps + tiny
        )


@pytest.mark.parametrize("resident", [False, True])
def test_empty_structure_rejects_dependent_active_cell(resident: bool):
    """Regression #10: linearly dependent active cell rows raise InputError even for N=0."""
    singular = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    empty = np.zeros((0, 3), dtype=np.float64)
    inp = to_device(empty) if resident else empty
    with pytest.raises(InputError, match="linearly independent"):
        neighbor_list(inp, 1.0, cell=singular, pbc=[1, 1, 1])

    # Inside a multi-structure batch where structure 1 has 0 atoms and a singular cell.
    pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    cells = np.stack([np.eye(3), singular], axis=0)
    pbcs = np.array([[1, 1, 1], [1, 1, 0]], dtype=np.uint8)
    inp_b = to_device(pts) if resident else pts
    with pytest.raises(InputError, match="linearly independent"):
        neighbor_list(inp_b, 1.0, cell=cells, pbc=pbcs, batch_ptr=[0, 2, 2])

    # Inactive dependent row is ignored and succeeds.
    res = neighbor_list(inp, 1.0, cell=singular, pbc=[1, 0, 1])
    if resident:
        res = res.to_host()
    assert len(res) == 0


def test_python_api_validation_regressions():
    """Regressions #8 & #11: cutoff overflow, exact integrals > 2^53, CAI mask/strides, flags, SearchBudget."""
    pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)

    # Cutoff overflow raises InputError (ValueError), not OverflowError.
    with pytest.raises(InputError):
        neighbor_list(pts, 2**1024)

    # Exact integral promotion above 2^53 (float64) and 2^24 (float32 cell).
    exact_i64 = np.array([[0, 0, 0], [1 << 60, 0, 0]], dtype=np.int64)
    assert len(neighbor_list(exact_i64, 1.0)) == 0
    exact_u64 = np.array([[0, 0, 0], [1 << 63, 0, 0]], dtype=np.uint64)
    assert len(neighbor_list(exact_u64, 1.0)) == 0
    exact_min_i64 = np.array([[0, 0, 0], [-(1 << 63), 0, 0]], dtype=np.int64)
    assert len(neighbor_list(exact_min_i64, 1.0)) == 0
    for bad in (
        np.array([[0, 0, 0], [(1 << 53) + 1, 0, 0]], dtype=np.int64),
        np.array([[0, 0, 0], [(1 << 63) - 1, 0, 0]], dtype=np.int64),
        np.array([[0, 0, 0], [(1 << 64) - 1, 0, 0]], dtype=np.uint64),
    ):
        with pytest.raises(InputError, match="exact"):
            neighbor_list(bad, 1.0)

    pts32 = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float32)
    cell_i64_ok = np.diag([1 << 30, 1 << 30, 1 << 30]).astype(np.int64)
    assert len(neighbor_list(pts32, 0.5, cell=cell_i64_ok, pbc=[1, 1, 1])) == 2
    cell_i64_bad = np.diag([(1 << 24) + 1, 1, 1]).astype(np.int64)
    with pytest.raises(InputError, match="exact"):
        neighbor_list(pts32, 0.5, cell=cell_i64_bad, pbc=[1, 1, 1])

    # Non-bool flags must raise InputError.
    for kw in (
        {"half_list": None},
        {"include_self": 1},
        {"vectors": 1},
        {"distances": None},
    ):
        with pytest.raises(InputError, match="boolean"):
            neighbor_list(pts, 0.5, **kw)

    # NaN / Inf positions rejected on both host and device.
    bad_pts = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(InputError, match="finite"):
        neighbor_list(bad_pts, 0.5)
    with pytest.raises(InputError, match="finite"):
        neighbor_list(to_device(bad_pts), 0.5)

    # SearchBudget supports up to UINT64_MAX and rejects negative/bool/overflow.
    max_budget = SearchBudget(edges=(1 << 64) - 1)
    assert max_budget.edges == (1 << 64) - 1
    assert len(neighbor_list(pts, 0.5, budget=max_budget)) == 2
    for bad_edges in (-1, 1 << 64, True):
        with pytest.raises(InputError):
            SearchBudget(edges=bad_edges)

    # __cuda_array_interface__ mask and non-contiguous strides rejected.
    d_pos = to_device(pts)

    class _CustomCAI:
        def __init__(self, iface: dict):
            self.__cuda_array_interface__ = iface

    masked = dict(d_pos.__cuda_array_interface__)
    masked["mask"] = d_pos
    with pytest.raises(InputError, match="masked"):
        neighbor_list(_CustomCAI(masked), 0.5)

    strided = dict(d_pos.__cuda_array_interface__)
    strided["strides"] = (32, 8)
    with pytest.raises(InputError, match="C-contiguous"):
        neighbor_list(_CustomCAI(strided), 0.5)

    # CAI stream values None, 1 (legacy), 2 (per-thread) and device inference (device=None).
    for stream_val in (None, 1, 2):
        iface = dict(d_pos.__cuda_array_interface__)
        iface["stream"] = stream_val
        r = neighbor_list(_CustomCAI(iface), 0.5, ordering="lexicographic").to_host()
        assert len(r) == 2


def test_python_device_result_survives_destroyed_stream():
    """Regression #7: Python GPU-resident outputs survive destruction of caller's CUDA stream."""
    cudart = ctypes.CDLL("libcudart.so")
    stream = ctypes.c_void_p()
    assert cudart.cudaStreamCreate(ctypes.byref(stream)) == 0
    pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float32)
    d_pos = to_device(pts)

    class _StreamCAI:
        def __init__(self, base, stream_handle: int):
            iface = dict(base.__cuda_array_interface__)
            iface["stream"] = stream_handle
            self.__cuda_array_interface__ = iface

    res = neighbor_list(
        _StreamCAI(d_pos, int(stream.value)),
        0.5,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    # Destroy the caller stream BEFORE calling to_host() and freeing res!
    assert cudart.cudaStreamDestroy(stream) == 0
    host = res.to_host()
    assert len(host) == 2
    assert np.allclose(host.distances, [0.25, 0.25])
    del res
    gc.collect()


@pytest.mark.parametrize("ordering", ["source", "lexicographic"])
@pytest.mark.parametrize("resident", [False, True])
def test_gpu_only_ordering_multi_structure_batch(ordering: str, resident: bool):
    """Regression #5a: multi-structure batch ordering runs strictly on GPU in both modes."""
    p0 = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0]], dtype=np.float64)
    p1 = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=np.float64)
    pts = np.concatenate([p0, p1], axis=0)
    cells = np.stack([np.eye(3), np.eye(3)], axis=0)
    pbcs = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.uint8)
    inp = to_device(pts) if resident else pts
    res = neighbor_list(
        inp,
        0.4,
        cell=cells,
        pbc=pbcs,
        batch_ptr=[0, 3, 5],
        vectors=True,
        distances=True,
        ordering=ordering,
    )
    if resident:
        res = res.to_host()
    keys = _edge_keys(res)
    assert len(keys) == 6
    if ordering == "lexicographic":
        assert keys == sorted(keys)
    else:
        src_keys = [(k[0], k[1]) for k in keys]
        assert src_keys == sorted(src_keys)


@pytest.mark.parametrize("algorithm", ["cell_list", "brute_force"])
@pytest.mark.parametrize("tensor_core", [False, True])
def test_gpu_general_device_only_tiling(algorithm: str, tensor_core: bool):
    """Regression #5b: gpu_general fallback path executes tiling strictly on GPU."""
    # Extreme exponent (> 2^38) routes cleanly into gpu_general.
    scale = 2.0**50
    pts = np.array(
        [[0.0, 0.0, 0.0], [0.25 * scale, 0.0, 0.0], [0.75 * scale, 0.0, 0.0]],
        dtype=np.float64,
    )
    res = neighbor_list(
        pts,
        0.5 * scale,
        algorithm=algorithm,
        tensor_core=tensor_core,
        vectors=True,
        distances=True,
        ordering="lexicographic",
    )
    assert _edge_keys(res) == [
        (0, 0, 1, 0, 0, 0),
        (0, 1, 0, 0, 0, 0),
    ]


def test_single_source_ambig_buffer_growth():
    """Regression #9: single source overflowing initial ambig_cap grows buffer instead of throwing."""
    # Place atom 0 at origin and 18000 atoms at exact distance ~cutoff in a large sparse box
    # so initial out_cap/ambig_cap (~16384) overflows for n == 1 and must grow cleanly.
    n_shell = 18000
    pts = np.zeros((n_shell + 2, 3), dtype=np.float64)
    cutoff = 1.0
    # Slightly below cutoff within the FP32 screen ambiguity band so pairs go to ambig buffer.
    r_in = math.nextafter(cutoff, 0.0)
    angles = np.linspace(0.0, 2.0 * math.pi, n_shell, endpoint=False)
    pts[1 : n_shell + 1, 0] = r_in * np.cos(angles)
    pts[1 : n_shell + 1, 1] = r_in * np.sin(angles)
    # Far-away atom stretches domain_vol so estimate_output_capacity stays small (~16384).
    pts[-1] = [1000.0, 1000.0, 1000.0]

    res = neighbor_list(
        pts,
        cutoff,
        algorithm="cell_list",
        half_list=True,
        budget=SearchBudget(edges=1 << 28),
    )
    # Every shell atom is strictly inside cutoff from atom 0.
    src0_targets = res.target[res.source == 0]
    assert len(src0_targets) == n_shell
