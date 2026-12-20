"""CPU and CUDA neighbor search for Cartesian coordinates."""

from __future__ import annotations

import numbers
import operator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._native import Diagnostics, InputError, SearchBudget, SearchError, cuda_enabled

__all__ = [
    "Diagnostics",
    "InputError",
    "NeighborList",
    "SearchBudget",
    "SearchError",
    "cuda_enabled",
    "neighbor_list",
]

_ALGORITHMS = _native.Algorithm.__members__
_ORDERINGS = _native.Ordering.__members__
_DEFAULT_BUDGET = SearchBudget()


@dataclass(frozen=True, slots=True)
class NeighborList:
    """Aligned per-edge arrays in original structure, atom, and image identities."""

    structure: NDArray[np.int64]
    source: NDArray[np.int64]
    target: NDArray[np.int64]
    shifts: NDArray[np.int32]
    vectors: NDArray[np.float32] | NDArray[np.float64] | None
    distances: NDArray[np.float32] | NDArray[np.float64] | None
    diagnostics: Diagnostics

    def __len__(self) -> int:
        return len(self.source)


def _host_array(array: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    return np.require(array, dtype=dtype, requirements=["C", "A"])


def _require_exact_integral(array: np.ndarray, target: np.dtype, name: str) -> None:
    limit = (1 << 24) if target == np.dtype(np.float32) else (1 << 53)
    if array.dtype.kind == "u":
        if np.any(array > limit):
            raise InputError(f"integral {name} values exceed exact {target} precision")
    elif np.any((array < -limit) | (array > limit)):
        raise InputError(f"integral {name} values exceed exact {target} precision")


def neighbor_list(
    positions: ArrayLike,
    cutoff: float,
    *,
    cell: ArrayLike | None = None,
    pbc: ArrayLike | None = None,
    batch_ptr: ArrayLike | None = None,
    backend: Literal["cpu", "cuda"] = "cpu",
    device: int | None = None,
    threads: int | None = None,
    algorithm: Literal[
        "auto", "brute_force", "cell_list", "experimental_tensor_core"
    ] = "auto",
    ordering: Literal["unspecified", "source", "lexicographic"] = "unspecified",
    half_list: bool = False,
    include_self: bool = False,
    vectors: bool = False,
    distances: bool = False,
    budget: SearchBudget = _DEFAULT_BUDGET,
) -> NeighborList:
    """Find every atom image strictly inside the binary64 cutoff.

    Supply an (N, 3) array of Cartesian positions. Float32 selects FP32 mode
    (FP32 inputs and FP32-accurate neighbor results) and float64 selects FP64
    mode (FP64 inputs and FP64-accurate neighbor results); internal arithmetic
    may use arbitrary precision or emulation while preserving exact ``<``
    membership on the represented inputs. Integral positions promote to
    float64 when exactly representable. For one structure, cell and pbc have
    shapes (3, 3) and (3,). For a batch, pass B+1 atom offsets and metadata
    with a leading dimension B. Floating cell arrays must match the positions
    dtype; integral cells must be exactly representable in that dtype.
    Periodicity defaults to off.

    Both backends take host inputs and return owned NumPy arrays. The CUDA
    backend uses the default stream on the selected device, zero by default.
    Keep inputs stable until the call returns. CPU uses one thread by default.

    Shifts translate target atoms in the original basis. A half list keeps
    the lexicographically smaller directed key. Include_self controls only
    the zero-shift self edge. Requested vectors and distances use the
    positions dtype.
    """
    if isinstance(cutoff, bool) or not isinstance(cutoff, numbers.Real):
        raise InputError("cutoff must be a real scalar")
    cutoff_value = float(cutoff)

    points = np.asarray(positions)
    if points.ndim != 2 or points.shape[1] != 3:
        raise InputError("positions must have shape (N, 3)")
    if points.dtype.kind in "iu":
        dtype = np.dtype(np.float64)
        _require_exact_integral(points, dtype, "positions")
    elif points.dtype.type in (np.float32, np.float64):
        dtype = np.dtype(points.dtype.type)
    else:
        raise InputError("positions must be float32, float64, or integral")

    metadata_shape: tuple[int, ...] = ()
    if batch_ptr is None:
        offsets = np.array([0, len(points)], dtype=np.int64)
    else:
        offsets = np.asarray(batch_ptr)
        if offsets.ndim != 1 or not offsets.size or offsets.dtype.kind not in "iu":
            raise InputError("batch_ptr must be a nonempty vector of integers")
        if offsets.dtype.kind == "u" and np.any(offsets > np.iinfo(np.int64).max):
            raise InputError("batch_ptr value exceeds int64 range")
        metadata_shape = (len(offsets) - 1,)

    flags = np.zeros((*metadata_shape, 3), dtype=np.uint8)
    if pbc is not None:
        supplied = np.asarray(pbc)
        if supplied.shape != flags.shape or supplied.dtype.kind not in "biu":
            raise InputError("pbc must have one boolean triple per structure")
        if np.any((supplied != 0) & (supplied != 1)):
            raise InputError("pbc flags must be zero or one")
        flags = _host_array(supplied, np.uint8)
    if cell is None:
        if flags.any():
            raise InputError("periodic search requires a cell")
        cells = np.zeros((*metadata_shape, 3, 3), dtype=dtype)
    else:
        cells = np.asarray(cell)
        if cells.shape != (*metadata_shape, 3, 3) or cells.dtype.kind not in "fiu":
            raise InputError("cell must have one real 3-by-3 matrix per structure")
        if cells.dtype.kind == "f":
            if cells.dtype.newbyteorder("=") != dtype:
                raise InputError(
                    f"cell dtype {cells.dtype} must match positions dtype {dtype}"
                )
        else:
            _require_exact_integral(cells, dtype, "cell")

    if backend == "cpu":
        if device is not None:
            raise InputError("device is only supported by the CUDA backend")
        cpu_threads = 1 if threads is None else operator.index(threads)
        cuda_device = -1
    elif backend == "cuda":
        if threads is not None:
            raise InputError("threads is only supported by the CPU backend")
        cpu_threads = 1
        cuda_device = 0 if device is None else operator.index(device)
        if cuda_device < 0 or cuda_device > np.iinfo(np.intc).max:
            raise InputError("device must be a nonnegative CUDA device index")
    else:
        raise InputError("backend must be 'cpu' or 'cuda'")

    if algorithm not in _ALGORITHMS:
        raise InputError(
            "algorithm must be 'auto', 'brute_force', 'cell_list', "
            "or 'experimental_tensor_core'"
        )
    if ordering not in _ORDERINGS:
        raise InputError("ordering must be 'unspecified', 'source', or 'lexicographic'")
    return NeighborList(
        *_native.search(
            _host_array(points, dtype),
            _host_array(offsets, np.int64),
            _host_array(cells, dtype),
            flags,
            cutoff_value,
            _ALGORITHMS[algorithm],
            half_list,
            include_self,
            vectors,
            distances,
            _ORDERINGS[ordering],
            budget,
            cpu_threads,
            cuda_device,
        )
    )
