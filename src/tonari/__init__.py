"""Pure-CUDA exact neighbor search for Cartesian coordinates."""

from __future__ import annotations

import numbers
import operator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._native import DeviceArray, Diagnostics, InputError, SearchBudget, SearchError

__all__ = [
    "DeviceArray",
    "Diagnostics",
    "InputError",
    "NeighborList",
    "SearchBudget",
    "SearchError",
    "neighbor_list",
    "to_device",
]

_ALGORITHMS = _native.Algorithm.__members__
_ORDERINGS = _native.Ordering.__members__
_DEFAULT_BUDGET = SearchBudget()


@dataclass(frozen=True, slots=True)
class NeighborList:
    """Aligned per-edge arrays in original structure, atom, and image identities.

    In non-resident (host I/O) mode, fields are NumPy arrays. In GPU-resident
    mode, fields are CUDA ``DeviceArray`` objects on the execution device; call
    ``to_host()`` to transfer them to host NumPy arrays.
    """

    structure: NDArray[np.int64] | Any
    source: NDArray[np.int64] | Any
    target: NDArray[np.int64] | Any
    shifts: NDArray[np.int32] | Any
    vectors: NDArray[np.float32] | NDArray[np.float64] | Any | None
    distances: NDArray[np.float32] | NDArray[np.float64] | Any | None
    diagnostics: Diagnostics

    def __len__(self) -> int:
        return len(self.source)

    @property
    def is_device(self) -> bool:
        return isinstance(self.source, DeviceArray)

    def to_host(self) -> NeighborList:
        """Return a host-resident NeighborList (copies from GPU if device-resident)."""
        if not self.is_device:
            return self
        dev_arrays = [self.structure, self.source, self.target, self.shifts]
        if self.vectors is not None:
            dev_arrays.append(self.vectors)
        if self.distances is not None:
            dev_arrays.append(self.distances)
        host_arrays = _native.download_device_arrays(dev_arrays)
        idx = 4
        vectors = None
        if self.vectors is not None:
            vectors = host_arrays[idx]
            idx += 1
        distances = None
        if self.distances is not None:
            distances = host_arrays[idx]
        return NeighborList(
            structure=host_arrays[0],
            source=host_arrays[1],
            target=host_arrays[2],
            shifts=host_arrays[3],
            vectors=vectors,
            distances=distances,
            diagnostics=self.diagnostics,
        )


def _host_array(array: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    return np.require(array, dtype=dtype, requirements=["C", "A"])


def _require_exact_integral(array: np.ndarray, target: np.dtype, name: str) -> None:
    if array.size == 0:
        return
    if target == np.dtype(np.float64):
        if array.dtype == np.dtype(np.int64):
            max_exact = (1 << 63) - 1024
            if np.any(array > max_exact) or np.any(
                array.astype(np.float64).astype(np.int64) != array
            ):
                raise InputError(
                    f"integral {name} values exceed exact {target} precision"
                )
        elif array.dtype == np.dtype(np.uint64):
            max_exact = (1 << 64) - 2048
            if np.any(array > max_exact) or np.any(
                array.astype(np.float64).astype(np.uint64) != array
            ):
                raise InputError(
                    f"integral {name} values exceed exact {target} precision"
                )
        return
    if target == np.dtype(np.float32):
        max_exact_by_dtype = {
            np.dtype(np.int64): (1 << 63) - (1 << 39),
            np.dtype(np.uint64): (1 << 64) - (1 << 40),
            np.dtype(np.int32): (1 << 31) - 128,
            np.dtype(np.uint32): (1 << 32) - 256,
        }
        max_exact = max_exact_by_dtype.get(array.dtype)
        if max_exact is not None and (
            np.any(array > max_exact)
            or np.any(array.astype(np.float32).astype(array.dtype) != array)
        ):
            raise InputError(f"integral {name} values exceed exact {target} precision")


def to_device(array: ArrayLike, *, device: int = 0) -> DeviceArray:
    """Copy a host array (float32, float64, int64, or int32) onto a CUDA device."""
    cuda_device = operator.index(device)
    if cuda_device < 0 or cuda_device > np.iinfo(np.intc).max:
        raise InputError("device must be a nonnegative CUDA device index")
    host = np.asarray(array)
    if host.dtype.type not in (np.float32, np.float64, np.int64, np.int32):
        raise InputError("to_device supports float32, float64, int64, or int32 arrays")
    native_dtype = np.dtype(host.dtype.type)
    return _native.to_device(_host_array(host, native_dtype), cuda_device)


def _parse_cuda_positions(positions: Any) -> tuple[int, int, np.dtype, int]:
    """Validate a CUDA device position array via __cuda_array_interface__."""
    iface = positions.__cuda_array_interface__
    if iface.get("mask") is not None:
        raise InputError("masked CUDA arrays are not supported")
    shape = tuple(int(dim) for dim in iface["shape"])
    if len(shape) != 2 or shape[1] != 3:
        raise InputError("positions must have shape (N, 3)")
    raw_dtype = np.dtype(iface["typestr"])
    if raw_dtype.type not in (np.float32, np.float64):
        raise InputError("GPU-resident positions must have dtype float32 or float64")
    if raw_dtype.byteorder not in ("=", "|", "<"):
        raise InputError("GPU-resident positions must use native little-endian layout")
    dtype = np.dtype(raw_dtype.type)
    strides = iface.get("strides")
    if strides is not None and shape[0] > 0:
        item = dtype.itemsize
        expected = (3 * item, item)
        if tuple(int(s) for s in strides) != expected and not (
            shape[0] == 1 and int(strides[1]) == item
        ):
            raise InputError("GPU-resident positions must be C-contiguous")
    data = iface["data"]
    ptr = int(data[0])
    if shape[0] > 0 and ptr == 0:
        raise InputError("GPU-resident positions have a null device pointer")
    stream = iface.get("stream")
    stream_ptr = 0 if stream is None else int(stream)
    return ptr, shape[0], dtype, stream_ptr


def neighbor_list(
    positions: ArrayLike | Any,
    cutoff: float,
    *,
    cell: ArrayLike | None = None,
    pbc: ArrayLike | None = None,
    batch_ptr: ArrayLike | None = None,
    device: int | None = None,
    algorithm: Literal["auto", "brute_force", "cell_list"] = "auto",
    tensor_core: bool = False,
    ordering: Literal["unspecified", "source", "lexicographic"] = "unspecified",
    half_list: bool = False,
    include_self: bool = False,
    vectors: bool = False,
    distances: bool = False,
    budget: SearchBudget = _DEFAULT_BUDGET,
) -> NeighborList:
    """Find every atom image strictly inside the binary64 cutoff on CUDA.

    Supply an (N, 3) array of Cartesian positions. Float32 selects FP32 mode
    (FP32 inputs and FP32-accurate neighbor results) and float64 selects FP64
    mode (FP64 inputs and FP64-accurate neighbor results); internal arithmetic
    may use arbitrary precision, emulation, or optional Tensor Core
    acceleration (``tensor_core=True``) while preserving exact ``<`` membership
    on the represented inputs. Integral host positions promote to
    float64 when exactly representable. For one structure, cell and pbc have
    shapes (3, 3) and (3,). For a batch, pass B+1 atom offsets and metadata
    with a leading dimension B. Floating cell arrays must match the positions
    dtype; integral cells must be exactly representable in that dtype.
    Periodicity defaults to off.

    Memory residency modes (all search computation runs strictly on GPU):
    - Non-resident (host I/O) mode: host ``positions`` return host NumPy arrays.
    - GPU-resident mode: pass a ``DeviceArray`` (from ``to_device``) or any
      object implementing ``__cuda_array_interface__``; inputs and returned
      neighbor arrays stay in CUDA device memory with no H2D coordinate or D2H
      result transfers.

    Shifts translate target atoms in the original basis. A half list keeps
    the lexicographically smaller directed key. Include_self controls only
    the zero-shift self edge. Requested vectors and distances use the
    positions dtype.
    """
    if isinstance(cutoff, bool) or not isinstance(cutoff, numbers.Real):
        raise InputError("cutoff must be a real scalar")
    try:
        cutoff_value = float(cutoff)
    except OverflowError as exc:
        raise InputError("cutoff must be a finite positive binary64 scalar") from exc

    is_cuda_input = isinstance(positions, DeviceArray) or hasattr(
        positions, "__cuda_array_interface__"
    )
    if is_cuda_input:
        pos_ptr, num_points, dtype, stream_ptr = _parse_cuda_positions(positions)
        points = None
    else:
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
        pos_ptr = 0
        num_points = len(points)
        stream_ptr = 0

    metadata_shape: tuple[int, ...] = ()
    if batch_ptr is None:
        offsets = np.array([0, num_points], dtype=np.int64)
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

    if isinstance(positions, DeviceArray):
        if device is None:
            cuda_device = positions.device
        else:
            cuda_device = operator.index(device)
            if cuda_device != positions.device:
                raise InputError(
                    f"positions reside on CUDA device {positions.device}, "
                    f"not requested device {cuda_device}"
                )
    elif is_cuda_input and device is None:
        cuda_device = _native.pointer_device(pos_ptr) if num_points > 0 else 0
    else:
        cuda_device = 0 if device is None else operator.index(device)
    if cuda_device < 0 or cuda_device > np.iinfo(np.intc).max:
        raise InputError("device must be a nonnegative CUDA device index")

    if algorithm not in _ALGORITHMS:
        raise InputError("algorithm must be 'auto', 'brute_force', or 'cell_list'")
    for flag_name, flag_val in (
        ("tensor_core", tensor_core),
        ("half_list", half_list),
        ("include_self", include_self),
        ("vectors", vectors),
        ("distances", distances),
    ):
        if not isinstance(flag_val, bool | np.bool_):
            raise InputError(f"{flag_name} must be a boolean")
    use_tensor_core = bool(tensor_core)
    use_half_list = bool(half_list)
    use_include_self = bool(include_self)
    use_vectors = bool(vectors)
    use_distances = bool(distances)
    if ordering not in _ORDERINGS:
        raise InputError("ordering must be 'unspecified', 'source', or 'lexicographic'")

    if is_cuda_input:
        return NeighborList(
            *_native.search_device(
                pos_ptr,
                num_points,
                _host_array(offsets, np.int64),
                _host_array(cells, dtype),
                flags,
                cutoff_value,
                _ALGORITHMS[algorithm],
                use_tensor_core,
                use_half_list,
                use_include_self,
                use_vectors,
                use_distances,
                _ORDERINGS[ordering],
                budget,
                cuda_device,
                stream_ptr,
            )
        )

    if points is None:
        raise InputError("positions must be provided")
    return NeighborList(
        *_native.search(
            _host_array(points, dtype),
            _host_array(offsets, np.int64),
            _host_array(cells, dtype),
            flags,
            cutoff_value,
            _ALGORITHMS[algorithm],
            use_tensor_core,
            use_half_list,
            use_include_self,
            use_vectors,
            use_distances,
            _ORDERINGS[ordering],
            budget,
            cuda_device,
        )
    )
