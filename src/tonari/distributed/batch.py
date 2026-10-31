from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, prod
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, Union, cast

import numpy as np

from tonari._validation import positive_finite_cutoff
from tonari.api import neighbor_list

if TYPE_CHECKING:
    from torch import Tensor

    from ._runtime import Runtime

Array: TypeAlias = Union[np.ndarray, "Tensor"]
Algorithm: TypeAlias = Literal["auto", "brute_force", "cell_list"]
Precision: TypeAlias = Literal["native", "robust"]
_MAX_COST = 1e300


def _saturated_product(*values: float) -> float:
    if any(value == 0 for value in values):
        return 0.0
    result = 1.0
    for value in values:
        if not isfinite(value) or value > _MAX_COST / result:
            return _MAX_COST
        result *= value
        if result == 0:
            return 0.0
    return result


def _arrays(
    positions: Array,
    cell: Array,
    pbc: Array,
    batch_ptr: Array,
    structure_ids: Array | None,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a complete batch without importing Torch for NumPy callers."""
    numpy = isinstance(positions, np.ndarray)
    values = (positions, cell, pbc, batch_ptr)
    if numpy:
        if any(not isinstance(value, np.ndarray) for value in values):
            raise TypeError("all batch inputs must be NumPy arrays")
        if structure_ids is not None and not isinstance(structure_ids, np.ndarray):
            raise TypeError("structure_ids must be a NumPy array")
        pos, cells, flags, ptr = cast(tuple[np.ndarray, ...], values)
        ids = structure_ids
    else:
        import torch

        if any(not isinstance(value, torch.Tensor) for value in values):
            raise TypeError("all batch inputs must be Torch tensors")
        if structure_ids is not None and not isinstance(structure_ids, torch.Tensor):
            raise TypeError("structure_ids must be a Torch tensor")
        tensors = cast(tuple["Tensor", ...], values)
        if any(value.device.type != "cpu" for value in tensors):
            raise ValueError("batch inputs must be CPU tensors")
        if structure_ids is not None and structure_ids.device.type != "cpu":
            raise ValueError("structure_ids must be a CPU tensor")
        pos, cells, flags, ptr = (value.detach().numpy() for value in tensors)
        ids = None if structure_ids is None else structure_ids.detach().numpy()
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError(
            "positions must have shape (N, 3) and dtype float32 or float64"
        )
    if ptr.ndim != 1 or ptr.size == 0 or ptr.dtype != np.int64:
        raise ValueError("batch_ptr must have dtype int64 and shape (B + 1,)")
    batch_size = len(ptr) - 1
    if cells.shape != (batch_size, 3, 3) or cells.dtype != pos.dtype:
        raise ValueError("cell must have shape (B, 3, 3) and match the positions dtype")
    if flags.shape != (batch_size, 3) or flags.dtype != np.bool_:
        raise ValueError("pbc must have shape (B, 3) and dtype bool")
    if ptr[0] != 0 or ptr[-1] != len(pos) or np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("batch_ptr must start at zero, be nondecreasing and end at N")
    if not np.isfinite(pos).all() or not np.isfinite(cells).all():
        raise ValueError("positions and cell must be finite")
    if ids is None:
        ids = np.arange(batch_size, dtype=np.int64)
    if ids.shape != (batch_size,) or ids.dtype != np.int64:
        raise ValueError("structure_ids must have dtype int64 and shape (B,)")
    if np.any(ids < 0) or len(np.unique(ids)) != batch_size:
        raise ValueError("structure_ids must be unique nonnegative int64 values")
    return numpy, pos, cells, flags, ptr, ids


def _estimated_costs(
    positions: np.ndarray,
    cells: np.ndarray,
    pbc: np.ndarray,
    ptr: np.ndarray,
    cutoff: float | None,
    algorithm: Algorithm,
    expected_density: float | None,
) -> tuple[float, ...]:
    """Scheduling estimates only; physical image ranges come from the search."""
    costs: list[float] = []
    for b in range(len(ptr) - 1):
        start, end = int(ptr[b]), int(ptr[b + 1])
        n = end - start
        if n == 0:
            costs.append(0.0)
            continue
        images = 1.0
        if cutoff is not None and np.any(pbc[b]):
            try:
                with np.errstate(all="ignore"):
                    dual = np.linalg.pinv(cells[b, pbc[b]].astype(np.float64))
                    magnitudes = cutoff * np.linalg.norm(dual, axis=0)
                if not np.isfinite(magnitudes).all() or np.any(magnitudes > 1e50):
                    images = _MAX_COST
                else:
                    images = float(
                        min(_MAX_COST, prod(2 * ceil(float(x)) + 1 for x in magnitudes))
                    )
            except np.linalg.LinAlgError:
                # Search performs authoritative rank/certification checks.
                images = _MAX_COST
        density = expected_density
        if density is None and cutoff is not None:
            span = np.ptp(positions[start:end].astype(np.float64), axis=0)
            with np.errstate(all="ignore"):
                volume = float(np.prod(np.maximum(span, cutoff)))
            density = n / volume if volume > 0 and isfinite(volume) else 0.0
        with np.errstate(all="ignore"):
            candidate_work = min(_MAX_COST, float(n) * n * images)
            radius = float(cutoff) if cutoff is not None else 0.0
            output_work = _saturated_product(
                float(n), density or 0.0, radius, radius, radius, 4.1887902047863905
            )
            selected = algorithm
            if selected == "auto":
                selected = "brute_force" if candidate_work <= 16384 else "cell_list"
            if selected == "brute_force":
                cost = candidate_work + output_work
            else:
                cost = n * images + output_work + n
        costs.append(float(min(_MAX_COST, cost)) if isfinite(cost) else _MAX_COST)
    return tuple(costs)


def _resolve_costs(
    costs: tuple[float, ...] | list[float] | None,
    positions: np.ndarray,
    cells: np.ndarray,
    pbc: np.ndarray,
    ptr: np.ndarray,
    cutoff: float | None,
    algorithm: Algorithm,
    expected_density: float | None,
) -> tuple[float, ...]:
    if costs is None:
        return _estimated_costs(
            positions, cells, pbc, ptr, cutoff, algorithm, expected_density
        )
    if len(costs) != len(ptr) - 1:
        raise ValueError("costs must have one entry per structure")
    estimated = tuple(float(cost) for cost in costs)
    if any(not isfinite(cost) or cost < 0 for cost in estimated):
        raise ValueError("costs must be finite and nonnegative")
    return estimated


def _options(
    world_size: int,
    rank: int,
    algorithm: str,
    cutoff: float | None,
    expected_density: float | None,
) -> None:
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size < 1
    ):
        raise ValueError("world_size must be a positive integer")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world_size
    ):
        raise ValueError("rank must be an integer in [0, world_size)")
    if algorithm not in ("auto", "brute_force", "cell_list"):
        raise ValueError("algorithm must be 'auto', 'brute_force', or 'cell_list'")
    if cutoff is not None and not positive_finite_cutoff(float(cutoff)):
        raise ValueError("cutoff must be finite and positive")
    if expected_density is not None and (
        not isfinite(expected_density) or expected_density < 0
    ):
        raise ValueError("expected_density must be finite and nonnegative")


def _assign(
    costs: tuple[float, ...], world_size: int
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    assignments = [0] * len(costs)
    loads = [0.0] * world_size
    structure_counts = [0] * world_size
    for index in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        rank = min(range(world_size), key=lambda r: (loads[r], structure_counts[r], r))
        assignments[index] = rank
        loads[rank] = min(_MAX_COST, loads[rank] + costs[index])
        structure_counts[rank] += 1
    return tuple(assignments), tuple(loads)


def _select(value: Array, index: np.ndarray, numpy: bool) -> Array:
    if numpy:
        return cast(Array, cast(np.ndarray, value)[index])
    import torch

    return cast(Array, cast("Tensor", value).index_select(0, torch.from_numpy(index)))


def _integer_array(values: np.ndarray, numpy: bool) -> Array:
    if numpy:
        return values
    import torch

    return torch.from_numpy(values)


@dataclass(frozen=True)
class BatchResult:
    """Selected edge quantities plus the global structure ID of every edge.

    ``gather`` is explicit and collective. It returns a result on every rank:
    the root result contains all edges, while non-root results have zero rows.
    When gathered geometry requires gradients, all ranks must backpropagate the
    same selected gathered quantities, including sums over their empty rows.
    """

    quantities: str
    values: tuple[Array, ...]
    edge_structure_ids: Array
    is_root: bool | None = None

    def get(self, quantity: str) -> Array:
        if len(quantity) != 1 or quantity not in self.quantities:
            raise KeyError(quantity)
        return self.values[self.quantities.index(quantity)]

    def gather(
        self, runtime: Runtime, *, root: int = 0, max_bytes: int = 1 << 34
    ) -> BatchResult:
        """Gather edge rows to ``root`` using a borrowed CPU/Gloo runtime.

        The root is a group-local rank. No atoms or positions are gathered.
        Gathered row order is group rank followed by local edge order. Passing
        root-only losses requires every rank to participate in backward by
        summing the same gathered quantities on its returned result.
        """
        import torch

        error: str | None = None
        if (
            isinstance(root, bool)
            or not isinstance(root, int)
            or not 0 <= root < runtime.size
        ):
            error = "root must be a group-local rank"
        elif (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 0
        ):
            error = "max_bytes must be a nonnegative integer"
        runtime.agree("batch.gather.arguments", error, (root, max_bytes))
        numpy = isinstance(self.edge_structure_ids, np.ndarray)
        unique: tuple[str, ...] = ()
        arrays: tuple[Array, ...] = ()
        row_bytes: tuple[int, ...] = ()
        try:
            unique = tuple(dict.fromkeys(self.quantities))
            arrays = (self.edge_structure_ids,) + tuple(self.get(q) for q in unique)
            rows = len(arrays[0])
            if any(
                not isinstance(a, (np.ndarray, torch.Tensor))
                or a.ndim == 0
                or len(a) != rows
                or (isinstance(a, torch.Tensor) and a.device.type != "cpu")
                for a in arrays
            ):
                raise ValueError(
                    "gathered values must be CPU edge-row tensors with matching lengths"
                )
            if any(isinstance(a, np.ndarray) != numpy for a in arrays):
                raise ValueError(
                    "all gathered values must use the same array ecosystem"
                )
            metadata = (
                self.quantities,
                numpy,
                tuple((str(a.dtype), tuple(a.shape[1:])) for a in arrays),
            )
            row_bytes = tuple(
                int(
                    (
                        a.dtype.itemsize
                        if isinstance(a, np.ndarray)
                        else a.element_size()
                    )
                    * prod(a.shape[1:])
                )
                for a in arrays
            )
            error = None
        except Exception as exc:
            rows = 0
            metadata = None
            error = f"invalid batch result: {type(exc).__name__}: {exc}"
        runtime.agree("batch.gather.metadata", error, metadata)
        send = tuple(rows if rank == root else 0 for rank in range(runtime.size))
        recv = runtime.counts(send)
        total_bytes = (
            sum(recv) * sum(row_bytes)
            + (rows + sum(recv)) * max(row_bytes, default=0)
            + 8 * rows
        )
        runtime.agree(
            "batch.gather.budget",
            None
            if total_bytes <= max_bytes
            else f"batch gather memory budget exceeded: need {total_bytes}, limit {max_bytes}",
        )
        tensors: tuple[Tensor, ...] = ()
        row_indices = None
        error = None
        try:
            tensors = tuple(
                torch.from_numpy(np.ascontiguousarray(a))
                if isinstance(a, np.ndarray)
                else a.contiguous()
                for a in arrays
            )
            row_indices = torch.arange(rows, dtype=torch.int64)
        except Exception as exc:
            error = (
                f"batch gather buffer allocation failed: {type(exc).__name__}: {exc}"
            )
        runtime.agree("batch.gather.prepare", error)
        assert row_indices is not None
        gathered = tuple(
            runtime.exchange(t, row_indices, send, recv, max_bytes=max_bytes)
            for t in tensors
        )
        if numpy:
            outputs: tuple[Array, ...] = tuple(t.detach().numpy() for t in gathered)
        else:
            outputs = gathered
        selected = dict(zip(unique, outputs[1:], strict=True))
        return BatchResult(
            self.quantities,
            tuple(selected[q] for q in self.quantities),
            outputs[0],
            runtime.rank == root,
        )


@dataclass(frozen=True)
class BatchShard:
    """Whole structures selected for one worker, with original identity maps."""

    positions: Array
    cell: Array
    pbc: Array
    batch_ptr: Array
    global_structure_ids: Array
    original_structure_indices: Array
    original_atom_indices: Array
    assignments: tuple[int, ...]
    estimated_costs: tuple[float, ...]
    estimated_rank_costs: tuple[float, ...]
    rank: int
    world_size: int

    def neighbor_list(
        self,
        quantities: str,
        cutoff: float,
        *,
        algorithm: Algorithm = "auto",
        precision: Precision = "native",
        cpu_threads: int | None = None,
        sorted: bool = False,
        half_list: bool = False,
        include_self: bool = False,
    ) -> BatchResult:
        """Search this shard; index quantities refer to original batch atoms."""
        search = cast(Any, neighbor_list)
        values: tuple[Array, ...] = search(
            "P" + quantities,
            self.positions,
            self.cell,
            self.pbc,
            cutoff,
            self.batch_ptr,
            algorithm=algorithm,
            precision=precision,
            cpu_threads=cpu_threads,
            sorted=sorted,
            half_list=half_list,
            include_self=include_self,
        )
        pairs = values[0]
        selected = dict(zip(quantities, values[1:], strict=True))
        mapped = self.original_atom_indices[pairs]
        selected.update({"P": mapped, "i": mapped[:, 0], "j": mapped[:, 1]})
        structure: Array
        if isinstance(pairs, np.ndarray):
            structure = np.searchsorted(self.batch_ptr[1:], pairs[:, 0], side="right")
        else:
            import torch

            structure = torch.bucketize(
                pairs[:, 0].contiguous(), cast("Tensor", self.batch_ptr)[1:], right=True
            )
        return BatchResult(
            quantities,
            tuple(selected[q] for q in quantities),
            self.global_structure_ids[structure],
        )


def shard_batch(
    positions: Array,
    cell: Array,
    pbc: Array,
    batch_ptr: Array,
    *,
    world_size: int,
    rank: int,
    structure_ids: Array | None = None,
    costs: tuple[float, ...] | list[float] | None = None,
    cutoff: float | None = None,
    expected_density: float | None = None,
    algorithm: Algorithm = "auto",
) -> BatchShard:
    """Assign complete structures greedily and return this rank's local shard.

    The entire input is local to the caller; this function performs no
    communication. Use one invocation per worker with the same inputs, or use
    ``distribute_batch`` for root-owned data. Stable IDs identify structures;
    atom identity is its original concatenated batch index. Costs may be
    supplied explicitly. Otherwise a scheduling estimate combines atom count,
    active-cell image count, selected algorithm and expected density. Estimates
    never change the search cutoff or image range.
    """
    _options(world_size, rank, algorithm, cutoff, expected_density)
    numpy, pos, cells, flags, ptr, ids = _arrays(
        positions, cell, pbc, batch_ptr, structure_ids
    )
    estimated = _resolve_costs(
        costs, pos, cells, flags, ptr, cutoff, algorithm, expected_density
    )
    assignments, loads = _assign(estimated, world_size)
    structures = np.array(
        [i for i, assigned in enumerate(assignments) if assigned == rank],
        dtype=np.int64,
    )
    atoms = (
        np.concatenate(
            [np.arange(ptr[i], ptr[i + 1], dtype=np.int64) for i in structures]
        )
        if len(structures)
        else np.empty(0, dtype=np.int64)
    )
    lengths = [int(ptr[i + 1] - ptr[i]) for i in structures]
    local_ptr = np.array([0, *np.cumsum(lengths, dtype=np.int64)], dtype=np.int64)
    return BatchShard(
        _select(positions, atoms, numpy),
        _select(cell, structures, numpy),
        _select(pbc, structures, numpy),
        _integer_array(local_ptr, numpy),
        _integer_array(ids[structures].copy(), numpy),
        _integer_array(structures, numpy),
        _integer_array(atoms, numpy),
        assignments,
        estimated,
        loads,
        rank,
        world_size,
    )


def distribute_batch(
    runtime: Runtime,
    positions: Array | None = None,
    cell: Array | None = None,
    pbc: Array | None = None,
    batch_ptr: Array | None = None,
    *,
    root: int = 0,
    structure_ids: Array | None = None,
    costs: tuple[float, ...] | list[float] | None = None,
    cutoff: float | None = None,
    expected_density: float | None = None,
    algorithm: Algorithm = "auto",
    max_bytes: int = 1 << 34,
) -> BatchShard:
    """Collectively distribute a root-owned batch without splitting structures.

    Only ``root`` supplies arrays, optional IDs and optional costs. Other ranks
    pass no arrays. Counts, integer mappings, and cells move as typed CPU/Gloo
    payloads; the neighbor search remains local. Returned Torch positions and
    cells keep a differentiable exchange to root inputs. If a scalar loss uses
    them, every group rank must take part in backward, even on empty shards.
    ``max_bytes`` bounds estimated per-rank communication buffers.
    """
    import torch
    import torch.distributed as dist

    error: str | None = None
    metadata: object = None
    ptr: np.ndarray | None = None
    ids: np.ndarray | None = None
    try:
        cutoff = None if cutoff is None else float(cutoff)
        expected_density = None if expected_density is None else float(expected_density)
        _options(runtime.size, runtime.rank, algorithm, cutoff, expected_density)
        if (
            isinstance(root, bool)
            or not isinstance(root, int)
            or not 0 <= root < runtime.size
        ):
            raise ValueError("root must be a group-local rank")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 0
        ):
            raise ValueError("max_bytes must be a nonnegative integer")
        if runtime.rank == root:
            if any(value is None for value in (positions, cell, pbc, batch_ptr)):
                raise ValueError("root must supply positions, cell, pbc and batch_ptr")
            assert (
                positions is not None
                and cell is not None
                and pbc is not None
                and batch_ptr is not None
            )
            numpy, pos, cells, flags, ptr, ids = _arrays(
                positions, cell, pbc, batch_ptr, structure_ids
            )
            estimated = _resolve_costs(
                costs, pos, cells, flags, ptr, cutoff, algorithm, expected_density
            )
            assignments, loads = _assign(estimated, runtime.size)
            if 24 * len(estimated) + 8 * runtime.size > max_bytes:
                raise ValueError("resource limit exceeded: batch schedule metadata")
            metadata = (
                numpy,
                str(pos.dtype),
                assignments,
                estimated,
                loads,
            )
        elif any(
            value is not None
            for value in (positions, cell, pbc, batch_ptr, structure_ids, costs)
        ):
            raise ValueError("only root may supply batch inputs, IDs, or costs")
    except Exception as exc:
        error = f"batch distribution validation failed: {type(exc).__name__}: {exc}"
    runtime.agree(
        "batch.distribute.arguments",
        error,
        (root, algorithm, cutoff, expected_density, max_bytes),
    )
    # Replicate only the small scheduling description. Coordinates and output
    # edges are transferred solely to their selected rank.
    shared = [metadata]
    runtime._collective(
        lambda: dist.broadcast_object_list(
            shared, group=runtime.group, group_src=root, device=torch.device("cpu")
        )
    )
    numpy, dtype_name, assignments, estimated, loads = cast(
        tuple[bool, str, tuple[int, ...], tuple[float, ...], tuple[float, ...]],
        shared[0],
    )
    torch_dtype = torch.float32 if dtype_name == "float32" else torch.float64
    atom_send = [0] * runtime.size
    structure_send = [0] * runtime.size
    if runtime.rank == root:
        assert ptr is not None
        for i, destination in enumerate(assignments):
            atom_send[destination] += int(ptr[i + 1] - ptr[i])
            structure_send[destination] += 1
    recv_atoms = runtime.counts(atom_send)
    recv_structures = runtime.counts(structure_send)
    atom_row_bytes = 3 * torch.empty((), dtype=torch_dtype).element_size() + 8
    structure_row_bytes = 9 * torch.empty((), dtype=torch_dtype).element_size() + 3 + 24
    need = (
        (sum(atom_send) + sum(recv_atoms)) * atom_row_bytes
        + (sum(structure_send) + sum(recv_structures)) * structure_row_bytes
        + 8 * (sum(atom_send) + sum(structure_send))
    )
    runtime.agree(
        "batch.distribute.budget",
        None
        if need <= max_bytes
        else f"resource limit exceeded: batch transport needs {need} bytes, limit {max_bytes}",
    )
    error = None
    atom_rows = structure_rows = None
    original_atoms = original_structures = local_positions = local_cell = local_pbc = (
        None
    )
    local_ids = local_lengths = None
    try:
        if runtime.rank == root:
            assert (
                positions is not None
                and cell is not None
                and pbc is not None
                and ptr is not None
                and ids is not None
            )
            order = [
                i
                for peer in range(runtime.size)
                for i, dest in enumerate(assignments)
                if dest == peer
            ]
            structure_rows = torch.tensor(order, dtype=torch.int64)
            indices = [np.arange(ptr[i], ptr[i + 1], dtype=np.int64) for i in order]
            atom_rows_np = (
                np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
            )
            atom_rows = torch.from_numpy(atom_rows_np)
            if numpy:
                local_positions = torch.from_numpy(np.ascontiguousarray(positions))
                local_cell = torch.from_numpy(np.ascontiguousarray(cell))
                local_pbc = torch.from_numpy(np.ascontiguousarray(pbc))
            else:
                local_positions = cast("Tensor", positions).contiguous()
                local_cell = cast("Tensor", cell).contiguous()
                local_pbc = cast("Tensor", pbc).contiguous()
            local_ids = torch.from_numpy(ids.copy())
            local_lengths = torch.from_numpy(np.diff(ptr).copy())
            original_atoms = torch.arange(len(local_positions), dtype=torch.int64)
            original_structures = torch.arange(len(assignments), dtype=torch.int64)
        else:
            atom_rows = torch.empty(0, dtype=torch.int64)
            structure_rows = torch.empty(0, dtype=torch.int64)
            original_atoms = torch.empty(0, dtype=torch.int64)
            original_structures = torch.empty(0, dtype=torch.int64)
            local_positions = torch.empty((0, 3), dtype=torch_dtype)
            local_cell = torch.empty((0, 3, 3), dtype=torch_dtype)
            local_pbc = torch.empty((0, 3), dtype=torch.bool)
            local_ids = torch.empty(0, dtype=torch.int64)
            local_lengths = torch.empty(0, dtype=torch.int64)
    except Exception as exc:
        error = (
            f"batch distribution buffer allocation failed: {type(exc).__name__}: {exc}"
        )
    runtime.agree("batch.distribute.prepare", error)
    assert atom_rows is not None and structure_rows is not None
    assert (
        local_positions is not None and local_cell is not None and local_pbc is not None
    )
    assert local_ids is not None and local_lengths is not None
    assert original_atoms is not None and original_structures is not None
    received_positions = runtime.exchange(
        local_positions, atom_rows, atom_send, recv_atoms, max_bytes=max_bytes
    )
    received_cell = runtime.exchange(
        local_cell, structure_rows, structure_send, recv_structures, max_bytes=max_bytes
    )
    received_pbc = runtime.exchange(
        local_pbc, structure_rows, structure_send, recv_structures, max_bytes=max_bytes
    )
    received_ids = runtime.exchange(
        local_ids, structure_rows, structure_send, recv_structures, max_bytes=max_bytes
    )
    received_lengths = runtime.exchange(
        local_lengths,
        structure_rows,
        structure_send,
        recv_structures,
        max_bytes=max_bytes,
    )
    received_structure_indices = runtime.exchange(
        original_structures,
        structure_rows,
        structure_send,
        recv_structures,
        max_bytes=max_bytes,
    )
    received_atom_indices = runtime.exchange(
        original_atoms, atom_rows, atom_send, recv_atoms, max_bytes=max_bytes
    )
    local_ptr = torch.cat(
        (torch.zeros(1, dtype=torch.int64), received_lengths.cumsum(0))
    )
    result_arrays = (
        received_positions,
        received_cell,
        received_pbc,
        local_ptr,
        received_ids,
        received_structure_indices,
        received_atom_indices,
    )
    if numpy:
        output: tuple[Array, ...] = tuple(
            value.detach().numpy() for value in result_arrays
        )
    else:
        output = result_arrays
    return BatchShard(
        output[0],
        output[1],
        output[2],
        output[3],
        output[4],
        output[5],
        output[6],
        assignments,
        estimated,
        loads,
        runtime.rank,
        runtime.size,
    )
