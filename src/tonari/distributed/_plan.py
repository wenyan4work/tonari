from __future__ import annotations

import math
import struct
import threading
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Callable, Literal, TypeVar, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from tonari._extensions import load_numpy_cpu
from tonari._validation import positive_finite_cutoff
from tonari.api import _VALID_ALGORITHMS, _VALID_QUANTITIES

from ._runtime import Runtime

T = TypeVar("T")


@dataclass(frozen=True)
class SearchBudget:
    """Checked computational limits, independent of the physical cutoff."""

    images: int = 1 << 24
    nodes: int = 1 << 22
    edges: int = 1 << 26
    halo_bytes: int = 1 << 30
    transport_bytes: int = 1 << 30
    workspace_bytes: int = 1 << 30
    gather_bytes: int = 1 << 30

    def validate(self) -> None:
        for name, value in vars(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < 1 << 63
            ):
                raise ValueError(f"{name} budget must be a nonnegative int64 integer")


@dataclass(frozen=True)
class OwnedAtoms:
    """Current owner layout and its map back to the input shards.

    Positions may be replaced with :meth:`with_positions` before a build.
    ``build`` migrates current positions and publishes a new layout in
    ``result.owned``. Previous epochs are rejected, including on empty ranks.
    Position exchange keeps its autograd path to the original input shards.
    """

    positions: Tensor
    global_ids: Tensor
    origin_ranks: Tensor
    origin_slots: Tensor
    wraps: Tensor
    epoch: int
    _plan_key: object
    _identity_snapshot: Tensor

    def with_positions(self, positions: Tensor) -> OwnedAtoms:
        return OwnedAtoms(
            positions,
            self.global_ids,
            self.origin_ranks,
            self.origin_slots,
            self.wraps,
            self.epoch,
            self._plan_key,
            self._identity_snapshot,
        )


def _numpy(tensor: Tensor) -> np.ndarray:
    return tensor.detach().contiguous().numpy()


def _key_order(pairs: Tensor, shifts: Tensor) -> Tensor:
    order = torch.arange(len(pairs), dtype=torch.int64)
    for values in (shifts[:, 2], shifts[:, 1], shifts[:, 0], pairs[:, 1], pairs[:, 0]):
        order = order[torch.argsort(values[order], stable=True)]
    return order


def _float_key(value: float) -> int:
    bits: int = struct.unpack("=Q", struct.pack("=d", value))[0]
    return -(bits & ((1 << 63) - 1)) - 1 if bits >> 63 else bits


def _key_float(value: int) -> float:
    bits = (-value - 1) | (1 << 63) if value < 0 else value
    result: float = struct.unpack("=d", struct.pack("=Q", bits))[0]
    return result


def _interpolate(left: float, right: float, fraction: float) -> float:
    # Convex interpolation avoids overflowing right-left. Clamp with bitwise
    # ordering, which remains reliable in a caller's flush-denormal mode.
    if fraction == 0:
        return left
    if fraction == 1:
        return right
    value = left * (1 - fraction) + right * fraction
    key = max(_float_key(left), min(_float_key(right), _float_key(value)))
    return _key_float(key)


def _monotone(cuts: tuple[float, ...]) -> tuple[float, ...]:
    # Separate rounded convex sums can move backwards by one ULP. Ownership
    # requires a nondecreasing sequence, even when a cloud spans only a few
    # represented values. Every input already lies inside its endpoint range.
    previous = _float_key(cuts[0])
    result = [cuts[0]]
    for value in cuts[1:]:
        previous = max(previous, _float_key(value))
        result.append(_key_float(previous))
    return tuple(result)


def _weighted_cuts(
    edges: tuple[float, ...], weights: list[int], ranks: int
) -> tuple[float, ...]:
    total = sum(weights)
    if not total:
        return _monotone(
            tuple(
                _interpolate(edges[0], edges[-1], r / ranks) for r in range(ranks + 1)
            )
        )
    cuts = [edges[0]]
    cumulative, bin_index = 0, 0
    for rank in range(1, ranks):
        target = total * rank
        while (
            bin_index + 1 < len(weights)
            and (cumulative + weights[bin_index]) * ranks < target
        ):
            cumulative += weights[bin_index]
            bin_index += 1
        fraction = (
            (target - cumulative * ranks) / (weights[bin_index] * ranks)
            if weights[bin_index]
            else 0.0
        )
        cuts.append(_interpolate(edges[bin_index], edges[bin_index + 1], fraction))
    cuts.append(edges[-1])
    return _monotone(tuple(cuts))


def _work_weights(
    edges: tuple[float, ...], counts: list[int], reach: float, periodic: bool
) -> list[int]:
    prefix = [0]
    for value in counts:
        prefix.append(prefix[-1] + value)
    span = edges[-1] - edges[0]

    def count_between(left: float, right: float) -> int:
        low = max(0, bisect_left(edges, left) - 1)
        high = min(len(counts), bisect_right(edges, right))
        return prefix[high] - prefix[low]

    weights = []
    for index, count in enumerate(counts):
        left, right = edges[index] - reach, edges[index + 1] + reach
        if not math.isfinite(reach) or right - left >= span:
            neighbors = prefix[-1]
        else:
            neighbors = count_between(left, right)
            if periodic and left < edges[0]:
                neighbors += count_between(left + span, edges[-1])
            if periodic and right > edges[-1]:
                neighbors += count_between(edges[0], right - span)
        # Expected candidate/edge work plus per-atom memory, not atom count alone.
        weights.append(count * (1 + neighbors))
    return weights


class DistributedNeighborPlan:
    """Blocking CPU/Gloo neighbor search for one physical structure per group.

    The application initializes the caller group. This plan owns a private
    communication context and never destroys the caller's group. ``spatial``
    exchanges complete image-aware halos without gathering the global cloud;
    ``replicated`` explicitly replicates target images and partitions sources
    by stable ID. Both use exact represented-input robust topology.

    ``distribute`` and ``build`` are collective, as are geometry backwards on
    their results. Every rank participates, including empty ranks. Cell
    gradients are rank-local contributions; use ``sum_cell_gradients`` only
    when an explicit global SUM is wanted. Higher-order communication
    derivatives are unsupported. No CUDA initialization or execution occurs.

    Cell/PBC/cutoff mutations require a new ``distribute`` before ``build``;
    stale geometry/layouts fail collectively. Ordinary position movement is
    migrated automatically by ``build``. Plans have independent contexts;
    callers must construct overlapping groups in consistent collective order.
    """

    def __init__(
        self,
        *,
        group: ProcessGroup | None,
        cell: Tensor,
        pbc: Tensor,
        cutoff: float,
        mode: Literal["replicated", "spatial"] = "spatial",
        precision: Literal["robust"] = "robust",
        algorithm: Literal["auto", "brute_force", "cell_list"] = "auto",
        cpu_threads: int | None = None,
        budget: SearchBudget | None = None,
    ) -> None:
        self._runtime = Runtime(group)
        self._lock = threading.RLock()
        self._key = object()
        self._epoch = 0
        self._closed = False
        self.cell, self.pbc = cell, pbc
        self.cutoff = cutoff
        self.mode, self.precision, self.algorithm = mode, precision, algorithm
        self.cpu_threads = 1 if cpu_threads is None else cpu_threads
        self.budget = SearchBudget() if budget is None else budget
        self._chart: Any = None
        self._fingerprint: object = None
        self._domain_lower = (0.0, 0.0, 0.0)
        self._domain_upper = (1.0, 1.0, 1.0)
        self._cuts: tuple[float, ...] = (0.0, 1.0)
        self._partition_work = 0
        self._axis = 0
        try:
            self._backend = self._call("geometry.provider", load_numpy_cpu)
            self._refresh_geometry(certify=False)
        except Exception:
            self._runtime.close()
            raise

    @property
    def rank(self) -> int:
        return self._runtime.rank

    @property
    def world_size(self) -> int:
        return self._runtime.size

    def _call(self, stage: str, operation: Callable[[], T]) -> T:
        value: T | None = None
        error = None
        try:
            value = operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._runtime.agree(stage, error)
        return cast(T, value)

    def _metadata(self) -> tuple[object, ...]:
        self.cutoff = float(self.cutoff)
        if (
            not isinstance(self.cell, Tensor)
            or self.cell.device.type != "cpu"
            or self.cell.shape != (3, 3)
        ):
            raise ValueError("cell must be a CPU tensor with shape (3, 3)")
        if self.cell.dtype not in (torch.float32, torch.float64):
            raise ValueError("cell must have dtype float32 or float64")
        if (
            not isinstance(self.pbc, Tensor)
            or self.pbc.device.type != "cpu"
            or self.pbc.shape != (3,)
            or self.pbc.dtype != torch.bool
        ):
            raise ValueError("pbc must be a CPU bool tensor with shape (3,)")
        if not bool(torch.isfinite(self.cell).all()):
            raise ValueError("cell must contain only finite values")
        if not positive_finite_cutoff(self.cutoff):
            raise ValueError("cutoff must be finite and positive")
        if self.precision != "robust" or self.mode not in ("replicated", "spatial"):
            raise ValueError(
                "CPU plans require robust precision and replicated or spatial mode"
            )
        if self.algorithm not in _VALID_ALGORITHMS:
            raise ValueError("unsupported algorithm")
        if (
            isinstance(self.cpu_threads, bool)
            or not isinstance(self.cpu_threads, int)
            or not 1 <= self.cpu_threads < 1 << 63
        ):
            raise ValueError("cpu_threads must be a positive int64 integer")
        if not isinstance(self.budget, SearchBudget):
            raise TypeError("budget must be a SearchBudget")
        self.budget.validate()
        return (
            "tonari-cpu-robust-v1",
            str(self.cell.dtype),
            _numpy(self.cell).tobytes(),
            _numpy(self.pbc).tobytes(),
            struct.pack("=d", self.cutoff),
            self.mode,
            self.precision,
            self.algorithm,
        )

    def _refresh_geometry(self, *, certify: bool = True, empty: bool = False) -> None:
        metadata = self._call("geometry.validate", self._metadata)
        self._runtime.agree("geometry.metadata", metadata=metadata)
        if not certify:
            self._fingerprint = metadata
            return
        chart = self._call(
            "geometry.certify",
            lambda: self._backend._Partition(
                _numpy(self.cell),
                np.zeros(3, dtype=np.bool_) if empty else _numpy(self.pbc),
            ),
        )
        self._runtime.agree("geometry.basis", metadata=chart.basis)
        self._chart = chart
        self._fingerprint = metadata

    def _validate_positions(self, positions: Tensor, ids: Tensor) -> None:
        if (
            not isinstance(positions, Tensor)
            or positions.device.type != "cpu"
            or positions.ndim != 2
            or positions.shape[1] != 3
            or positions.dtype != self.cell.dtype
        ):
            raise ValueError(
                "positions must be CPU (N, 3) tensors matching the cell dtype"
            )
        if (
            not isinstance(ids, Tensor)
            or ids.device.type != "cpu"
            or ids.dtype != torch.int64
            or ids.shape != (len(positions),)
        ):
            raise ValueError("global_ids must be a CPU int64 vector of length N")
        if bool((ids < 0).any()):
            raise ValueError("global IDs must be nonnegative")
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("positions must contain only finite values")

    def _route(
        self, destinations: Tensor, stage: str
    ) -> tuple[Tensor, tuple[int, ...], tuple[int, ...]]:
        def prepare() -> tuple[Tensor, tuple[int, ...]]:
            rows = torch.argsort(destinations, stable=True)
            counts = tuple(
                int(v)
                for v in torch.bincount(
                    destinations, minlength=self.world_size
                ).tolist()
            )
            return rows, counts

        rows, counts = self._call(stage, prepare)
        return rows, counts, self._runtime.counts(counts)

    def _check_unique_ids(self, ids: Tensor) -> None:
        destinations = self._call(
            "ids.destinations", lambda: ids.remainder(self.world_size)
        )
        rows, send, recv = self._route(destinations, "ids.route")
        contiguous = self._call("ids.contiguous", ids.contiguous)
        checked = self._runtime.exchange(
            contiguous, rows, send, recv, max_bytes=self.budget.transport_bytes
        )

        def check() -> None:
            ordered = torch.sort(checked).values
            if bool((ordered[1:] == ordered[:-1]).any()):
                raise ValueError("duplicate global atom IDs")

        self._call("ids.unique", check)

    def _partition(self, positions: Tensor) -> None:
        _, lower, upper = self._call(
            "partition.transform", lambda: self._chart.transform(_numpy(positions))
        )

        def bounds() -> Tensor:
            values = []
            for axis in range(3):
                if bool(self.pbc[axis]):
                    lo, hi = 0.0, 1.0
                elif len(positions):

                    def integer_keys(values: np.ndarray) -> np.ndarray:
                        bits = values.view(np.uint64)
                        magnitudes = (bits & np.uint64((1 << 63) - 1)).astype(np.int64)
                        return np.where(
                            bits >> np.uint64(63), -magnitudes - 1, bits.view(np.int64)
                        )

                    lo_key = int(integer_keys(lower[:, axis]).min())
                    hi_key = int(integer_keys(upper[:, axis]).max())
                    if not math.isfinite(_key_float(lo_key)) or not math.isfinite(
                        _key_float(hi_key)
                    ):
                        raise ValueError(
                            "geometry-certification failed: finite-cloud coordinate range"
                        )
                    values.append((lo_key, hi_key))
                    continue
                else:
                    lo, hi = math.inf, -math.inf
                values.append((_float_key(lo), _float_key(hi)))
            return torch.tensor(values, dtype=torch.int64)

        encoded = self._call("partition.bounds", bounds)
        minimum, maximum = self._call(
            "partition.reduction_buffers",
            lambda: (encoded[:, 0].contiguous(), encoded[:, 1].contiguous()),
        )
        # Integer ordering preserves even subnormal boundary bits under DAZ.
        self._runtime._collective(
            lambda: dist.all_reduce(
                minimum, op=dist.ReduceOp.MIN, group=self._runtime.group
            )
        )
        self._runtime._collective(
            lambda: dist.all_reduce(
                maximum, op=dist.ReduceOp.MAX, group=self._runtime.group
            )
        )

        def layout() -> tuple[tuple[float, ...], float]:
            lows, highs = [], []
            for axis in range(3):
                lo, hi = int(minimum[axis]), int(maximum[axis])
                lows.append(_key_float(lo) if lo <= hi else 0.0)
                highs.append(_key_float(hi) if lo <= hi else 1.0)
            inverse = np.asarray(self._chart.inverse_bounds)
            norm = np.max(np.abs(inverse), axis=2).sum(axis=0)
            with np.errstate(over="ignore", invalid="ignore"):
                spans = np.divide(
                    np.maximum(0.0, np.array(highs) - lows),
                    norm,
                    out=np.zeros(3),
                    where=norm > 0,
                )
            self._axis = int(np.argmax(spans))
            self._domain_lower = cast(tuple[float, float, float], tuple(lows))
            self._domain_upper = cast(tuple[float, float, float], tuple(highs))
            bins = 256 if self.world_size > 1 else 1
            edges = _monotone(
                tuple(
                    _interpolate(lows[self._axis], highs[self._axis], b / bins)
                    for b in range(bins + 1)
                )
            )
            return edges, self.cutoff * float(norm[self._axis])

        edges, reach = self._call("partition.choose", layout)
        self._runtime.agree(
            "partition.domain",
            metadata=(self._axis, self._domain_lower, self._domain_upper),
        )
        self._partition_work = len(positions)
        if self.world_size > 1:
            # Bounded replicated histograms refine crowded bins without moving
            # or gathering any global coordinates. Four passes resolve ordinary
            # clusters; indivisible coincident sites remain explicitly imbalanced.
            for refinement in range(4):
                owners = self._call(
                    "partition.histogram_classify",
                    lambda: torch.from_numpy(
                        self._chart.owners_with_cuts(
                            _numpy(positions), self._axis, edges
                        )
                    ),
                )
                histogram = self._call(
                    "partition.histogram_buffer",
                    lambda: torch.bincount(owners, minlength=len(edges) - 1),
                )
                self._runtime._collective(
                    lambda: dist.all_reduce(histogram, group=self._runtime.group)
                )

                def refine() -> tuple[float, ...]:
                    weights = _work_weights(
                        edges,
                        [int(v) for v in histogram.tolist()],
                        reach,
                        bool(self.pbc[self._axis]),
                    )
                    self._partition_work = sum(weights)
                    return _weighted_cuts(
                        edges, weights, self.world_size if refinement == 3 else 256
                    )

                edges = self._call("partition.histogram_refine", refine)
                # Compare full boundary bits before any next ownership phase.
                self._runtime.agree("partition.histogram_edges", metadata=edges)
        self._cuts = edges
        self._runtime.agree(
            "partition.layout",
            metadata=(self._axis, self._domain_lower, self._domain_upper, self._cuts),
        )

    def _migrate(self, positions: Tensor, ids: Tensor, origins: Tensor) -> OwnedAtoms:
        self._partition(positions)
        destinations = self._call(
            "migration.classify",
            lambda: (
                ids.remainder(self.world_size)
                if self.mode == "replicated"
                else torch.from_numpy(
                    self._chart.owners_with_cuts(
                        _numpy(positions), self._axis, self._cuts
                    )
                )
            ),
        )
        rows, send, recv = self._route(destinations, "migration.route")
        contiguous = self._call("migration.contiguous", positions.contiguous)
        migrated = self._runtime.exchange(
            contiguous, rows, send, recv, max_bytes=self.budget.transport_bytes
        )
        metadata = self._call(
            "migration.metadata",
            lambda: torch.column_stack((ids, origins)).contiguous(),
        )
        mapping = self._runtime.exchange(
            metadata, rows, send, recv, max_bytes=self.budget.transport_bytes
        )

        def reorder() -> tuple[Tensor, Tensor]:
            order = torch.argsort(mapping[:, 0], stable=True)
            return migrated[order], mapping[order]

        migrated, mapping = self._call("migration.reorder", reorder)
        wraps, _, _ = self._call(
            "migration.wraps", lambda: self._chart.transform(_numpy(migrated))
        )
        return self._call(
            "migration.layout",
            lambda: OwnedAtoms(
                migrated,
                mapping[:, 0].contiguous(),
                mapping[:, 1].contiguous(),
                mapping[:, 2].contiguous(),
                torch.from_numpy(wraps),
                self._epoch + 1,
                self._key,
                mapping.clone(),
            ),
        )

    def distribute(self, local_positions: Tensor, global_ids: Tensor) -> OwnedAtoms:
        """Collectively migrate arbitrary initial shards to unique source owners."""
        with self._lock:
            previous = (
                self._chart,
                self._fingerprint,
                self._domain_lower,
                self._domain_upper,
                self._cuts,
                self._axis,
            )
            try:
                self._refresh_geometry(certify=False)
                self._call(
                    "distribute.validate",
                    lambda: self._validate_positions(local_positions, global_ids),
                )
                count = self._call(
                    "distribute.count_buffer",
                    lambda: torch.tensor(len(local_positions), dtype=torch.int64),
                )
                self._runtime._collective(
                    lambda: dist.all_reduce(count, group=self._runtime.group)
                )
                self._refresh_geometry(empty=int(count) == 0)
                self._check_unique_ids(global_ids)
                origins = self._call(
                    "distribute.origins",
                    lambda: torch.column_stack(
                        (
                            torch.full(
                                (len(global_ids),), self.rank, dtype=torch.int64
                            ),
                            torch.arange(len(global_ids), dtype=torch.int64),
                        )
                    ),
                )
                owned = self._migrate(local_positions, global_ids, origins)
                self._epoch = owned.epoch
                return owned
            except Exception:
                (
                    self._chart,
                    self._fingerprint,
                    self._domain_lower,
                    self._domain_upper,
                    self._cuts,
                    self._axis,
                ) = previous
                raise

    def _validate_owned(self, owned: OwnedAtoms) -> None:
        if self._metadata() != self._fingerprint:
            raise ValueError(
                "plan metadata changed; call distribute to refresh geometry"
            )
        if (
            not isinstance(owned, OwnedAtoms)
            or owned._plan_key is not self._key
            or owned.epoch != self._epoch
        ):
            raise ValueError("stale or foreign owned layout epoch")
        self._validate_positions(owned.positions, owned.global_ids)
        current = torch.column_stack(
            (owned.global_ids, owned.origin_ranks, owned.origin_slots)
        )
        if not torch.equal(current, owned._identity_snapshot):
            raise ValueError(
                "owned identity/migration mapping changed; call distribute"
            )

    def _targets(self, owned: OwnedAtoms) -> tuple[Tensor, Tensor, dict[str, int]]:
        def schedule() -> tuple[Tensor, Tensor, Tensor]:
            # Bound C++ schedule storage and returned arrays before enumeration;
            # receive payloads get a separate preflight after count exchange.
            max_send = min(
                self.budget.nodes,
                self.budget.halo_bytes // 256,
                self.budget.transport_bytes // 256,
            )
            cuts = (
                self._cuts
                if self.mode == "spatial"
                else (self._cuts[0], self._cuts[-1])
            )
            rows, destinations, images = self._chart.halo_schedule_with_cuts(
                _numpy(owned.positions),
                self._axis,
                self._domain_lower,
                self._domain_upper,
                cuts,
                self.cutoff,
                self.budget.images,
                max_send if self.mode == "spatial" else max_send // self.world_size,
            )
            if self.mode == "replicated":
                if len(rows) * self.world_size > self.budget.nodes:
                    raise ValueError(
                        "resource limit exceeded: replicated target-image nodes"
                    )
                destinations = np.repeat(
                    np.arange(self.world_size, dtype=np.int64), len(rows)
                )
                rows = np.tile(rows, self.world_size)
                images = np.tile(images, (self.world_size, 1))
            return (
                torch.from_numpy(rows),
                torch.from_numpy(destinations),
                torch.from_numpy(images),
            )

        rows, destinations, images = self._call("halo.schedule", schedule)
        send = self._call(
            "halo.counts",
            lambda: tuple(
                int(v)
                for v in torch.bincount(
                    destinations, minlength=self.world_size
                ).tolist()
            ),
        )
        recv = self._runtime.counts(send)
        # Include schedules, metadata, send copies, saved row maps and receive buffers.
        halo_bytes = sum(send) * 256 + sum(recv) * 128

        def preflight() -> Tensor:
            if sum(recv) > self.budget.nodes or halo_bytes > self.budget.halo_bytes:
                raise ValueError(
                    f"resource limit exceeded: halo buffers need {halo_bytes} bytes/{sum(recv)} receive nodes, limits {self.budget.halo_bytes}/{self.budget.nodes}"
                )
            return torch.column_stack(
                (
                    owned.global_ids[rows],
                    torch.full((len(rows),), self.rank, dtype=torch.int64),
                    rows,
                    owned.wraps[rows],
                    images,
                )
            ).contiguous()

        outgoing = self._call("halo.preflight", preflight)
        contiguous, record_rows = self._call(
            "halo.buffers",
            lambda: (
                owned.positions.contiguous(),
                torch.arange(len(rows), dtype=torch.int64),
            ),
        )
        targets = self._runtime.exchange(
            contiguous, rows, send, recv, max_bytes=self.budget.transport_bytes
        )
        records = self._runtime.exchange(
            outgoing, record_rows, send, recv, max_bytes=self.budget.transport_bytes
        )
        return (
            targets,
            records,
            {
                "halo_bytes": halo_bytes,
                "halo_send_nodes": len(rows),
                "halo_receive_nodes": len(targets),
            },
        )

    def build(
        self,
        owned: OwnedAtoms,
        *,
        quantities: str = "ijS",
        half_list: bool = False,
        include_self: bool = False,
        sorted: bool = False,
        deterministic: bool = False,
    ) -> DistributedNeighborResult:
        """Collectively migrate, exchange halos, and return source-owned edges.

        Geometry is differentiable for fixed topology. Every rank must use its
        local loss in backward, including an empty ``result.quantity('D').sum()``
        on ranks without edges. Use ``result.owned`` for subsequent builds.
        """
        with self._lock:
            started = time.perf_counter()

            def validate() -> None:
                self._validate_owned(owned)
                if (
                    not isinstance(quantities, str)
                    or set(quantities) - _VALID_QUANTITIES
                ):
                    raise ValueError("unsupported quantities")
                if not all(
                    isinstance(v, bool)
                    for v in (half_list, include_self, sorted, deterministic)
                ):
                    raise TypeError("search options must be bool")

            self._call("build.validate", validate)
            self._runtime.agree(
                "build.options",
                metadata=(
                    owned.epoch,
                    quantities,
                    half_list,
                    include_self,
                    sorted,
                    deterministic,
                ),
            )
            origins = self._call(
                "build.origins",
                lambda: torch.column_stack((owned.origin_ranks, owned.origin_slots)),
            )
            current = self._migrate(owned.positions, owned.global_ids, origins)
            migrated_at = time.perf_counter()
            targets, records, diagnostics = self._targets(current)
            halo_at = time.perf_counter()

            def workspace() -> int:
                # Conservative peak for promoted coordinates, wraps, intervals,
                # explicit image nodes, sparse bins and duplicate-key checks.
                demand = len(current.global_ids) * 192 + len(targets) * 640
                if demand > self.budget.workspace_bytes:
                    raise ValueError(
                        f"resource limit exceeded: search workspace needs {demand} bytes, limit {self.budget.workspace_bytes}"
                    )
                return demand

            workspace_bytes = self._call("build.workspace", workspace)
            pairs_np, shifts_np, search_stats = self._call(
                "build.search",
                lambda: self._backend._search_images(
                    _numpy(current.positions),
                    _numpy(current.global_ids),
                    _numpy(current.wraps),
                    _numpy(targets),
                    _numpy(records[:, 0]),
                    _numpy(records[:, 3:6]),
                    _numpy(records[:, 6:9]),
                    _numpy(self.cell),
                    self.cutoff,
                    half_list,
                    include_self,
                    self.algorithm,
                    self.cpu_threads,
                    self.budget.nodes,
                    self.budget.edges,
                ),
            )
            searched_at = time.perf_counter()

            def assemble() -> DistributedNeighborResult:
                local = torch.from_numpy(pairs_np)
                shifts = torch.from_numpy(shifts_np)
                pairs = torch.column_stack(
                    (current.global_ids[local[:, 0]], records[:, 0][local[:, 1]])
                )
                if deterministic:
                    order = _key_order(pairs, shifts)
                    local, pairs, shifts = local[order], pairs[order], shifts[order]
                # The compiled engine groups by owned source slot, even when
                # full lexicographic ordering is not requested.
                degrees = torch.bincount(local[:, 0], minlength=len(current.global_ids))
                row_ptr = torch.cat(
                    (torch.zeros(1, dtype=torch.int64), degrees.cumsum(0))
                )
                values = {"P": pairs, "S": shifts, "i": pairs[:, 0], "j": pairs[:, 1]}
                if "D" in quantities or "d" in quantities:
                    vectors = (
                        targets[local[:, 1]]
                        - current.positions[local[:, 0]]
                        + shifts.to(self.cell.dtype) @ self.cell
                    )
                    values["D"] = vectors
                    if "d" in quantities:
                        values["d"] = torch.linalg.vector_norm(vectors, dim=1)
                stats: dict[str, Any] = {
                    **diagnostics,
                    **search_stats,
                    "mode": self.mode,
                    "rank": self.rank,
                    "ranks": self.world_size,
                    "owned_atoms": len(current.global_ids),
                    "source_grouping": True,
                    "epoch": current.epoch,
                    "precision": "robust",
                    "split_axis": self._axis,
                    "partition_work_estimate": self._partition_work,
                    "workspace_bytes_estimate": workspace_bytes,
                    "algorithm": self.algorithm
                    if self.algorithm != "auto"
                    else (
                        "cell_list"
                        if search_stats["cell_list_sources"]
                        else "brute_force"
                    ),
                    "certified_decisions": search_stats["candidates"]
                    - search_stats["exact_resolutions"],
                    "fallback_reasons": [],
                }
                return DistributedNeighborResult(
                    self,
                    quantities,
                    values,
                    current,
                    pairs,
                    shifts,
                    local[:, 0],
                    local[:, 1],
                    targets,
                    records,
                    row_ptr,
                    stats,
                    deterministic,
                )

            result = self._call("build.assemble", assemble)
            counts = self._call(
                "build.global_count_buffers",
                lambda: torch.tensor(
                    [len(current.global_ids), len(result.pairs), len(targets)],
                    dtype=torch.int64,
                ),
            )
            per_rank = self._call(
                "build.count_receive_buffers",
                lambda: [torch.empty_like(counts) for _ in range(self.world_size)],
            )
            self._runtime._collective(
                lambda: dist.all_gather(per_rank, counts, group=self._runtime.group)
            )

            def publish() -> None:
                totals = tuple(
                    sum(int(row[column]) for row in per_rank) for column in range(3)
                )
                if any(value >= 1 << 63 for value in totals):
                    raise ValueError(
                        "resource limit exceeded: global counts exceed int64"
                    )
                result._global_counts = cast(tuple[int, int, int], totals)
                result.diagnostics.update(
                    global_atoms=totals[0],
                    global_edges=totals[1],
                    global_halo_nodes=totals[2],
                    owned_imbalance=max(int(row[0]) for row in per_rank)
                    * self.world_size
                    / max(1, totals[0]),
                    edge_imbalance=max(int(row[1]) for row in per_rank)
                    * self.world_size
                    / max(1, totals[1]),
                    local_timings_seconds={
                        "migration_and_partition": migrated_at - started,
                        "halo_exchange": halo_at - migrated_at,
                        "search": searched_at - halo_at,
                        "assembly_and_publication": time.perf_counter() - searched_at,
                        "total": time.perf_counter() - started,
                    },
                )

            self._call("build.publish", publish)
            self._epoch = current.epoch
            return result

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._runtime.close()

    def __enter__(self) -> DistributedNeighborPlan:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@dataclass
class GatheredNeighborResult:
    quantities: str
    _values: dict[str, Tensor]
    pairs: Tensor
    shifts: Tensor
    owned_global_ids: Tensor
    row_ptr: Tensor
    diagnostics: dict[str, Any]

    @property
    def values(self) -> tuple[Tensor, ...]:
        return tuple(self._values[q] for q in self.quantities)

    def quantity(self, name: str) -> Tensor:
        return self._values[name]


@dataclass
class DistributedNeighborResult:
    _plan: DistributedNeighborPlan
    quantities: str
    _values: dict[str, Tensor]
    owned: OwnedAtoms
    pairs: Tensor
    shifts: Tensor
    source_local: Tensor
    target_local: Tensor
    target_positions: Tensor
    target_records: Tensor
    row_ptr: Tensor
    diagnostics: dict[str, Any]
    deterministic: bool
    _global_counts: tuple[int, int, int] = (0, 0, 0)

    @property
    def values(self) -> tuple[Tensor, ...]:
        return tuple(self._values[q] for q in self.quantities)

    def quantity(self, name: str) -> Tensor:
        return self._values[name]

    @property
    def owned_global_ids(self) -> Tensor:
        return self.owned.global_ids

    @property
    def target_global_ids(self) -> Tensor:
        return self.target_records[:, 0]

    @property
    def target_owner_ranks(self) -> Tensor:
        return self.target_records[:, 1]

    @property
    def target_owner_slots(self) -> Tensor:
        return self.target_records[:, 2]

    @property
    def target_images(self) -> Tensor:
        return self.target_records[:, 6:9]

    @property
    def target_wraps(self) -> Tensor:
        return self.target_records[:, 3:6]

    @property
    def migration_map(self) -> Tensor:
        """Origin group rank and input-shard slot for each current owned row."""
        return torch.column_stack((self.owned.origin_ranks, self.owned.origin_slots))

    def gather(
        self,
        *,
        destination: Literal["cpu"] = "cpu",
        root: int = 0,
        max_bytes: int | None = None,
    ) -> GatheredNeighborResult:
        """Collectively gather to root; nonroots receive empty gradient anchors.

        Call backward on all ranks for differentiable gathered geometry. Root
        output is lexicographic, with zero-degree source identities in CSR.
        """
        with self._plan._lock:
            return self._gather(destination=destination, root=root, max_bytes=max_bytes)

    def _gather(
        self,
        *,
        destination: Literal["cpu"] = "cpu",
        root: int = 0,
        max_bytes: int | None = None,
    ) -> GatheredNeighborResult:
        """Explicit collective gather; nonroot results contain empty tensors.

        Differentiable gathered losses require backward on every rank; sum an
        empty returned geometry tensor on nonroots. Gathering never detaches
        coordinates or implicitly averages gradients. Root ordering is fully
        lexicographic and includes zero-degree source identities in CSR rows.
        """
        plan, runtime = self._plan, self._plan._runtime
        budget = plan._call(
            "gather.budget",
            lambda: plan.budget.gather_bytes if max_bytes is None else max_bytes,
        )
        error = None
        if (
            destination != "cpu"
            or isinstance(root, bool)
            or not isinstance(root, int)
            or not 0 <= root < runtime.size
        ):
            error = "destination must be cpu and root must be a valid group rank"
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            error = "gather budget must be a nonnegative integer"
        runtime.agree("gather.validate", error, (destination, root, self.quantities))
        runtime.agree("gather.result", metadata=(self.owned.epoch, self._global_counts))
        # Counts/bytes are small replicated metadata, never atom payloads.
        atoms, edges, _ = self._global_counts
        requested = atoms * 64 + edges * (256 + 8 * self.owned.positions.element_size())
        runtime.agree(
            "gather.preflight",
            f"resource limit exceeded: gathered result needs {requested} bytes, limit {budget}"
            if requested > budget
            else None,
        )

        def rows(value: Tensor) -> Tensor:
            send = tuple(
                len(value) if peer == root else 0 for peer in range(runtime.size)
            )
            recv = runtime.counts(send)
            contiguous, indices = plan._call(
                "gather.buffers",
                lambda: (
                    value.contiguous(),
                    torch.arange(len(value), dtype=torch.int64),
                ),
            )
            return runtime.exchange(contiguous, indices, send, recv, max_bytes=budget)

        pairs, shifts, ids = (
            rows(self.pairs),
            rows(self.shifts),
            rows(self.owned_global_ids),
        )
        values = {"P": pairs, "S": shifts, "i": pairs[:, 0], "j": pairs[:, 1]}
        for name in ("D", "d"):
            if name in self._values:
                values[name] = rows(self._values[name])

        def assemble() -> GatheredNeighborResult:
            order = _key_order(pairs, shifts)
            selected = {name: value[order] for name, value in values.items()}
            owned_ids = torch.sort(ids).values
            source_slots = torch.searchsorted(
                owned_ids, selected["P"][:, 0].contiguous()
            )
            degrees = torch.bincount(source_slots, minlength=len(owned_ids))
            ptr = torch.cat((torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)))
            return GatheredNeighborResult(
                self.quantities,
                selected,
                selected["P"],
                selected["S"],
                owned_ids,
                ptr,
                {
                    **self.diagnostics,
                    "gather_root": root,
                    "gather_bytes_estimate": requested,
                },
            )

        return plan._call("gather.assemble", assemble)


def sum_cell_gradients(local_gradient: Tensor, *, group: ProcessGroup | None) -> Tensor:
    """Explicit SUM of rank-local cell contributions, without DDP averaging.

    This helper is collective and differentiable through one communication
    backward. Do not also SUM a shared parameter with DDP afterwards.
    """
    runtime = Runtime(group)
    try:
        error = None
        if (
            not isinstance(local_gradient, Tensor)
            or local_gradient.device.type != "cpu"
            or local_gradient.shape != (3, 3)
            or local_gradient.dtype not in (torch.float32, torch.float64)
        ):
            error = (
                "cell gradient must be a CPU float32/float64 tensor with shape (3, 3)"
            )
        runtime.agree("cell_gradient.validate", error)
        counts = (1,) * runtime.size
        payload: Tensor | None = None
        rows: Tensor | None = None
        error = None
        try:
            payload = local_gradient.reshape(1, 3, 3).contiguous()
            rows = torch.zeros(runtime.size, dtype=torch.int64)
        except Exception as exc:
            error = (
                f"cell gradient buffer allocation failed: {type(exc).__name__}: {exc}"
            )
        runtime.agree("cell_gradient.buffers", error)
        assert payload is not None and rows is not None
        received = runtime.exchange(
            payload,
            rows,
            counts,
            counts,
        )
        return received.sum(0)
    finally:
        runtime.close()
