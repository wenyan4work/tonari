from __future__ import annotations

import secrets
import struct
import sys
import threading
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.distributed import ProcessGroup


class DistributedError(RuntimeError):
    """A collective validation, allocation, or transport failure."""


_MAX_INT64 = (1 << 63) - 1
_MAX_DIAGNOSTIC = 1024
_DEFAULT_MAX_BYTES = 1 << 34


def _metadata(value: object, depth: int = 0, budget: list[int] | None = None) -> object:
    """Freeze bounded small metadata using value and binary64 bits, without hashing it."""
    if budget is None:
        budget = [65536]
    if depth > 12:
        raise ValueError("metadata nesting exceeds 12 levels")
    budget[0] -= 16
    if isinstance(value, str):
        budget[0] -= 4 * len(value)
    elif isinstance(value, bytes):
        budget[0] -= len(value)
    elif isinstance(value, int):
        if value.bit_length() > 1024:
            raise ValueError("metadata integer is too large")
        budget[0] -= (value.bit_length() + 7) // 8
    if budget[0] < 0:
        raise ValueError("metadata exceeds the 65536-byte budget")
    if value is None or isinstance(value, (str, bytes, bool, int)):
        return (type(value).__name__, value)
    if isinstance(value, float):
        return ("float64", struct.pack("=d", value))
    if isinstance(value, (tuple, list)):
        if len(value) > 1024:
            raise ValueError("metadata contains too many items")
        return (
            type(value).__name__,
            tuple(_metadata(x, depth + 1, budget) for x in value),
        )
    if isinstance(value, dict):
        if len(value) > 1024 or not all(isinstance(k, str) for k in value):
            raise ValueError("metadata dictionaries require at most 1024 string keys")
        budget[0] -= sum(4 * len(k) + 16 for k in value)
        if budget[0] < 0:
            raise ValueError("metadata exceeds the 65536-byte budget")
        return (
            "dict",
            tuple((k, _metadata(value[k], depth + 1, budget)) for k in sorted(value)),
        )
    raise TypeError(
        "metadata must contain only small built-in scalar and container values"
    )


def _counts(values: Sequence[int], size: int) -> tuple[int, ...]:
    if len(values) != size:
        raise ValueError(f"counts must contain one entry for each of {size} peers")
    result: list[int] = []
    total = 0
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("counts must be nonnegative Python integers")
        if value > _MAX_INT64 or total > _MAX_INT64 - value:
            raise ValueError("counts exceed the int64 range")
        result.append(value)
        total += value
    return tuple(result)


class _Lease:
    """Keep a private communication context alive through an autograd graph."""

    def __init__(self, runtime: Runtime) -> None:
        self.runtime: Runtime | None = runtime
        runtime._acquire_lease()

    def __del__(self) -> None:
        runtime, self.runtime = self.runtime, None
        if runtime is not None:
            runtime._release_lease()


class _ExchangeRows(Function):
    @staticmethod
    def forward(
        ctx: Any,
        data: Tensor,
        rows: Tensor,
        selected: Tensor,
        received: Tensor,
        runtime: Runtime,
        send: tuple[int, ...],
        recv: tuple[int, ...],
        anchor: Tensor,
        exchange_id: int,
    ) -> Tensor:
        del anchor
        ctx.runtime = runtime
        ctx.send = send
        ctx.recv = recv
        ctx.input_shape = tuple(data.shape)
        ctx.exchange_id = exchange_id
        ctx.save_for_backward(rows)
        # The lease persists while this autograd node is retained, including
        # repeated backward with retain_graph=True and a logically closed plan.
        ctx.lease = _Lease(runtime)
        runtime._exchange_payload(received, selected, recv, send)
        return received

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Any, ...]:
        runtime: Runtime = ctx.runtime
        (rows,) = ctx.saved_tensors
        with runtime._lock:
            runtime._ensure_live(allow_closed=True)
            error: str | None = None
            gradient: Tensor | None = None
            returned: Tensor | None = None
            incoming: Tensor | None = None
            try:
                incoming = grad_output.contiguous()
                returned = torch.empty(
                    (sum(ctx.send), *ctx.input_shape[1:]),
                    dtype=grad_output.dtype,
                    device="cpu",
                )
                gradient = torch.zeros(
                    ctx.input_shape, dtype=grad_output.dtype, device="cpu"
                )
            except Exception as exc:
                error = (
                    f"backward buffer allocation failed: {type(exc).__name__}: {exc}"
                )
            # Detect different backward graph orders before matching typed
            # payload collectives; exchanging gradients for unrelated builds
            # can otherwise corrupt results even when their shapes agree.
            runtime._agree(
                "exchange.backward.allocate",
                error,
                metadata=(
                    ctx.exchange_id,
                    str(grad_output.dtype),
                    tuple(grad_output.shape[1:]),
                ),
                allow_closed=True,
            )
            assert (
                incoming is not None and returned is not None and gradient is not None
            )
            runtime._exchange_payload(returned, incoming, ctx.send, ctx.recv)
            # Every repeated selected row is a separate communicated image and
            # contributes independently to the original position gradient.
            error = None
            try:
                gradient.index_add_(0, rows, returned)
            except Exception as exc:
                error = f"backward accumulation failed: {type(exc).__name__}: {exc}"
            runtime._agree(
                "exchange.backward.scatter",
                error,
                metadata=(
                    ctx.exchange_id,
                    str(grad_output.dtype),
                    tuple(grad_output.shape[1:]),
                ),
                allow_closed=True,
            )
            return gradient, None, None, None, None, None, None, None, None


class Runtime:
    """Blocking, group-local CPU/Gloo transport with checked collective phases.

    Construction is collective over the caller's existing group. All ranks in
    overlapping groups must construct runtimes in the same order. Each runtime
    owns a separate Gloo context, while the original process group is borrowed.
    Methods within a context, and autograd backward traversals using it, must be
    invoked in matching order on every participating rank, including empty ranks.
    Backend process loss and communicator failure are reported, not recovered.
    """

    def __init__(self, group: ProcessGroup | None) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise DistributedError("a caller-initialized process group is required")
        if dist.get_rank(group) < 0:
            raise DistributedError("the caller must be a member of the process group")
        if str(dist.get_backend(group)).lower() != "gloo":
            raise DistributedError("the CPU distributed runtime requires a Gloo group")
        caller = group if group is not None else dist.group.WORLD
        if caller is None:
            raise DistributedError("a caller-initialized process group is required")
        members = dist.get_process_group_ranks(caller)
        rank = dist.get_rank(caller)
        size = dist.get_world_size(caller)
        self._lock = threading.RLock()
        self._closed = False
        self._broken = False
        self._leases = 0
        self._sequence = 0

        # torch.new_group(use_local_synchronization=True) selects its internal
        # store prefix using each process's local process-group count. That
        # count can differ among caller-group members with unrelated subgroup
        # histories, causing a hang. The pinned Torch release exposes the same
        # helper used by new_group and accepts a caller-supplied group name.
        # Agree a fresh opaque name *over the caller group* first, then create
        # the private Gloo context on its store with the caller's rank order.
        c10d = dist.distributed_c10d
        error: str | None = None
        store: Any = None
        timeout: Any = None
        token: str | None = None
        try:
            for name in (
                "_new_process_group_helper",
                "_get_process_group_store",
                "_world",
                "GroupName",
            ):
                if not hasattr(c10d, name):
                    raise RuntimeError(
                        f"Torch does not provide required distributed capability {name}"
                    )
            store = c10d._get_process_group_store(caller)
            backend = caller._get_backend(torch.device("cpu"))
            while hasattr(backend, "wrapped_pg"):
                backend = backend.wrapped_pg
            timeout = backend.options._timeout
            if rank == 0:
                token = secrets.token_hex(16)
        except Exception as exc:
            error = f"Gloo context setup failed: {type(exc).__name__}: {exc}"
        records: list[Any] = [None] * size
        try:
            dist.all_gather_object(records, (members, error, token), group=caller)
        except Exception as exc:
            raise DistributedError(
                f"Gloo context agreement failed: {type(exc).__name__}: {exc}"
            ) from exc
        failures = [
            (i, record[1]) for i, record in enumerate(records) if record[1] is not None
        ]
        if failures:
            detail = "; ".join(f"rank {i}: {message}" for i, message in failures)
            raise DistributedError(f"collective Gloo context setup failed: {detail}")
        if any(record[0] != members for record in records):
            raise DistributedError("caller group members disagree on rank order")
        token = records[0][2]
        if not isinstance(token, str):
            raise DistributedError("caller group did not provide a Gloo context name")
        try:
            private, _ = c10d._new_process_group_helper(
                size,
                rank,
                members,
                dist.Backend.GLOO,
                store,
                c10d.GroupName("tonari-" + token),
                timeout=timeout,
                group_desc="tonari-cpu-runtime",
            )
            if private is None or private == dist.GroupMember.NON_GROUP_MEMBER:
                raise RuntimeError("private Gloo context does not contain this rank")
            # new_group adds this mapping after calling the same helper.
            c10d._world.pg_group_ranks[private] = {
                global_rank: local_rank
                for local_rank, global_rank in enumerate(members)
            }
        except Exception as exc:
            raise DistributedError(
                f"Gloo communication context creation failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._group: ProcessGroup | None = private
        self.rank = dist.get_rank(private)
        self.size = dist.get_world_size(private)
        if self.rank != rank or self.size != size:
            dist.destroy_process_group(private)
            self._group = None
            raise DistributedError(
                "private context changed the caller's group rank order"
            )

    @property
    def group(self) -> ProcessGroup:
        self._ensure_live()
        assert self._group is not None
        return self._group

    def _ensure_live(self, *, allow_closed: bool = False) -> None:
        if self._broken:
            raise DistributedError("the Gloo communication context is broken")
        if self._group is None or (self._closed and not allow_closed):
            raise DistributedError("the Gloo communication context is closed")

    def _collective(self, operation: Any) -> None:
        try:
            operation()
        except Exception as exc:
            # Once a backend collective fails, peers may have failed or left the
            # communicator. Never attempt a second diagnostic collective here.
            self._broken = True
            raise DistributedError(
                f"Gloo collective failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _agree(
        self,
        stage: str,
        error: str | None = None,
        metadata: object = None,
        *,
        allow_closed: bool = False,
    ) -> None:
        self._ensure_live(allow_closed=allow_closed)
        frozen: object = None
        try:
            if not isinstance(stage, str) or not stage or len(stage) > 128:
                raise ValueError(
                    "stage must be a nonempty string of at most 128 characters"
                )
            if error is not None and not isinstance(error, str):
                raise TypeError("error must be a string or None")
            frozen = _metadata(metadata)
        except Exception as exc:
            stage = stage[:128] if isinstance(stage, str) and stage else "invalid-stage"
            error = f"invalid collective metadata: {type(exc).__name__}: {exc}"
        if error is not None:
            error = error[:_MAX_DIAGNOSTIC]
        local = (self._sequence, stage, error, frozen)
        self._sequence += 1
        records: list[Any] = [None] * self.size
        assert self._group is not None
        self._collective(
            lambda: dist.all_gather_object(records, local, group=self._group)
        )
        phases = [(item[0], item[1]) for item in records]
        if any(phase != phases[0] for phase in phases[1:]):
            raise DistributedError(f"collective phase mismatch: {phases}")
        failures = [
            (rank, item[2]) for rank, item in enumerate(records) if item[2] is not None
        ]
        if failures:
            detail = "; ".join(f"rank {rank}: {message}" for rank, message in failures)
            raise DistributedError(f"collective {stage} failed: {detail}")
        mismatched = [
            rank for rank, item in enumerate(records) if item[3] != records[0][3]
        ]
        if mismatched:
            raise DistributedError(
                f"collective {stage} metadata mismatch: ranks {mismatched} differ from rank 0; "
                f"rank 0={records[0][3]!r:.256}, rank {mismatched[0]}={records[mismatched[0]][3]!r:.256}"
            )

    def agree(
        self, stage: str, error: str | None = None, metadata: object = None
    ) -> None:
        """Raise the same rank-attributed failure on every participating rank."""
        with self._lock:
            self._agree(stage, error, metadata)

    def counts(self, send_counts: Sequence[int]) -> tuple[int, ...]:
        """Exchange one checked int64 row count with every peer, including self."""
        with self._lock:
            self._ensure_live()
            error: str | None = None
            send: Tensor | None = None
            recv: Tensor | None = None
            try:
                counts = _counts(send_counts, self.size)
                send = torch.tensor(counts, dtype=torch.int64, device="cpu")
                recv = torch.empty(self.size, dtype=torch.int64, device="cpu")
            except Exception as exc:
                error = f"count preparation failed: {type(exc).__name__}: {exc}"
            self._agree("counts.prepare", error)
            assert send is not None and recv is not None and self._group is not None
            self._collective(
                lambda: dist.all_to_all_single(
                    recv,
                    send,
                    output_split_sizes=[1] * self.size,
                    input_split_sizes=[1] * self.size,
                    group=self._group,
                )
            )
            values = tuple(int(v) for v in recv.tolist())
            # Individual peer counts are nonnegative by construction; a sum
            # can still overflow int64 even when every sender was valid.
            local_error = None
            try:
                _counts(values, self.size)
            except (TypeError, ValueError) as exc:
                local_error = str(exc)
            self._agree("counts.receive", local_error)
            return values

    def _exchange_payload(
        self,
        output: Tensor,
        input: Tensor,
        recv: tuple[int, ...],
        send: tuple[int, ...],
    ) -> None:
        self._ensure_live(allow_closed=True)
        assert self._group is not None
        self._collective(
            lambda: dist.all_to_all_single(
                output,
                input,
                output_split_sizes=list(recv),
                input_split_sizes=list(send),
                group=self._group,
            )
        )

    def exchange(
        self,
        data: Tensor,
        send_rows: Tensor,
        send_counts: Sequence[int],
        recv_counts: Sequence[int],
        *,
        track_grad: bool = False,
        max_bytes: int = _DEFAULT_MAX_BYTES,
    ) -> Tensor:
        """Exchange selected rows and optionally attach a collective adjoint.

        Rows must already be grouped by destination. Count and payload
        validation is collective. If any rank requests tracking or has
        ``data.requires_grad``, all ranks get an autograd anchor, including
        ranks with empty payloads or nondifferentiable local inputs. All ranks
        must then participate in the corresponding backward in the same order.
        """
        with self._lock:
            self._ensure_live()
            error: str | None = None
            metadata: object = None
            grad_enabled = torch.is_grad_enabled()
            send: tuple[int, ...] = ()
            recv: tuple[int, ...] = ()
            try:
                if not isinstance(data, Tensor) or data.device.type != "cpu":
                    raise ValueError("data must be a CPU tensor")
                if (
                    data.layout != torch.strided
                    or data.ndim < 1
                    or not data.is_contiguous()
                ):
                    raise ValueError(
                        "data must be a contiguous strided tensor with a row dimension"
                    )
                if not isinstance(send_rows, Tensor) or send_rows.device.type != "cpu":
                    raise ValueError("send_rows must be a CPU tensor")
                if (
                    send_rows.dtype != torch.int64
                    or send_rows.ndim != 1
                    or not send_rows.is_contiguous()
                ):
                    raise ValueError("send_rows must be a contiguous int64 vector")
                send, recv = (
                    _counts(send_counts, self.size),
                    _counts(recv_counts, self.size),
                )
                if len(send_rows) != sum(send):
                    raise ValueError("send_rows length must equal total send counts")
                if send_rows.numel() and (
                    int(send_rows.min()) < 0 or int(send_rows.max()) >= data.shape[0]
                ):
                    raise ValueError("send_rows contains an out-of-range row")
                if not isinstance(track_grad, bool):
                    raise TypeError("track_grad must be bool")
                if (
                    isinstance(max_bytes, bool)
                    or not isinstance(max_bytes, int)
                    or max_bytes < 0
                ):
                    raise ValueError("max_bytes must be a nonnegative integer")
                row_elements = 1
                for dimension in data.shape[1:]:
                    row_elements *= dimension
                row_bytes = row_elements * data.element_size()
                requested_bytes = (sum(send) + sum(recv)) * row_bytes + len(
                    send_rows
                ) * 8
                if requested_bytes > min(max_bytes, sys.maxsize):
                    raise ValueError(
                        f"resource limit exceeded: transport buffers need {requested_bytes} bytes, "
                        f"limit {min(max_bytes, sys.maxsize)}"
                    )
                if track_grad and not grad_enabled:
                    raise ValueError("track_grad requires enabled autograd")
                metadata = (
                    str(data.dtype),
                    tuple(data.shape[1:]),
                    grad_enabled,
                )
            except Exception as exc:
                error = f"exchange validation failed: {type(exc).__name__}: {exc}"
            self._agree("exchange.validate", error, metadata)
            actual_recv = self.counts(send)
            error = (
                None
                if actual_recv == recv
                else f"receive counts {recv} do not match {actual_recv}"
            )
            self._agree("exchange.counts", error)
            selected: Tensor | None = None
            output: Tensor | None = None
            rows: Tensor | None = None
            flags: Tensor | None = None
            try:
                with torch.no_grad():
                    rows = send_rows.clone()
                    selected = data.index_select(0, rows)
                    output = torch.empty(
                        (sum(recv), *data.shape[1:]), dtype=data.dtype, device="cpu"
                    )
                    flags = torch.tensor(
                        [int(grad_enabled and (track_grad or data.requires_grad))],
                        dtype=torch.int32,
                    )
            except Exception as exc:
                error = (
                    f"transport buffer allocation failed: {type(exc).__name__}: {exc}"
                )
            self._agree("exchange.allocate", error)
            assert (
                selected is not None
                and output is not None
                and rows is not None
                and flags is not None
            )
            assert self._group is not None
            self._collective(
                lambda: dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self._group)
            )
            global_tracking = bool(flags.item())
            grad_error = None
            if global_tracking and not (data.is_floating_point() or data.is_complex()):
                grad_error = "gradient tracking requires floating or complex payloads"
            elif global_tracking:
                # Backward needs a reverse receive buffer, an optional contiguous
                # incoming gradient and the gradient in the original row layout.
                backward_bytes = (
                    sum(send) + sum(recv) + data.shape[0]
                ) * row_bytes + len(send_rows) * 8
                if backward_bytes > min(max_bytes, sys.maxsize):
                    grad_error = (
                        f"resource limit exceeded: transport backward buffers need {backward_bytes} bytes, "
                        f"limit {min(max_bytes, sys.maxsize)}"
                    )
            self._agree("exchange.gradient", grad_error)
            if global_tracking:
                anchor: Tensor | None = None
                error = None
                try:
                    # Adding zero to data could flush represented subnormals.
                    # This separate input forces a graph even for empty and
                    # otherwise nondifferentiable participating ranks.
                    anchor = torch.zeros(
                        (), dtype=data.dtype, device="cpu", requires_grad=True
                    )
                except Exception as exc:
                    error = f"autograd anchor allocation failed: {type(exc).__name__}: {exc}"
                self._agree("exchange.anchor", error)
                assert anchor is not None
                return cast(
                    Tensor,
                    _ExchangeRows.apply(  # type: ignore[no-untyped-call]
                        data,
                        rows,
                        selected,
                        output,
                        self,
                        send,
                        recv,
                        anchor,
                        self._sequence,
                    ),
                )
            self._exchange_payload(output, selected, recv, send)
            return output

    def _acquire_lease(self) -> None:
        with self._lock:
            self._ensure_live(allow_closed=True)
            self._leases += 1

    def _release_lease(self) -> None:
        with self._lock:
            self._leases -= 1
            if self._leases == 0 and self._closed:
                self._destroy_private()

    def _destroy_private(self) -> None:
        group, self._group = self._group, None
        if group is not None and dist.is_initialized():
            # Only the private group is destroyed; the caller-owned group is
            # never touched. __del__ may run during interpreter shutdown.
            try:
                dist.destroy_process_group(group)
            except (ValueError, RuntimeError):
                if not self._broken:
                    raise

    def close(self) -> None:
        """Close this runtime without destroying its borrowed caller group.

        Live autograd graphs retain the private context for their backward;
        its destruction is deferred until the final graph lease is released.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._leases == 0:
                self._destroy_private()

    def __enter__(self) -> Runtime:
        self._ensure_live()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
