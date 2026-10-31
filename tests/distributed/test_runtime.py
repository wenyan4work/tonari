from __future__ import annotations

import gc
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tonari.distributed._runtime import DistributedError, Runtime


def _same_failure(
    group: dist.ProcessGroup, call: Callable[[], object], match: str
) -> str:
    try:
        call()
    except DistributedError as exc:
        message = str(exc)
    else:
        raise AssertionError(f"expected collective failure containing {match!r}")
    assert match in message
    gathered: list[str] = [""] * dist.get_world_size(group)
    dist.all_gather_object(gathered, message, group=group)
    assert all(item == gathered[0] for item in gathered), gathered
    return message


def _worker(rank: int, size: int, path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=45),
    )
    subgroup = None
    singleton = None
    try:
        # Reversing the group rank order exposes accidental assumptions that
        # group ranks and global ranks are interchangeable.
        subgroup = dist.new_group(
            ranks=list(reversed(range(size))),
            backend="gloo",
            sort_ranks=False,
            timeout=timedelta(seconds=45),
        )
        local = size - rank - 1
        # A rank-local preexisting group makes PyTorch's registered-group
        # histories differ among members of the caller subgroup. Creating a
        # private context must not rely on those local counts.
        if size > 1 and rank == 0:
            singleton = dist.new_group(
                ranks=[0],
                backend="gloo",
                use_local_synchronization=True,
                timeout=timedelta(seconds=45),
            )
        dist.barrier(group=subgroup)
        histories: list[int] = [0] * size
        dist.all_gather_object(
            histories, len(dist.distributed_c10d._world.pg_names), group=subgroup
        )
        if size > 1:
            assert len(set(histories)) > 1
        # A newly created context needs a fresh rendezvous prefix even after
        # earlier private contexts with identical members are destroyed.
        previous = Runtime(subgroup)
        previous.agree("first-incarnation")
        previous.close()
        replacement = Runtime(subgroup)
        replacement.agree("second-incarnation")
        replacement.close()
        first = Runtime(subgroup)
        second = Runtime(subgroup)
        third = Runtime(subgroup)
        assert first.rank == second.rank == third.rank == local
        assert first.size == second.size == third.size == size

        # Agree on complete values, including signed-zero binary64 metadata.
        second.agree("same", metadata=("value", {"float": 1.25}, b"abc"))
        error_rank = min(1, size - 1)
        failure = _same_failure(
            subgroup,
            lambda: second.agree(
                "injected", error="bad input" if local == error_rank else None
            ),
            "bad input",
        )
        assert f"rank {error_rank}" in failure
        second.agree("recovered")
        if size > 1:
            _same_failure(
                subgroup,
                lambda: second.agree(
                    "mismatch", metadata=(0.0 if local == 0 else -0.0,)
                ),
                "metadata mismatch",
            )
            _same_failure(
                subgroup,
                lambda: second.agree("first" if local == 0 else "second"),
                "phase mismatch",
            )
        second.agree("after-mismatch")

        # Two independently named contexts may execute from threads in the
        # opposite order across ranks without cross-matching collectives.
        thread_errors: list[BaseException] = []
        start = threading.Barrier(2)

        def parallel_context(runtime: Runtime, name: str) -> None:
            try:
                start.wait(timeout=10)
                runtime.agree(name, metadata=(name, size))
                counts = [0] * size
                counts[local] = 1
                assert runtime.counts(counts) == tuple(counts)
            except BaseException as exc:
                thread_errors.append(exc)

        threads = [
            threading.Thread(target=parallel_context, args=(second, "A")),
            threading.Thread(target=parallel_context, args=(third, "B")),
        ]
        if local % 2:
            threads.reverse()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert not any(thread.is_alive() for thread in threads)
        assert not thread_errors, thread_errors

        # Input to one destination can include repeated rows; rank 0's last
        # peer receives no rows, including the all-zero-size case at size 1.
        row_count = 0 if local == size - 1 and size > 1 else 2
        values = (
            torch.tensor(
                [
                    [local * 10.0, local * 10.0 + 1],
                    [local * 10.0 + 2, local * 10.0 + 3],
                ][:row_count],
                dtype=torch.float64,
            )
            .reshape(row_count, 2)
            .requires_grad_(local % 2 == 0)
        )
        counts = [
            0 if row_count == 0 or dest == size - 1 else 2 for dest in range(size)
        ]
        if size == 1:
            counts = [2]
        row_values = [0 for count in counts for _ in range(count)]
        rows = torch.tensor(row_values, dtype=torch.int64)
        recv = first.counts(counts)
        expected_recv = tuple(
            0
            if source == size - 1 and size > 1 or local == size - 1 and size > 1
            else 2
            for source in range(size)
        )
        assert recv == expected_recv
        output = first.exchange(values, rows, counts, recv, track_grad=local == 0)
        assert output.requires_grad
        expected_rows = [
            [source * 10.0, source * 10.0 + 1]
            for source, number in enumerate(recv)
            for _ in range(number)
        ]
        torch.testing.assert_close(
            output, torch.tensor(expected_rows, dtype=torch.float64).reshape(-1, 2)
        )
        loss = output.sum() * (local + 1)
        # Logical close cannot destroy the context until every retained graph
        # has released it, including a second backward with retain_graph.
        first.close()
        loss.backward(retain_graph=True)
        if values.requires_grad:
            expected_gradient = torch.zeros_like(values)
            if row_count:
                expected_gradient[0] = sum(
                    2 * (dest + 1) for dest, number in enumerate(counts) if number
                )
            torch.testing.assert_close(values.grad, expected_gradient)
            values.grad = None
        loss.backward()
        if values.requires_grad:
            torch.testing.assert_close(values.grad, expected_gradient)
        with pytest.raises(DistributedError, match="closed"):
            first.agree("closed")
        assert first._group is not None and first._leases == 1
        del output, loss
        gc.collect()
        assert first._group is None and first._leases == 0
        # Both the caller subgroup and WORLD remain operational.
        value = torch.tensor([local], dtype=torch.int64)
        dist.all_reduce(value, group=subgroup)
        assert value.item() == size * (size - 1) // 2

        # The remaining context is usable after recoverable per-rank failures.
        self_counts = tuple(int(peer == local) for peer in range(size))
        assert second.counts(self_counts) == self_counts
        invalid_counts = list(self_counts)
        if local == error_rank:
            invalid_counts[local] = -1
        _same_failure(subgroup, lambda: second.counts(invalid_counts), "nonnegative")
        scalar = torch.tensor([[local]], dtype=torch.int64)
        valid_rows = torch.tensor([0], dtype=torch.int64)
        bad_rows = torch.tensor([1 if local == error_rank else 0], dtype=torch.int64)
        _same_failure(
            subgroup,
            lambda: second.exchange(scalar, bad_rows, self_counts, self_counts),
            "out-of-range",
        )
        invalid_recv = list(self_counts)
        if local == error_rank:
            invalid_recv[local] += 1
        _same_failure(
            subgroup,
            lambda: second.exchange(scalar, valid_rows, self_counts, invalid_recv),
            "receive counts",
        )
        _same_failure(
            subgroup,
            lambda: second.exchange(
                scalar,
                valid_rows,
                self_counts,
                self_counts,
                max_bytes=0 if local == error_rank else 1024,
            ),
            "resource limit exceeded",
        )
        if size > 1:
            incompatible = scalar.to(torch.float32) if local == error_rank else scalar
            _same_failure(
                subgroup,
                lambda: second.exchange(
                    incompatible, valid_rows, self_counts, self_counts
                ),
                "metadata mismatch",
            )
        answer = second.exchange(scalar, valid_rows, self_counts, self_counts)
        assert answer.item() == local and not answer.requires_grad
        with torch.no_grad():
            float_value = scalar.to(torch.float64).requires_grad_()
            no_grad = second.exchange(float_value, valid_rows, self_counts, self_counts)
            assert not no_grad.requires_grad
        # Distinct empty data/empty indices must still enter the typed payload.
        empty_counts = (0,) * size
        empty = second.exchange(
            torch.empty((0, 3), dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            empty_counts,
            empty_counts,
        )
        assert empty.shape == (0, 3)
        # Two live graphs may have identical tensor shapes. A different
        # backward order must fail collectively instead of mixing gradients.
        if size > 1:
            x = scalar.to(torch.float64).requires_grad_()
            first_graph = second.exchange(
                x, valid_rows, self_counts, self_counts, track_grad=True
            )
            second_graph = second.exchange(
                x, valid_rows, self_counts, self_counts, track_grad=True
            )
            chosen = first_graph if local == 0 else second_graph
            _same_failure(
                subgroup, lambda: chosen.sum().backward(), "metadata mismatch"
            )
        second.close()
        third.close()
        dist.barrier(group=subgroup)
    finally:
        if singleton is not None:
            dist.destroy_process_group(singleton)
        if subgroup is not None:
            dist.destroy_process_group(subgroup)
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_group_runtime_and_adjoint(size: int, tmp_path: Path) -> None:
    mp.spawn(_worker, args=(size, str(tmp_path / "store")), nprocs=size, join=True)


def test_requires_caller_initialized_group() -> None:
    if not dist.is_initialized():
        with pytest.raises(DistributedError, match="caller-initialized"):
            Runtime(None)


def _subgroup_worker(rank: int, size: int, path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=45),
    )
    members = [size - 1, 0]
    subgroup = dist.new_group(
        ranks=members, backend="gloo", sort_ranks=False, timeout=timedelta(seconds=45)
    )
    try:
        if rank in members:
            runtime = Runtime(subgroup)
            assert runtime.rank == members.index(rank)
            runtime.agree("only-subgroup-members", metadata=tuple(members))
            sends = tuple(int(peer == runtime.rank) for peer in range(2))
            assert runtime.counts(sends) == sends
            runtime.close()
        # Nonmembers did not enter Runtime construction or its collectives.
        dist.barrier()
    finally:
        dist.destroy_process_group(subgroup)
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [3, 4])
def test_only_subgroup_members_join_runtime(size: int, tmp_path: Path) -> None:
    mp.spawn(
        _subgroup_worker, args=(size, str(tmp_path / "store")), nprocs=size, join=True
    )


def _timeout_worker(rank: int, path: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    runtime = Runtime(dist.group.WORLD)
    try:
        if rank == 1:
            time.sleep(4.2)
        with pytest.raises(DistributedError, match="Gloo collective failed"):
            runtime.agree("deliberately-unmatched")
        # Broken contexts do not try a second diagnostic/transport collective.
        with pytest.raises(DistributedError, match="broken"):
            runtime.counts((0, 0))
    finally:
        runtime.close()
        dist.destroy_process_group()


def test_transport_timeout_marks_context_broken(tmp_path: Path) -> None:
    mp.spawn(_timeout_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True)
