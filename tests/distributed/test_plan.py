from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.support.exact_reference import exact_neighbor_list
from tonari import neighbor_list
from tonari.distributed import (
    DistributedError,
    DistributedNeighborPlan,
    SearchBudget,
    sum_cell_gradients,
)


def _keys(
    pairs: torch.Tensor | np.ndarray, shifts: torch.Tensor | np.ndarray
) -> list[tuple[int, ...]]:
    if isinstance(pairs, torch.Tensor):
        pairs = pairs.numpy()
    if isinstance(shifts, torch.Tensor):
        shifts = shifts.numpy()
    rows = sorted(tuple(map(int, k)) for k in np.column_stack((pairs, shifts)))
    assert len(rows) == len(set(rows)), "duplicate full distributed atom-image keys"
    return rows


def _fixtures() -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]]:
    cases = [
        (
            torch.zeros((1, 3), dtype=torch.float64),
            torch.eye(3, dtype=torch.float64),
            torch.tensor(mask),
            2.5,
        )
        for mask in product((False, True), repeat=3)
    ]
    cases.append(
        (
            torch.zeros((1, 3), dtype=torch.float64),
            torch.diag(torch.tensor([1.0, 2, 4], dtype=torch.float64)),
            torch.ones(3, dtype=torch.bool),
            5.25,
        )
    )
    for axis in range(3):
        cell = torch.zeros((3, 3), dtype=torch.float64)
        cell[axis, axis] = 1
        pbc = torch.zeros(3, dtype=torch.bool)
        pbc[axis] = True
        cases.append((torch.zeros((1, 3), dtype=torch.float64), cell, pbc, 32.5))
    cases.extend(
        [
            (
                torch.zeros((1, 3), dtype=torch.float64),
                torch.tensor(
                    [[4.0, 0, 0], [28, 0.25, 0], [0, 0, 4]], dtype=torch.float64
                ),
                torch.ones(3, dtype=torch.bool),
                0.375,
            ),
            (
                torch.tensor([[13.0, -5, 0], [-16.25, 7, 0]], dtype=torch.float64),
                torch.eye(3, dtype=torch.float64),
                torch.ones(3, dtype=torch.bool),
                2.5,
            ),
            (
                torch.tensor(
                    [[0.0, 0, 0], [0, 0, 0], [0.5, 0, 0]], dtype=torch.float64
                ),
                torch.zeros((3, 3), dtype=torch.float64),
                torch.zeros(3, dtype=torch.bool),
                0.75,
            ),
            (
                torch.zeros((0, 3), dtype=torch.float64),
                torch.zeros((3, 3), dtype=torch.float64),
                torch.zeros(3, dtype=torch.bool),
                1.0,
            ),
        ]
    )
    cases.append(
        (
            torch.empty((0, 3), dtype=torch.float64),
            torch.zeros((3, 3), dtype=torch.float64),
            torch.ones(3, dtype=torch.bool),
            1.0,
        )
    )
    return cases + [
        (positions.float(), cell.float(), pbc, radius)
        for positions, cell, pbc, radius in cases
    ]


def _same_failure(call: object, text: str) -> None:
    with pytest.raises(DistributedError, match=text):
        call()  # type: ignore[operator]


def _worker(rank: int, size: int, path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=60),
    )
    try:
        # Reversed caller group order catches global-rank/owner-rank confusion.
        group = dist.new_group(
            list(reversed(range(size))), backend="gloo", sort_ranks=False
        )
        local_rank = size - rank - 1
        for mode in ("spatial", "replicated"):
            for case_number, (positions, cell, pbc, cutoff) in enumerate(_fixtures()):
                ids = torch.tensor([91, 7, 1009][: len(positions)], dtype=torch.int64)
                selected = torch.arange(len(positions))[
                    (torch.arange(len(positions)) + 1).remainder(size) == local_rank
                ]
                with DistributedNeighborPlan(
                    group=group,
                    cell=cell,
                    pbc=pbc,
                    cutoff=cutoff,
                    mode=mode,
                    algorithm="cell_list" if case_number % 2 else "brute_force",
                ) as plan:
                    owned = plan.distribute(positions[selected], ids[selected])
                    for half, include_self in product((False, True), repeat=2):
                        result = plan.build(
                            owned,
                            quantities="PSDDdij",
                            half_list=half,
                            include_self=include_self,
                            deterministic=True,
                        )
                        owned = result.owned
                        assert result.values[2] is result.values[3]
                        assert result.row_ptr.shape == (
                            len(result.owned_global_ids) + 1,
                        )
                        assert int(result.row_ptr[-1]) == len(result.pairs)
                        assert torch.equal(
                            result.owned_global_ids[result.source_local],
                            result.pairs[:, 0],
                        )
                        assert torch.equal(
                            result.target_global_ids[result.target_local],
                            result.pairs[:, 1],
                        )
                        assert _keys(result.pairs, result.shifts) == [
                            tuple(map(int, (*p, *s)))
                            for p, s in zip(
                                result.pairs.tolist(),
                                result.shifts.tolist(),
                                strict=True,
                            )
                        ]
                        d = (
                            result.target_positions[result.target_local]
                            - owned.positions[result.source_local]
                            + result.shifts.to(cell.dtype) @ cell
                        )
                        torch.testing.assert_close(result.quantity("D"), d)
                        gathered = result.gather(root=size - 1)
                        assert gathered.values[2] is gathered.values[3]
                        if local_rank == size - 1:
                            reference_pairs, reference_shifts = exact_neighbor_list(
                                positions.numpy(),
                                cell.numpy(),
                                pbc.numpy(),
                                cutoff,
                                include_self=include_self,
                            )
                            mapped = ids[torch.from_numpy(reference_pairs)].numpy()
                            expected = _keys(mapped, reference_shifts)
                            if half:
                                expected = [
                                    k
                                    for k in expected
                                    if k <= (k[1], k[0], *(-s for s in k[2:]))
                                ]
                            assert _keys(gathered.pairs, gathered.shifts) == expected, (
                                mode,
                                case_number,
                                half,
                                include_self,
                            )
                            assert gathered.owned_global_ids.tolist() == sorted(
                                ids.tolist()
                            )
                        else:
                            assert gathered.pairs.shape == (0, 2)
                            assert gathered.quantity("D").shape == (0, 3)

        # Differentiable migration and repeated-image halos reduce every target
        # contribution back to its original arbitrary input shard.
        for mode, half, gathered_loss, gradient_case in product(
            ("spatial", "replicated"),
            (False, True),
            (False, True),
            ((1.2, False), (2.5, False), (2.5, True)),
        ):
            cutoff, coincident = gradient_case
            positions = torch.tensor(
                [[0.1, 0.2, 0.3], [0.75, 0.2, 0.3], [1.4, 0.4, 0.2]],
                dtype=torch.float64,
            )
            if coincident:
                positions[1] = positions[0]
            ids = torch.tensor([91, 7, 1009], dtype=torch.int64)
            selected = torch.arange(3)[
                (torch.arange(3) + 1).remainder(size) == local_rank
            ]
            local_positions = positions[selected].clone().requires_grad_()
            cell = torch.eye(3, dtype=torch.float64, requires_grad=True)
            pbc = torch.ones(3, dtype=torch.bool)
            with DistributedNeighborPlan(
                group=group,
                cell=cell,
                pbc=pbc,
                cutoff=cutoff,
                mode=mode,
                algorithm="cell_list",
            ) as plan:
                owned = plan.distribute(local_positions, ids[selected])
                result = plan.build(
                    owned, quantities="PSDd", half_list=half, include_self=True
                )
                active = result.gather(root=0) if gathered_loss else result
                pairs = active.pairs
                loss = (
                    (active.quantity("D").square().sum(1) + 0.3 * active.quantity("d"))
                    * (pairs[:, 0].remainder(7) + 1)
                ).sum()
                loss.backward()
                order = torch.argsort(ids)
                reference_positions = positions[order].clone().requires_grad_()
                reference_cell = torch.eye(3, dtype=torch.float64, requires_grad=True)
                rp, _, rd, rl = neighbor_list(
                    "PSDd",
                    reference_positions,
                    reference_cell,
                    pbc,
                    cutoff,
                    precision="robust",
                    half_list=half,
                    include_self=True,
                )
                reference_loss = (
                    (rd.square().sum(1) + 0.3 * rl)
                    * (ids[order][rp[:, 0]].remainder(7) + 1)
                ).sum()
                reference_loss.backward()
                inverse = torch.argsort(order)
                torch.testing.assert_close(
                    local_positions.grad, reference_positions.grad[inverse[selected]]
                )
                global_cell = sum_cell_gradients(cell.grad, group=group)
                torch.testing.assert_close(global_cell, reference_cell.grad)

        # Checked failures are collective and a failed build does not publish
        # a new epoch, so the same valid input can be retried with more budget.
        cell = torch.eye(3, dtype=torch.float64)
        pbc = torch.ones(3, dtype=torch.bool)
        local_positions = torch.zeros((int(local_rank == 0), 3), dtype=torch.float64)
        ids = torch.full((len(local_positions),), 91, dtype=torch.int64)
        with DistributedNeighborPlan(
            group=group, cell=cell, pbc=pbc, cutoff=2.5
        ) as plan:
            initial = plan.distribute(local_positions, ids)
            for name, value in (
                ("images", 1),
                ("nodes", 1),
                ("edges", 79),
                ("halo_bytes", 0),
                ("workspace_bytes", 0),
            ):
                plan.budget = replace(SearchBudget(), **{name: value})
                _same_failure(lambda: plan.build(initial), "resource limit exceeded")
            plan.budget = SearchBudget()
            result = plan.build(initial)
            assert result.diagnostics["global_edges"] == 80
            _same_failure(lambda: plan.build(initial), "stale")
            _same_failure(lambda: result.gather(max_bytes=1), "resource limit exceeded")
            with torch.no_grad():
                cell[0, 0] = 2
            _same_failure(lambda: plan.build(result.owned), "metadata changed")
            refreshed = plan.distribute(local_positions, ids)
            refreshed_result = plan.build(refreshed)
            assert refreshed_result.diagnostics["global_atoms"] == 1
            with torch.no_grad():
                cell[1, 1] = 3
            duplicate_positions = torch.zeros(
                (2 if local_rank == 0 else 0, 3), dtype=torch.float64
            )
            duplicate_ids = torch.full(
                (len(duplicate_positions),), 91, dtype=torch.int64
            )
            _same_failure(
                lambda: plan.distribute(duplicate_positions, duplicate_ids),
                "duplicate global atom IDs",
            )
            _same_failure(
                lambda: plan.build(refreshed_result.owned), "metadata changed"
            )

        if size > 1:
            duplicate_positions = torch.zeros((1, 3), dtype=torch.float64)
            with DistributedNeighborPlan(
                group=group, cell=torch.eye(3, dtype=torch.float64), pbc=pbc, cutoff=1
            ) as plan:
                _same_failure(
                    lambda: plan.distribute(duplicate_positions, torch.tensor([7])),
                    "duplicate global atom IDs",
                )
            _same_failure(
                lambda: DistributedNeighborPlan(
                    group=group, cell=cell, pbc=pbc, cutoff=1.0 + local_rank
                ),
                "metadata mismatch",
            )
        dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_distributed_cpu_plan(
    size: int, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    mp.spawn(_worker, args=(size, str(tmp_path / "store")), nprocs=size, join=True)
    for name, value in {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF,PIMG-008,PIMG-010",
        "rank_count": size,
        "precision": "robust",
        "modes": "replicated,spatial",
        "dtypes": "float32,float64",
        "pbc_masks": "all eight",
        "cutoff_set": "0.375,0.75,1,2.5,5.25,32.5",
        "comparison": "complete duplicate-free exact keys, all half/self policies",
        "gradients": "positions,cell,migration,halo,gather,distant-images,zero-distance",
        "status": "passed",
    }.items():
        record_property(name, value)


def _qualification_worker(rank: int, size: int, path: str) -> None:
    import threading

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=45),
    )
    try:
        group = dist.group.WORLD
        full = torch.tensor(
            [[0.1, 0, 0], [1.1, 0, 0], [2.1, 0, 0], [3.1, 0, 0]], dtype=torch.float64
        )
        ids = torch.tensor([91, 7, 15, 42], dtype=torch.int64)
        selected = torch.arange(4)[torch.arange(4).remainder(size) == rank]
        cell = torch.diag(torch.tensor([4.0, 0, 0], dtype=torch.float64))
        pbc = torch.tensor([True, False, False])
        with DistributedNeighborPlan(
            group=group, cell=cell, pbc=pbc, cutoff=0.9
        ) as plan:
            owned = plan.distribute(full[selected], ids[selected])
            moved = owned.with_positions(
                owned.positions
                + torch.column_stack(
                    (
                        torch.where(owned.global_ids.remainder(2) == 0, 1.3, -2.2),
                        torch.zeros((len(owned.global_ids), 2)),
                    )
                )
            )
            old = plan.build(moved, quantities="PS")
            new = plan.build(old.owned, quantities="PS")
            _same_failure(
                lambda: (old if rank == 0 else new).gather(), "metadata mismatch"
            )
            merged = new.gather()
            if rank == 0:
                shift = torch.where(ids.remainder(2) == 0, 1.3, -2.2).double()
                expected_positions = full.clone()
                expected_positions[:, 0] += shift
                rp, rs = exact_neighbor_list(
                    expected_positions.numpy(), cell.numpy(), pbc.numpy(), 0.9
                )
                assert _keys(merged.pairs, merged.shifts) == _keys(
                    ids[torch.from_numpy(rp)], rs
                )
            for i, gid in enumerate(new.owned.global_ids.tolist()):
                original_slot = ids.tolist().index(gid)
                assert int(new.owned.origin_ranks[i]) == original_slot % size
                assert int(new.owned.origin_slots[i]) == original_slot // size

        # Independent full plans can run on opposite thread schedules.
        first = DistributedNeighborPlan(
            group=group,
            cell=torch.eye(3, dtype=torch.float64),
            pbc=torch.ones(3, dtype=torch.bool),
            cutoff=1.5,
        )
        second = DistributedNeighborPlan(
            group=group,
            cell=torch.eye(3, dtype=torch.float64) * 2,
            pbc=torch.ones(3, dtype=torch.bool),
            cutoff=2.5,
        )
        point = torch.zeros((int(rank == 0), 3), dtype=torch.float64)
        point_ids = torch.full((len(point),), 91, dtype=torch.int64)
        own1, own2 = (
            first.distribute(point, point_ids),
            second.distribute(point, point_ids),
        )
        errors: list[BaseException] = []

        def concurrent(
            plan: DistributedNeighborPlan, owned: object, expected: int
        ) -> None:
            try:
                result = plan.build(owned)  # type: ignore[arg-type]
                assert result.diagnostics["global_edges"] == expected
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=concurrent, args=(first, own1, 18)),
            threading.Thread(target=concurrent, args=(second, own2, 6)),
        ]
        if rank % 2:
            threads.reverse()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert not any(thread.is_alive() for thread in threads) and not errors, errors
        first.close()
        second.close()

        # A fixed-density wire and slab partition along their physical extent.
        # The spies reject global coordinate gathers during production build.
        original_gather = dist.all_gather
        original_objects = dist.all_gather_object

        def check_object(value: object) -> None:
            assert not isinstance(value, (torch.Tensor, np.ndarray, float)), (
                "spatial build gathered coordinates"
            )
            if isinstance(value, (tuple, list)):
                for child in value:
                    check_object(child)
            elif isinstance(value, dict):
                for child in value.values():
                    check_object(child)

        def object_gather(output: list, value: object, **kwargs: object) -> None:
            check_object(value)
            original_objects(output, value, **kwargs)

        def tensor_gather(output: list, value: torch.Tensor, **kwargs: object) -> None:
            assert value.ndim <= 1, "spatial build gathered a coordinate tensor"
            original_gather(output, value, **kwargs)

        for slab in (False, True):
            count = 64
            positions = torch.zeros((count, 3), dtype=torch.float64)
            positions[:, 0] = torch.arange(count) % (8 if slab else 64) + 0.1
            if slab:
                positions[:, 1] = torch.arange(count) // 8 + 0.1
            cell = torch.diag(
                torch.tensor(
                    [8 if slab else 64, 8 if slab else 0, 0], dtype=torch.float64
                )
            )
            flags = torch.tensor([True, slab, False])
            local = torch.arange(count)[torch.arange(count).remainder(size) == rank]
            with (
                patch.object(dist, "all_gather", tensor_gather),
                patch.object(dist, "all_gather_object", object_gather),
            ):
                with DistributedNeighborPlan(
                    group=group,
                    cell=cell,
                    pbc=flags,
                    cutoff=1.25,
                    algorithm="cell_list",
                ) as plan:
                    owned = plan.distribute(positions[local], local)
                    result = plan.build(owned)
                    assert result.diagnostics["split_axis"] in ([0, 1] if slab else [0])
                    assert len(result.owned_global_ids) <= (
                        count + size - 1
                    ) // size + (8 if slab else 1)
                    assert len(result.target_global_ids) <= (
                        count + size - 1
                    ) // size + (64 if slab else 8)

        # Synchronous finite differences perturb one original-shard variable,
        # and separately one replicated cell entry; losses sum emitted edges.
        base = torch.tensor([[0.12, 0.2, 0.3], [0.73, 0.2, 0.3]], dtype=torch.float64)
        ids = torch.tensor([91, 7], dtype=torch.int64)
        selected = torch.arange(2)[torch.arange(2).remainder(size) == rank]
        local = base[selected].clone().requires_grad_()
        cell = torch.eye(3, dtype=torch.float64, requires_grad=True)
        flags = torch.ones(3, dtype=torch.bool)
        with DistributedNeighborPlan(
            group=group, cell=cell, pbc=flags, cutoff=2.5
        ) as plan:
            result = plan.build(plan.distribute(local, ids[selected]), quantities="D")
            result.quantity("D").square().sum().backward()
            cell_sum = sum_cell_gradients(cell.grad, group=group)
            if rank == 0:
                expected_position = float(local.grad[0, 0])
            else:
                expected_position = 0.0
            expected = torch.tensor(expected_position, dtype=torch.float64)
            dist.all_reduce(expected)
            for variable in ("position", "cell"):
                losses = []
                for sign in (-1, 1):
                    perturbed = base.clone()
                    if variable == "position":
                        perturbed[0, 0] += sign * 1e-6
                    with torch.no_grad():
                        cell[0, 1] = sign * 1e-6 if variable == "cell" else 0.0
                        output = plan.build(
                            plan.distribute(perturbed[selected], ids[selected]),
                            quantities="D",
                        )
                        loss = output.quantity("D").square().sum()
                        dist.all_reduce(loss)
                    losses.append(float(loss))
                derivative = (losses[1] - losses[0]) / 2e-6
                target = (
                    float(expected) if variable == "position" else float(cell_sum[0, 1])
                )
                assert derivative == pytest.approx(target, rel=1e-5, abs=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 3, 4])
def test_distributed_cpu_qualification(size: int, tmp_path: Path) -> None:
    mp.spawn(
        _qualification_worker,
        args=(size, str(tmp_path / "store")),
        nprocs=size,
        join=True,
    )
