from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.support.exact_reference import exact_neighbor_list
from tonari.distributed import DistributedError, DistributedNeighborPlan


def _keys(pairs: torch.Tensor, shifts: torch.Tensor) -> set[tuple[int, ...]]:
    rows = [
        tuple(map(int, row))
        for row in torch.cat((pairs, shifts.to(torch.int64)), 1).tolist()
    ]
    assert len(rows) == len(set(rows)), "duplicate full distributed atom-image key"
    return set(rows)


def _oracle(half: bool, include_self: bool) -> set[tuple[int, ...]]:
    positions = np.array([[13.0, -5.0, 0.0], [-16.25, 7.0, 0.0]])
    cell = np.eye(3)
    pbc = np.ones(3, dtype=np.bool_)
    ids = np.array([91, 7], dtype=np.int64)
    pairs, shifts = exact_neighbor_list(
        positions, cell, pbc, 2.5, include_self=include_self
    )
    rows = [
        tuple(map(int, (*ids[pair], *shift)))
        for pair, shift in zip(pairs, shifts, strict=True)
    ]
    assert len(rows) == len(set(rows))
    return {
        key
        for key in rows
        if not half or key <= (key[1], key[0], *(-x for x in key[2:]))
    }


def _mutate_halo(
    original: Callable[[Any], tuple[torch.Tensor, torch.Tensor, dict[str, int]]],
    mutation: str,
    owned: Any,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    targets, records, diagnostics = original(owned)
    kept: list[int] = []
    if mutation == "atom-id-only":
        seen: set[int] = set()
        for i, record in enumerate(records.tolist()):
            if record[0] not in seen:
                seen.add(record[0])
                kept.append(i)
    elif mutation == "one-image-per-peer":
        # Mutate transport to keep only the first internal translation seen
        # from each owner peer, even when that peer supplies more valid images.
        selected: dict[int, tuple[int, ...]] = {}
        for i, record in enumerate(records.tolist()):
            owner, image = record[1], tuple(record[6:9])
            if owner not in selected:
                selected[owner] = image
            if selected[owner] == image:
                kept.append(i)
    else:
        raise AssertionError(f"unrecognized mutation {mutation}")
    index = torch.tensor(kept, dtype=torch.int64)
    return targets[index], records[index], diagnostics


def _worker(rank: int, size: int, store: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=60),
    )
    try:
        positions = torch.tensor(
            [[13.0, -5.0, 0.0], [-16.25, 7.0, 0.0]], dtype=torch.float64
        )
        ids = torch.tensor([91, 7], dtype=torch.int64)
        initial = torch.arange(2)[torch.arange(2).remainder(size) == rank]
        for mode in ("spatial", "replicated"):
            with DistributedNeighborPlan(
                group=dist.group.WORLD,
                cell=torch.eye(3, dtype=torch.float64),
                pbc=torch.ones(3, dtype=torch.bool),
                cutoff=2.5,
                mode=mode,
                algorithm="cell_list",
            ) as plan:
                owned = plan.distribute(positions[initial], ids[initial])
                for half, include_self in product((False, True), repeat=2):
                    expected = _oracle(half, include_self)
                    baseline = plan.build(
                        owned,
                        quantities="PS",
                        half_list=half,
                        include_self=include_self,
                    )
                    owned = baseline.owned
                    assert baseline.diagnostics["cell_list_sources"] == len(
                        owned.global_ids
                    )
                    assert baseline.diagnostics["brute_force_sources"] == 0
                    result = baseline.gather(root=0)
                    status = 1
                    if rank == 0:
                        observed = _keys(result.pairs, result.shifts)
                        status = int(observed == expected)
                    valid = torch.tensor([status], dtype=torch.int64)
                    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                    assert int(valid.item()) == 1, (
                        mode,
                        half,
                        include_self,
                        "baseline mismatch",
                    )
                    for mutation in ("atom-id-only", "one-image-per-peer"):
                        original = plan._targets
                        with patch.object(
                            plan,
                            "_targets",
                            side_effect=lambda owned, original=original, mutation=mutation: (
                                _mutate_halo(original, mutation, owned)
                            ),
                        ):
                            result = plan.build(
                                owned,
                                quantities="PS",
                                half_list=half,
                                include_self=include_self,
                            )
                        owned = result.owned
                        gathered = result.gather(root=0)
                        status = 1
                        if rank == 0:
                            mutated = _keys(gathered.pairs, gathered.shifts)
                            # A killed mutant must omit real full keys, not just
                            # run more slowly or raise a resource exception.
                            status = int(
                                bool(expected - mutated) and not (mutated - expected)
                            )
                        detected = torch.tensor([status], dtype=torch.int64)
                        dist.all_reduce(detected, op=dist.ReduceOp.MIN)
                        assert int(detected.item()) == 1, (
                            mode,
                            half,
                            include_self,
                            mutation,
                        )
                adequate = plan.budget
                for resource, limit in (
                    ("images", 1),
                    ("nodes", 1),
                    ("edges", 1),
                    ("halo_bytes", 0),
                    ("workspace_bytes", 0),
                    ("transport_bytes", 0),
                ):
                    plan.budget = replace(adequate, **{resource: limit})
                    with pytest.raises(
                        DistributedError, match="resource limit exceeded"
                    ):
                        plan.build(owned, quantities="PS")
                    plan.budget = adequate
                    result = plan.build(owned, quantities="PS")
                    owned = result.owned
                    gathered = result.gather(root=0)
                    status = int(
                        rank != 0
                        or _keys(gathered.pairs, gathered.shifts)
                        == _oracle(False, False)
                    )
                    recovered = torch.tensor(status, dtype=torch.int64)
                    dist.all_reduce(recovered, op=dist.ReduceOp.MIN)
                    assert int(recovered) == 1, (mode, resource)
                    with pytest.raises(
                        DistributedError, match="resource limit exceeded"
                    ):
                        result.gather(max_bytes=1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 4])
def test_periodic_halo_transport_mutations_are_detected(
    size: int, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    full = _oracle(False, False)
    assert len(full) == 298
    maxima = [max(abs(key[a]) for key in full) for a in (2, 3, 4)]
    outside = sum(max(abs(x) for x in key[2:]) > 1 for key in full)
    for name, value in {
        "requirement_ids": "GEO-ALL-IMAGES,GEO-UNRESTRICTED-CUTOFF,PIMG-008,PIMG-010",
        "radius": 2.5,
        "active_edge_lengths": "[1.0,1.0,1.0]",
        "pbc_mask": "[true,true,true]",
        "max_public_shift": str(maxima),
        "expected_keys": 298,
        "observed_keys": 298,
        "policy_key_counts": "full:298,full+self:300,half:149,half+self:151",
        "outside_first_shell": outside,
        "requested_algorithm": "cell_list",
        "observed_algorithm": "forced cell_list",
        "precision": "robust",
        "rank_count": size,
        "mutations": "atom-id-only,one-image-per-peer",
        "resource_gates": "images,nodes,edges,halo_bytes,workspace_bytes,transport_bytes,gather_bytes",
        "screening_path": "none",
    }.items():
        record_property(name, value)
    mp.spawn(_worker, args=(size, str(tmp_path / "store")), nprocs=size, join=True)
    record_property("status", "passed")
