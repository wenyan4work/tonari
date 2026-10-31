from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed.test_plan import _keys
from tonari import neighbor_list
from tonari.distributed import DistributedNeighborPlan
from tonari.distributed._plan import _float_key, _interpolate, _monotone, _weighted_cuts


def _worker(rank: int, size: int, path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=45),
    )
    try:
        for clustered in (False, True):
            count = 1024 if clustered else 256
            positions = torch.zeros((count, 3), dtype=torch.float64)
            if clustered:
                positions[:-24, 0] = torch.linspace(0, 1e-4, count - 24)
                positions[-24:, 0] = torch.arange(24) + 100.0
                cutoff = 1e-6
            else:
                positions[:, 0] = torch.linspace(0.001, 0.099, count)
                cutoff = 0.001
            ids = torch.arange(count, dtype=torch.int64) * 17 + 7
            local = torch.arange(count)[torch.arange(count).remainder(size) == rank]
            cell = torch.zeros((3, 3), dtype=torch.float64)
            pbc = torch.zeros(3, dtype=torch.bool)
            with DistributedNeighborPlan(
                group=dist.group.WORLD,
                cell=cell,
                pbc=pbc,
                cutoff=cutoff,
                algorithm="cell_list",
            ) as plan:
                result = plan.build(
                    plan.distribute(positions[local], ids[local]), quantities="PS"
                )
                assert result.diagnostics["split_axis"] == 0
                # Histograms balance dense work and per-atom storage, while
                # expanded domains retain only a bounded halo on this family.
                assert len(result.owned_global_ids) <= (count + size - 1) // size + (
                    64 if clustered else 16
                )
                assert len(result.target_global_ids) <= (count + size - 1) // size + (
                    128 if clustered else 32
                )
                merged = result.gather()
                if rank == 0:
                    pairs, shifts = neighbor_list(
                        "PS",
                        positions,
                        cell,
                        pbc,
                        cutoff,
                        precision="robust",
                        algorithm="brute_force",
                    )
                    assert _keys(merged.pairs, merged.shifts) == _keys(
                        ids[pairs], shifts
                    )
        # Ambient flushing must preserve input and partition-boundary bits.
        for dtype, integer_dtype, cutoff in (
            (np.float32, np.uint32, 1.5 * 2**-149),
            (np.float64, np.uint64, np.array([3], dtype=np.uint64).view(np.float64)[0]),
        ):
            positions_np = np.zeros((3, 3), dtype=dtype)
            positions_np[:, 0] = np.array([1, 2, 5], dtype=integer_dtype).view(dtype)
            ids = torch.tensor([7, 91, 1009])
            local = torch.arange(3)[torch.arange(3).remainder(size) == rank]
            cell = torch.zeros(
                (3, 3), dtype=torch.float32 if dtype is np.float32 else torch.float64
            )
            assert torch.set_flush_denormal(True)
            try:
                with DistributedNeighborPlan(
                    group=dist.group.WORLD,
                    cell=cell,
                    pbc=torch.zeros(3, dtype=torch.bool),
                    cutoff=float(cutoff),
                ) as plan:
                    result = plan.build(
                        plan.distribute(
                            torch.from_numpy(positions_np)[local], ids[local]
                        ),
                        quantities="PS",
                    )
                    merged = result.gather()
                    if rank == 0:
                        assert _keys(merged.pairs, merged.shifts) == [
                            (7, 91, 0, 0, 0),
                            (91, 7, 0, 0, 0),
                        ]
            finally:
                torch.set_flush_denormal(False)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 4])
def test_subunit_and_clustered_cpu_capacity(size: int, tmp_path: Path) -> None:
    mp.spawn(_worker, args=(size, str(tmp_path / "store")), nprocs=size, join=True)


def test_narrow_and_subnormal_partition_cuts() -> None:
    left = float.fromhex("0x1.424e61694de31p-111")
    right = float.fromhex("0x1.424e61694de46p-111")
    cuts = _monotone(tuple(_interpolate(left, right, r / 256) for r in range(257)))
    assert cuts[0] == left and cuts[-1] == right
    assert all(a <= b for a, b in zip(cuts, cuts[1:]))
    weighted = _weighted_cuts((left, right), [256], 256)
    assert all(a <= b for a, b in zip(weighted, weighted[1:]))
    lo, hi = np.array([1, 2], dtype=np.uint64).view(np.float64)
    assert torch.set_flush_denormal(True)
    try:
        assert _float_key(_interpolate(float(lo), float(hi), 0)) == 1
        assert _float_key(_interpolate(float(lo), float(hi), 1)) == 2
    finally:
        torch.set_flush_denormal(False)
