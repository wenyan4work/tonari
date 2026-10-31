from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tonari import neighbor_list
from tonari.distributed.batch import distribute_batch, shard_batch


def data(dtype: type = np.float64) -> tuple[np.ndarray, ...]:
    positions = np.array(
        [[0, 0, 0], [0.6, 0, 0], [0.25, 0, 0], [0, 0, 0], [0.8, 0, 0]], dtype=dtype
    )
    cell = np.stack([np.eye(3) * x for x in (2, 3, 4, 5)]).astype(dtype)
    pbc = np.array(
        [
            [True, False, False],
            [False, False, False],
            [False, False, False],
            [True, True, True],
        ]
    )
    ptr = np.array([0, 2, 2, 3, 5], dtype=np.int64)
    ids = np.array([91, 7, 203, 12], dtype=np.int64)
    return positions, cell, pbc, ptr, ids


def key_rows(pairs: Any, shifts: Any, edge_ids: Any) -> set[tuple[int, ...]]:
    if isinstance(pairs, torch.Tensor):
        pairs, shifts, edge_ids = (
            pairs.detach().numpy(),
            shifts.detach().numpy(),
            edge_ids.detach().numpy(),
        )
    rows = [tuple(map(int, r)) for r in np.column_stack((edge_ids, pairs, shifts))]
    assert len(set(rows)) == len(rows), "duplicate full batch atom-image key"
    return set(rows)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ecosystem", ["numpy", "torch"])
@pytest.mark.parametrize("precision", ["native", "robust"])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("algorithm", ["auto", "brute_force", "cell_list"])
def test_shards_match_whole_batch_keys_and_values(
    dtype: type, ecosystem: str, precision: str, half: bool, algorithm: str
) -> None:
    arrays = data(dtype)
    positions, cell, pbc, ptr, ids = arrays
    expected_pairs, expected_shifts, expected_d = neighbor_list(
        "PSD",
        positions,
        cell,
        pbc,
        1.1,
        ptr,
        half_list=half,
        include_self=True,
        precision=precision,
    )
    edge_ids = ids[np.searchsorted(ptr[1:], expected_pairs[:, 0], side="right")]
    expected = key_rows(expected_pairs, expected_shifts, edge_ids)
    if ecosystem == "torch":
        arrays = tuple(torch.from_numpy(x) for x in arrays)
    positions, cell, pbc, ptr, ids = arrays
    merged: set[tuple[int, ...]] = set()
    atom_ids: list[int] = []
    structure_ids: list[int] = []
    assignments = None
    for rank in range(3):
        shard = shard_batch(
            positions,
            cell,
            pbc,
            ptr,
            world_size=3,
            rank=rank,
            structure_ids=ids,
            costs=[9, 0, 1, 8],
            cutoff=1.1,
        )
        assignments = shard.assignments if assignments is None else assignments
        assert shard.assignments == assignments
        atom_ids.extend(int(i) for i in shard.original_atom_indices)
        structure_ids.extend(int(i) for i in shard.global_structure_ids)
        result = shard.neighbor_list(
            "iiPSDdd",
            1.1,
            half_list=half,
            include_self=True,
            precision=precision,
            algorithm=algorithm,
        )
        assert result.values[0] is result.values[1]
        assert result.values[5] is result.values[6]
        pairs, shifts, vectors = result.get("P"), result.get("S"), result.get("D")
        local = key_rows(pairs, shifts, result.edge_structure_ids)
        assert not merged.intersection(local)
        merged.update(local)
        if isinstance(vectors, torch.Tensor):
            pairs, shifts, vectors = (
                pairs.detach().numpy(),
                shifts.detach().numpy(),
                vectors.detach().numpy(),
            )
        if len(pairs):
            indices = np.searchsorted(data(dtype)[3][1:], pairs[:, 0], side="right")
            expected_vectors = (
                data(dtype)[0][pairs[:, 1]]
                - data(dtype)[0][pairs[:, 0]]
                + np.einsum("ei,eij->ej", shifts, data(dtype)[1][indices])
            )
            np.testing.assert_allclose(vectors, expected_vectors, atol=1e-6)
    assert merged == expected
    assert sorted(atom_ids) == list(range(len(data(dtype)[0])))
    assert sorted(structure_ids) == sorted(data(dtype)[4].tolist())
    assert len(expected_d) == len(merged)


def test_weighted_scheduler_is_deterministic_and_balances_costs() -> None:
    positions, cell, pbc, ptr, ids = data()
    assignments = []
    for rank in range(2):
        shard = shard_batch(
            positions,
            cell,
            pbc,
            ptr,
            world_size=2,
            rank=rank,
            structure_ids=ids,
            costs=[9, 8, 1, 0],
        )
        assignments.append(shard.assignments)
        assert shard.estimated_rank_costs == (9, 9)
    assert assignments == [(0, 1, 1, 0)] * 2


def test_image_count_and_density_affect_estimated_work() -> None:
    positions = np.zeros((2, 3))
    cell = np.stack((np.eye(3), np.eye(3) * 10))
    pbc = np.ones((2, 3), dtype=bool)
    ptr = np.array([0, 1, 2], dtype=np.int64)
    shard = shard_batch(
        positions,
        cell,
        pbc,
        ptr,
        world_size=2,
        rank=0,
        cutoff=2.5,
        expected_density=1.0,
        algorithm="brute_force",
    )
    assert shard.estimated_costs[0] > shard.estimated_costs[1]
    assert all(np.isfinite(shard.estimated_costs))
    extreme = shard_batch(positions, cell, pbc, ptr, world_size=2, rank=0, cutoff=1e308)
    assert all(np.isfinite(extreme.estimated_costs))
    tiny = shard_batch(positions, cell, pbc, ptr, world_size=2, rank=0, cutoff=1e-250)
    assert all(np.isfinite(tiny.estimated_costs))


def test_empty_batches_and_empty_structures_are_preserved() -> None:
    positions = np.empty((0, 3), dtype=np.float64)
    for count in (0, 5):
        cell = np.zeros((count, 3, 3))
        pbc = np.zeros((count, 3), dtype=np.bool_)
        ptr = np.zeros(count + 1, dtype=np.int64)
        seen: list[int] = []
        for rank in range(3):
            shard = shard_batch(positions, cell, pbc, ptr, world_size=3, rank=rank)
            seen.extend(shard.global_structure_ids.tolist())
            result = shard.neighbor_list("PS", 1.0, precision="robust")
            assert result.get("P").shape == (0, 2)
            assert result.get("S").shape == (0, 3)
        assert sorted(seen) == list(range(count))


def test_torch_shards_propagate_position_and_cell_gradients() -> None:
    p, c, pbc, ptr, ids = data()
    positions = torch.tensor(p, requires_grad=True)
    cell = torch.tensor(c, requires_grad=True)
    pbc_t, ptr_t, ids_t = map(torch.from_numpy, (pbc, ptr, ids))
    shard_loss = torch.zeros((), dtype=torch.float64)
    for rank in range(3):
        shard = shard_batch(
            positions,
            cell,
            pbc_t,
            ptr_t,
            world_size=3,
            rank=rank,
            structure_ids=ids_t,
            cutoff=1.1,
            costs=[9, 0, 1, 8],
        )
        result = shard.neighbor_list("D", 1.1, precision="robust", include_self=False)
        shard_loss = shard_loss + result.get("D").square().sum()
    shard_grads = torch.autograd.grad(shard_loss, (positions, cell))
    direct = (
        neighbor_list("D", positions, cell, pbc_t, 1.1, ptr_t, precision="robust")[0]
        .square()
        .sum()
    )
    direct_grads = torch.autograd.grad(direct, (positions, cell))
    for got, expected in zip(shard_grads, direct_grads, strict=True):
        torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(
    "invalid",
    [
        "duplicate_ids",
        "negative_ids",
        "malformed_ptr",
        "nan_positions",
        "wrong_cell_dtype",
        "mixed_types",
        "negative_cost",
        "bad_rank",
        "bad_algorithm",
    ],
)
def test_invalid_batch_inputs_are_rejected(invalid: str) -> None:
    positions, cell, pbc, ptr, ids = data()
    kwargs: dict[str, Any] = {"world_size": 2, "rank": 0, "structure_ids": ids}
    if invalid == "duplicate_ids":
        ids[2] = ids[0]
    elif invalid == "negative_ids":
        ids[0] = -1
    elif invalid == "malformed_ptr":
        ptr[1] = 4
    elif invalid == "nan_positions":
        positions[0, 0] = np.nan
    elif invalid == "wrong_cell_dtype":
        cell = cell.astype(np.float32)
    elif invalid == "mixed_types":
        pbc = torch.from_numpy(pbc)
    elif invalid == "negative_cost":
        kwargs["costs"] = [1, 1, -1, 1]
    elif invalid == "bad_rank":
        kwargs["rank"] = 2
    else:
        kwargs["algorithm"] = "invalid"
    with pytest.raises((TypeError, ValueError)):
        shard_batch(positions, cell, pbc, ptr, **kwargs)


def test_numpy_batch_api_does_not_import_torch() -> None:
    path = Path(__file__).resolve().parents[2]
    # The subprocess explicitly uses the same package path as the tested module.
    import tonari.distributed.batch as module

    module_root = str(Path(module.__file__).resolve().parents[1])
    script = f"""
import importlib.abc
import sys
import tonari
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("Torch is deliberately blocked")
        return None
sys.meta_path.insert(0, BlockTorch())
tonari.__path__.insert(0, {module_root!r})
import numpy as np
from tonari.distributed.batch import shard_batch
p=np.array([[0.,0.,0.],[0.5,0,0]])
s=shard_batch(p,np.eye(3)[None],np.zeros((1,3),dtype=bool),np.array([0,2]),world_size=1,rank=0)
r=s.neighbor_list("PS",1.,precision="robust")
assert len(r.get("P")) == 2
assert "torch" not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(path)
    subprocess.run([sys.executable, "-c", script], env=env, cwd=path, check=True)


class OneRankRuntime:
    rank = 0
    size = 1

    def agree(
        self, stage: str, error: str | None = None, metadata: object = None
    ) -> None:
        if error is not None:
            raise RuntimeError(error)

    def counts(self, send: tuple[int, ...]) -> tuple[int, ...]:
        return send

    def exchange(
        self,
        tensor: torch.Tensor,
        rows: torch.Tensor,
        send: tuple[int, ...],
        recv: tuple[int, ...],
        *,
        max_bytes: int,
    ) -> torch.Tensor:
        assert send == recv == (len(rows),)
        return tensor.index_select(0, rows)


def test_explicit_single_rank_gather_preserves_repeats_gradients_and_budget() -> None:
    positions, cell, pbc, ptr, ids = data()
    positions_t = torch.tensor(positions, requires_grad=True)
    cell_t = torch.tensor(cell, requires_grad=True)
    shard = shard_batch(
        positions_t,
        cell_t,
        torch.from_numpy(pbc),
        torch.from_numpy(ptr),
        structure_ids=torch.from_numpy(ids),
        world_size=1,
        rank=0,
    )
    original = shard.neighbor_list("iPSDD", 1.1, precision="robust")
    runtime = OneRankRuntime()
    gathered = original.gather(runtime)  # type: ignore[arg-type]
    assert gathered.is_root
    assert gathered.get("D") is gathered.values[-1]
    assert key_rows(
        gathered.get("P"), gathered.get("S"), gathered.edge_structure_ids
    ) == key_rows(original.get("P"), original.get("S"), original.edge_structure_ids)
    gathered.get("D").square().sum().backward()
    assert positions_t.grad is not None and cell_t.grad is not None
    with pytest.raises(RuntimeError, match="batch gather memory budget exceeded"):
        original.gather(runtime, max_bytes=1)  # type: ignore[arg-type]


def _distributed_worker(rank: int, world: int, store: str) -> None:
    from tonari.distributed._runtime import Runtime

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    runtime = Runtime(dist.group.WORLD)
    p, c, pbc, ptr, ids = data()
    positions = torch.tensor(p, requires_grad=True) if rank == 0 else None
    cell = torch.tensor(c, requires_grad=True) if rank == 0 else None
    if rank == 0:
        kwargs = dict(
            positions=positions,
            cell=cell,
            pbc=torch.from_numpy(pbc),
            batch_ptr=torch.from_numpy(ptr),
            structure_ids=torch.from_numpy(ids),
            costs=[9, 0, 1, 8],
        )
    else:
        kwargs = {}
    shard = distribute_batch(runtime, **kwargs, cutoff=1.1)
    result = shard.neighbor_list("PSDd", 1.1, precision="robust")
    gather_root = 1 if world > 1 else 0
    gathered = result.gather(runtime, root=gather_root)
    if rank == gather_root:
        direct_pairs, direct_shifts = neighbor_list(
            "PS", p, c, pbc, 1.1, ptr, precision="robust"
        )
        direct_ids = ids[np.searchsorted(ptr[1:], direct_pairs[:, 0], side="right")]
        assert key_rows(
            gathered.get("P"), gathered.get("S"), gathered.edge_structure_ids
        ) == key_rows(direct_pairs, direct_shifts, direct_ids)
        assert gathered.is_root
    else:
        assert len(gathered.edge_structure_ids) == 0
        assert not gathered.is_root
    (gathered.get("D").square().sum() + gathered.get("d").sum()).backward()
    if rank == 0:
        assert positions is not None and cell is not None
        p_ref = torch.tensor(p, requires_grad=True)
        c_ref = torch.tensor(c, requires_grad=True)
        d, length = neighbor_list(
            "Dd",
            p_ref,
            c_ref,
            torch.from_numpy(pbc),
            1.1,
            torch.from_numpy(ptr),
            precision="robust",
        )
        (d.square().sum() + length.sum()).backward()
        torch.testing.assert_close(positions.grad, p_ref.grad)
        torch.testing.assert_close(cell.grad, c_ref.grad)
    # A checked failure is collective and the same runtime supports a retry.
    with pytest.raises(RuntimeError, match="resource limit exceeded"):
        distribute_batch(runtime, **kwargs, cutoff=1.1, max_bytes=1)
    retry = distribute_batch(runtime, **kwargs, cutoff=1.1)
    assert retry.assignments == shard.assignments
    runtime.close()
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_multiprocess_distribution_gather_and_gradients(
    world: int, tmp_path: Path
) -> None:
    ctx = mp.get_context("spawn")
    store = str(tmp_path / "gloo-store")
    procs = [
        ctx.Process(target=_distributed_worker, args=(rank, world, store))
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    try:
        for proc in procs:
            proc.join(timeout=50)
            assert proc.exitcode == 0, f"worker exit code {proc.exitcode}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join()
