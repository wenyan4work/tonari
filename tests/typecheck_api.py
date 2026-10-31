from __future__ import annotations

from typing import assert_type

import numpy as np
import torch
from numpy.typing import NDArray

from tonari import neighbor_list
from tonari.distributed import (
    BatchShard,
    DistributedNeighborPlan,
    DistributedNeighborResult,
    GatheredNeighborResult,
    OwnedAtoms,
    SearchBudget,
    shard_batch,
)

numpy_positions: NDArray[np.float64] = np.zeros((2, 3), dtype=np.float64)
numpy_cell: NDArray[np.float64] = np.zeros((3, 3), dtype=np.float64)
numpy_pbc: NDArray[np.bool_] = np.zeros(3, dtype=np.bool_)
assert_type(
    neighbor_list(
        "PS", numpy_positions, numpy_cell, numpy_pbc, 1.0, precision="robust"
    ),
    tuple[np.ndarray, ...],
)

torch_positions = torch.zeros((2, 3))
torch_cell = torch.zeros((3, 3))
torch_pbc = torch.zeros(3, dtype=torch.bool)
assert_type(
    neighbor_list(
        "PS", torch_positions, torch_cell, torch_pbc, 1.0, precision="robust"
    ),
    tuple[torch.Tensor, ...],
)

neighbor_list(  # type: ignore[call-overload]
    "PS", numpy_positions, torch_cell, numpy_pbc, 1.0
)
neighbor_list(  # type: ignore[call-overload]
    "PS", torch_positions, torch_cell, torch_pbc, 1.0, algorithm="fast"
)
neighbor_list(  # type: ignore[call-overload]
    "PS", torch_positions, torch_cell, torch_pbc, 1.0, precision="fast"
)


def check_distributed(group: torch.distributed.ProcessGroup) -> None:
    plan = DistributedNeighborPlan(
        group=group, cell=torch_cell, pbc=torch_pbc, cutoff=1.0, budget=SearchBudget()
    )
    owned = plan.distribute(torch_positions, torch.arange(2))
    assert_type(owned, OwnedAtoms)
    result = plan.build(owned, quantities="PSDd")
    assert_type(result, DistributedNeighborResult)
    assert_type(result.values, tuple[torch.Tensor, ...])
    assert_type(result.gather(), GatheredNeighborResult)
    plan.close()


assert_type(
    shard_batch(
        numpy_positions,
        numpy_cell[None],
        numpy_pbc[None],
        np.array([0, 2], dtype=np.int64),
        world_size=2,
        rank=0,
    ),
    BatchShard,
)
