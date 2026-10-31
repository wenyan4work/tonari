"""Explicit CPU distribution utilities; NumPy batch imports remain Torch-free."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._plan import (
        DistributedNeighborPlan,
        DistributedNeighborResult,
        GatheredNeighborResult,
        OwnedAtoms,
        SearchBudget,
        sum_cell_gradients,
    )
    from ._runtime import DistributedError, Runtime
    from .batch import BatchResult, BatchShard, distribute_batch, shard_batch

__all__ = [
    "DistributedNeighborPlan",
    "DistributedNeighborResult",
    "GatheredNeighborResult",
    "OwnedAtoms",
    "SearchBudget",
    "sum_cell_gradients",
    "DistributedError",
    "Runtime",
    "BatchResult",
    "BatchShard",
    "distribute_batch",
    "shard_batch",
]


def __getattr__(name: str) -> Any:
    if name in {"BatchResult", "BatchShard", "distribute_batch", "shard_batch"}:
        from . import batch

        return getattr(batch, name)
    if name in {"DistributedError", "Runtime"}:
        from . import _runtime

        return getattr(_runtime, name)
    if name in __all__:
        from . import _plan

        return getattr(_plan, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
