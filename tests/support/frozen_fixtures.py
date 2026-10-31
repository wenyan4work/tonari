"""Load losslessly frozen, exact-key geometry regression cases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FrozenCase:
    id: str
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    cutoff: float
    keys: tuple[tuple[int, int, int, int, int], ...]
    metadata: dict[str, Any]


def _decode_hex_array(values: list[list[str]], dtype: np.dtype) -> np.ndarray:
    decoded = np.asarray(
        [[float.fromhex(x) for x in row] for row in values], dtype=np.float64
    )
    return decoded.astype(dtype)


def decode_case(record: dict[str, Any]) -> FrozenCase:
    """Decode a stored record; no floating-point value is read as decimal JSON."""
    dtype = np.dtype(record["cast_dtype"])
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("unsupported fixture dtype")
    positions = _decode_hex_array(record["positions_hex"], dtype).reshape(-1, 3)
    cell = _decode_hex_array(record["cell_hex"], dtype)
    pbc = np.asarray(record["pbc"], dtype=np.bool_)
    cutoff = float.fromhex(record["cutoff_hex"])
    keys = tuple(tuple(int(x) for x in row) for row in record["keys"])
    if cell.shape != (3, 3) or pbc.shape != (3,) or any(len(row) != 5 for row in keys):
        raise ValueError("invalid fixture shapes")
    if (
        not np.isfinite(positions).all()
        or not np.isfinite(cell).all()
        or not np.isfinite(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("nonfinite fixture or nonpositive cutoff")
    if tuple(sorted(set(keys))) != keys:
        raise ValueError("fixture keys must be unique and sorted")
    return FrozenCase(record["id"], positions, cell, pbc, cutoff, keys, record)


def read_archive(path: str | Path | None = None) -> tuple[FrozenCase, ...]:
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "geometry" / "cases.json"
    archive = json.loads(Path(path).read_text(encoding="utf-8"))
    if archive["schema_version"] != 1:
        raise ValueError("unsupported geometry fixture schema")
    cases = tuple(decode_case(record) for record in archive["cases"])
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("duplicate fixture IDs")
    return cases
