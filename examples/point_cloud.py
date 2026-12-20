"""Runnable example of exact neighbor search with Tonari."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tonari import neighbor_list, to_device


def run_examples() -> dict[str, int]:
    """Run nonperiodic, partial-periodic, and skewed triclinic examples."""
    rng = np.random.default_rng(42)

    # 1. Nonperiodic point cloud verified directly against SciPy cKDTree.
    points = rng.uniform(0.0, 4.0, size=(64, 3))
    cutoff = 1.25
    nonperiodic = neighbor_list(
        points, cutoff, vectors=True, distances=True, ordering="lexicographic"
    )
    tree = cKDTree(points)
    ref_pairs = sorted(
        (i, j)
        for i, nbrs in enumerate(tree.query_ball_point(points, cutoff))
        for j in nbrs
        if i != j and float(np.linalg.norm(points[j] - points[i])) < cutoff
    )
    got_pairs = list(
        zip(nonperiodic.source.tolist(), nonperiodic.target.tolist(), strict=True)
    )
    if got_pairs != ref_pairs:
        raise RuntimeError("nonperiodic example edges did not match cKDTree reference")

    # 2. Partial periodicity (1P wire) with cutoff larger than the cell length.
    wire_cell = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    wire = neighbor_list(
        np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]),
        2.5,
        cell=wire_cell,
        pbc=[True, False, False],
        ordering="lexicographic",
    )

    # 3. Skewed, non-reduced 3P triclinic cell in GPU-resident FP32 mode.
    skew_cell = np.array(
        [[4.0, 0.0, 0.0], [28.0, 0.25, 0.0], [0.0, 0.0, 4.0]], dtype=np.float32
    )
    d_skew_pos = to_device(np.zeros((1, 3), dtype=np.float32), device=0)
    skew_dev = neighbor_list(
        d_skew_pos,
        0.375,
        cell=skew_cell,
        pbc=[True, True, True],
        vectors=True,
        ordering="lexicographic",
    )
    if not skew_dev.is_device:
        raise RuntimeError("GPU-resident example did not return DeviceArray outputs")
    skew = skew_dev.to_host()
    if skew.shifts.tolist() != [[-7, 1, 0], [7, -1, 0]]:
        raise RuntimeError(f"unexpected skew triclinic shifts: {skew.shifts.tolist()}")
    if skew.vectors is None or skew.vectors.dtype != np.float32:
        raise RuntimeError("GPU-resident FP32 example did not return float32 vectors")

    return {
        "nonperiodic_edges": len(nonperiodic),
        "wire_edges": len(wire),
        "skew_triclinic_edges": len(skew),
    }


def main() -> int:
    counts = run_examples()
    for name, value in counts.items():
        print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
