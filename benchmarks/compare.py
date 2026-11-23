"""Time and verify one Tonari neighbor list against independent references."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TypeVar

import numpy as np

from examples.point_cloud import (
    ckdtree_reference,
    compare_keys,
    generate_cloud,
    load_case,
    validate_case,
)
from tests.support.pymatgen_reference import pymatgen_neighbor_list
from tonari import neighbor_list

Result = TypeVar("Result")


def _time(
    run: Callable[[], Result], warmup: int, repeats: int
) -> tuple[Result, list[float]]:
    for _ in range(warmup):
        run()
    samples = []
    for index in range(repeats):
        start = perf_counter()
        output = run()
        samples.append(perf_counter() - start)
        if index + 1 < repeats:
            del output
    return output, samples


def _timing(samples: list[float]) -> dict[str, float | list[float]]:
    return {"median_seconds": median(samples), "samples_seconds": samples}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", choices=("ckdtree", "pymatgen", "both"), default="both"
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, help="CPU search threads")
    parser.add_argument("--device", type=int, help="CUDA device index")
    parser.add_argument(
        "--algorithm", choices=("auto", "brute_force", "cell_list"), default="auto"
    )
    parser.add_argument("--half-list", action="store_true")
    parser.add_argument("--include-self", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--input", type=Path, help="replay a point-cloud NPZ case")
    generated = parser.add_argument_group("generated cloud options")
    generated.add_argument("--points", type=int, default=256)
    generated.add_argument("--seed", type=int, default=42)
    generated.add_argument(
        "--distribution",
        choices=("uniform", "normal", "lognormal", "clusters"),
        default="uniform",
    )
    generated.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    generated.add_argument("--cutoff", type=float, default=1.0)
    generated.add_argument(
        "--pbc", default="110", help="three lattice-axis flags such as 110"
    )
    generated.add_argument(
        "--cell",
        type=float,
        nargs=9,
        default=(6, 0, 0, 2, 6, 0, 1, 1, 6),
        metavar="X",
        help="nine row-major Cartesian cell components",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if args.input is None:
        if len(args.pbc) != 3 or set(args.pbc) - {"0", "1"}:
            parser.error("pbc must contain exactly three 0/1 flags")
        pbc = np.array([flag == "1" for flag in args.pbc])
        cell = np.asarray(args.cell, dtype=args.dtype).reshape(3, 3)
        positions = generate_cloud(
            args.points,
            cell,
            pbc,
            distribution=args.distribution,
            seed=args.seed,
            dtype=args.dtype,
        )
        cutoff = args.cutoff
        source = {"distribution": args.distribution, "seed": args.seed}
    else:
        positions, cell, pbc, cutoff, _ = load_case(args.input)
        source = {"input": str(args.input)}
    validate_case(positions, cell, pbc, cutoff)
    policy = {"half_list": args.half_list, "include_self": args.include_self}

    actual, samples = _time(
        lambda: neighbor_list(
            positions,
            cutoff,
            cell=cell,
            pbc=pbc,
            backend=args.backend,
            threads=args.threads,
            device=args.device,
            algorithm=args.algorithm,
            **policy,
        ),
        args.warmup,
        args.repeats,
    )
    keys = np.column_stack((actual.source, actual.target, actual.shifts))
    invalid_structures = int(np.count_nonzero(actual.structure))
    references = {}
    for name in ("ckdtree", "pymatgen"):
        if args.reference not in (name, "both"):
            continue
        if name == "ckdtree":
            (expected, _), times = _time(
                lambda: ckdtree_reference(positions, cell, pbc, cutoff, **policy),
                args.warmup,
                args.repeats,
            )
        else:
            (pairs, shifts), times = _time(
                lambda: pymatgen_neighbor_list(positions, cell, pbc, cutoff, **policy),
                args.warmup,
                args.repeats,
            )
            expected = np.column_stack((pairs, shifts))
        references[name] = {
            **_timing(times),
            "verification": compare_keys(keys, expected),
        }

    passed = not invalid_structures and all(
        result["verification"]["passed"] for result in references.values()
    )
    print(
        json.dumps(
            {
                "case": {
                    **source,
                    "points": len(positions),
                    "dtype": str(positions.dtype),
                    "cell": cell.tolist(),
                    "pbc": pbc.tolist(),
                    "cutoff": cutoff,
                    **policy,
                },
                "warmups": args.warmup,
                "tonari": {
                    "backend": args.backend,
                    "algorithm": args.algorithm,
                    "threads": args.threads,
                    "device": args.device,
                    "brute_force_sources": actual.diagnostics.brute_force_sources,
                    "cell_list_sources": actual.diagnostics.cell_list_sources,
                    "candidates": actual.diagnostics.candidates,
                    "exact_resolutions": actual.diagnostics.exact_resolutions,
                    **_timing(samples),
                },
                "references": references,
                "invalid_structure_ids": invalid_structures,
                "passed": passed,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
