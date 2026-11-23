# Python neighbor search performance

Measured on November 22, 2026. The sweep completed 104 CPU rows and 42 CUDA rows, with 1,043 passing full-key comparisons across measured repetitions. It covered uniform nonperiodic and skew-periodic clouds, clustered replays, two input precisions, three cutoffs, and explicit brute-force and cell-list searches.

At 32,768 FP64 atoms and cutoff 1.0, eight CPU threads cut the nonperiodic median from 257.2 ms to 49.3 ms (5.22×), ahead of CUDA at 57.9 ms. For the skew-periodic case, eight CPU threads cut the median from 1,015.5 ms to 740.6 ms (1.37×). CUDA took 452.9 ms, and the translated-image cKDTree reference took 294.4 ms. Across both workloads at this size, changing from FP64 to FP32 changed Tonari medians by at most 2.2%.

On CUDA at 128 skew-periodic atoms, auto selected the cell list and took 2.724 ms. Forcing brute force took 0.555 ms, a 4.9× speedup. At 2,048 skew-periodic atoms the forced cell list took 28.199 ms and brute force took 347.971 ms.

## Method

The host ran Linux 7.0.0-44-generic on an AMD Ryzen 7 9700X with 8 cores and 16 hardware threads. CUDA used an NVIDIA GeForce RTX 5070 Ti with 16,303 MiB, driver 620.70.06, and CUDA toolkit 13.4.92. The Python 3.12.14 environment used Tonari 0.1.0, NumPy 2.5.1, SciPy 1.18.0, pymatgen 2026.9.24, and pymatgen-core 2026.9.23.

Each row has one warmup and seven measured calls per method. Method order rotates across repetitions. Timings cover the synchronous topology call and host output construction, including host/device transfers for CUDA. The timer excludes generation, replay loading, and the final full-key comparison. Reference timings include the reference helpers' candidate filtering. The benchmark checks every measured result for complete atom-image identities and duplicates. The runs were serial, with cKDTree, OpenBLAS, and OpenMP configured for one worker or thread each.

All timing cells are **median (interquartile range) in ms**. CPU column numbers give Tonari thread counts. cKDTree and pymatgen timings come from the corresponding one-thread CPU runs. Edge counts are for full neighbor lists with zero-shift self edges excluded.

## Fixed density scaling

Uniform clouds use seed 42 and density 128/216 atoms per cubic coordinate unit. The cell is scaled by `(N / 128) ** (1 / 3)`, and the cutoff stays at 1.0. Tonari uses auto algorithm selection. The skew cell has three periodic axes, and the nonperiodic cloud uses a cube.

### Nonperiodic

| Precision | Atoms | Edges | CPU 1 | CPU 4 | CPU 8 | CUDA | cKDTree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP64 | 128 | 232 | 0.277 (0.017) | 0.394 (0.018) | 0.376 (0.062) | 0.172 (0.039) | 0.257 (0.038) |
| FP64 | 512 | 1,166 | 1.259 (0.125) | 0.765 (0.115) | 0.538 (0.025) | 1.297 (0.017) | 0.825 (0.017) |
| FP64 | 2,048 | 4,724 | 8.787 (0.158) | 3.261 (0.153) | 2.104 (0.093) | 3.396 (0.045) | 3.590 (0.015) |
| FP64 | 8,192 | 19,414 | 50.677 (5.981) | 16.851 (0.757) | 10.740 (0.198) | 13.175 (0.126) | 16.548 (0.123) |
| FP64 | 32,768 | 79,356 | 257.157 (15.685) | 80.176 (1.455) | 49.258 (0.318) | 57.931 (0.998) | 77.849 (0.426) |
| FP32 | 128 | 232 | 0.215 (0.006) | 0.338 (0.034) | 0.308 (0.087) | 0.165 (0.041) | 0.218 (0.019) |
| FP32 | 512 | 1,166 | 1.260 (0.143) | 0.694 (0.075) | 0.541 (0.023) | 1.291 (0.016) | 0.827 (0.013) |
| FP32 | 2,048 | 4,724 | 9.486 (0.811) | 3.500 (0.158) | 2.121 (0.091) | 3.384 (0.132) | 3.626 (0.036) |
| FP32 | 8,192 | 19,414 | 52.770 (6.968) | 17.219 (0.178) | 10.521 (0.267) | 13.136 (0.151) | 16.575 (0.040) |
| FP32 | 32,768 | 79,356 | 257.210 (6.745) | 80.242 (0.876) | 49.999 (0.119) | 58.389 (0.728) | 77.220 (1.284) |

### Skew-periodic

| Precision | Atoms | Edges | CPU 1 | CPU 4 | CPU 8 | CUDA | cKDTree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP64 | 128 | 266 | 2.662 (0.025) | 2.553 (0.035) | 2.543 (0.031) | 2.724 (0.019) | 1.621 (0.051) |
| FP64 | 512 | 1,302 | 11.136 (0.094) | 9.850 (0.123) | 9.549 (0.033) | 7.654 (0.243) | 4.006 (0.071) |
| FP64 | 2,048 | 5,110 | 49.051 (0.777) | 41.032 (0.203) | 39.347 (0.489) | 28.405 (0.316) | 15.457 (0.174) |
| FP64 | 8,192 | 20,400 | 220.017 (7.487) | 174.789 (1.240) | 167.096 (0.995) | 112.223 (0.440) | 63.227 (5.582) |
| FP64 | 32,768 | 81,822 | 1015.488 (35.344) | 780.841 (2.300) | 740.556 (1.596) | 452.914 (1.166) | 294.372 (1.235) |
| FP32 | 128 | 266 | 2.697 (0.027) | 2.558 (0.152) | 2.566 (0.026) | 2.713 (0.024) | 1.615 (0.048) |
| FP32 | 512 | 1,302 | 11.206 (0.270) | 10.011 (0.080) | 9.566 (0.008) | 7.650 (0.031) | 4.036 (0.078) |
| FP32 | 2,048 | 5,110 | 49.844 (0.926) | 41.079 (0.470) | 39.434 (0.373) | 28.447 (0.213) | 15.604 (0.220) |
| FP32 | 8,192 | 20,400 | 221.406 (2.451) | 175.543 (2.018) | 165.754 (1.487) | 112.277 (0.221) | 63.488 (6.268) |
| FP32 | 32,768 | 81,822 | 1037.231 (20.388) | 782.815 (3.243) | 742.759 (2.201) | 452.985 (1.250) | 298.758 (4.158) |

## Forced search algorithms

FP64, cutoff 1.0. Each cell gives brute force / cell list. The scaling tables show the corresponding auto timings.

| Workload | Atoms | CPU 1 | CPU 4 | CUDA |
| --- | --- | --- | --- | --- |
| nonperiodic | 128 | 0.213 (0.008) / 0.156 (0.013) | 0.282 (0.096) / 0.209 (0.079) | 0.170 (0.054) / 0.772 (0.048) |
| nonperiodic | 512 | 3.122 (0.007) / 1.210 (0.141) | 1.778 (0.250) / 0.598 (0.041) | 0.324 (0.027) / 1.294 (0.018) |
| nonperiodic | 2,048 | 49.566 (0.395) / 8.773 (0.218) | 26.830 (1.705) / 3.201 (0.161) | 1.687 (0.016) / 3.424 (0.169) |
| skew-periodic | 128 | 6.960 (0.063) / 2.675 (0.029) | 4.968 (2.142) / 2.573 (0.217) | 0.555 (0.022) / 2.715 (0.027) |
| skew-periodic | 512 | 90.234 (0.366) / 11.182 (0.097) | 52.990 (1.420) / 9.954 (0.225) | 6.444 (0.042) / 7.633 (0.033) |
| skew-periodic | 2,048 | 1356.811 (8.932) / 48.443 (0.719) | 770.163 (26.916) / 40.708 (0.172) | 347.971 (4.389) / 28.199 (0.289) |

## Cutoff sensitivity

FP64 with auto selection. The 1.0 rows come from the scaling sweep.

| Workload | Atoms | Cutoff | Edges | CPU 1 | CPU 4 | CUDA | cKDTree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nonperiodic | 2,048 | 0.50 | 654 | 7.345 (0.251) | 2.445 (0.119) | 3.123 (0.092) | 2.590 (0.022) |
| nonperiodic | 2,048 | 1.00 | 4,724 | 8.787 (0.158) | 3.261 (0.153) | 3.396 (0.045) | 3.590 (0.015) |
| nonperiodic | 2,048 | 1.75 | 23,784 | 12.451 (0.276) | 5.462 (0.209) | 4.353 (0.235) | 6.633 (0.383) |
| nonperiodic | 8,192 | 0.50 | 2,432 | 38.292 (0.095) | 11.900 (0.157) | 11.221 (0.052) | 12.065 (0.084) |
| nonperiodic | 8,192 | 1.00 | 19,414 | 50.677 (5.981) | 16.851 (0.757) | 13.175 (0.126) | 16.548 (0.123) |
| nonperiodic | 8,192 | 1.75 | 100,504 | 81.984 (1.242) | 33.460 (3.161) | 17.929 (0.517) | 30.479 (0.825) |
| skew-periodic | 2,048 | 0.50 | 642 | 46.374 (0.162) | 40.456 (0.986) | 28.229 (0.376) | 12.238 (0.171) |
| skew-periodic | 2,048 | 1.00 | 5,110 | 49.051 (0.777) | 41.032 (0.203) | 28.405 (0.316) | 15.457 (0.174) |
| skew-periodic | 2,048 | 1.75 | 27,236 | 55.861 (0.585) | 44.707 (1.342) | 30.557 (0.383) | 27.408 (0.390) |
| skew-periodic | 8,192 | 0.50 | 2,450 | 207.396 (1.148) | 173.651 (1.029) | 110.917 (1.224) | 44.768 (0.134) |
| skew-periodic | 8,192 | 1.00 | 20,400 | 220.017 (7.487) | 174.789 (1.240) | 112.223 (0.440) | 63.227 (5.582) |
| skew-periodic | 8,192 | 1.75 | 109,864 | 262.368 (2.720) | 187.607 (1.121) | 121.160 (1.022) | 112.649 (5.566) |

## Clustered replays

Both FP32 skew cells used eight clusters, periodicity on cell axes 1 and 3, and cutoff 1.0. The pymatgen adapter stopped at its output budget for 512 atoms. Repeating the 512-atom run with cKDTree alone verified all 10,426 edges. Both references verified the 128-atom replay.

| Atoms | Edges | CPU 1 | CPU 4 | CUDA | cKDTree | pymatgen |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 1,694 | 0.957 (0.007) | 1.073 (0.057) | 1.704 (0.135) | 0.884 (0.080) | 33.728 (0.293) |
| 512 | 10,426 | 4.256 (0.347) | 3.575 (0.083) | 3.428 (0.152) | 2.793 (0.261) | Budget exceeded |

## Reproduction

Run from the repository root. The benchmark command for each flag combination is `uv run --locked --no-sync python -m benchmarks.compare`. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. For CUDA, first run `uv sync --locked --reinstall-package tonari -Ccmake.define.TONARI_BUILD_CUDA=ON` and use `--backend cuda --device 0` in place of the CPU thread flags. Each row below gives the flags to append to the benchmark command.

| Sweep | Case flags | CPU flags |
| --- | --- | --- |
| Scaling | `--sizes 128 512 2048 8192 32768 --dtype float64` and again with `--dtype float32` | `--threads 1 4 8` |
| Forced algorithms | `--sizes 128 512 2048 --algorithm brute_force` and again with `--algorithm cell_list` | `--threads 1 4` |
| Cutoff | `--sizes 2048 8192 --cutoff 0.5` and again with `--cutoff 1.75` | `--threads 1 4` |
| 128-atom replay | `--input .artifacts/performance/clustered-small-fp32.npz --reference both` | `--threads 1 4` |
| 512-atom replay | `--input .artifacts/performance/clustered-fp32.npz` | `--threads 1 4` |

Create the two replay inputs with `examples.point_cloud.generate_cloud` and `save_case`. Use the FP32 cell rows `[[6, 0, 0], [2, 6, 0], [1, 1, 6]]` scaled by `(N / 128) ** (1 / 3)`, the periodic mask `[True, False, True]`, and cutoff 1.0. Generate FP32 coordinates with `distribution="clusters"`, `clusters=8`, `cluster_width=0.06`, and `seed=42`.

Raw JSON includes all seven samples, throughput, and native diagnostics. The local run directory also contains the replay inputs and the two incomplete CPU rows from the original 512-atom dual-reference attempt. [Run artifacts](../.artifacts/performance/) · [pymatgen budget result](../.artifacts/performance/unsupported-pymatgen-cpu-clustered.json)
