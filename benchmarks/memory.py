"""Host and GPU memory probing and conservative OOM guards for benchmarks."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
from pathlib import Path

MIN_SCALE_POINTS = 65_536
MAX_SCALE_POINTS = 65_536 * 1024
ALL_SCALE_SIZES = tuple(MIN_SCALE_POINTS << shift for shift in range(11))
DEFAULT_SCALE_SIZES = (65_536, 262_144, 1_048_576, 4_194_304, 16_777_216, 67_108_864)

_OOM_MARKERS = (
    "out of memory",
    "bad_alloc",
    "host allocation",
    "host output allocation",
    "host metadata allocation",
    "memory allocation",
    "unable to allocate",
)


def format_bytes(num_bytes: int) -> str:
    """Format a byte count as GiB or MiB for OOM diagnostics."""
    gib = 1024**3
    mib = 1024**2
    if num_bytes >= gib:
        return f"{num_bytes / gib:.2f} GiB"
    return f"{num_bytes / mib:.1f} MiB"


def _cgroup_memory_available_bytes() -> int | None:
    """Return remaining cgroup memory headroom when running under a memory limit."""
    # cgroup v2
    max_path = Path("/sys/fs/cgroup/memory.max")
    cur_path = Path("/sys/fs/cgroup/memory.current")
    if max_path.is_file() and cur_path.is_file():
        try:
            raw_max = max_path.read_text(encoding="utf-8").strip()
            if raw_max != "max":
                limit = int(raw_max)
                current = int(cur_path.read_text(encoding="utf-8").strip())
                return max(0, limit - current)
        except (OSError, ValueError):
            pass

    # cgroup v1
    v1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if v1_max.is_file() and v1_cur.is_file():
        try:
            limit = int(v1_max.read_text(encoding="utf-8").strip())
            if limit < (1 << 60):
                current = int(v1_cur.read_text(encoding="utf-8").strip())
                return max(0, limit - current)
        except (OSError, ValueError):
            pass
    return None


def available_host_memory_bytes() -> int | None:
    """Return currently available host RAM in bytes, respecting cgroup limits."""
    host_avail: int | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        host_avail = int(parts[1]) * 1024
                        break
        except (OSError, ValueError):
            host_avail = None

    if host_avail is None:
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                host_avail = int(pages) * int(page_size)
        except (AttributeError, OSError, ValueError):
            host_avail = None

    cgroup_avail = _cgroup_memory_available_bytes()
    if host_avail is not None and cgroup_avail is not None:
        return min(host_avail, cgroup_avail)
    return cgroup_avail if host_avail is None else host_avail


def _load_cudart() -> ctypes.CDLL | None:
    candidates = [
        "libcudart.so",
        "libcudart.so.13",
        ctypes.util.find_library("cudart"),
    ]
    for name in candidates:
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def available_gpu_memory_bytes(device: int = 0) -> int | None:
    """Return free GPU device memory in bytes for the selected CUDA device."""
    cudart = _load_cudart()
    if cudart is not None:
        try:
            if cudart.cudaSetDevice(ctypes.c_int(device)) == 0:
                # Trim the default stream-ordered pool so previously cached
                # buffers from earlier benchmark rows count as free memory.
                if hasattr(cudart, "cudaDeviceGetDefaultMemPool") and hasattr(
                    cudart, "cudaMemPoolTrimTo"
                ):
                    pool = ctypes.c_void_p()
                    if (
                        cudart.cudaDeviceGetDefaultMemPool(
                            ctypes.byref(pool), ctypes.c_int(device)
                        )
                        == 0
                        and pool.value
                    ):
                        cudart.cudaMemPoolTrimTo(pool, ctypes.c_size_t(0))
                free_bytes = ctypes.c_size_t(0)
                total_bytes = ctypes.c_size_t(0)
                if (
                    cudart.cudaMemGetInfo(
                        ctypes.byref(free_bytes), ctypes.byref(total_bytes)
                    )
                    == 0
                ):
                    return int(free_bytes.value)
        except (AttributeError, OSError):
            pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None or not isinstance(device, int) or device < 0:
        return None
    try:
        out = subprocess.check_output(  # noqa: S603
            [
                nvidia_smi,
                f"--id={device}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return int(out.splitlines()[0].strip()) * 1024 * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def gpu_device_info(device: int = 0) -> dict[str, int | str | None]:
    """Return best-effort GPU name, total VRAM bytes, and driver version."""
    info: dict[str, int | str | None] = {
        "name": None,
        "total_memory_bytes": None,
        "driver_version": None,
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None and isinstance(device, int) and device >= 0:
        try:
            out = subprocess.check_output(  # noqa: S603
                [
                    nvidia_smi,
                    f"--id={device}",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if out:
                parts = [part.strip() for part in out.splitlines()[0].split(",")]
                if len(parts) >= 1 and parts[0]:
                    info["name"] = parts[0]
                if len(parts) >= 2 and parts[1]:
                    info["total_memory_bytes"] = int(parts[1]) * 1024 * 1024
                if len(parts) >= 3 and parts[2]:
                    info["driver_version"] = parts[2]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    if info["total_memory_bytes"] is None:
        cudart = _load_cudart()
        if cudart is not None and isinstance(device, int) and device >= 0:
            try:
                if cudart.cudaSetDevice(ctypes.c_int(device)) == 0:
                    free_bytes = ctypes.c_size_t(0)
                    total_bytes = ctypes.c_size_t(0)
                    if (
                        cudart.cudaMemGetInfo(
                            ctypes.byref(free_bytes), ctypes.byref(total_bytes)
                        )
                        == 0
                    ):
                        info["total_memory_bytes"] = int(total_bytes.value)
            except (AttributeError, OSError):
                pass
    return info


def is_oom_error(exc: BaseException) -> bool:
    """Return True when an exception indicates host or GPU memory exhaustion."""
    if isinstance(exc, MemoryError):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _OOM_MARKERS)


def estimate_cloud_host_bytes(points: int, dtype: str = "float64") -> int:
    """Estimate peak host bytes to generate and hold an (N, 3) point cloud."""
    itemsize = 4 if dtype == "float32" else 8
    # generate_cloud builds float64 fractional (24*N), RNG temporaries (~24*N),
    # and output positions (3*itemsize*N).
    return points * (48 + 3 * itemsize)


def estimate_cuda_memory_bytes(
    points: int,
    *,
    estimated_nodes: int,
    estimated_edges: int,
    vectors: bool = False,
    distances: bool = False,
    dtype: str = "float64",
    resident: bool = True,
) -> tuple[int, int]:
    """Return estimated (host_bytes, gpu_bytes) for GPU-native CUDA search."""
    itemsize = 4 if dtype == "float32" else 8
    extra_edge = (3 * itemsize if vectors else 0) + (itemsize if distances else 0)
    periodic = estimated_nodes > points

    # Host output buffers hold the downloaded SoA arrays (Step 5 D2H).
    host_bytes = (42 + extra_edge) * estimated_edges + 64 * 1024 * 1024
    # Peak GPU VRAM occurs either during dense-grid build or batched SoA search
    # (plus GPU-resident output arrays when resident=True).
    pos_bytes = 3 * itemsize * points
    wrap_bytes = 48 * points if periodic else 0
    grid_cells = min(200_000_000, max(16, int(2.2 * estimated_nodes)))
    build_gpu = (
        pos_bytes
        + wrap_bytes
        + (64 if periodic else 48) * estimated_nodes
        + 16 * grid_cells
        + 64 * 1024 * 1024
    )
    batch_edges = min(1 << 24, max(1 << 19, min(estimated_edges, 4 * points)))
    resident_out_gpu = (36 + extra_edge) * estimated_edges if resident else 0
    search_gpu = (
        pos_bytes
        + wrap_bytes
        + (32 if periodic else 16) * estimated_nodes
        + 4 * grid_cells
        + (28 + extra_edge) * batch_edges
        + resident_out_gpu
        + 64 * 1024 * 1024
    )
    return host_bytes, max(build_gpu, search_gpu)


def estimate_ckdtree_host_bytes(points: int, *, estimated_edges: int) -> int:
    """Estimate peak additional host RAM for cKDTree reference and key comparison."""
    return 140 * points + 160 * estimated_edges


def check_memory(
    need_host: int,
    *,
    need_gpu: int = 0,
    device: int = 0,
    safety_fraction: float = 0.80,
    host_available_bytes: int | None = None,
    gpu_available_bytes: int | None = None,
) -> tuple[str, str] | None:
    """Return ('host'|'gpu', reason) when estimated memory exceeds available headroom."""
    host_avail = (
        available_host_memory_bytes()
        if host_available_bytes is None
        else host_available_bytes
    )
    if host_avail is not None and need_host > int(host_avail * safety_fraction):
        return (
            "host",
            f"estimated {format_bytes(need_host)} exceeds "
            f"{int(safety_fraction * 100)}% of {format_bytes(host_avail)} available host RAM",
        )
    if need_gpu > 0:
        gpu_avail = (
            available_gpu_memory_bytes(device)
            if gpu_available_bytes is None
            else gpu_available_bytes
        )
        if gpu_avail is not None and need_gpu > int(gpu_avail * safety_fraction):
            return (
                "gpu",
                f"estimated {format_bytes(need_gpu)} exceeds "
                f"{int(safety_fraction * 100)}% of {format_bytes(gpu_avail)} available GPU memory",
            )
    return None
