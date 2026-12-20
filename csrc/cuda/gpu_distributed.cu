#include "gpu_distributed.hpp"

#include "errors.hpp"
#include "geometry.hpp"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/std/tuple>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace tonari::cuda_detail::dist {
namespace {

using tonari::detail::FloatingEnvironment;
using tonari::detail::Interval;
using tonari::detail::kCoordinateLimit;
using tonari::detail::require_input;
using tonari::detail::require_search;

constexpr int kBlock = 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw SearchError(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceScope {
    int previous_{};
    bool restore_ = false;

public:
    explicit DeviceScope(int device) {
        require_input(device >= 0, "CUDA device must be nonnegative");
        check(cudaGetDevice(&previous_), "get current CUDA device");
        if (previous_ != device) {
            check(cudaSetDevice(device), "set CUDA execution device");
            restore_ = true;
        }
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    ~DeviceScope() {
        if (restore_) {
            cudaSetDevice(previous_);
        }
    }
};

class StreamOnError {
    cudaStream_t stream_;
    int exception_count_ = std::uncaught_exceptions();

public:
    explicit StreamOnError(cudaStream_t stream) : stream_(stream) {}
    StreamOnError(const StreamOnError&) = delete;
    StreamOnError& operator=(const StreamOnError&) = delete;
    ~StreamOnError() {
        if (std::uncaught_exceptions() > exception_count_) {
            cudaStreamSynchronize(stream_);
        }
    }
};

void validate_stream(int device, cudaStream_t stream) {
    int stream_device = -1;
    check(cudaStreamGetDevice(stream, &stream_device), "inspect CUDA execution stream");
    require_input(stream_device == device, "CUDA stream must belong to the execution device");
}

void require_device_ptr(const void* ptr, std::size_t count, int device, const char* message) {
    if (count == 0U) {
        return;
    }
    require_input(ptr != nullptr, message);
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr, ptr), "inspect CUDA device pointer");
    require_input(attr.type == cudaMemoryTypeDevice && attr.device == device, message);
}

void require_host_ptr(const void* ptr, std::size_t count, const char* message) {
    if (count == 0U) {
        return;
    }
    require_input(ptr != nullptr, message);
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr, ptr), "inspect CUDA host pointer");
    require_input(attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered,
                  message);
}

template <class U>
DeviceArray<U> alloc_device_array(std::size_t count, int device, cudaStream_t stream) {
    if (count == 0U) {
        return DeviceArray<U>(nullptr, 0U, 0U, device, stream, false);
    }
    require_search(count <= std::numeric_limits<std::size_t>::max() / sizeof(U),
                   "CUDA allocation byte count exceeds checked range");
    bool async_pool = false;
    void* raw = allocate_device_bytes(count * sizeof(U), device, stream, async_pool);
    return DeviceArray<U>(static_cast<U*>(raw), count, count, device, stream, async_pool);
}

DeviceArray<std::byte> alloc_cub_workspace(std::size_t bytes, int device, cudaStream_t stream) {
    return alloc_device_array<std::byte>(std::max<std::size_t>(bytes, 1U), device, stream);
}

template <class U>
void upload_async(U* dst, std::span<const U> src, cudaStream_t stream, const char* op) {
    if (!src.empty()) {
        check(cudaMemcpyAsync(dst, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, stream),
              op);
    }
}

template <class U>
void download_async(std::span<U> dst, const U* src, cudaStream_t stream, const char* op) {
    if (!dst.empty()) {
        check(cudaMemcpyAsync(dst.data(), src, dst.size_bytes(), cudaMemcpyDeviceToHost, stream),
              op);
    }
}

unsigned grid_for(std::size_t count) {
    if (count == 0U) {
        return 0U;
    }
    const std::size_t blocks =
        (count + static_cast<std::size_t>(kBlock) - 1U) / static_cast<std::size_t>(kBlock);
    return static_cast<unsigned>(std::min<std::size_t>(blocks, 65535U));
}

void validate_ordering(Ordering ordering) {
    switch (ordering) {
    case Ordering::unspecified:
    case Ordering::source:
    case Ordering::lexicographic:
        return;
    }
    throw InputError("invalid edge ordering");
}

__host__ __device__ __forceinline__ std::uint64_t double_to_ordered(double v) {
#ifdef __CUDA_ARCH__
    const auto bits = static_cast<std::uint64_t>(__double_as_longlong(v));
#else
    const auto bits = std::bit_cast<std::uint64_t>(v);
#endif
    return (bits & 0x8000000000000000ULL) ? ~bits : (bits ^ 0x8000000000000000ULL);
}

__host__ __device__ __forceinline__ double ordered_to_double(std::uint64_t ord) {
    const std::uint64_t bits = (ord & 0x8000000000000000ULL) ? (ord ^ 0x8000000000000000ULL) : ~ord;
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return std::bit_cast<double>(bits);
#endif
}

__device__ __forceinline__ unsigned long long warp_atomic_add_bucket(unsigned long long* counters,
                                                                     int bucket) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned mask = __activemask();
    const unsigned peers = __match_any_sync(mask, bucket);
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(peers) - 1;
    const unsigned count = __popc(peers);
    const unsigned rank = __popc(peers & ((1U << lane) - 1U));
    unsigned long long base = 0ULL;
    if (lane == leader) {
        base = atomicAdd(&counters[bucket], static_cast<unsigned long long>(count));
    }
    return __shfl_sync(peers, base, leader) + static_cast<unsigned long long>(rank);
#else
    return atomicAdd(&counters[bucket], 1ULL);
#endif
}

__device__ __forceinline__ double ldexp_rd(double v, int e) {
    if (v == 0.0 || !isfinite(v)) {
        return v;
    }
    const double r = ldexp(v, e);
    if (r == 0.0) {
        return v < 0.0 ? -0x1p-1074 : 0.0;
    }
    if (!isfinite(r)) {
        return v < 0.0 ? -INFINITY : 1.7976931348623157e+308;
    }
    if (fabs(r) <= 0x1p-1022) {
        return __dsub_rd(r, 0x1p-1074);
    }
    return r;
}

__device__ __forceinline__ double ldexp_ru(double v, int e) {
    if (v == 0.0 || !isfinite(v)) {
        return v;
    }
    const double r = ldexp(v, e);
    if (r == 0.0) {
        return v > 0.0 ? 0x1p-1074 : 0.0;
    }
    if (!isfinite(r)) {
        return v > 0.0 ? INFINITY : -1.7976931348623157e+308;
    }
    if (fabs(r) <= 0x1p-1022) {
        return __dadd_ru(r, 0x1p-1074);
    }
    return r;
}

__device__ __forceinline__ double dev_mul_scaled_mid(double x, double d_mid, int exp_a) {
    if (x == 0.0 || d_mid == 0.0) {
        return 0.0;
    }
    int ex = 0;
    const double mx = frexp(x, &ex);
    return ldexp(mx * d_mid, ex + exp_a);
}

__device__ __forceinline__ void dev_mul_scaled_point(double x, double d_lo, double d_hi, int exp_a,
                                                     double& out_lo, double& out_hi) {
    if (x == 0.0) {
        out_lo = 0.0;
        out_hi = 0.0;
        return;
    }
    int ex = 0;
    const double mx = frexp(x, &ex);
    const int te = ex + exp_a;
    const double ds[2] = {d_lo, d_hi};
    double lo = INFINITY;
    double hi = -INFINITY;
#pragma unroll
    for (int id = 0; id < 2; ++id) {
        const double d = ds[id];
        if (d == 0.0) {
            lo = fmin(lo, 0.0);
            hi = fmax(hi, 0.0);
        } else {
            const double p_lo = ldexp_rd(__dmul_rd(mx, d), te);
            const double p_hi = ldexp_ru(__dmul_ru(mx, d), te);
            lo = fmin(lo, p_lo);
            hi = fmax(hi, p_hi);
        }
    }
    out_lo = lo;
    out_hi = hi;
}

__device__ __forceinline__ void dev_add_interval(double a_lo, double a_hi, double b_lo, double b_hi,
                                                 double& out_lo, double& out_hi) {
    if (!isfinite(a_lo) || !isfinite(b_lo) || !isfinite(a_hi) || !isfinite(b_hi)) {
        out_lo = -INFINITY;
        out_hi = INFINITY;
        return;
    }
    out_lo = __dadd_rd(a_lo, b_lo);
    out_hi = __dadd_ru(a_hi, b_hi);
    if (isnan(out_lo)) {
        out_lo = -INFINITY;
    }
    if (isnan(out_hi)) {
        out_hi = INFINITY;
    }
}

__device__ __forceinline__ bool dev_compute_chart(const double p[3], const ScaledInverse& inv,
                                                  std::int64_t wrap[3], double clo[3],
                                                  double chi[3], double cmid[3], int& bad_wrap,
                                                  int& bad_chart) {
    constexpr double kLim = static_cast<double>(kCoordinateLimit);
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        double u_lo = 0.0;
        double u_hi = 0.0;
        double u_mid = 0.0;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            double p_lo = 0.0;
            double p_hi = 0.0;
            dev_mul_scaled_point(p[c], inv.lo[c][axis], inv.hi[c][axis], inv.exp[axis], p_lo, p_hi);
            dev_add_interval(u_lo, u_hi, p_lo, p_hi, u_lo, u_hi);
            u_mid += dev_mul_scaled_mid(p[c], inv.mid[c][axis], inv.exp[axis]);
        }
        if (!isfinite(u_lo) || !isfinite(u_hi) || u_lo > u_hi) {
            bad_chart = 1;
            return false;
        }
        if (!inv.active[axis]) {
            wrap[axis] = 0;
            clo[axis] = u_lo;
            chi[axis] = u_hi;
            const double mid_cand = isfinite(u_mid) ? u_mid : (0.5 * u_lo + 0.5 * u_hi);
            cmid[axis] = fmin(fmax(mid_cand, u_lo), u_hi);
            continue;
        }
        const double fl = floor(u_lo);
        const double fh = floor(u_hi);
        double f_mid = isfinite(u_mid) ? floor(u_mid) : floor(0.5 * u_lo + 0.5 * u_hi);
        if (f_mid < fl) {
            f_mid = fl;
        }
        if (f_mid > fh) {
            f_mid = fh;
        }
        if (!isfinite(f_mid) || f_mid <= -kLim || f_mid >= kLim) {
            bad_wrap = 1;
            return false;
        }
        const auto w = static_cast<std::int64_t>(f_mid);
        const auto wd = static_cast<double>(w);
        double wlo = __dsub_rd(u_lo, wd);
        double whi = __dsub_ru(u_hi, wd);
        if (fl == fh) {
            wlo = fmax(0.0, wlo);
            whi = fmin(1.0, whi);
        }
        if (!isfinite(wlo) || !isfinite(whi) || wlo > whi) {
            bad_chart = 1;
            return false;
        }
        wrap[axis] = w;
        clo[axis] = wlo;
        chi[axis] = whi;
        const double mid_cand = isfinite(u_mid) ? (u_mid - wd) : (0.5 * wlo + 0.5 * whi);
        cmid[axis] = fmin(fmax(mid_cand, wlo), whi);
    }
    return true;
}

template <class T>
__global__ void validate_shard_kernel(const T* __restrict__ positions,
                                      const std::int64_t* __restrict__ ids, std::int64_t count,
                                      int* __restrict__ flags) {
    int local_bad_pos = 0;
    int local_bad_id = 0;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        if (ids[i] < 0) {
            local_bad_id = 1;
        }
        if (!isfinite(static_cast<double>(positions[3 * i + 0])) ||
            !isfinite(static_cast<double>(positions[3 * i + 1])) ||
            !isfinite(static_cast<double>(positions[3 * i + 2]))) {
            local_bad_pos = 1;
        }
    }
    if (local_bad_pos != 0) {
        atomicExch(&flags[0], 1);
    }
    if (local_bad_id != 0) {
        atomicExch(&flags[1], 1);
    }
}

__global__ void count_ids_by_rank_kernel(const std::int64_t* __restrict__ ids, std::int64_t count,
                                         int ranks, unsigned long long* __restrict__ counts,
                                         int* __restrict__ bad_id) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t id = ids[i];
        if (id < 0) {
            atomicExch(bad_id, 1);
            continue;
        }
        const int dest = static_cast<int>(id % ranks);
        warp_atomic_add_bucket(counts, dest);
    }
}

__global__ void scatter_ids_by_rank_kernel(const std::int64_t* __restrict__ ids, std::int64_t count,
                                           int ranks, unsigned long long* __restrict__ cursors,
                                           std::int64_t* __restrict__ out_ids) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t id = ids[i];
        const int dest = static_cast<int>(id % ranks);
        const unsigned long long slot = warp_atomic_add_bucket(cursors, dest);
        out_ids[slot] = id;
    }
}

__global__ void check_adj_dup_i64_kernel(const std::int64_t* __restrict__ sorted,
                                         std::int64_t count, int* __restrict__ dup_flag) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i + 1 < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        if (sorted[i] == sorted[i + 1]) {
            atomicExch(dup_flag, 1);
        }
    }
}

struct ChartBoundsSummary {
    unsigned long long min_ord[3];
    unsigned long long max_ord[3];
    int bad_pos;
    int bad_id;
    int bad_wrap;
    int bad_chart;
};

struct ChartBoundsAcc {
    double lo[3];
    double hi[3];
    int bad_pos;
    int bad_id;
    int bad_wrap;
    int bad_chart;
};

struct ChartBoundsOp {
    __device__ __forceinline__ ChartBoundsAcc operator()(const ChartBoundsAcc& a,
                                                         const ChartBoundsAcc& b) const {
        ChartBoundsAcc out;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            out.lo[c] = fmin(a.lo[c], b.lo[c]);
            out.hi[c] = fmax(a.hi[c], b.hi[c]);
        }
        out.bad_pos = a.bad_pos | b.bad_pos;
        out.bad_id = a.bad_id | b.bad_id;
        out.bad_wrap = a.bad_wrap | b.bad_wrap;
        out.bad_chart = a.bad_chart | b.bad_chart;
        return out;
    }
};

__device__ __forceinline__ void commit_chart_summary(const ChartBoundsAcc& r,
                                                     ChartBoundsSummary* summary) {
    if (r.bad_pos != 0) {
        atomicExch(&summary->bad_pos, 1);
    }
    if (r.bad_id != 0) {
        atomicExch(&summary->bad_id, 1);
    }
    if (r.bad_wrap != 0) {
        atomicExch(&summary->bad_wrap, 1);
    }
    if (r.bad_chart != 0) {
        atomicExch(&summary->bad_chart, 1);
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        if (isfinite(r.lo[a])) {
            atomicMin(&summary->min_ord[a], double_to_ordered(r.lo[a]));
        }
        if (isfinite(r.hi[a])) {
            atomicMax(&summary->max_ord[a], double_to_ordered(r.hi[a]));
        }
    }
}

template <class T>
__global__ void compute_chart_bounds_kernel(const T* __restrict__ positions, std::int64_t count,
                                            ScaledInverse inv,
                                            ChartBoundsSummary* __restrict__ summary) {
    ChartBoundsAcc acc;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        acc.lo[a] = INFINITY;
        acc.hi[a] = -INFINITY;
    }
    acc.bad_pos = 0;
    acc.bad_id = 0;
    acc.bad_wrap = 0;
    acc.bad_chart = 0;

    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double p[3] = {static_cast<double>(positions[3 * i + 0]),
                             static_cast<double>(positions[3 * i + 1]),
                             static_cast<double>(positions[3 * i + 2])};
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) {
            acc.bad_pos = 1;
            continue;
        }
        std::int64_t wrap[3]{};
        double clo[3]{};
        double chi[3]{};
        double cmid[3]{};
        if (!dev_compute_chart(p, inv, wrap, clo, chi, cmid, acc.bad_wrap, acc.bad_chart)) {
            continue;
        }
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            acc.lo[a] = fmin(acc.lo[a], clo[a]);
            acc.hi[a] = fmax(acc.hi[a], chi[a]);
        }
    }

    using BlockReduce = cub::BlockReduce<ChartBoundsAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const ChartBoundsAcc reduced = BlockReduce(smem).Reduce(acc, ChartBoundsOp{});
    if (threadIdx.x == 0) {
        commit_chart_summary(reduced, summary);
    }
}

template <class T>
__global__ void
compute_migration_dest_kernel(const T* __restrict__ positions, const std::int64_t* __restrict__ ids,
                              std::int64_t count, int ranks, bool replicated, int split_axis,
                              const double* __restrict__ cuts, ScaledInverse inv,
                              std::int32_t* __restrict__ dests,
                              unsigned long long* __restrict__ counts, int* __restrict__ status) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t id = ids[i];
        if (id < 0) {
            atomicExch(&status[1], 1);
            continue;
        }
        const double p[3] = {static_cast<double>(positions[3 * i + 0]),
                             static_cast<double>(positions[3 * i + 1]),
                             static_cast<double>(positions[3 * i + 2])};
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) {
            atomicExch(&status[0], 1);
            continue;
        }
        int dest = 0;
        if (replicated || ranks == 1) {
            dest = static_cast<int>(id % ranks);
        } else {
            std::int64_t wrap[3]{};
            double clo[3]{};
            double chi[3]{};
            double cmid[3]{};
            int bw = 0;
            int bc = 0;
            if (!dev_compute_chart(p, inv, wrap, clo, chi, cmid, bw, bc)) {
                if (bw != 0) {
                    atomicExch(&status[2], 1);
                }
                if (bc != 0) {
                    atomicExch(&status[3], 1);
                }
                continue;
            }
            const double val = cmid[split_axis];
            int lo = 0;
            int hi = ranks;
            while (hi - lo > 1) {
                const int mid = lo + (hi - lo) / 2;
                if (val < cuts[mid]) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            dest = lo;
        }
        dests[i] = static_cast<std::int32_t>(dest);
        warp_atomic_add_bucket(counts, dest);
    }
}

template <class T>
__global__ void
pack_migrated_atoms_kernel(const T* __restrict__ positions, const std::int64_t* __restrict__ ids,
                           const std::int32_t* __restrict__ dests, std::int64_t count,
                           std::int64_t origin_rank, unsigned long long* __restrict__ cursors,
                           AtomPacket<T>* __restrict__ out_packets) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int dest = static_cast<int>(dests[i]);
        const unsigned long long slot = warp_atomic_add_bucket(cursors, dest);
        AtomPacket<T> pkt{};
        pkt.id = ids[i];
        pkt.origin_rank = origin_rank;
        pkt.origin_slot = i;
        pkt.pos[0] = positions[3 * i + 0];
        pkt.pos[1] = positions[3 * i + 1];
        pkt.pos[2] = positions[3 * i + 2];
        pkt.pad = T{0};
        out_packets[slot] = pkt;
    }
}

template <class T>
__global__ void extract_atom_packet_keys_kernel(const AtomPacket<T>* __restrict__ packets,
                                                std::int64_t count, std::int64_t* __restrict__ keys,
                                                std::int64_t* __restrict__ perm) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = packets[i].id;
        perm[i] = i;
    }
}

template <class T>
__global__ void unpack_sorted_atoms_kernel(
    const AtomPacket<T>* __restrict__ packets, const std::int64_t* __restrict__ perm,
    std::int64_t count, ScaledInverse inv, T* __restrict__ out_pos,
    std::int64_t* __restrict__ out_ids, std::int64_t* __restrict__ out_wraps,
    std::int32_t* __restrict__ out_origin_rank, std::int64_t* __restrict__ out_origin_slot,
    double* __restrict__ out_chart_lo, double* __restrict__ out_chart_hi,
    ChartBoundsSummary* __restrict__ summary) {
    ChartBoundsAcc acc;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        acc.lo[a] = INFINITY;
        acc.hi[a] = -INFINITY;
    }
    acc.bad_pos = 0;
    acc.bad_id = 0;
    acc.bad_wrap = 0;
    acc.bad_chart = 0;

    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t src = perm != nullptr ? perm[i] : i;
        const AtomPacket<T> pkt = packets[src];
        if (pkt.id < 0 || pkt.origin_rank < 0 || pkt.origin_rank > INT32_MAX ||
            pkt.origin_slot < 0) {
            acc.bad_id = 1;
            continue;
        }
        const double p[3] = {static_cast<double>(pkt.pos[0]), static_cast<double>(pkt.pos[1]),
                             static_cast<double>(pkt.pos[2])};
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) {
            acc.bad_pos = 1;
            continue;
        }
        std::int64_t wrap[3]{};
        double clo[3]{};
        double chi[3]{};
        double cmid[3]{};
        if (!dev_compute_chart(p, inv, wrap, clo, chi, cmid, acc.bad_wrap, acc.bad_chart)) {
            continue;
        }
        out_ids[i] = pkt.id;
        out_origin_rank[i] = static_cast<std::int32_t>(pkt.origin_rank);
        out_origin_slot[i] = pkt.origin_slot;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            out_pos[3 * i + a] = pkt.pos[a];
            out_wraps[3 * i + a] = wrap[a];
            out_chart_lo[3 * i + a] = clo[a];
            out_chart_hi[3 * i + a] = chi[a];
            acc.lo[a] = fmin(acc.lo[a], clo[a]);
            acc.hi[a] = fmax(acc.hi[a], chi[a]);
        }
    }

    using BlockReduce = cub::BlockReduce<ChartBoundsAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const ChartBoundsAcc reduced = BlockReduce(smem).Reduce(acc, ChartBoundsOp{});
    if (threadIdx.x == 0) {
        commit_chart_summary(reduced, summary);
    }
}

struct HaloParams {
    double reach[3];
    std::uint8_t active[3];
};

__device__ __forceinline__ bool dev_compute_halo_range(const double clo[3], const double chi[3],
                                                       const double rlo[3], const double rhi[3],
                                                       const HaloParams& hp, std::int64_t start[3],
                                                       std::int64_t stop[3], int& bad_range) {
    constexpr double kLim = static_cast<double>(kCoordinateLimit);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        const double exp_lo = __dsub_rd(rlo[a], hp.reach[a]);
        const double exp_hi = __dadd_ru(rhi[a], hp.reach[a]);
        if (!hp.active[a]) {
            if (isfinite(exp_lo) && chi[a] < exp_lo) {
                return false;
            }
            if (isfinite(exp_hi) && clo[a] > exp_hi) {
                return false;
            }
            start[a] = 0;
            stop[a] = 0;
            continue;
        }
        if (!isfinite(exp_lo) || !isfinite(exp_hi)) {
            bad_range = 1;
            return false;
        }
        const double diff_lo = __dsub_rd(exp_lo, chi[a]);
        const double diff_hi = __dsub_ru(exp_hi, clo[a]);
        if (!isfinite(diff_lo) || !isfinite(diff_hi)) {
            bad_range = 1;
            return false;
        }
        const double first_d = ceil(diff_lo);
        const double last_d = floor(diff_hi);
        if (first_d > last_d) {
            return false;
        }
        if (!isfinite(first_d) || !isfinite(last_d) || first_d <= -kLim || last_d >= kLim) {
            bad_range = 1;
            return false;
        }
        start[a] = static_cast<std::int64_t>(first_d);
        stop[a] = static_cast<std::int64_t>(last_d);
    }
    return true;
}

__global__ void
count_halo_packets_kernel(const double* __restrict__ chart_lo, const double* __restrict__ chart_hi,
                          std::int64_t atom_count, const int* __restrict__ active_peers,
                          const double* __restrict__ peer_bounds_6, std::int64_t peer_count,
                          HaloParams hp, std::uint64_t budget,
                          unsigned long long* __restrict__ counts,
                          unsigned long long* __restrict__ total_count, int* __restrict__ status) {
    const std::int64_t total_pairs = atom_count * peer_count;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs; idx += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t atom_i = idx / peer_count;
        const std::int64_t peer_idx = idx % peer_count;
        const int peer_rank = active_peers[peer_idx];
        const double clo[3] = {chart_lo[3 * atom_i + 0], chart_lo[3 * atom_i + 1],
                               chart_lo[3 * atom_i + 2]};
        const double chi[3] = {chart_hi[3 * atom_i + 0], chart_hi[3 * atom_i + 1],
                               chart_hi[3 * atom_i + 2]};
        const double rlo[3] = {peer_bounds_6[6 * peer_idx + 0], peer_bounds_6[6 * peer_idx + 1],
                               peer_bounds_6[6 * peer_idx + 2]};
        const double rhi[3] = {peer_bounds_6[6 * peer_idx + 3], peer_bounds_6[6 * peer_idx + 4],
                               peer_bounds_6[6 * peer_idx + 5]};
        std::int64_t start[3]{};
        std::int64_t stop[3]{};
        int bad_range = 0;
        if (!dev_compute_halo_range(clo, chi, rlo, rhi, hp, start, stop, bad_range)) {
            if (bad_range != 0) {
                atomicExch(&status[0], 1);
            }
            continue;
        }
        const auto c0 = static_cast<std::uint64_t>(stop[0] - start[0] + 1);
        const auto c1 = static_cast<std::uint64_t>(stop[1] - start[1] + 1);
        const auto c2 = static_cast<std::uint64_t>(stop[2] - start[2] + 1);
        if (c0 > budget || c1 > budget / c0) {
            atomicExch(&status[1], 1);
            continue;
        }
        const std::uint64_t c01 = c0 * c1;
        if (c2 > budget / c01) {
            atomicExch(&status[1], 1);
            continue;
        }
        const std::uint64_t prod = c01 * c2;
        if (status[1] != 0) {
            continue;
        }
        const unsigned long long prev =
            atomicAdd(total_count, static_cast<unsigned long long>(prod));
        if (prev > budget || prod > budget - prev) {
            atomicExch(&status[1], 1);
            continue;
        }
        atomicAdd(&counts[peer_rank], static_cast<unsigned long long>(prod));
    }
}

template <class T>
__global__ void
emit_halo_packets_kernel(const T* __restrict__ positions, const std::int64_t* __restrict__ ids,
                         const std::int64_t* __restrict__ wraps,
                         const double* __restrict__ chart_lo, const double* __restrict__ chart_hi,
                         std::int64_t atom_count, const int* __restrict__ active_peers,
                         const double* __restrict__ peer_bounds_6, std::int64_t peer_count,
                         HaloParams hp, unsigned long long* __restrict__ cursors,
                         TargetPacket<T>* __restrict__ out_packets) {
    const std::int64_t total_pairs = atom_count * peer_count;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs; idx += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t atom_i = idx / peer_count;
        const std::int64_t peer_idx = idx % peer_count;
        const int peer_rank = active_peers[peer_idx];
        const double clo[3] = {chart_lo[3 * atom_i + 0], chart_lo[3 * atom_i + 1],
                               chart_lo[3 * atom_i + 2]};
        const double chi[3] = {chart_hi[3 * atom_i + 0], chart_hi[3 * atom_i + 1],
                               chart_hi[3 * atom_i + 2]};
        const double rlo[3] = {peer_bounds_6[6 * peer_idx + 0], peer_bounds_6[6 * peer_idx + 1],
                               peer_bounds_6[6 * peer_idx + 2]};
        const double rhi[3] = {peer_bounds_6[6 * peer_idx + 3], peer_bounds_6[6 * peer_idx + 4],
                               peer_bounds_6[6 * peer_idx + 5]};
        std::int64_t start[3]{};
        std::int64_t stop[3]{};
        int bad_range = 0;
        if (!dev_compute_halo_range(clo, chi, rlo, rhi, hp, start, stop, bad_range)) {
            continue;
        }
        const auto prod = static_cast<unsigned long long>(stop[0] - start[0] + 1) *
                          static_cast<unsigned long long>(stop[1] - start[1] + 1) *
                          static_cast<unsigned long long>(stop[2] - start[2] + 1);
        unsigned long long cursor = atomicAdd(&cursors[peer_rank], prod);
        const std::int64_t id = ids[atom_i];
        const std::int64_t w0 = wraps[3 * atom_i + 0];
        const std::int64_t w1 = wraps[3 * atom_i + 1];
        const std::int64_t w2 = wraps[3 * atom_i + 2];
        const T p0 = positions[3 * atom_i + 0];
        const T p1 = positions[3 * atom_i + 1];
        const T p2 = positions[3 * atom_i + 2];
        for (std::int64_t x = start[0]; x <= stop[0]; ++x) {
            for (std::int64_t y = start[1]; y <= stop[1]; ++y) {
                for (std::int64_t z = start[2]; z <= stop[2]; ++z) {
                    TargetPacket<T> pkt{};
                    pkt.id = id;
                    pkt.wrap[0] = w0;
                    pkt.wrap[1] = w1;
                    pkt.wrap[2] = w2;
                    pkt.image[0] = x;
                    pkt.image[1] = y;
                    pkt.image[2] = z;
                    pkt.pos[0] = p0;
                    pkt.pos[1] = p1;
                    pkt.pos[2] = p2;
                    pkt.pad = T{0};
                    out_packets[cursor++] = pkt;
                }
            }
        }
    }
}

template <class T>
__global__ void unpack_target_packets_kernel(const TargetPacket<T>* __restrict__ packets,
                                             std::int64_t count, T* __restrict__ out_pos,
                                             std::int64_t* __restrict__ out_ids,
                                             std::int64_t* __restrict__ out_wraps,
                                             std::int64_t* __restrict__ out_images) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const TargetPacket<T> pkt = packets[i];
        out_ids[i] = pkt.id;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            out_pos[3 * i + a] = pkt.pos[a];
            out_wraps[3 * i + a] = pkt.wrap[a];
            out_images[3 * i + a] = pkt.image[a];
        }
    }
}

__global__ void analyze_edge_destinations_kernel(
    const std::int64_t* __restrict__ edge_sources, std::int64_t edge_count,
    const std::int64_t* __restrict__ shard_ids, const std::int32_t* __restrict__ shard_origin_rank,
    const std::int64_t* __restrict__ shard_origin_slot, std::int64_t shard_count, int ranks,
    std::int32_t* __restrict__ out_dest_rank, std::int64_t* __restrict__ out_source_slot,
    unsigned long long* __restrict__ counts, int* __restrict__ bad_flags) {
    for (std::int64_t e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < edge_count; e += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t src_id = edge_sources[e];
        std::int64_t lo = 0;
        std::int64_t hi = shard_count;
        while (lo < hi) {
            const std::int64_t mid = lo + (hi - lo) / 2;
            if (shard_ids[mid] < src_id) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo >= shard_count || shard_ids[lo] != src_id) {
            atomicExch(&bad_flags[0], 1);
            continue;
        }
        const std::int32_t dest = shard_origin_rank[lo];
        if (dest < 0 || dest >= ranks) {
            atomicExch(&bad_flags[1], 1);
            continue;
        }
        out_dest_rank[e] = dest;
        out_source_slot[e] = shard_origin_slot[lo];
        warp_atomic_add_bucket(counts, static_cast<int>(dest));
    }
}

template <class T>
__global__ void pack_routed_edges_kernel(
    const std::int64_t* __restrict__ structure, const std::int64_t* __restrict__ source,
    const std::int64_t* __restrict__ target, const std::int32_t* __restrict__ shifts,
    const T* __restrict__ vectors, const T* __restrict__ distances,
    const std::int32_t* __restrict__ dest_rank, const std::int64_t* __restrict__ source_slot,
    std::int64_t count, unsigned long long* __restrict__ cursors,
    EdgePacket<T>* __restrict__ out_packets) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const int dest = static_cast<int>(dest_rank[i]);
        const unsigned long long slot = warp_atomic_add_bucket(cursors, dest);
        EdgePacket<T> pkt{};
        pkt.structure = structure[i];
        pkt.source = source[i];
        pkt.target = target[i];
        pkt.source_input_slot = source_slot[i];
        pkt.shift[0] = shifts[3 * i + 0];
        pkt.shift[1] = shifts[3 * i + 1];
        pkt.shift[2] = shifts[3 * i + 2];
        pkt.pad = 0;
        if (vectors != nullptr) {
            pkt.vec[0] = vectors[3 * i + 0];
            pkt.vec[1] = vectors[3 * i + 1];
            pkt.vec[2] = vectors[3 * i + 2];
        } else {
            pkt.vec[0] = T{0};
            pkt.vec[1] = T{0};
            pkt.vec[2] = T{0};
        }
        pkt.dist = distances != nullptr ? distances[i] : T{0};
        out_packets[slot] = pkt;
    }
}

template <class T>
__global__ void pack_gather_edges_kernel(const std::int64_t* __restrict__ structure,
                                         const std::int64_t* __restrict__ source,
                                         const std::int64_t* __restrict__ target,
                                         const std::int32_t* __restrict__ shifts,
                                         const T* __restrict__ vectors,
                                         const T* __restrict__ distances, std::int64_t count,
                                         EdgePacket<T>* __restrict__ out_packets) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        EdgePacket<T> pkt{};
        pkt.structure = structure[i];
        pkt.source = source[i];
        pkt.target = target[i];
        pkt.source_input_slot = 0;
        pkt.shift[0] = shifts[3 * i + 0];
        pkt.shift[1] = shifts[3 * i + 1];
        pkt.shift[2] = shifts[3 * i + 2];
        pkt.pad = 0;
        if (vectors != nullptr) {
            pkt.vec[0] = vectors[3 * i + 0];
            pkt.vec[1] = vectors[3 * i + 1];
            pkt.vec[2] = vectors[3 * i + 2];
        } else {
            pkt.vec[0] = T{0};
            pkt.vec[1] = T{0};
            pkt.vec[2] = T{0};
        }
        pkt.dist = distances != nullptr ? distances[i] : T{0};
        out_packets[i] = pkt;
    }
}

struct DistSrcKey {
    std::int64_t structure;
    std::int64_t source;
};

struct DistSrcKeyDecomposer {
    __host__ __device__ auto operator()(DistSrcKey& k) const {
        return cuda::std::tie(k.structure, k.source);
    }
};

struct DistLexKey {
    std::int64_t structure;
    std::int64_t source;
    std::int64_t target;
    std::int32_t sx;
    std::int32_t sy;
    std::int32_t sz;
};

struct DistLexKeyDecomposer {
    __host__ __device__ auto operator()(DistLexKey& k) const {
        return cuda::std::tie(k.structure, k.source, k.target, k.sx, k.sy, k.sz);
    }
};

template <class T>
__global__ void build_packet_src_keys_kernel(const EdgePacket<T>* __restrict__ packets,
                                             std::int64_t count, DistSrcKey* __restrict__ keys,
                                             std::int64_t* __restrict__ perm) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = DistSrcKey{packets[i].structure, packets[i].source};
        perm[i] = i;
    }
}

template <class T>
__global__ void build_packet_lex_keys_kernel(const EdgePacket<T>* __restrict__ packets,
                                             std::int64_t count, DistLexKey* __restrict__ keys,
                                             std::int64_t* __restrict__ perm) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const EdgePacket<T>& pkt = packets[i];
        keys[i] = DistLexKey{pkt.structure, pkt.source,   pkt.target,
                             pkt.shift[0],  pkt.shift[1], pkt.shift[2]};
        perm[i] = i;
    }
}

template <class T>
__global__ void unpack_edge_packets_kernel(
    const EdgePacket<T>* __restrict__ packets, const std::int64_t* __restrict__ perm,
    std::int64_t count, std::int64_t* __restrict__ out_structure,
    std::int64_t* __restrict__ out_source, std::int64_t* __restrict__ out_target,
    std::int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
    T* __restrict__ out_distances, std::int64_t* __restrict__ out_source_slot) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t src = perm != nullptr ? perm[i] : i;
        const EdgePacket<T> pkt = packets[src];
        out_structure[i] = pkt.structure;
        out_source[i] = pkt.source;
        out_target[i] = pkt.target;
        out_shifts[3 * i + 0] = pkt.shift[0];
        out_shifts[3 * i + 1] = pkt.shift[1];
        out_shifts[3 * i + 2] = pkt.shift[2];
        if (out_vectors != nullptr) {
            out_vectors[3 * i + 0] = pkt.vec[0];
            out_vectors[3 * i + 1] = pkt.vec[1];
            out_vectors[3 * i + 2] = pkt.vec[2];
        }
        if (out_distances != nullptr) {
            out_distances[i] = pkt.dist;
        }
        out_source_slot[i] = pkt.source_input_slot;
    }
}

__global__ void build_soa_src_keys_kernel(const std::int64_t* __restrict__ structure,
                                          const std::int64_t* __restrict__ source,
                                          std::int64_t count, DistSrcKey* __restrict__ keys,
                                          std::int64_t* __restrict__ perm) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = DistSrcKey{structure[i], source[i]};
        perm[i] = i;
    }
}

__global__ void build_soa_lex_keys_kernel(const std::int64_t* __restrict__ structure,
                                          const std::int64_t* __restrict__ source,
                                          const std::int64_t* __restrict__ target,
                                          const std::int32_t* __restrict__ shifts,
                                          std::int64_t count, DistLexKey* __restrict__ keys,
                                          std::int64_t* __restrict__ perm) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = DistLexKey{structure[i],      source[i],         target[i],
                             shifts[3 * i + 0], shifts[3 * i + 1], shifts[3 * i + 2]};
        perm[i] = i;
    }
}

template <class T>
__global__ void gather_edges_with_slots_kernel(
    const std::int64_t* __restrict__ perm, std::int64_t count,
    const std::int64_t* __restrict__ in_structure, const std::int64_t* __restrict__ in_source,
    const std::int64_t* __restrict__ in_target, const std::int32_t* __restrict__ in_shifts,
    const T* __restrict__ in_vectors, const T* __restrict__ in_distances,
    const std::int64_t* __restrict__ in_slot, std::int64_t* __restrict__ out_structure,
    std::int64_t* __restrict__ out_source, std::int64_t* __restrict__ out_target,
    std::int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
    T* __restrict__ out_distances, std::int64_t* __restrict__ out_slot) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t src = perm[i];
        out_structure[i] = in_structure[src];
        out_source[i] = in_source[src];
        out_target[i] = in_target[src];
        out_shifts[3 * i + 0] = in_shifts[3 * src + 0];
        out_shifts[3 * i + 1] = in_shifts[3 * src + 1];
        out_shifts[3 * i + 2] = in_shifts[3 * src + 2];
        if (out_vectors != nullptr) {
            out_vectors[3 * i + 0] = in_vectors[3 * src + 0];
            out_vectors[3 * i + 1] = in_vectors[3 * src + 1];
            out_vectors[3 * i + 2] = in_vectors[3 * src + 2];
        }
        if (out_distances != nullptr) {
            out_distances[i] = in_distances[src];
        }
        if (out_slot != nullptr) {
            out_slot[i] = in_slot[src];
        }
    }
}

__global__ void remap_batch_edges_kernel(std::int64_t* __restrict__ structure,
                                         std::int64_t* __restrict__ source,
                                         std::int64_t* __restrict__ target, std::int64_t edge_count,
                                         const std::int64_t* __restrict__ structure_ids,
                                         const std::int64_t* __restrict__ first_atoms,
                                         const std::int64_t* __restrict__ local_offsets,
                                         std::int64_t num_structures, int* __restrict__ bad_flag) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < edge_count; i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t s = structure[i];
        if (s < 0 || s >= num_structures) {
            atomicExch(bad_flag, 1);
            continue;
        }
        const std::int64_t first = first_atoms[s];
        const std::int64_t local_first = local_offsets[s];
        const std::int64_t ds = source[i] - local_first;
        const std::int64_t dt = target[i] - local_first;
        if (ds < 0 || dt < 0 || first > INT64_MAX - ds || first > INT64_MAX - dt) {
            atomicExch(bad_flag, 1);
            continue;
        }
        structure[i] = structure_ids[s];
        source[i] = first + ds;
        target[i] = first + dt;
    }
}

void exclusive_sum_u64(const unsigned long long* d_in, unsigned long long* d_out, int ranks,
                       int device, cudaStream_t stream) {
    std::size_t scan_bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_in, d_out,
                                        static_cast<std::int64_t>(ranks), stream),
          "size CUDA distributed bucket scan");
    auto ws = alloc_cub_workspace(scan_bytes, device, stream);
    check(cub::DeviceScan::ExclusiveSum(ws.data(), scan_bytes, d_in, d_out,
                                        static_cast<std::int64_t>(ranks), stream),
          "run CUDA distributed bucket scan");
}

} // namespace

ScaledInverse make_scaled_inverse(const std::array<std::array<Interval, 3>, 3>& inv,
                                  const std::array<bool, 3>& active) {
    const FloatingEnvironment environment;
    ScaledInverse out{};
    for (int a = 0; a < 3; ++a) {
        out.active[a] = active[a] ? 1U : 0U;
        long double max_abs = 0.0L;
        for (int c = 0; c < 3; ++c) {
            require_search(tonari::detail::finite(inv[c][a]) && inv[c][a].lo <= inv[c][a].hi,
                           "geometry-certification failed: inverse enclosure overflow");
            max_abs = std::max(max_abs, std::max(std::abs(inv[c][a].lo), std::abs(inv[c][a].hi)));
        }
        require_search(std::isfinite(max_abs),
                       "geometry-certification failed: inverse enclosure overflow");
        const int exp_a = max_abs == 0.0L ? 0 : std::ilogb(max_abs);
        out.exp[a] = exp_a;
        for (int c = 0; c < 3; ++c) {
            const long double sl = std::ldexp(inv[c][a].lo, -exp_a);
            const long double sh = std::ldexp(inv[c][a].hi, -exp_a);
            double dl = static_cast<double>(sl);
            if (static_cast<long double>(dl) > sl) {
                dl = std::nextafter(dl, -std::numeric_limits<double>::infinity());
            }
            double dh = static_cast<double>(sh);
            if (static_cast<long double>(dh) < sh) {
                dh = std::nextafter(dh, std::numeric_limits<double>::infinity());
            }
            const double mid = std::clamp(static_cast<double>(0.5L * (sl + sh)), dl, dh);
            out.lo[c][a] = dl;
            out.hi[c][a] = dh;
            out.mid[c][a] = mid;
        }
    }
    return out;
}

template <Coordinate T>
void validate_device_shard(std::span<const T> d_positions, std::span<const std::int64_t> d_ids,
                           int device, cudaStream_t stream) {
    require_input(d_positions.size() % 3 == 0 && d_positions.size() / 3 == d_ids.size(),
                  "positions must contain one Cartesian triple per atom ID");
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_positions.data(), d_positions.size(), device,
                       "device positions must belong to the execution device");
    require_device_ptr(d_ids.data(), d_ids.size(), device,
                       "device atom IDs must belong to the execution device");
    if (d_ids.empty()) {
        return;
    }
    const StreamOnError guard(stream);
    auto d_flags = alloc_device_array<int>(2U, device, stream);
    check(cudaMemsetAsync(d_flags.data(), 0, 2U * sizeof(int), stream),
          "clear CUDA shard validation flags");
    validate_shard_kernel<T><<<grid_for(d_ids.size()), kBlock, 0, stream>>>(
        d_positions.data(), d_ids.data(), static_cast<std::int64_t>(d_ids.size()), d_flags.data());
    check(cudaGetLastError(), "launch CUDA shard validation kernel");
    std::array<int, 2> flags{};
    download_async(std::span<int>(flags), d_flags.data(), stream,
                   "read CUDA shard validation flags");
    check(cudaStreamSynchronize(stream), "complete CUDA shard validation");
    require_input(flags[0] == 0, "positions must contain only finite values");
    require_input(flags[1] == 0, "global atom IDs must be nonnegative");
}

DeviceBuckets<std::int64_t> bucket_ids_by_rank_device(std::span<const std::int64_t> d_ids,
                                                      int ranks, int device, cudaStream_t stream) {
    require_input(ranks > 0, "MPI rank count must be positive");
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_ids.data(), d_ids.size(), device,
                       "device atom IDs must belong to the execution device");
    DeviceBuckets<std::int64_t> out;
    out.counts.assign(static_cast<std::size_t>(ranks), 0);
    out.data = DeviceArray<std::int64_t>(nullptr, 0U, 0U, device, stream, false);
    if (d_ids.empty()) {
        return out;
    }

    const StreamOnError guard(stream);
    const std::size_t n = d_ids.size();
    auto d_counts =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    auto d_bad = alloc_device_array<int>(1U, device, stream);
    check(cudaMemsetAsync(d_counts.data(), 0, d_counts.size_bytes(), stream),
          "clear CUDA ID bucket counts");
    check(cudaMemsetAsync(d_bad.data(), 0, sizeof(int), stream), "clear CUDA ID validation flag");
    count_ids_by_rank_kernel<<<grid_for(n), kBlock, 0, stream>>>(
        d_ids.data(), static_cast<std::int64_t>(n), ranks, d_counts.data(), d_bad.data());
    check(cudaGetLastError(), "launch CUDA ID bucket counting kernel");

    std::vector<unsigned long long> counts_u64(static_cast<std::size_t>(ranks), 0ULL);
    int bad_id = 0;
    download_async(std::span<unsigned long long>(counts_u64), d_counts.data(), stream,
                   "read CUDA ID bucket counts");
    download_async(std::span<int>(&bad_id, 1U), d_bad.data(), stream, "read CUDA ID check flag");
    check(cudaStreamSynchronize(stream), "complete CUDA ID bucket counting");
    require_input(bad_id == 0, "global atom IDs must be nonnegative");
    for (int r = 0; r < ranks; ++r) {
        out.counts[static_cast<std::size_t>(r)] =
            static_cast<std::int64_t>(counts_u64[static_cast<std::size_t>(r)]);
    }

    out.data = alloc_device_array<std::int64_t>(n, device, stream);
    if (ranks == 1) {
        check(cudaMemcpyAsync(out.data.data(), d_ids.data(), n * sizeof(std::int64_t),
                              cudaMemcpyDeviceToDevice, stream),
              "copy single-rank device IDs");
        return out;
    }

    auto d_cursors =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    exclusive_sum_u64(d_counts.data(), d_cursors.data(), ranks, device, stream);
    scatter_ids_by_rank_kernel<<<grid_for(n), kBlock, 0, stream>>>(
        d_ids.data(), static_cast<std::int64_t>(n), ranks, d_cursors.data(), out.data.data());
    check(cudaGetLastError(), "launch CUDA ID bucket scatter kernel");
    return out;
}

void check_unique_ids_device(const std::int64_t* d_ids, std::size_t count, int device,
                             cudaStream_t stream) {
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_ids, count, device, "device atom IDs must belong to the execution device");
    if (count <= 1U) {
        return;
    }
    const StreamOnError guard(stream);
    auto d_sorted = alloc_device_array<std::int64_t>(count, device, stream);
    std::size_t sort_bytes = 0;
    check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, d_ids, d_sorted.data(),
                                         static_cast<std::int64_t>(count), 0, 64, stream),
          "size CUDA unique-ID radix sort");
    auto ws = alloc_cub_workspace(sort_bytes, device, stream);
    check(cub::DeviceRadixSort::SortKeys(ws.data(), sort_bytes, d_ids, d_sorted.data(),
                                         static_cast<std::int64_t>(count), 0, 64, stream),
          "sort CUDA global atom IDs");
    auto d_dup = alloc_device_array<int>(1U, device, stream);
    check(cudaMemsetAsync(d_dup.data(), 0, sizeof(int), stream), "clear CUDA duplicate-ID flag");
    check_adj_dup_i64_kernel<<<grid_for(count - 1U), kBlock, 0, stream>>>(
        d_sorted.data(), static_cast<std::int64_t>(count), d_dup.data());
    check(cudaGetLastError(), "launch CUDA adjacent duplicate-ID check");
    int dup = 0;
    download_async(std::span<int>(&dup, 1U), d_dup.data(), stream, "read CUDA duplicate-ID flag");
    check(cudaStreamSynchronize(stream), "complete CUDA unique-ID check");
    require_input(dup == 0, "global atom IDs must be unique");
}

template <Coordinate T>
ChartBounds compute_chart_bounds_device(std::span<const T> d_positions, const ScaledInverse& inv,
                                        int device, cudaStream_t stream) {
    require_input(d_positions.size() % 3 == 0, "positions must have shape (N, 3)");
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_positions.data(), d_positions.size(), device,
                       "device positions must belong to the execution device");
    ChartBounds out;
    out.lower.fill(std::numeric_limits<double>::infinity());
    out.upper.fill(-std::numeric_limits<double>::infinity());
    const std::size_t count = d_positions.size() / 3U;
    if (count == 0U) {
        return out;
    }

    const StreamOnError guard(stream);
    ChartBoundsSummary init{};
    const std::uint64_t pos_inf = double_to_ordered(std::numeric_limits<double>::infinity());
    const std::uint64_t neg_inf = double_to_ordered(-std::numeric_limits<double>::infinity());
    for (int a = 0; a < 3; ++a) {
        init.min_ord[a] = pos_inf;
        init.max_ord[a] = neg_inf;
    }
    auto d_summary = alloc_device_array<ChartBoundsSummary>(1U, device, stream);
    upload_async(d_summary.data(), std::span<const ChartBoundsSummary>(&init, 1U), stream,
                 "initialize CUDA chart bounds summary");
    compute_chart_bounds_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
        d_positions.data(), static_cast<std::int64_t>(count), inv, d_summary.data());
    check(cudaGetLastError(), "launch CUDA chart bounds kernel");

    ChartBoundsSummary summary{};
    download_async(std::span<ChartBoundsSummary>(&summary, 1U), d_summary.data(), stream,
                   "read CUDA chart bounds summary");
    check(cudaStreamSynchronize(stream), "complete CUDA chart bounds computation");

    require_input(summary.bad_pos == 0, "positions must contain only finite values");
    require_search(summary.bad_wrap == 0,
                   "geometry-certification failed: representative wrap exceeds checked range");
    require_search(summary.bad_chart == 0,
                   "geometry-certification failed: MPI chart endpoint exceeds binary64 range");
    for (int a = 0; a < 3; ++a) {
        out.lower[a] = ordered_to_double(summary.min_ord[a]);
        out.upper[a] = ordered_to_double(summary.max_ord[a]);
        require_search(std::isfinite(out.lower[a]) && std::isfinite(out.upper[a]) &&
                           out.lower[a] <= out.upper[a],
                       "geometry-certification failed: spatial coordinate enclosure");
    }
    return out;
}

template <Coordinate T>
DeviceBuckets<AtomPacket<T>>
bucket_atoms_for_migration_device(std::span<const T> d_positions,
                                  std::span<const std::int64_t> d_ids, int rank, int ranks,
                                  bool replicated, int split_axis, std::span<const double> cuts,
                                  const ScaledInverse& inv, int device, cudaStream_t stream) {
    require_input(ranks > 0 && rank >= 0 && rank < ranks,
                  "invalid MPI rank or communicator size for atom migration");
    require_input(d_positions.size() % 3 == 0 && d_positions.size() / 3 == d_ids.size(),
                  "positions must contain one Cartesian triple per atom ID");
    if (!replicated && ranks > 1) {
        require_input(split_axis >= 0 && split_axis < 3, "partition split axis must be 0, 1, or 2");
        require_input(cuts.size() == static_cast<std::size_t>(ranks) + 1U,
                      "partition cuts must contain ranks + 1 boundaries");
        require_host_ptr(cuts.data(), cuts.size(), "partition cuts must reside in host memory");
        for (std::size_t i = 0; i < cuts.size(); ++i) {
            require_input(std::isfinite(cuts[i]) && (i == 0U || cuts[i - 1U] <= cuts[i]),
                          "partition cuts must be finite and nondecreasing");
        }
    }
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_positions.data(), d_positions.size(), device,
                       "device positions must belong to the execution device");
    require_device_ptr(d_ids.data(), d_ids.size(), device,
                       "device atom IDs must belong to the execution device");

    DeviceBuckets<AtomPacket<T>> out;
    out.counts.assign(static_cast<std::size_t>(ranks), 0);
    out.data = DeviceArray<AtomPacket<T>>(nullptr, 0U, 0U, device, stream, false);
    const std::size_t n = d_ids.size();
    if (n == 0U) {
        return out;
    }

    const StreamOnError guard(stream);
    DeviceArray<double> d_cuts;
    if (!replicated && ranks > 1) {
        d_cuts = alloc_device_array<double>(cuts.size(), device, stream);
        upload_async(d_cuts.data(), cuts, stream, "upload CUDA partition cuts");
    }
    auto d_dests = alloc_device_array<std::int32_t>(n, device, stream);
    auto d_counts =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    auto d_status = alloc_device_array<int>(4U, device, stream);
    check(cudaMemsetAsync(d_counts.data(), 0, d_counts.size_bytes(), stream),
          "clear CUDA migration bucket counts");
    check(cudaMemsetAsync(d_status.data(), 0, d_status.size_bytes(), stream),
          "clear CUDA migration status");

    compute_migration_dest_kernel<T><<<grid_for(n), kBlock, 0, stream>>>(
        d_positions.data(), d_ids.data(), static_cast<std::int64_t>(n), ranks, replicated,
        split_axis, d_cuts.data(), inv, d_dests.data(), d_counts.data(), d_status.data());
    check(cudaGetLastError(), "launch CUDA atom migration classification kernel");

    std::vector<unsigned long long> counts_u64(static_cast<std::size_t>(ranks), 0ULL);
    std::array<int, 4> status{};
    download_async(std::span<unsigned long long>(counts_u64), d_counts.data(), stream,
                   "read CUDA migration bucket counts");
    download_async(std::span<int>(status), d_status.data(), stream, "read CUDA migration status");
    check(cudaStreamSynchronize(stream), "complete CUDA atom migration classification");

    require_input(status[0] == 0, "positions must contain only finite values");
    require_input(status[1] == 0, "global atom IDs must be nonnegative");
    require_search(status[2] == 0,
                   "geometry-certification failed: representative wrap exceeds checked range");
    require_search(status[3] == 0,
                   "geometry-certification failed: MPI chart endpoint exceeds binary64 range");

    for (int r = 0; r < ranks; ++r) {
        out.counts[static_cast<std::size_t>(r)] =
            static_cast<std::int64_t>(counts_u64[static_cast<std::size_t>(r)]);
    }

    auto d_cursors =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    exclusive_sum_u64(d_counts.data(), d_cursors.data(), ranks, device, stream);
    out.data = alloc_device_array<AtomPacket<T>>(n, device, stream);
    pack_migrated_atoms_kernel<T><<<grid_for(n), kBlock, 0, stream>>>(
        d_positions.data(), d_ids.data(), d_dests.data(), static_cast<std::int64_t>(n),
        static_cast<std::int64_t>(rank), d_cursors.data(), out.data.data());
    check(cudaGetLastError(), "launch CUDA atom migration packing kernel");
    return out;
}

template <Coordinate T>
SpatialShard<T> unpack_migrated_atoms_device(const AtomPacket<T>* d_packets, std::size_t count,
                                             const ScaledInverse& inv, int device,
                                             cudaStream_t stream) {
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_packets, count, device,
                       "device migrated atom packets must belong to the execution device");
    SpatialShard<T> shard;
    shard.bounds.lower.fill(std::numeric_limits<double>::infinity());
    shard.bounds.upper.fill(-std::numeric_limits<double>::infinity());
    shard.count = count;
    if (count == 0U) {
        return shard;
    }

    const StreamOnError guard(stream);
    DeviceArray<std::int64_t> d_perm_out;
    DeviceArray<int> d_dup;
    if (count > 1U) {
        auto d_keys_in = alloc_device_array<std::int64_t>(count, device, stream);
        auto d_keys_out = alloc_device_array<std::int64_t>(count, device, stream);
        auto d_perm_in = alloc_device_array<std::int64_t>(count, device, stream);
        d_perm_out = alloc_device_array<std::int64_t>(count, device, stream);
        extract_atom_packet_keys_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
            d_packets, static_cast<std::int64_t>(count), d_keys_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "launch CUDA migrated atom key extraction");
        std::size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(
                  nullptr, sort_bytes, d_keys_in.data(), d_keys_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(count), 0, 64, stream),
              "size CUDA migrated atom ID radix sort");
        auto ws = alloc_cub_workspace(sort_bytes, device, stream);
        check(cub::DeviceRadixSort::SortPairs(
                  ws.data(), sort_bytes, d_keys_in.data(), d_keys_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(count), 0, 64, stream),
              "sort CUDA migrated atoms by global ID");
        d_dup = alloc_device_array<int>(1U, device, stream);
        check(cudaMemsetAsync(d_dup.data(), 0, sizeof(int), stream),
              "clear CUDA migrated atom duplicate flag");
        check_adj_dup_i64_kernel<<<grid_for(count - 1U), kBlock, 0, stream>>>(
            d_keys_out.data(), static_cast<std::int64_t>(count), d_dup.data());
        check(cudaGetLastError(), "launch CUDA migrated atom duplicate check");
    }

    shard.positions = alloc_device_array<T>(3U * count, device, stream);
    shard.ids = alloc_device_array<std::int64_t>(count, device, stream);
    shard.wraps = alloc_device_array<std::int64_t>(3U * count, device, stream);
    shard.origin_rank = alloc_device_array<std::int32_t>(count, device, stream);
    shard.origin_slot = alloc_device_array<std::int64_t>(count, device, stream);
    shard.chart_lo = alloc_device_array<double>(3U * count, device, stream);
    shard.chart_hi = alloc_device_array<double>(3U * count, device, stream);

    ChartBoundsSummary init{};
    const std::uint64_t pos_inf = double_to_ordered(std::numeric_limits<double>::infinity());
    const std::uint64_t neg_inf = double_to_ordered(-std::numeric_limits<double>::infinity());
    for (int a = 0; a < 3; ++a) {
        init.min_ord[a] = pos_inf;
        init.max_ord[a] = neg_inf;
    }
    auto d_summary = alloc_device_array<ChartBoundsSummary>(1U, device, stream);
    upload_async(d_summary.data(), std::span<const ChartBoundsSummary>(&init, 1U), stream,
                 "initialize CUDA spatial shard summary");

    unpack_sorted_atoms_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
        d_packets, count > 1U ? d_perm_out.data() : nullptr, static_cast<std::int64_t>(count), inv,
        shard.positions.data(), shard.ids.data(), shard.wraps.data(), shard.origin_rank.data(),
        shard.origin_slot.data(), shard.chart_lo.data(), shard.chart_hi.data(), d_summary.data());
    check(cudaGetLastError(), "launch CUDA migrated atom unpack kernel");

    ChartBoundsSummary summary{};
    int dup = 0;
    download_async(std::span<ChartBoundsSummary>(&summary, 1U), d_summary.data(), stream,
                   "read CUDA spatial shard summary");
    if (count > 1U) {
        download_async(std::span<int>(&dup, 1U), d_dup.data(), stream,
                       "read CUDA migrated atom duplicate flag");
    }
    check(cudaStreamSynchronize(stream), "complete CUDA migrated atom unpack");

    require_input(summary.bad_pos == 0, "positions must contain only finite values");
    require_input(summary.bad_id == 0, "global atom IDs must be nonnegative");
    require_input(dup == 0, "global atom IDs must be unique");
    require_search(summary.bad_wrap == 0,
                   "geometry-certification failed: representative wrap exceeds checked range");
    require_search(summary.bad_chart == 0,
                   "geometry-certification failed: MPI chart endpoint exceeds binary64 range");
    for (int a = 0; a < 3; ++a) {
        shard.bounds.lower[a] = ordered_to_double(summary.min_ord[a]);
        shard.bounds.upper[a] = ordered_to_double(summary.max_ord[a]);
        require_search(std::isfinite(shard.bounds.lower[a]) &&
                           std::isfinite(shard.bounds.upper[a]) &&
                           shard.bounds.lower[a] <= shard.bounds.upper[a],
                       "geometry-certification failed: spatial coordinate enclosure");
    }
    return shard;
}

template <Coordinate T>
DeviceBuckets<TargetPacket<T>>
build_halo_packets_device(const SpatialShard<T>& shard, int ranks,
                          std::span<const int> rank_nonempty,
                          std::span<const double> all_rank_bounds_6, const ScaledInverse& inv,
                          const std::array<double, 3>& reach, std::int64_t image_budget, int device,
                          cudaStream_t stream) {
    require_input(ranks > 0, "MPI rank count must be positive");
    require_input(rank_nonempty.size() == static_cast<std::size_t>(ranks),
                  "rank_nonempty must have length equal to rank count");
    require_input(all_rank_bounds_6.size() == static_cast<std::size_t>(ranks) * 6U,
                  "all_rank_bounds_6 must have length 6 * ranks");
    require_input(image_budget >= 0, "halo image budget must be nonnegative");
    require_host_ptr(rank_nonempty.data(), rank_nonempty.size(),
                     "rank_nonempty must reside in host memory");
    require_host_ptr(all_rank_bounds_6.data(), all_rank_bounds_6.size(),
                     "all_rank_bounds_6 must reside in host memory");
    require_input(shard.positions.size() == 3U * shard.count && shard.ids.size() == shard.count &&
                      shard.wraps.size() == 3U * shard.count &&
                      shard.chart_lo.size() == 3U * shard.count &&
                      shard.chart_hi.size() == 3U * shard.count,
                  "spatial shard arrays have inconsistent sizes");
    for (int a = 0; a < 3; ++a) {
        require_input(!std::isnan(reach[a]) && reach[a] >= 0.0, "halo reach must be nonnegative");
        if (inv.active[a] != 0U) {
            require_search(std::isfinite(reach[a]),
                           "geometry-certification failed: halo image range exceeds checked range");
        }
    }

    std::vector<int> active_peers;
    std::vector<double> peer_bounds;
    active_peers.reserve(static_cast<std::size_t>(ranks));
    peer_bounds.reserve(static_cast<std::size_t>(ranks) * 6U);
    for (int r = 0; r < ranks; ++r) {
        if (rank_nonempty[static_cast<std::size_t>(r)] == 0) {
            continue;
        }
        const double* b = all_rank_bounds_6.data() + 6 * r;
        for (int a = 0; a < 3; ++a) {
            require_input(std::isfinite(b[a]) && std::isfinite(b[3 + a]) && b[a] <= b[3 + a],
                          "rank chart bounds must be finite and nondecreasing");
        }
        active_peers.push_back(r);
        peer_bounds.insert(peer_bounds.end(), b, b + 6);
    }

    const DeviceScope scope(device);
    validate_stream(device, stream);
    DeviceBuckets<TargetPacket<T>> out;
    out.counts.assign(static_cast<std::size_t>(ranks), 0);
    out.data = DeviceArray<TargetPacket<T>>(nullptr, 0U, 0U, device, stream, false);
    if (shard.count == 0U || active_peers.empty()) {
        return out;
    }

    require_device_ptr(shard.positions.data(), shard.positions.size(), device,
                       "spatial shard positions must belong to the execution device");
    require_device_ptr(shard.ids.data(), shard.ids.size(), device,
                       "spatial shard IDs must belong to the execution device");
    require_device_ptr(shard.wraps.data(), shard.wraps.size(), device,
                       "spatial shard wraps must belong to the execution device");
    require_device_ptr(shard.chart_lo.data(), shard.chart_lo.size(), device,
                       "spatial shard chart_lo must belong to the execution device");
    require_device_ptr(shard.chart_hi.data(), shard.chart_hi.size(), device,
                       "spatial shard chart_hi must belong to the execution device");

    const std::size_t peer_count = active_peers.size();
    require_search(shard.count <= static_cast<std::size_t>(INT64_MAX) / peer_count,
                   "resource limit exceeded: halo pair count overflow");
    const std::size_t total_pairs = shard.count * peer_count;

    const StreamOnError guard(stream);
    auto d_active_peers = alloc_device_array<int>(peer_count, device, stream);
    auto d_peer_bounds = alloc_device_array<double>(peer_bounds.size(), device, stream);
    upload_async(d_active_peers.data(), std::span<const int>(active_peers), stream,
                 "upload CUDA active peer list");
    upload_async(d_peer_bounds.data(), std::span<const double>(peer_bounds), stream,
                 "upload CUDA active peer chart bounds");

    auto d_counts =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    auto d_total = alloc_device_array<unsigned long long>(1U, device, stream);
    auto d_status = alloc_device_array<int>(2U, device, stream);
    check(cudaMemsetAsync(d_counts.data(), 0, d_counts.size_bytes(), stream),
          "clear CUDA halo bucket counts");
    check(cudaMemsetAsync(d_total.data(), 0, sizeof(unsigned long long), stream),
          "clear CUDA halo total image count");
    check(cudaMemsetAsync(d_status.data(), 0, d_status.size_bytes(), stream),
          "clear CUDA halo status flags");

    HaloParams hp{};
    for (int a = 0; a < 3; ++a) {
        hp.reach[a] = reach[a];
        hp.active[a] = inv.active[a];
    }

    count_halo_packets_kernel<<<grid_for(total_pairs), kBlock, 0, stream>>>(
        shard.chart_lo.data(), shard.chart_hi.data(), static_cast<std::int64_t>(shard.count),
        d_active_peers.data(), d_peer_bounds.data(), static_cast<std::int64_t>(peer_count), hp,
        static_cast<std::uint64_t>(image_budget), d_counts.data(), d_total.data(), d_status.data());
    check(cudaGetLastError(), "launch CUDA halo counting kernel");

    std::vector<unsigned long long> counts_u64(static_cast<std::size_t>(ranks), 0ULL);
    unsigned long long total_images = 0ULL;
    std::array<int, 2> status{};
    download_async(std::span<unsigned long long>(counts_u64), d_counts.data(), stream,
                   "read CUDA halo bucket counts");
    download_async(std::span<unsigned long long>(&total_images, 1U), d_total.data(), stream,
                   "read CUDA halo total image count");
    download_async(std::span<int>(status), d_status.data(), stream, "read CUDA halo status flags");
    check(cudaStreamSynchronize(stream), "complete CUDA halo counting");

    require_search(status[0] == 0,
                   "geometry-certification failed: halo image range exceeds checked range");
    require_search(status[1] == 0 && total_images <= static_cast<std::uint64_t>(image_budget),
                   "resource limit exceeded: halo images");

    for (int r = 0; r < ranks; ++r) {
        out.counts[static_cast<std::size_t>(r)] =
            static_cast<std::int64_t>(counts_u64[static_cast<std::size_t>(r)]);
    }
    if (total_images == 0ULL) {
        return out;
    }

    auto d_cursors =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    exclusive_sum_u64(d_counts.data(), d_cursors.data(), ranks, device, stream);
    out.data =
        alloc_device_array<TargetPacket<T>>(static_cast<std::size_t>(total_images), device, stream);
    emit_halo_packets_kernel<T><<<grid_for(total_pairs), kBlock, 0, stream>>>(
        shard.positions.data(), shard.ids.data(), shard.wraps.data(), shard.chart_lo.data(),
        shard.chart_hi.data(), static_cast<std::int64_t>(shard.count), d_active_peers.data(),
        d_peer_bounds.data(), static_cast<std::int64_t>(peer_count), hp, d_cursors.data(),
        out.data.data());
    check(cudaGetLastError(), "launch CUDA halo emission kernel");
    return out;
}

template <Coordinate T>
UnpackedTargets<T> unpack_target_packets_device(const TargetPacket<T>* d_packets, std::size_t count,
                                                int device, cudaStream_t stream) {
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_packets, count, device,
                       "device target packets must belong to the execution device");
    UnpackedTargets<T> out;
    out.count = count;
    if (count == 0U) {
        return out;
    }
    out.positions = alloc_device_array<T>(3U * count, device, stream);
    out.ids = alloc_device_array<std::int64_t>(count, device, stream);
    out.wraps = alloc_device_array<std::int64_t>(3U * count, device, stream);
    out.images = alloc_device_array<std::int64_t>(3U * count, device, stream);
    unpack_target_packets_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
        d_packets, static_cast<std::int64_t>(count), out.positions.data(), out.ids.data(),
        out.wraps.data(), out.images.data());
    check(cudaGetLastError(), "launch CUDA target packet unpack kernel");
    return out;
}

template <Coordinate T>
EdgeRoutingPlan analyze_edge_destinations_device(const DeviceNeighborList<T>& local_edges,
                                                 const SpatialShard<T>& shard, int my_rank,
                                                 int ranks, int device, cudaStream_t stream) {
    require_input(ranks > 0 && my_rank >= 0 && my_rank < ranks,
                  "invalid MPI rank or communicator size for edge routing");
    require_input(shard.ids.size() == shard.count && shard.origin_rank.size() == shard.count &&
                      shard.origin_slot.size() == shard.count,
                  "spatial shard arrays have inconsistent sizes");
    const DeviceScope scope(device);
    validate_stream(device, stream);

    EdgeRoutingPlan plan;
    plan.counts.assign(static_cast<std::size_t>(ranks), 0);
    plan.has_remote_edges = false;
    const std::size_t edge_count = local_edges.edge_count;
    if (edge_count == 0U) {
        return plan;
    }

    require_input(local_edges.source.size() == edge_count,
                  "device neighbor list source array size does not match edge_count");
    require_search(shard.count > 0U, "local search emitted an unowned source");
    require_device_ptr(local_edges.source.data(), edge_count, device,
                       "device edge sources must belong to the execution device");
    require_device_ptr(shard.ids.data(), shard.count, device,
                       "spatial shard IDs must belong to the execution device");
    require_device_ptr(shard.origin_rank.data(), shard.count, device,
                       "spatial shard origin_rank must belong to the execution device");
    require_device_ptr(shard.origin_slot.data(), shard.count, device,
                       "spatial shard origin_slot must belong to the execution device");

    const StreamOnError guard(stream);
    plan.dest_rank = alloc_device_array<std::int32_t>(edge_count, device, stream);
    plan.source_input_slot = alloc_device_array<std::int64_t>(edge_count, device, stream);
    auto d_counts =
        alloc_device_array<unsigned long long>(static_cast<std::size_t>(ranks), device, stream);
    auto d_bad = alloc_device_array<int>(2U, device, stream);
    check(cudaMemsetAsync(d_counts.data(), 0, d_counts.size_bytes(), stream),
          "clear CUDA edge destination counts");
    check(cudaMemsetAsync(d_bad.data(), 0, d_bad.size_bytes(), stream),
          "clear CUDA edge destination status");

    analyze_edge_destinations_kernel<<<grid_for(edge_count), kBlock, 0, stream>>>(
        local_edges.source.data(), static_cast<std::int64_t>(edge_count), shard.ids.data(),
        shard.origin_rank.data(), shard.origin_slot.data(), static_cast<std::int64_t>(shard.count),
        ranks, plan.dest_rank.data(), plan.source_input_slot.data(), d_counts.data(), d_bad.data());
    check(cudaGetLastError(), "launch CUDA edge destination analysis kernel");

    std::vector<unsigned long long> counts_u64(static_cast<std::size_t>(ranks), 0ULL);
    std::array<int, 2> bad{};
    download_async(std::span<unsigned long long>(counts_u64), d_counts.data(), stream,
                   "read CUDA edge destination counts");
    download_async(std::span<int>(bad), d_bad.data(), stream, "read CUDA edge destination status");
    check(cudaStreamSynchronize(stream), "complete CUDA edge destination analysis");

    require_search(bad[0] == 0, "local search emitted an unowned source");
    require_search(bad[1] == 0, "migrated atom origin rank is out of range");
    for (int r = 0; r < ranks; ++r) {
        plan.counts[static_cast<std::size_t>(r)] =
            static_cast<std::int64_t>(counts_u64[static_cast<std::size_t>(r)]);
    }
    plan.has_remote_edges =
        plan.counts[static_cast<std::size_t>(my_rank)] != static_cast<std::int64_t>(edge_count);
    return plan;
}

template <Coordinate T>
DeviceArray<EdgePacket<T>>
pack_routed_edges_device(const DeviceNeighborList<T>& local_edges, const EdgeRoutingPlan& plan,
                         bool need_vectors, bool need_distances, int device, cudaStream_t stream) {
    require_input(!plan.counts.empty(), "edge routing plan must have positive rank count");
    const std::size_t e = local_edges.edge_count;
    require_input(plan.dest_rank.size() == e && plan.source_input_slot.size() == e,
                  "edge routing plan arrays do not match edge_count");
    require_input(local_edges.structure.size() == e && local_edges.source.size() == e &&
                      local_edges.target.size() == e && local_edges.shifts.size() == 3U * e,
                  "device neighbor list arrays have inconsistent sizes");
    if (need_vectors) {
        require_input(local_edges.vectors.size() == 3U * e,
                      "device neighbor list vectors size does not match edge_count");
    }
    if (need_distances) {
        require_input(local_edges.distances.size() == e,
                      "device neighbor list distances size does not match edge_count");
    }
    const DeviceScope scope(device);
    validate_stream(device, stream);
    if (e == 0U) {
        return DeviceArray<EdgePacket<T>>(nullptr, 0U, 0U, device, stream, false);
    }

    std::vector<unsigned long long> offsets(plan.counts.size(), 0ULL);
    unsigned long long running = 0ULL;
    for (std::size_t r = 0; r < plan.counts.size(); ++r) {
        require_input(plan.counts[r] >= 0, "edge routing counts must be nonnegative");
        offsets[r] = running;
        running += static_cast<unsigned long long>(plan.counts[r]);
    }
    require_input(running == static_cast<unsigned long long>(e),
                  "edge routing counts sum does not match edge_count");

    const StreamOnError guard(stream);
    auto d_cursors = alloc_device_array<unsigned long long>(offsets.size(), device, stream);
    upload_async(d_cursors.data(), std::span<const unsigned long long>(offsets), stream,
                 "upload CUDA edge routing offsets");
    auto out = alloc_device_array<EdgePacket<T>>(e, device, stream);
    pack_routed_edges_kernel<T><<<grid_for(e), kBlock, 0, stream>>>(
        local_edges.structure.data(), local_edges.source.data(), local_edges.target.data(),
        local_edges.shifts.data(), need_vectors ? local_edges.vectors.data() : nullptr,
        need_distances ? local_edges.distances.data() : nullptr, plan.dest_rank.data(),
        plan.source_input_slot.data(), static_cast<std::int64_t>(e), d_cursors.data(), out.data());
    check(cudaGetLastError(), "launch CUDA routed edge packing kernel");
    check(cudaStreamSynchronize(stream), "complete CUDA routed edge packing");
    return out;
}

template <Coordinate T>
void unpack_and_sort_edge_packets_device(const EdgePacket<T>* d_packets, std::size_t count,
                                         bool need_vectors, bool need_distances, Ordering ordering,
                                         int device, cudaStream_t stream,
                                         DeviceNeighborList<T>& out_neighbors,
                                         DeviceArray<std::int64_t>& out_source_input_slot) {
    validate_ordering(ordering);
    const DeviceScope scope(device);
    validate_stream(device, stream);
    require_device_ptr(d_packets, count, device,
                       "device edge packets must belong to the execution device");

    out_neighbors.device = device;
    out_neighbors.stream = stream;
    out_neighbors.edge_count = count;
    if (count == 0U) {
        out_neighbors.structure = DeviceArray<std::int64_t>(nullptr, 0U, 0U, device, stream, false);
        out_neighbors.source = DeviceArray<std::int64_t>(nullptr, 0U, 0U, device, stream, false);
        out_neighbors.target = DeviceArray<std::int64_t>(nullptr, 0U, 0U, device, stream, false);
        out_neighbors.shifts = DeviceArray<std::int32_t>(nullptr, 0U, 0U, device, stream, false);
        out_neighbors.vectors = DeviceArray<T>(nullptr, 0U, 0U, device, stream, false);
        out_neighbors.distances = DeviceArray<T>(nullptr, 0U, 0U, device, stream, false);
        out_source_input_slot = DeviceArray<std::int64_t>(nullptr, 0U, 0U, device, stream, false);
        return;
    }

    DeviceArray<std::int64_t> d_perm_out;
    if (ordering != Ordering::unspecified && count > 1U) {
        auto d_perm_in = alloc_device_array<std::int64_t>(count, device, stream);
        d_perm_out = alloc_device_array<std::int64_t>(count, device, stream);
        if (ordering == Ordering::source) {
            auto d_k_in = alloc_device_array<DistSrcKey>(count, device, stream);
            auto d_k_out = alloc_device_array<DistSrcKey>(count, device, stream);
            build_packet_src_keys_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
                d_packets, static_cast<std::int64_t>(count), d_k_in.data(), d_perm_in.data());
            check(cudaGetLastError(), "launch CUDA packet source sort key builder");
            std::size_t sort_bytes = 0;
            check(cub::DeviceRadixSort::SortPairs(
                      nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), static_cast<std::int64_t>(count), DistSrcKeyDecomposer{},
                      stream),
                  "size CUDA packet source radix sort");
            auto ws = alloc_cub_workspace(sort_bytes, device, stream);
            check(cub::DeviceRadixSort::SortPairs(
                      ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), static_cast<std::int64_t>(count), DistSrcKeyDecomposer{},
                      stream),
                  "run CUDA packet source radix sort");
        } else {
            auto d_k_in = alloc_device_array<DistLexKey>(count, device, stream);
            auto d_k_out = alloc_device_array<DistLexKey>(count, device, stream);
            build_packet_lex_keys_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
                d_packets, static_cast<std::int64_t>(count), d_k_in.data(), d_perm_in.data());
            check(cudaGetLastError(), "launch CUDA packet lex sort key builder");
            std::size_t sort_bytes = 0;
            check(cub::DeviceRadixSort::SortPairs(
                      nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), static_cast<std::int64_t>(count), DistLexKeyDecomposer{},
                      stream),
                  "size CUDA packet lex radix sort");
            auto ws = alloc_cub_workspace(sort_bytes, device, stream);
            check(cub::DeviceRadixSort::SortPairs(
                      ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), static_cast<std::int64_t>(count), DistLexKeyDecomposer{},
                      stream),
                  "run CUDA packet lex radix sort");
        }
    }

    auto out_structure = alloc_device_array<std::int64_t>(count, device, stream);
    auto out_source = alloc_device_array<std::int64_t>(count, device, stream);
    auto out_target = alloc_device_array<std::int64_t>(count, device, stream);
    auto out_shifts = alloc_device_array<std::int32_t>(3U * count, device, stream);
    auto out_vectors = alloc_device_array<T>(need_vectors ? 3U * count : 0U, device, stream);
    auto out_distances = alloc_device_array<T>(need_distances ? count : 0U, device, stream);
    auto out_slot = alloc_device_array<std::int64_t>(count, device, stream);

    unpack_edge_packets_kernel<T><<<grid_for(count), kBlock, 0, stream>>>(
        d_packets, d_perm_out.empty() ? nullptr : d_perm_out.data(),
        static_cast<std::int64_t>(count), out_structure.data(), out_source.data(),
        out_target.data(), out_shifts.data(), need_vectors ? out_vectors.data() : nullptr,
        need_distances ? out_distances.data() : nullptr, out_slot.data());
    check(cudaGetLastError(), "launch CUDA edge packet unpack kernel");

    out_neighbors.structure = std::move(out_structure);
    out_neighbors.source = std::move(out_source);
    out_neighbors.target = std::move(out_target);
    out_neighbors.shifts = std::move(out_shifts);
    out_neighbors.vectors = std::move(out_vectors);
    out_neighbors.distances = std::move(out_distances);
    out_source_input_slot = std::move(out_slot);
}

template <Coordinate T>
void sort_device_edges_with_slots(DeviceNeighborList<T>& neighbors,
                                  DeviceArray<std::int64_t>& source_input_slot, Ordering ordering,
                                  int device, cudaStream_t stream) {
    validate_ordering(ordering);
    const std::size_t n = neighbors.edge_count;
    require_input(neighbors.structure.size() == n && neighbors.source.size() == n &&
                      neighbors.target.size() == n && neighbors.shifts.size() == 3U * n,
                  "device neighbor list arrays have inconsistent sizes");
    require_input(neighbors.vectors.empty() || neighbors.vectors.size() == 3U * n,
                  "device neighbor list vectors size does not match edge_count");
    require_input(neighbors.distances.empty() || neighbors.distances.size() == n,
                  "device neighbor list distances size does not match edge_count");
    require_input(source_input_slot.empty() || source_input_slot.size() == n,
                  "source_input_slot size does not match edge_count");
    const DeviceScope scope(device);
    validate_stream(device, stream);
    if (ordering == Ordering::unspecified || n <= 1U) {
        return;
    }

    auto d_perm_in = alloc_device_array<std::int64_t>(n, device, stream);
    auto d_perm_out = alloc_device_array<std::int64_t>(n, device, stream);
    if (ordering == Ordering::source) {
        auto d_k_in = alloc_device_array<DistSrcKey>(n, device, stream);
        auto d_k_out = alloc_device_array<DistSrcKey>(n, device, stream);
        build_soa_src_keys_kernel<<<grid_for(n), kBlock, 0, stream>>>(
            neighbors.structure.data(), neighbors.source.data(), static_cast<std::int64_t>(n),
            d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "launch CUDA SoA source sort key builder");
        std::size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(
                  nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(n), DistSrcKeyDecomposer{}, stream),
              "size CUDA SoA source radix sort");
        auto ws = alloc_cub_workspace(sort_bytes, device, stream);
        check(cub::DeviceRadixSort::SortPairs(
                  ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(n), DistSrcKeyDecomposer{}, stream),
              "run CUDA SoA source radix sort");
    } else {
        auto d_k_in = alloc_device_array<DistLexKey>(n, device, stream);
        auto d_k_out = alloc_device_array<DistLexKey>(n, device, stream);
        build_soa_lex_keys_kernel<<<grid_for(n), kBlock, 0, stream>>>(
            neighbors.structure.data(), neighbors.source.data(), neighbors.target.data(),
            neighbors.shifts.data(), static_cast<std::int64_t>(n), d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "launch CUDA SoA lex sort key builder");
        std::size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(
                  nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(n), DistLexKeyDecomposer{}, stream),
              "size CUDA SoA lex radix sort");
        auto ws = alloc_cub_workspace(sort_bytes, device, stream);
        check(cub::DeviceRadixSort::SortPairs(
                  ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                  d_perm_out.data(), static_cast<std::int64_t>(n), DistLexKeyDecomposer{}, stream),
              "run CUDA SoA lex radix sort");
    }

    const bool has_vec = !neighbors.vectors.empty();
    const bool has_dist = !neighbors.distances.empty();
    const bool has_slot = !source_input_slot.empty();
    auto out_structure = alloc_device_array<std::int64_t>(n, device, stream);
    auto out_source = alloc_device_array<std::int64_t>(n, device, stream);
    auto out_target = alloc_device_array<std::int64_t>(n, device, stream);
    auto out_shifts = alloc_device_array<std::int32_t>(3U * n, device, stream);
    auto out_vectors = alloc_device_array<T>(has_vec ? 3U * n : 0U, device, stream);
    auto out_distances = alloc_device_array<T>(has_dist ? n : 0U, device, stream);
    auto out_slot = alloc_device_array<std::int64_t>(has_slot ? n : 0U, device, stream);

    gather_edges_with_slots_kernel<T><<<grid_for(n), kBlock, 0, stream>>>(
        d_perm_out.data(), static_cast<std::int64_t>(n), neighbors.structure.data(),
        neighbors.source.data(), neighbors.target.data(), neighbors.shifts.data(),
        has_vec ? neighbors.vectors.data() : nullptr,
        has_dist ? neighbors.distances.data() : nullptr,
        has_slot ? source_input_slot.data() : nullptr, out_structure.data(), out_source.data(),
        out_target.data(), out_shifts.data(), has_vec ? out_vectors.data() : nullptr,
        has_dist ? out_distances.data() : nullptr, has_slot ? out_slot.data() : nullptr);
    check(cudaGetLastError(), "launch CUDA sorted edges with slots gather kernel");

    neighbors.structure = std::move(out_structure);
    neighbors.source = std::move(out_source);
    neighbors.target = std::move(out_target);
    neighbors.shifts = std::move(out_shifts);
    if (has_vec) {
        neighbors.vectors = std::move(out_vectors);
    }
    if (has_dist) {
        neighbors.distances = std::move(out_distances);
    }
    if (has_slot) {
        source_input_slot = std::move(out_slot);
    }
}

template <Coordinate T>
DeviceArray<EdgePacket<T>> pack_device_edges_for_gather(const DeviceNeighborList<T>& neighbors,
                                                        bool need_vectors, bool need_distances,
                                                        int device, cudaStream_t stream) {
    const std::size_t e = neighbors.edge_count;
    require_input(neighbors.structure.size() == e && neighbors.source.size() == e &&
                      neighbors.target.size() == e && neighbors.shifts.size() == 3U * e,
                  "device neighbor list arrays have inconsistent sizes");
    if (need_vectors) {
        require_input(neighbors.vectors.size() == 3U * e,
                      "gather geometry fields do not match the edge array");
    }
    if (need_distances) {
        require_input(neighbors.distances.size() == e,
                      "gather geometry fields do not match the edge array");
    }
    const DeviceScope scope(device);
    validate_stream(device, stream);
    if (e == 0U) {
        return DeviceArray<EdgePacket<T>>(nullptr, 0U, 0U, device, stream, false);
    }
    auto out = alloc_device_array<EdgePacket<T>>(e, device, stream);
    pack_gather_edges_kernel<T><<<grid_for(e), kBlock, 0, stream>>>(
        neighbors.structure.data(), neighbors.source.data(), neighbors.target.data(),
        neighbors.shifts.data(), need_vectors ? neighbors.vectors.data() : nullptr,
        need_distances ? neighbors.distances.data() : nullptr, static_cast<std::int64_t>(e),
        out.data());
    check(cudaGetLastError(), "launch CUDA gather edge packing kernel");
    return out;
}

template <Coordinate T>
void remap_batch_edges_device(DeviceNeighborList<T>& neighbors,
                              std::span<const std::int64_t> structure_ids,
                              std::span<const std::int64_t> first_atoms,
                              std::span<const std::int64_t> local_offsets, int device,
                              cudaStream_t stream) {
    const std::size_t num_structures = structure_ids.size();
    require_input(first_atoms.size() == num_structures,
                  "batch remap structure_ids and first_atoms must have equal size");
    require_input(local_offsets.size() == num_structures ||
                      local_offsets.size() == num_structures + 1U,
                  "batch remap local_offsets size does not match structure count");
    require_host_ptr(structure_ids.data(), structure_ids.size(),
                     "batch remap structure_ids must reside in host memory");
    require_host_ptr(first_atoms.data(), first_atoms.size(),
                     "batch remap first_atoms must reside in host memory");
    require_host_ptr(local_offsets.data(), local_offsets.size(),
                     "batch remap local_offsets must reside in host memory");

    const DeviceScope scope(device);
    validate_stream(device, stream);
    const std::size_t e = neighbors.edge_count;
    if (e == 0U) {
        return;
    }
    require_input(num_structures > 0U,
                  "batch remap requires at least one structure for non-empty edges");
    require_input(neighbors.structure.size() == e && neighbors.source.size() == e &&
                      neighbors.target.size() == e,
                  "device neighbor list arrays have inconsistent sizes");

    const StreamOnError guard(stream);
    auto d_sids = alloc_device_array<std::int64_t>(num_structures, device, stream);
    auto d_first = alloc_device_array<std::int64_t>(num_structures, device, stream);
    auto d_local = alloc_device_array<std::int64_t>(num_structures, device, stream);
    auto d_bad = alloc_device_array<int>(1U, device, stream);
    upload_async(d_sids.data(), structure_ids, stream, "upload CUDA batch structure IDs");
    upload_async(d_first.data(), first_atoms, stream, "upload CUDA batch first atom offsets");
    upload_async(d_local.data(), local_offsets.first(num_structures), stream,
                 "upload CUDA batch local atom offsets");
    check(cudaMemsetAsync(d_bad.data(), 0, sizeof(int), stream), "clear CUDA batch remap status");

    remap_batch_edges_kernel<<<grid_for(e), kBlock, 0, stream>>>(
        neighbors.structure.data(), neighbors.source.data(), neighbors.target.data(),
        static_cast<std::int64_t>(e), d_sids.data(), d_first.data(), d_local.data(),
        static_cast<std::int64_t>(num_structures), d_bad.data());
    check(cudaGetLastError(), "launch CUDA batch edge remap kernel");

    int bad = 0;
    download_async(std::span<int>(&bad, 1U), d_bad.data(), stream, "read CUDA batch remap status");
    check(cudaStreamSynchronize(stream), "complete CUDA batch edge remap");
    require_search(bad == 0, "batch remap encountered an invalid local structure or atom offset");
}

template void validate_device_shard<float>(std::span<const float>, std::span<const std::int64_t>,
                                           int, cudaStream_t);
template void validate_device_shard<double>(std::span<const double>, std::span<const std::int64_t>,
                                            int, cudaStream_t);

template ChartBounds compute_chart_bounds_device<float>(std::span<const float>,
                                                        const ScaledInverse&, int, cudaStream_t);
template ChartBounds compute_chart_bounds_device<double>(std::span<const double>,
                                                         const ScaledInverse&, int, cudaStream_t);

template DeviceBuckets<AtomPacket<float>>
bucket_atoms_for_migration_device<float>(std::span<const float>, std::span<const std::int64_t>, int,
                                         int, bool, int, std::span<const double>,
                                         const ScaledInverse&, int, cudaStream_t);
template DeviceBuckets<AtomPacket<double>>
bucket_atoms_for_migration_device<double>(std::span<const double>, std::span<const std::int64_t>,
                                          int, int, bool, int, std::span<const double>,
                                          const ScaledInverse&, int, cudaStream_t);

template SpatialShard<float> unpack_migrated_atoms_device<float>(const AtomPacket<float>*,
                                                                 std::size_t, const ScaledInverse&,
                                                                 int, cudaStream_t);
template SpatialShard<double> unpack_migrated_atoms_device<double>(const AtomPacket<double>*,
                                                                   std::size_t,
                                                                   const ScaledInverse&, int,
                                                                   cudaStream_t);

template DeviceBuckets<TargetPacket<float>>
build_halo_packets_device<float>(const SpatialShard<float>&, int, std::span<const int>,
                                 std::span<const double>, const ScaledInverse&,
                                 const std::array<double, 3>&, std::int64_t, int, cudaStream_t);
template DeviceBuckets<TargetPacket<double>>
build_halo_packets_device<double>(const SpatialShard<double>&, int, std::span<const int>,
                                  std::span<const double>, const ScaledInverse&,
                                  const std::array<double, 3>&, std::int64_t, int, cudaStream_t);

template UnpackedTargets<float> unpack_target_packets_device<float>(const TargetPacket<float>*,
                                                                    std::size_t, int, cudaStream_t);
template UnpackedTargets<double>
unpack_target_packets_device<double>(const TargetPacket<double>*, std::size_t, int, cudaStream_t);

template EdgeRoutingPlan analyze_edge_destinations_device<float>(const DeviceNeighborList<float>&,
                                                                 const SpatialShard<float>&, int,
                                                                 int, int, cudaStream_t);
template EdgeRoutingPlan analyze_edge_destinations_device<double>(const DeviceNeighborList<double>&,
                                                                  const SpatialShard<double>&, int,
                                                                  int, int, cudaStream_t);

template DeviceArray<EdgePacket<float>>
pack_routed_edges_device<float>(const DeviceNeighborList<float>&, const EdgeRoutingPlan&, bool,
                                bool, int, cudaStream_t);
template DeviceArray<EdgePacket<double>>
pack_routed_edges_device<double>(const DeviceNeighborList<double>&, const EdgeRoutingPlan&, bool,
                                 bool, int, cudaStream_t);

template void unpack_and_sort_edge_packets_device<float>(const EdgePacket<float>*, std::size_t,
                                                         bool, bool, Ordering, int, cudaStream_t,
                                                         DeviceNeighborList<float>&,
                                                         DeviceArray<std::int64_t>&);
template void unpack_and_sort_edge_packets_device<double>(const EdgePacket<double>*, std::size_t,
                                                          bool, bool, Ordering, int, cudaStream_t,
                                                          DeviceNeighborList<double>&,
                                                          DeviceArray<std::int64_t>&);

template void sort_device_edges_with_slots<float>(DeviceNeighborList<float>&,
                                                  DeviceArray<std::int64_t>&, Ordering, int,
                                                  cudaStream_t);
template void sort_device_edges_with_slots<double>(DeviceNeighborList<double>&,
                                                   DeviceArray<std::int64_t>&, Ordering, int,
                                                   cudaStream_t);

template DeviceArray<EdgePacket<float>>
pack_device_edges_for_gather<float>(const DeviceNeighborList<float>&, bool, bool, int,
                                    cudaStream_t);
template DeviceArray<EdgePacket<double>>
pack_device_edges_for_gather<double>(const DeviceNeighborList<double>&, bool, bool, int,
                                     cudaStream_t);

template void remap_batch_edges_device<float>(DeviceNeighborList<float>&,
                                              std::span<const std::int64_t>,
                                              std::span<const std::int64_t>,
                                              std::span<const std::int64_t>, int, cudaStream_t);
template void remap_batch_edges_device<double>(DeviceNeighborList<double>&,
                                               std::span<const std::int64_t>,
                                               std::span<const std::int64_t>,
                                               std::span<const std::int64_t>, int, cudaStream_t);

} // namespace tonari::cuda_detail::dist
