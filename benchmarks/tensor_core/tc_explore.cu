// Exploration of Tensor Core neighbor search designs vs pure FP32 on sm_120.
//
// All tiled methods use the same cubic boxes (side F >= rc), 16-atom source
// tiles, 8-atom target clusters, and fused single-pass warp-aggregated output.
// Both M=16 (1 tile/warp) and M=32 (2 same-box tiles/warp sharing B loads) are
// benchmarked for INT8, FP16, and FP32 so the comparison is apples-to-apples.
//
// Band refinement for exact Tensor Core methods is deferred out of the MMA loop
// into a compact refine_band kernel (certified FP32 test + Tonari FP64/exact
// predicate), keeping the MMA loop free of register bloat and branch divergence.
#include <tonari/neighbor_list.hpp>

#include "exact.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using tonari::cuda_detail::Decision;
constexpr unsigned full = 0xffffffffu;
constexpr int span = 124;

struct alignas(32) Pos {
    double x, y, z, w;
};

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        std::exit(2);
    }
}

template <class T> struct Device {
    T* data = nullptr;
    size_t count = 0;
    explicit Device(size_t n = 0) { resize(n); }
    void resize(size_t n) {
        if (data)
            cudaFree(data);
        data = nullptr;
        count = n;
        if (n)
            check(cudaMalloc(&data, n * sizeof(T)), "cudaMalloc");
    }
    void upload(const std::vector<T>& host) {
        check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
              "upload");
    }
    std::vector<T> download(size_t n) const {
        std::vector<T> host(n);
        if (n)
            check(cudaMemcpy(host.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return host;
    }
    ~Device() {
        if (data)
            cudaFree(data);
    }
    Device(const Device&) = delete;
};

__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t(a) & 0xff) | ((uint32_t(b) & 0xff) << 8) | ((uint32_t(c) & 0xff) << 16) |
           ((uint32_t(d) & 0xff) << 24);
}

__device__ __forceinline__ uint32_t pack2h(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                       uint32_t a3, uint32_t b0, uint32_t b1, int c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c));
}

__device__ __forceinline__ void mma_f16(uint32_t (&d)[2], uint32_t a0, uint32_t a1, uint32_t a2,
                                        uint32_t a3, uint32_t b0, uint32_t b1, uint32_t c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, "
                 "{%6,%7}, {%8,%8};\n"
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c));
}

enum class Mode { count, fused };

struct Grid {
    int nb[3];
    const int* box_start;
    const int* tile_box;
};

struct Band {
    float accept, reject;
};

struct Output {
    unsigned* accepted;
    int2* edges;
    int2* band;
    unsigned* totals; // [0]=edges, [1]=band
    unsigned capacity, band_capacity;
};

struct TilePair {
    int tile0, tile1; // tile1 < 0 if unpaired
};

struct Work {
    int begin, end, step;
};

__device__ __forceinline__ Work warp_work(int n) {
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int start = blockIdx.x * chunk;
    return {start + int(threadIdx.x >> 5), min(n, start + chunk), int(blockDim.x >> 5)};
}

__device__ __forceinline__ unsigned warp_sum(unsigned v) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(full, v, o);
    return v;
}

__device__ __forceinline__ unsigned append(unsigned bits, const int (&s)[4], const int (&t)[4],
                                           int2* out, unsigned base) {
    const int lane = threadIdx.x & 31;
    const int n = __popc(bits);
    int inclusive = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(full, inclusive, o);
        if (lane >= o)
            inclusive += v;
    }
    unsigned position = base + inclusive - n;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (bits >> i & 1)
            out[position++] = make_int2(s[i], t[i]);
    return base + __shfl_sync(full, inclusive, 31);
}

struct Stencil {
    int first, count, prefix, total;
};

__device__ __forceinline__ Stencil gather(const Grid& grid, int box) {
    const int lane = threadIdx.x & 31;
    Stencil s{0, 0, 0, 0};
    if (lane < 27) {
        const int x = box % grid.nb[0] + lane % 3 - 1;
        const int y = (box / grid.nb[0]) % grid.nb[1] + (lane / 3) % 3 - 1;
        const int z = box / (grid.nb[0] * grid.nb[1]) + lane / 9 - 1;
        if (x >= 0 && x < grid.nb[0] && y >= 0 && y < grid.nb[1] && z >= 0 && z < grid.nb[2]) {
            const int nb = (z * grid.nb[1] + y) * grid.nb[0] + x;
            s.first = grid.box_start[nb] >> 3;
            s.count = (grid.box_start[nb + 1] >> 3) - s.first;
        }
    }
    int inclusive = s.count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(full, inclusive, o);
        if (lane >= o)
            inclusive += v;
    }
    s.prefix = inclusive - s.count;
    s.total = __shfl_sync(full, inclusive, 31);
    return s;
}

template <int Cap, class Body>
__device__ __forceinline__ void for_items(const Stencil& s, int* items, Body&& body) {
    const int lane = threadIdx.x & 31;
    for (int base = 0; base < s.total; base += Cap) {
        const int lo = max(0, base - s.prefix), hi = min(s.count, base + Cap - s.prefix);
        for (int j = lo; j < hi; ++j)
            items[s.prefix + j - base] = (s.first + j) << 5 | lane;
        __syncwarp();
        body(min(Cap, s.total - base));
        __syncwarp();
    }
}

// Replays accepted (low nibble) and deferred band (high nibble) masks for a
// chunk using one warp atomic per non-zero class.
template <bool HasBand>
__device__ __forceinline__ void replay_tc(const uint8_t (*masks)[32], const int* items, int m,
                                          int row0, int t, unsigned yes_n, unsigned band_n,
                                          uint64_t band_clusters, const Output& out) {
    if constexpr (HasBand) {
        if (!yes_n && !band_n)
            return;
    } else {
        if (!yes_n)
            return;
    }
    const int lane = threadIdx.x & 31;
    unsigned edge_base = 0, band_base = 0;
    if (lane == 0) {
        if (yes_n)
            edge_base = atomicAdd(out.totals, yes_n);
        if constexpr (HasBand)
            if (band_n)
                band_base = atomicAdd(out.totals + 1, band_n);
    }
    edge_base = __shfl_sync(full, edge_base, 0);
    if constexpr (HasBand)
        band_base = __shfl_sync(full, band_base, 0);
    if (edge_base + yes_n > out.capacity)
        return;
    if constexpr (HasBand)
        if (band_base + band_n > out.band_capacity)
            return;
    __syncwarp();
    const int sr[4] = {row0, row0, row0 + 8, row0 + 8};
    if (yes_n) {
        for (int i = 0; i < m; ++i) {
            const unsigned bits = masks[i][lane] & 15u;
            if (!__any_sync(full, bits))
                continue;
            const int col0 = (items[i] >> 5) * 8 + 2 * t;
            const int tr[4] = {col0, col0 + 1, col0, col0 + 1};
            edge_base = append(bits, sr, tr, out.edges, edge_base);
        }
    }
    if constexpr (HasBand) {
        while (band_clusters) {
            const int i = __ffsll(band_clusters) - 1;
            band_clusters &= band_clusters - 1;
            const unsigned bd = masks[i][lane] >> 4;
            const int col0 = (items[i] >> 5) * 8 + 2 * t;
            const int tr[4] = {col0, col0 + 1, col0, col0 + 1};
            band_base = append(bd, sr, tr, out.band, band_base);
        }
    }
}

// --------------------------------------------------------------- fragments

struct Lattice {
    double origin[3];
    double h;
    double box;
    int nb[3];
};

__global__ void quantize_s8(const Pos* positions, const int* slot_box, Lattice lat, char4* u,
                            int slots, int* bad) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < slots; s += blockDim.x * gridDim.x) {
        const Pos p = positions[s];
        if (p.w != 0) {
            u[s] = make_char4(0, 0, 0, 1);
            continue;
        }
        const int b = slot_box[s];
        const int bc[3] = {b % lat.nb[0], (b / lat.nb[0]) % lat.nb[1], b / (lat.nb[0] * lat.nb[1])};
        const double x[3] = {p.x, p.y, p.z};
        int q[3];
        for (int k = 0; k < 3; ++k) {
            const double t = (x[k] - lat.origin[k]) / lat.h - (bc[k] + 0.5) * span;
            const long long c = __double2ll_rn(t);
            if (c < -63 || c > 63)
                atomicExch(bad, 1);
            q[k] = int(max(-63LL, min(63LL, c)));
        }
        u[s] = make_char4(q[0], q[1], q[2], 0);
    }
}

__device__ __forceinline__ void digits(char4 q, int& p, int& r, int& dummy) {
    const int n = q.x * q.x + q.y * q.y + q.z * q.z;
    p = q.w ? 127 : n / 127;
    r = q.w ? 127 : n % 127;
    dummy = q.w ? 127 : 0;
}

__global__ void frag_s8_a(const char4* u, uint4* a, int tiles) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= tiles)
        return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t r[4];
    for (int half = 0; half < 2; ++half) {
        const char4 q = u[warp * 16 + g + 8 * half];
        int p, rem, dummy;
        digits(q, p, rem, dummy);
        uint32_t low = 0, high = 0;
        switch (t) {
        case 0:
            low = pack4(q.x, q.y, q.z, q.x);
            break;
        case 1:
            low = pack4(q.y, q.z, p, rem);
            break;
        case 2:
            low = pack4(127, 1, 127, dummy);
            high = pack4(q.x, q.y, q.z, q.x);
            break;
        case 3:
            high = pack4(q.y, q.z, 0, 0);
            break;
        }
        r[half] = low;
        r[2 + half] = high;
    }
    a[warp * 32 + lane] = make_uint4(r[0], r[1], r[2], r[3]);
}

__global__ void frag_s8_b(const char4* u, uint2* b, int clusters) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= clusters)
        return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const char4 q = u[warp * 8 + g];
    int p, rem, dummy;
    digits(q, p, rem, dummy);
    uint32_t low = 0, high = 0;
    switch (t) {
    case 0:
        low = pack4(-q.x, -q.y, -q.z, -q.x);
        high = pack4(q.x, q.y, q.z, q.x);
        break;
    case 1:
        low = pack4(-q.y, -q.z, 127, 1);
        high = pack4(q.y, q.z, 0, 0);
        break;
    case 2:
        low = pack4(p, rem, dummy, 127);
        break;
    case 3:
        break;
    }
    b[warp * 32 + lane] = make_uint2(low, high);
}

__global__ void quantize_f16(const Pos* positions, const int* slot_box, Lattice lat, float4* local,
                             int slots) {
    const double inv = 1.0 / lat.box;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < slots; s += blockDim.x * gridDim.x) {
        const Pos p = positions[s];
        if (p.w != 0) {
            local[s] = make_float4(0.0f, 0.0f, 0.0f, 64.0f);
            continue;
        }
        const int b = slot_box[s];
        const int bc[3] = {b % lat.nb[0], (b / lat.nb[0]) % lat.nb[1], b / (lat.nb[0] * lat.nb[1])};
        const float ux = float((p.x - lat.origin[0]) * inv - (bc[0] + 0.5));
        const float uy = float((p.y - lat.origin[1]) * inv - (bc[1] + 0.5));
        const float uz = float((p.z - lat.origin[2]) * inv - (bc[2] + 0.5));
        local[s] = make_float4(ux, uy, uz, ux * ux + uy * uy + uz * uz);
    }
}

__global__ void frag_f16_a(const float4* local, uint4* a, int tiles) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= tiles)
        return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t r[4] = {};
    for (int half = 0; half < 2; ++half) {
        const float4 u = local[warp * 16 + g + 8 * half];
        uint32_t low = 0, high = 0;
        switch (t) {
        case 0:
            low = pack2h(-2.0f * u.x, -2.0f * u.y);
            break;
        case 1:
            low = pack2h(-2.0f * u.z, u.w);
            break;
        case 2:
            low = pack2h(1.0f, 0.0f);
            high = pack2h(-2.0f * u.x, -2.0f * u.y);
            break;
        case 3:
            high = pack2h(-2.0f * u.z, 0.0f);
            break;
        }
        r[half] = low;
        r[2 + half] = high;
    }
    a[warp * 32 + lane] = make_uint4(r[0], r[1], r[2], r[3]);
}

__global__ void frag_f16_b(const float4* local, uint32_t* b, int clusters) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= clusters)
        return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const float4 v = local[warp * 8 + g];
    uint32_t low = 0;
    switch (t) {
    case 0:
        low = pack2h(v.x, v.y);
        break;
    case 1:
        low = pack2h(v.z, 1.0f);
        break;
    case 2:
        low = pack2h(v.w, 0.0f);
        break;
    case 3:
        low = 0;
        break;
    }
    b[warp * 32 + lane] = low;
}

// ------------------------------------------------------ INT8 search (deferred band)

struct S8Screen {
    int reject, accept; // accept = A - R (negative)
};

template <Mode M>
__global__ void __launch_bounds__(256)
    search_s8(Grid grid, const uint4* frag_a, const uint2* frag_b, const uint8_t* tile_valid,
              int tiles, S8Screen sc, Output out) {
    constexpr int cap = 64;
    __shared__ uint32_t patch[27 * 4];
    __shared__ int constant[27];
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    for (int i = threadIdx.x; i < 27; i += blockDim.x) {
        const int x = span * (i % 3 - 1), y = span * ((i / 3) % 3 - 1), z = span * (i / 9 - 1);
        patch[4 * i + 0] = pack4(x, y, z, x);
        patch[4 * i + 1] = pack4(y, z, 0, 0);
        patch[4 * i + 2] = pack4(-x, -y, -z, -x);
        patch[4 * i + 3] = pack4(-y, -z, 0, 0);
        constant[i] = x * x + y * y + z * z - sc.reject;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool low = t < 2;
    int* items = staged[warp];
    const Work work = warp_work(tiles);
    for (int tile = work.begin; tile < work.end; tile += work.step) {
        const uint4 a = frag_a[tile * 32 + lane];
        const int row0 = tile * 16 + g, row1 = row0 + 8;
        unsigned yes_count = 0;
        const Stencil s = gather(grid, grid.tile_box[tile]);
        for_items<cap>(s, items, [&](int m) {
            unsigned yes_n = 0, band_n = 0;
            uint64_t band_clusters = 0;
            const int delta = -sc.accept;
            auto screen = [&](int item, uint2 b, int (&d)[4]) {
                const int off = item & 31;
                const uint32_t p = patch[4 * off + t];
                mma_s8(d, a.x, a.y, low ? p : a.z, low ? p : a.w, b.x, low ? b.y : p,
                       constant[off]);
            };
            auto handle = [&](int i, int item, const int (&d)[4]) -> unsigned {
                if constexpr (M == Mode::count) {
                    yes_count += (unsigned(d[0]) >> 31) + (unsigned(d[1]) >> 31) +
                                 (unsigned(d[2]) >> 31) + (unsigned(d[3]) >> 31);
                    return 0;
                } else {
                    unsigned keep = unsigned(d[0]) >> 31 | (unsigned(d[1]) >> 31) << 1 |
                                    (unsigned(d[2]) >> 31) << 2 | (unsigned(d[3]) >> 31) << 3;
                    const int col0 = (item >> 5) * 8 + 2 * t;
                    if ((item & 31) == 13)
                        keep &= ~(unsigned(row0 == col0) | unsigned(row0 == col0 + 1) << 1 |
                                  unsigned(row1 == col0) << 2 | unsigned(row1 == col0 + 1) << 3);
                    const unsigned in =
                        keep &
                        (unsigned(d[0] + delta) >> 31 | (unsigned(d[1] + delta) >> 31) << 1 |
                         (unsigned(d[2] + delta) >> 31) << 2 | (unsigned(d[3] + delta) >> 31) << 3);
                    const unsigned bd = keep ^ in;
                    yes_n += __popc(in);
                    band_n += __popc(bd);
                    masks[warp][i][lane] = uint8_t(in | bd << 4);
                    return bd;
                }
            };
            for (int i = 0; i < m; i += 4) {
                const bool four = i + 2 < m;
                const int i0 = items[i], i1 = items[i + 1];
                const int i2 = items[four ? i + 2 : i], i3 = items[four ? i + 3 : i + 1];
                const uint2 b0 = frag_b[(i0 >> 5) * 32 + lane], b1 = frag_b[(i1 >> 5) * 32 + lane];
                const uint2 b2 = frag_b[(i2 >> 5) * 32 + lane], b3 = frag_b[(i3 >> 5) * 32 + lane];
                int d0[4], d1[4], d2[4], d3[4];
                screen(i0, b0, d0);
                screen(i1, b1, d1);
                screen(i2, b2, d2);
                screen(i3, b3, d3);
                const unsigned bd0 = handle(i, i0, d0);
                const unsigned bd1 = handle(i + 1, i1, d1);
                unsigned bd2 = 0, bd3 = 0;
                if (four) {
                    bd2 = handle(i + 2, i2, d2);
                    bd3 = handle(i + 3, i3, d3);
                }
                if constexpr (M == Mode::fused) {
                    if (__any_sync(full, bd0 | bd1 | bd2 | bd3)) {
                        if (__any_sync(full, bd0))
                            band_clusters |= 1ULL << i;
                        if (__any_sync(full, bd1))
                            band_clusters |= 1ULL << (i + 1);
                        if (four) {
                            if (__any_sync(full, bd2))
                                band_clusters |= 1ULL << (i + 2);
                            if (__any_sync(full, bd3))
                                band_clusters |= 1ULL << (i + 3);
                        }
                    }
                }
            }
            if constexpr (M == Mode::fused)
                replay_tc<true>(masks[warp], items, m, row0, t, warp_sum(yes_n), warp_sum(band_n),
                                band_clusters, out);
        });
        if constexpr (M == Mode::count) {
            yes_count = warp_sum(yes_count);
            if (lane == 0)
                out.accepted[tile] = yes_count - tile_valid[tile];
        }
    }
}

template <Mode M>
__global__ void __launch_bounds__(256)
    search_s8_m32(Grid grid, const TilePair* pairs, int pair_count, const uint4* frag_a,
                  const uint2* frag_b, const uint8_t* tile_valid, S8Screen sc, Output out) {
    constexpr int cap = 32; // 2 * 8 * 32 * 32 = 16 KB smem (same as M=16 cap=64)
    __shared__ uint32_t patch[27 * 4];
    __shared__ int constant[27];
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks0[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    __shared__ uint8_t masks1[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    for (int i = threadIdx.x; i < 27; i += blockDim.x) {
        const int x = span * (i % 3 - 1), y = span * ((i / 3) % 3 - 1), z = span * (i / 9 - 1);
        patch[4 * i + 0] = pack4(x, y, z, x);
        patch[4 * i + 1] = pack4(y, z, 0, 0);
        patch[4 * i + 2] = pack4(-x, -y, -z, -x);
        patch[4 * i + 3] = pack4(-y, -z, 0, 0);
        constant[i] = x * x + y * y + z * z - sc.reject;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool low = t < 2;
    int* items = staged[warp];
    const Work work = warp_work(pair_count);
    for (int pi = work.begin; pi < work.end; pi += work.step) {
        const TilePair tp = pairs[pi];
        const bool has1 = tp.tile1 >= 0;
        const uint4 a0 = frag_a[tp.tile0 * 32 + lane];
        const uint4 a1 = has1 ? frag_a[tp.tile1 * 32 + lane] : a0;
        const int row0_a = tp.tile0 * 16 + g, row0_b = has1 ? tp.tile1 * 16 + g : 0;
        unsigned yes0 = 0, yes1 = 0;
        const Stencil s = gather(grid, grid.tile_box[tp.tile0]);
        for_items<cap>(s, items, [&](int m) {
            unsigned y0 = 0, b0n = 0, y1 = 0, b1n = 0;
            auto eval = [&](int i, int item, uint2 b, const uint4& a, int row0, uint8_t (*mk)[32],
                            unsigned& yc, unsigned& yn, unsigned& bn) {
                const int off = item & 31;
                const uint32_t p = patch[4 * off + t];
                int d[4];
                mma_s8(d, a.x, a.y, low ? p : a.z, low ? p : a.w, b.x, low ? b.y : p,
                       constant[off]);
                if constexpr (M == Mode::count) {
                    yc += (unsigned(d[0]) >> 31) + (unsigned(d[1]) >> 31) + (unsigned(d[2]) >> 31) +
                          (unsigned(d[3]) >> 31);
                } else {
                    unsigned keep = unsigned(d[0]) >> 31 | (unsigned(d[1]) >> 31) << 1 |
                                    (unsigned(d[2]) >> 31) << 2 | (unsigned(d[3]) >> 31) << 3;
                    const int col0 = (item >> 5) * 8 + 2 * t;
                    if (off == 13)
                        keep &= ~(unsigned(row0 == col0) | unsigned(row0 == col0 + 1) << 1 |
                                  unsigned(row0 + 8 == col0) << 2 |
                                  unsigned(row0 + 8 == col0 + 1) << 3);
                    const unsigned in =
                        keep & (unsigned(d[0] < sc.accept) | unsigned(d[1] < sc.accept) << 1 |
                                unsigned(d[2] < sc.accept) << 2 | unsigned(d[3] < sc.accept) << 3);
                    const unsigned bd = keep ^ in;
                    yn += __popc(in);
                    bn += __popc(bd);
                    mk[i][lane] = uint8_t(in | bd << 4);
                }
            };
            for (int i = 0; i < m; i += 2) {
                const int i0 = items[i], i1 = items[i + 1];
                const uint2 b0 = frag_b[(i0 >> 5) * 32 + lane], b1 = frag_b[(i1 >> 5) * 32 + lane];
                eval(i, i0, b0, a0, row0_a, masks0[warp], yes0, y0, b0n);
                eval(i + 1, i1, b1, a0, row0_a, masks0[warp], yes0, y0, b0n);
                if (has1) {
                    eval(i, i0, b0, a1, row0_b, masks1[warp], yes1, y1, b1n);
                    eval(i + 1, i1, b1, a1, row0_b, masks1[warp], yes1, y1, b1n);
                }
            }
            if constexpr (M == Mode::fused) {
                replay_tc<true>(masks0[warp], items, m, row0_a, t, warp_sum(y0), warp_sum(b0n),
                                ~0ULL >> (64 - m), out);
                if (has1)
                    replay_tc<true>(masks1[warp], items, m, row0_b, t, warp_sum(y1), warp_sum(b1n),
                                    ~0ULL >> (64 - m), out);
            }
        });
        if constexpr (M == Mode::count) {
            yes0 = warp_sum(yes0);
            if (lane == 0)
                out.accepted[tp.tile0] = yes0 - tile_valid[tp.tile0];
            if (has1) {
                yes1 = warp_sum(yes1);
                if (lane == 0)
                    out.accepted[tp.tile1] = yes1 - tile_valid[tp.tile1];
            }
        }
    }
}

// ------------------------------------------------------ FP16 search (deferred band)

struct F16Screen {
    float reject;
    __half2 accept;
};

template <Mode M, bool Exact>
__global__ void __launch_bounds__(256)
    search_f16(Grid grid, const uint4* frag_a, const uint32_t* frag_b, const uint8_t* tile_valid,
               int tiles, F16Screen sc, Output out) {
    constexpr int cap = 64;
    __shared__ uint32_t patch[27 * 4];
    __shared__ uint32_t constant[27];
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    for (int i = threadIdx.x; i < 27; i += blockDim.x) {
        const float x = float(i % 3 - 1), y = float((i / 3) % 3 - 1), z = float(i / 9 - 1);
        patch[4 * i + 0] = pack2h(2.0f * x, 2.0f * y);
        patch[4 * i + 1] = pack2h(2.0f * z, 0.0f);
        patch[4 * i + 2] = pack2h(x, y);
        patch[4 * i + 3] = pack2h(z, 0.0f);
        const float c = x * x + y * y + z * z - sc.reject;
        constant[i] = pack2h(c, c);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool low = t < 2;
    int* items = staged[warp];
    const Work work = warp_work(tiles);
    for (int tile = work.begin; tile < work.end; tile += work.step) {
        const uint4 a = frag_a[tile * 32 + lane];
        const int row0 = tile * 16 + g, row1 = row0 + 8;
        unsigned yes_count = 0;
        const Stencil s = gather(grid, grid.tile_box[tile]);
        for_items<cap>(s, items, [&](int m) {
            unsigned yes_n = 0, band_n = 0;
            uint64_t band_clusters = 0;
            const __half2 neg_acc = __hneg2(sc.accept);
            auto screen = [&](int item, uint32_t b0, uint32_t (&d)[2]) {
                const int off = item & 31;
                const uint32_t p = patch[4 * off + t];
                const uint32_t b1 = t == 0 ? b0 : (t == 1 ? (b0 & 0x0000ffffu) : p);
                mma_f16(d, a.x, a.y, low ? p : a.z, low ? p : a.w, b0, b1, constant[off]);
            };
            auto handle = [&](int i, int item, const uint32_t (&d)[2]) -> unsigned {
                unsigned keep = ((d[0] >> 15) & 1u) | ((d[0] >> 30) & 2u) | ((d[1] >> 13) & 4u) |
                                ((d[1] >> 28) & 8u);
                if constexpr (M == Mode::count) {
                    yes_count += __popc(keep);
                    return 0;
                } else {
                    const int col0 = (item >> 5) * 8 + 2 * t;
                    if ((item & 31) == 13)
                        keep &= ~(unsigned(row0 == col0) | unsigned(row0 == col0 + 1) << 1 |
                                  unsigned(row1 == col0) << 2 | unsigned(row1 == col0 + 1) << 3);
                    unsigned in = keep, bd = 0;
                    if constexpr (Exact) {
                        const __half2 u0 =
                            __hadd2(*reinterpret_cast<const __half2*>(&d[0]), neg_acc);
                        const __half2 u1 =
                            __hadd2(*reinterpret_cast<const __half2*>(&d[1]), neg_acc);
                        const uint32_t m0 = *reinterpret_cast<const uint32_t*>(&u0);
                        const uint32_t m1 = *reinterpret_cast<const uint32_t*>(&u1);
                        in = keep & (((m0 >> 15) & 1u) | ((m0 >> 30) & 2u) | ((m1 >> 13) & 4u) |
                                     ((m1 >> 28) & 8u));
                        bd = keep ^ in;
                        band_n += __popc(bd);
                    }
                    yes_n += __popc(in);
                    masks[warp][i][lane] = uint8_t(in | bd << 4);
                    return bd;
                }
            };
            for (int i = 0; i < m; i += 4) {
                const bool four = i + 2 < m;
                const int i0 = items[i], i1 = items[i + 1];
                const int i2 = items[four ? i + 2 : i], i3 = items[four ? i + 3 : i + 1];
                const uint32_t b0 = frag_b[(i0 >> 5) * 32 + lane],
                               b1 = frag_b[(i1 >> 5) * 32 + lane];
                const uint32_t b2 = frag_b[(i2 >> 5) * 32 + lane],
                               b3 = frag_b[(i3 >> 5) * 32 + lane];
                uint32_t d0[2], d1[2], d2[2], d3[2];
                screen(i0, b0, d0);
                screen(i1, b1, d1);
                screen(i2, b2, d2);
                screen(i3, b3, d3);
                const unsigned bd0 = handle(i, i0, d0);
                const unsigned bd1 = handle(i + 1, i1, d1);
                unsigned bd2 = 0, bd3 = 0;
                if (four) {
                    bd2 = handle(i + 2, i2, d2);
                    bd3 = handle(i + 3, i3, d3);
                }
                if constexpr (M == Mode::fused && Exact) {
                    if (__any_sync(full, bd0 | bd1 | bd2 | bd3)) {
                        if (__any_sync(full, bd0))
                            band_clusters |= 1ULL << i;
                        if (__any_sync(full, bd1))
                            band_clusters |= 1ULL << (i + 1);
                        if (four) {
                            if (__any_sync(full, bd2))
                                band_clusters |= 1ULL << (i + 2);
                            if (__any_sync(full, bd3))
                                band_clusters |= 1ULL << (i + 3);
                        }
                    }
                }
            }
            if constexpr (M == Mode::fused)
                replay_tc<Exact>(masks[warp], items, m, row0, t, warp_sum(yes_n), warp_sum(band_n),
                                 band_clusters, out);
        });
        if constexpr (M == Mode::count) {
            yes_count = warp_sum(yes_count);
            if (lane == 0)
                out.accepted[tile] = yes_count - tile_valid[tile];
        }
    }
}

template <Mode M, bool Exact>
__global__ void __launch_bounds__(256)
    search_f16_m32(Grid grid, const TilePair* pairs, int pair_count, const uint4* frag_a,
                   const uint32_t* frag_b, const uint8_t* tile_valid, F16Screen sc, Output out) {
    constexpr int cap = 32; // 16 KB smem total
    __shared__ uint32_t patch[27 * 4];
    __shared__ uint32_t constant[27];
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks0[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    __shared__ uint8_t masks1[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    for (int i = threadIdx.x; i < 27; i += blockDim.x) {
        const float x = float(i % 3 - 1), y = float((i / 3) % 3 - 1), z = float(i / 9 - 1);
        patch[4 * i + 0] = pack2h(2.0f * x, 2.0f * y);
        patch[4 * i + 1] = pack2h(2.0f * z, 0.0f);
        patch[4 * i + 2] = pack2h(x, y);
        patch[4 * i + 3] = pack2h(z, 0.0f);
        const float c = x * x + y * y + z * z - sc.reject;
        constant[i] = pack2h(c, c);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool low = t < 2;
    int* items = staged[warp];
    const Work work = warp_work(pair_count);
    for (int pi = work.begin; pi < work.end; pi += work.step) {
        const TilePair tp = pairs[pi];
        const bool has1 = tp.tile1 >= 0;
        const uint4 a0 = frag_a[tp.tile0 * 32 + lane];
        const uint4 a1 = has1 ? frag_a[tp.tile1 * 32 + lane] : a0;
        const int row0_a = tp.tile0 * 16 + g, row0_b = has1 ? tp.tile1 * 16 + g : 0;
        unsigned yes0 = 0, yes1 = 0;
        const Stencil s = gather(grid, grid.tile_box[tp.tile0]);
        for_items<cap>(s, items, [&](int m) {
            unsigned y0 = 0, b0n = 0, y1 = 0, b1n = 0;
            auto eval = [&](int i, int item, uint32_t b0, const uint4& a, int row0,
                            uint8_t (*mk)[32], unsigned& yc, unsigned& yn, unsigned& bn) {
                const int off = item & 31;
                const uint32_t p = patch[4 * off + t];
                const uint32_t b1 = t == 0 ? b0 : (t == 1 ? (b0 & 0x0000ffffu) : p);
                uint32_t d[2];
                mma_f16(d, a.x, a.y, low ? p : a.z, low ? p : a.w, b0, b1, constant[off]);
                unsigned keep = ((d[0] >> 15) & 1u) | ((d[0] >> 30) & 2u) | ((d[1] >> 13) & 4u) |
                                ((d[1] >> 28) & 8u);
                if constexpr (M == Mode::count) {
                    yc += __popc(keep);
                } else {
                    const int col0 = (item >> 5) * 8 + 2 * t;
                    if (off == 13)
                        keep &= ~(unsigned(row0 == col0) | unsigned(row0 == col0 + 1) << 1 |
                                  unsigned(row0 + 8 == col0) << 2 |
                                  unsigned(row0 + 8 == col0 + 1) << 3);
                    unsigned in = keep, bd = 0;
                    if constexpr (Exact) {
                        const __half2 h0 = *reinterpret_cast<const __half2*>(&d[0]);
                        const __half2 h1 = *reinterpret_cast<const __half2*>(&d[1]);
                        const __half2 lt0 = __hlt2(h0, sc.accept), lt1 = __hlt2(h1, sc.accept);
                        const uint32_t m0 = *reinterpret_cast<const uint32_t*>(&lt0);
                        const uint32_t m1 = *reinterpret_cast<const uint32_t*>(&lt1);
                        in = keep & (((m0 & 0xffffu) ? 1u : 0u) | ((m0 >> 16) ? 2u : 0u) |
                                     ((m1 & 0xffffu) ? 4u : 0u) | ((m1 >> 16) ? 8u : 0u));
                        bd = keep ^ in;
                        bn += __popc(bd);
                    }
                    yn += __popc(in);
                    mk[i][lane] = uint8_t(in | bd << 4);
                }
            };
            for (int i = 0; i < m; i += 2) {
                const int i0 = items[i], i1 = items[i + 1];
                const uint32_t b0 = frag_b[(i0 >> 5) * 32 + lane],
                               b1 = frag_b[(i1 >> 5) * 32 + lane];
                eval(i, i0, b0, a0, row0_a, masks0[warp], yes0, y0, b0n);
                eval(i + 1, i1, b1, a0, row0_a, masks0[warp], yes0, y0, b0n);
                if (has1) {
                    eval(i, i0, b0, a1, row0_b, masks1[warp], yes1, y1, b1n);
                    eval(i + 1, i1, b1, a1, row0_b, masks1[warp], yes1, y1, b1n);
                }
            }
            if constexpr (M == Mode::fused) {
                replay_tc<Exact>(masks0[warp], items, m, row0_a, t, warp_sum(y0), warp_sum(b0n),
                                 ~0ULL >> (64 - m), out);
                if (has1)
                    replay_tc<Exact>(masks1[warp], items, m, row0_b, t, warp_sum(y1), warp_sum(b1n),
                                     ~0ULL >> (64 - m), out);
            }
        });
        if constexpr (M == Mode::count) {
            yes0 = warp_sum(yes0);
            if (lane == 0)
                out.accepted[tp.tile0] = yes0 - tile_valid[tp.tile0];
            if (has1) {
                yes1 = warp_sum(yes1);
                if (lane == 0)
                    out.accepted[tp.tile1] = yes1 - tile_valid[tp.tile1];
            }
        }
    }
}

// Deferred band refinement: certified FP32 test decides >99.9% of band pairs,
// and Tonari's FP64 filter + multiword exact predicate decide the rest.
__global__ void refine_band(const float4* single, const Pos* positions, const int2* band,
                            unsigned* totals, unsigned band_capacity, unsigned capacity,
                            Band bounds, double cutoff, int2* edges, unsigned* hard) {
    const unsigned count = min(totals[1], band_capacity);
    const int lane = threadIdx.x & 31;
    const unsigned stride = blockDim.x * gridDim.x;
    for (unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) & ~31u; first < count;
         first += stride) {
        const unsigned i = first + lane;
        const int2 pair = i < count ? band[i] : make_int2(0, 0);
        bool keep = false;
        if (i < count) {
            const float4 p = single[pair.x], q = single[pair.y];
            const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
            const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
            if (d2 < bounds.accept)
                keep = true;
            else if (d2 < bounds.reject) {
                atomicAdd(hard, 1u);
                const Pos s4 = positions[pair.x], t4 = positions[pair.y];
                const double s[3] = {s4.x, s4.y, s4.z}, t[3] = {t4.x, t4.y, t4.z};
                const double cell[9] = {};
                const int64_t shift[3] = {};
                Decision d = tonari::cuda_detail::filter(s, t, cell, shift, cutoff);
                if (d == Decision::ambiguous)
                    d = tonari::cuda_detail::exact_inside(s, t, cell, shift, cutoff)
                            ? Decision::accept
                            : Decision::reject;
                keep = d == Decision::accept;
            }
        }
        const unsigned vote = __ballot_sync(full, keep);
        unsigned base = 0;
        if (lane == 0 && vote)
            base = atomicAdd(totals, __popc(vote));
        base = __shfl_sync(full, base, 0);
        const unsigned position = base + __popc(vote & ((1u << lane) - 1));
        if (keep && position < capacity)
            edges[position] = pair;
    }
}

// ------------------------------------------------------------- FP32 baselines

template <Mode M>
__global__ void __launch_bounds__(256)
    search_fp32_tile(Grid grid, const float4* positions, const uint8_t* tile_valid, int tiles,
                     float cutoff2, Output out) {
    constexpr int cap = 64;
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane & 15, half = lane >> 4;
    int* items = staged[warp];
    const Work work = warp_work(tiles);
    for (int tile = work.begin; tile < work.end; tile += work.step) {
        const int source = tile * 16 + row;
        const float4 p = positions[source];
        unsigned found = 0;
        const Stencil s = gather(grid, grid.tile_box[tile]);
        for_items<cap>(s, items, [&](int m) {
            unsigned chunk = 0;
            for (int i = 0; i < m; i += 2) {
                unsigned keep[2] = {};
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int cluster = items[i + k] >> 5;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int target = cluster * 8 + half * 4 + j;
                        const float4 q = positions[target];
                        const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
                        const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
                        if constexpr (M == Mode::count)
                            keep[k] += d2 < cutoff2;
                        else
                            keep[k] |= unsigned(d2 < cutoff2 && target != source) << j;
                    }
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if constexpr (M == Mode::count)
                        found += keep[k];
                    else {
                        chunk += __popc(keep[k]);
                        masks[warp][i + k][lane] = uint8_t(keep[k]);
                    }
                }
            }
            if constexpr (M == Mode::fused) {
                chunk = warp_sum(chunk);
                unsigned edge_base = 0;
                if (lane == 0 && chunk)
                    edge_base = atomicAdd(out.totals, chunk);
                edge_base = __shfl_sync(full, edge_base, 0);
                if (edge_base + chunk > out.capacity)
                    return;
                __syncwarp();
                const int sr[4] = {source, source, source, source};
                for (int i = 0; i < m; ++i) {
                    const unsigned bits = masks[warp][i][lane];
                    if (!__any_sync(full, bits))
                        continue;
                    const int c = (items[i] >> 5) * 8 + half * 4;
                    const int tr[4] = {c, c + 1, c + 2, c + 3};
                    edge_base = append(bits, sr, tr, out.edges, edge_base);
                }
            }
        });
        if constexpr (M == Mode::count) {
            found = warp_sum(found);
            if (lane == 0)
                out.accepted[tile] = found - tile_valid[tile];
        }
    }
}

template <Mode M>
__global__ void __launch_bounds__(256)
    search_fp32_m32(Grid grid, const TilePair* pairs, int pair_count, const float4* positions,
                    const uint8_t* tile_valid, float cutoff2, Output out) {
    constexpr int cap = 32;
    __shared__ int staged[8][cap];
    __shared__ uint8_t masks0[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    __shared__ uint8_t masks1[M == Mode::fused ? 8 : 1][M == Mode::fused ? cap : 1][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane & 15, half = lane >> 4;
    int* items = staged[warp];
    const Work work = warp_work(pair_count);
    for (int pi = work.begin; pi < work.end; pi += work.step) {
        const TilePair tp = pairs[pi];
        const bool has1 = tp.tile1 >= 0;
        const int src0 = tp.tile0 * 16 + row, src1 = has1 ? tp.tile1 * 16 + row : src0;
        const float4 p0 = positions[src0], p1 = has1 ? positions[src1] : p0;
        unsigned f0 = 0, f1 = 0;
        const Stencil s = gather(grid, grid.tile_box[tp.tile0]);
        for_items<cap>(s, items, [&](int m) {
            unsigned c0 = 0, c1 = 0;
            for (int i = 0; i < m; ++i) {
                const int cluster = items[i] >> 5;
                unsigned k0 = 0, k1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int target = cluster * 8 + half * 4 + j;
                    const float4 q = positions[target];
                    {
                        const float ex = q.x - p0.x, ey = q.y - p0.y, ez = q.z - p0.z;
                        const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
                        if constexpr (M == Mode::count)
                            k0 += d2 < cutoff2;
                        else
                            k0 |= unsigned(d2 < cutoff2 && target != src0) << j;
                    }
                    if (has1) {
                        const float ex = q.x - p1.x, ey = q.y - p1.y, ez = q.z - p1.z;
                        const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
                        if constexpr (M == Mode::count)
                            k1 += d2 < cutoff2;
                        else
                            k1 |= unsigned(d2 < cutoff2 && target != src1) << j;
                    }
                }
                if constexpr (M == Mode::count) {
                    f0 += k0;
                    if (has1)
                        f1 += k1;
                } else {
                    c0 += __popc(k0);
                    masks0[warp][i][lane] = uint8_t(k0);
                    if (has1) {
                        c1 += __popc(k1);
                        masks1[warp][i][lane] = uint8_t(k1);
                    }
                }
            }
            if constexpr (M == Mode::fused) {
                auto flush = [&](uint8_t (*mk)[32], int src, unsigned ch) {
                    ch = warp_sum(ch);
                    unsigned base = 0;
                    if (lane == 0 && ch)
                        base = atomicAdd(out.totals, ch);
                    base = __shfl_sync(full, base, 0);
                    if (base + ch > out.capacity)
                        return;
                    __syncwarp();
                    const int sr[4] = {src, src, src, src};
                    for (int i = 0; i < m; ++i) {
                        const unsigned bits = mk[i][lane];
                        if (!__any_sync(full, bits))
                            continue;
                        const int c = (items[i] >> 5) * 8 + half * 4;
                        const int tr[4] = {c, c + 1, c + 2, c + 3};
                        base = append(bits, sr, tr, out.edges, base);
                    }
                };
                flush(masks0[warp], src0, c0);
                if (has1)
                    flush(masks1[warp], src1, c1);
            }
        });
        if constexpr (M == Mode::count) {
            f0 = warp_sum(f0);
            if (lane == 0)
                out.accepted[tp.tile0] = f0 - tile_valid[tp.tile0];
            if (has1) {
                f1 = warp_sum(f1);
                if (lane == 0)
                    out.accepted[tp.tile1] = f1 - tile_valid[tp.tile1];
            }
        }
    }
}

// ------------------------------------------------------------------ host

struct Timer {
    cudaEvent_t start, stop;
    Timer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    template <class F> double best(F&& f, int reps) {
        f();
        check(cudaDeviceSynchronize(), "warmup");
        double best_ms = 1e30;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(start);
            f();
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms = 0;
            cudaEventElapsedTime(&ms, start, stop);
            best_ms = std::min<double>(best_ms, ms);
        }
        check(cudaGetLastError(), "timed");
        return best_ms;
    }
};

using Keys = std::vector<std::pair<int, int>>;

Keys keys_from(const std::vector<int2>& edges, const std::vector<int>& original) {
    Keys keys;
    keys.reserve(edges.size());
    for (const int2& e : edges)
        keys.emplace_back(original[e.x], original[e.y]);
    std::sort(keys.begin(), keys.end());
    return keys;
}

struct Comparison {
    size_t missing = 0, extra = 0, duplicates = 0;
};

Comparison compare(const Keys& got, const Keys& truth) {
    Comparison c;
    for (size_t i = 1; i < got.size(); ++i)
        c.duplicates += got[i] == got[i - 1];
    size_t i = 0, j = 0;
    while (i < got.size() || j < truth.size()) {
        if (j == truth.size() || (i < got.size() && got[i] < truth[j])) {
            ++c.extra;
            ++i;
        } else if (i == got.size() || truth[j] < got[i]) {
            ++c.missing;
            ++j;
        } else {
            ++i;
            ++j;
        }
    }
    return c;
}

struct Tiles {
    Lattice lattice{};
    std::vector<int> box_start, tile_box, slot_box, original;
    std::vector<uint8_t> tile_valid;
    std::vector<Pos> exact;
    std::vector<float4> single;
    std::vector<TilePair> pairs;
    int slots = 0, tiles = 0, clusters = 0;
};

Tiles build_tiles(const std::vector<double>& pos, double box) {
    const int n = int(pos.size() / 3);
    Tiles tl;
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = 1e300;
        hi[k] = -1e300;
    }
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], pos[3 * i + k]);
            hi[k] = std::max(hi[k], pos[3 * i + k]);
        }
    tl.lattice.box = box;
    tl.lattice.h = box / span;
    for (int k = 0; k < 3; ++k) {
        tl.lattice.origin[k] = lo[k];
        tl.lattice.nb[k] = std::max(1, int(std::floor((hi[k] - lo[k]) / box)) + 1);
    }
    const int* nb = tl.lattice.nb;
    const int boxes = nb[0] * nb[1] * nb[2];
    std::vector<int> owner(n), count(boxes, 0);
    for (int i = 0; i < n; ++i) {
        int c[3];
        for (int k = 0; k < 3; ++k)
            c[k] =
                std::min(nb[k] - 1, std::max(0, int(std::floor((pos[3 * i + k] - lo[k]) / box))));
        owner[i] = (c[2] * nb[1] + c[1]) * nb[0] + c[0];
        ++count[owner[i]];
    }
    tl.box_start.assign(boxes + 1, 0);
    for (int b = 0; b < boxes; ++b)
        tl.box_start[b + 1] = tl.box_start[b] + (count[b] + 15) / 16 * 16;
    tl.slots = tl.box_start[boxes];
    tl.tiles = tl.slots / 16;
    tl.clusters = tl.slots / 8;
    tl.original.assign(tl.slots, -1);
    tl.slot_box.resize(tl.slots);
    tl.exact.assign(tl.slots, Pos{0, 0, 0, 1});
    tl.tile_box.resize(tl.tiles);
    for (int b = 0; b < boxes; ++b) {
        for (int s = tl.box_start[b]; s < tl.box_start[b + 1]; ++s)
            tl.slot_box[s] = b;
        const int t0 = tl.box_start[b] / 16, t1 = tl.box_start[b + 1] / 16;
        for (int t = t0; t < t1; ++t)
            tl.tile_box[t] = b;
        for (int t = t0; t < t1; t += 2)
            tl.pairs.push_back({t, t + 1 < t1 ? t + 1 : -1});
    }
    std::vector<int> fill(tl.box_start.begin(), tl.box_start.end() - 1);
    for (int i = 0; i < n; ++i) {
        const int s = fill[owner[i]]++;
        tl.original[s] = i;
        tl.exact[s] = Pos{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], 0};
    }
    tl.tile_valid.assign(tl.tiles, 0);
    for (int s = 0; s < tl.slots; ++s)
        tl.tile_valid[s / 16] += tl.original[s] >= 0;
    tl.single.resize(tl.slots);
    const float nan = __builtin_nanf("");
    for (int s = 0; s < tl.slots; ++s)
        tl.single[s] = tl.original[s] < 0 ? make_float4(nan, nan, nan, 0)
                                          : make_float4(float(tl.exact[s].x), float(tl.exact[s].y),
                                                        float(tl.exact[s].z), 0);
    return tl;
}

Keys reference(const std::vector<double>& pos, double cutoff, const std::string& cache) {
    Keys truth;
    std::ifstream in(cache, std::ios::binary);
    if (in) {
        size_t n = 0;
        in.read(reinterpret_cast<char*>(&n), sizeof n);
        truth.resize(n);
        in.read(reinterpret_cast<char*>(truth.data()), std::streamsize(n * sizeof(truth[0])));
        return truth;
    }
    const int64_t atoms = int64_t(pos.size() / 3);
    std::vector<int64_t> offsets{0, atoms};
    std::array<double, 9> cell{};
    std::array<uint8_t, 3> pbc{};
    tonari::SearchOptions options{.cutoff = cutoff};
    options.budget.edges = int64_t(1) << 31;
    options.budget.nodes = int64_t(1) << 31;
    const auto list = tonari::neighbor_list(tonari::BatchView<double>{pos, offsets, cell, pbc},
                                            options, tonari::CpuExecution{16});
    truth.reserve(list.edges.size());
    for (const auto& e : list.edges)
        truth.emplace_back(int(e.source), int(e.target));
    std::sort(truth.begin(), truth.end());
    std::ofstream outf(cache, std::ios::binary);
    const size_t n = truth.size();
    outf.write(reinterpret_cast<const char*>(&n), sizeof n);
    outf.write(reinterpret_cast<const char*>(truth.data()), std::streamsize(n * sizeof(truth[0])));
    return truth;
}

} // namespace

int main(int argc, char** argv) {
    int n = 1048576, reps = 10;
    double density = 128.0 / 216.0, cutoff = 3.0, scale = 1.0;
    float f16_margin = 0.006f;
    bool verify = true;
    auto next_arg = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", flag.c_str());
            std::exit(2);
        }
        return argv[++idx];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--n")
            n = std::atoi(next_arg(i, arg));
        else if (arg == "--density")
            density = std::atof(next_arg(i, arg));
        else if (arg == "--cutoff")
            cutoff = std::atof(next_arg(i, arg));
        else if (arg == "--box-scale")
            scale = std::atof(next_arg(i, arg));
        else if (arg == "--f16-margin")
            f16_margin = float(std::atof(next_arg(i, arg)));
        else if (arg == "--reps")
            reps = std::atoi(next_arg(i, arg));
        else if (arg == "--no-verify")
            verify = false;
    }
    if (n <= 0 || reps <= 0 || !(density > 0.0) || !(cutoff > 0.0) || !(scale > 0.0)) {
        std::fprintf(stderr, "n, reps, density, cutoff, and box-scale must be positive\n");
        return 2;
    }
    const double side = std::cbrt(n / density);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> uniform(0, side);
    std::vector<double> pos(3 * size_t(n));
    for (auto& x : pos)
        x = uniform(rng);

    Keys truth;
    if (verify) {
        char name[256];
        std::snprintf(name, sizeof name, ".artifacts/tc/truth_n%d_c%.4f_d%.6f.bin", n, cutoff,
                      density);
        truth = reference(pos, cutoff, name);
    }

    const double box = cutoff * scale * (1 + 1e-9);
    Tiles tl = build_tiles(pos, box);

    const long double h = tl.lattice.h;
    const long double tmax = side / h + 4 * span;
    const long double e8 = h * (0.5L + tmax * 0x1p-52L + 0x1p-40L);
    const long double eps8 = 2 * std::sqrt(3.0L) * e8 * (1 + 1e-12L);
    const long double out8 = (cutoff + eps8) / h, in8 = (cutoff - eps8) / h;
    const int s8_rej = int(std::ceil(out8 * out8 * (1 + 1e-15L))) + 1;
    const int s8_acc = in8 > 0 ? std::max(0, int(std::floor(in8 * in8 * (1 - 1e-15L))) - 1) : 0;
    const S8Screen s8_sc{s8_rej, s8_acc - s8_rej};

    const float r2 = float((cutoff / box) * (cutoff / box));
    const F16Screen f16_exact_sc{r2 + f16_margin,
                                 __floats2half2_rn(-2.0f * f16_margin, -2.0f * f16_margin)};
    const F16Screen f16_approx_sc{r2, __floats2half2_rn(0.0f, 0.0f)};

    Band band_bounds{};
    {
        long double x_max = 0;
        for (double v : pos)
            x_max = std::max<long double>(x_max, std::fabs(v));
        const long double u = 0x1p-24L;
        const long double eta = std::sqrt(3.0L) * (2.0001L * u * x_max + u * 1.1L * cutoff);
        const long double lo = (cutoff - eta) * (cutoff - eta) / (1 + 4 * u) * (1 - 1e-6L);
        const long double hi = (cutoff + eta) * (cutoff + eta) / (1 - 4 * u) * (1 + 1e-6L);
        band_bounds = {std::nextafter(float(lo), 0.0f), std::nextafter(float(hi), 1e30f)};
    }

    const size_t expected =
        verify ? truth.size() : size_t(n * 4.25 * density * std::pow(cutoff, 3));
    const size_t capacity = expected + expected / 4 + (1u << 20);
    const size_t band_cap = capacity / 3;

    Device<int> box_start(tl.box_start.size()), tile_box(tl.tiles), slot_box(tl.slots), bad(1);
    Device<uint8_t> tile_valid(tl.tiles);
    Device<Pos> exact(tl.slots);
    Device<float4> single(tl.slots), local_f16(tl.slots);
    Device<char4> u8(tl.slots);
    Device<uint4> s8_a(size_t(tl.tiles) * 32), f16_a(size_t(tl.tiles) * 32);
    Device<uint2> s8_b(size_t(tl.clusters) * 32);
    Device<uint32_t> f16_b(size_t(tl.clusters) * 32);
    Device<TilePair> pairs(tl.pairs.size());
    Device<int2> edges(capacity), band(band_cap);
    Device<unsigned> count_a(std::max(tl.tiles, n) + 1), totals(2), hard_cnt(1);
    box_start.upload(tl.box_start);
    tile_box.upload(tl.tile_box);
    tile_valid.upload(tl.tile_valid);
    slot_box.upload(tl.slot_box);
    exact.upload(tl.exact);
    single.upload(tl.single);
    pairs.upload(tl.pairs);
    check(cudaMemset(bad.data, 0, sizeof(int)), "memset");
    Grid grid{
        {tl.lattice.nb[0], tl.lattice.nb[1], tl.lattice.nb[2]}, box_start.data, tile_box.data};

    unsigned* host = nullptr;
    check(cudaMallocHost(&host, 4 * sizeof(unsigned)), "pinned");
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int threads = 256, warps = 8;
    const int tile_blocks = std::min((tl.tiles + warps - 1) / warps, sms * 6);
    const int pair_blocks = std::min((int(tl.pairs.size()) + warps - 1) / warps, sms * 6);
    Timer timer;

    double screened = 0;
    {
        const int* nb = tl.lattice.nb;
        for (int t = 0; t < tl.tiles; ++t) {
            const int b = tl.tile_box[t];
            const int bx = b % nb[0], by = (b / nb[0]) % nb[1], bz = b / (nb[0] * nb[1]);
            for (int z = std::max(0, bz - 1); z <= std::min(nb[2] - 1, bz + 1); ++z)
                for (int y = std::max(0, by - 1); y <= std::min(nb[1] - 1, by + 1); ++y)
                    for (int x = std::max(0, bx - 1); x <= std::min(nb[0] - 1, bx + 1); ++x) {
                        const int o = (z * nb[1] + y) * nb[0] + x;
                        screened += 16.0 * (tl.box_start[o + 1] - tl.box_start[o]);
                    }
        }
    }

    auto verdict = [&](const std::vector<int2>& got) {
        if (!verify)
            return std::string("unverified");
        const auto c = compare(keys_from(got, tl.original), truth);
        char buf[96];
        std::snprintf(buf, sizeof buf, "miss=%zu extra=%zu dup=%zu", c.missing, c.extra,
                      c.duplicates);
        return std::string(buf);
    };

    const float cutoff2 = float(cutoff * cutoff);

    auto prep_s8 = [&] {
        quantize_s8<<<(tl.slots + 255) / 256, 256>>>(exact.data, slot_box.data, tl.lattice, u8.data,
                                                     tl.slots, bad.data);
        frag_s8_a<<<(tl.tiles * 32 + 127) / 128, 128>>>(u8.data, s8_a.data, tl.tiles);
        frag_s8_b<<<(tl.clusters * 32 + 127) / 128, 128>>>(u8.data, s8_b.data, tl.clusters);
    };
    auto prep_f16 = [&] {
        quantize_f16<<<(tl.slots + 255) / 256, 256>>>(exact.data, slot_box.data, tl.lattice,
                                                      local_f16.data, tl.slots);
        frag_f16_a<<<(tl.tiles * 32 + 127) / 128, 128>>>(local_f16.data, f16_a.data, tl.tiles);
        frag_f16_b<<<(tl.clusters * 32 + 127) / 128, 128>>>(local_f16.data, f16_b.data,
                                                            tl.clusters);
    };
    const double prep_s8_ms = timer.best(prep_s8, reps);
    const double prep_f16_ms = timer.best(prep_f16, reps);

    std::printf("N=%d cutoff=%.2f scale=%.2f boxes=%dx%dx%d fill=%.3f tiles=%d pairs=%zu "
                "screened=%.1fM edges=%zu\n",
                n, cutoff, scale, tl.lattice.nb[0], tl.lattice.nb[1], tl.lattice.nb[2],
                double(n) / tl.slots, tl.tiles, tl.pairs.size(), screened * 1e-6, truth.size());
    std::printf("  prep_s8=%.3f ms  prep_f16=%.3f ms  f16_margin=%.4f\n", prep_s8_ms, prep_f16_ms,
                f16_margin);

    auto run_method = [&](const char* name, auto count_fn, auto fused_fn) {
        const double c_ms = timer.best(count_fn, reps);
        unsigned total = 0, band_n = 0, hard = 0;
        double ref_ms = 0;
        const double f_ms = timer.best([&] { fused_fn(total, band_n, hard, ref_ms); }, reps);
        auto got = edges.download(total);
        std::printf("  %-16s: count=%6.3f ms (%5.2f Tp/s)  fused=%6.3f ms (ref=%5.3f)  band=%7u  "
                    "hard=%5u  [%s]\n",
                    name, c_ms, screened / (c_ms * 1e-3) * 1e-12, f_ms, ref_ms, band_n, hard,
                    verdict(got).c_str());
    };

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    auto launch_refine = [&] {
        cudaEventRecord(ev0);
        refine_band<<<sms * 16, 128>>>(single.data, exact.data, band.data, totals.data,
                                       unsigned(band_cap), unsigned(capacity), band_bounds, cutoff,
                                       edges.data, hard_cnt.data);
        cudaEventRecord(ev1);
    };
    auto finish_exact = [&](unsigned& tot, unsigned& band_n, unsigned& hard, double& ref_ms) {
        cudaMemcpyAsync(host, totals.data, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost);
        cudaMemcpyAsync(host + 2, hard_cnt.data, sizeof(unsigned), cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(nullptr), "sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, ev0, ev1);
        ref_ms = ms;
        tot = host[0];
        band_n = host[1];
        hard = host[2];
    };

    run_method(
        "tc_s8_exact",
        [&] {
            search_s8<Mode::count><<<tile_blocks, threads>>>(
                grid, s8_a.data, s8_b.data, tile_valid.data, tl.tiles, s8_sc, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, 2 * sizeof(unsigned));
            cudaMemsetAsync(hard_cnt.data, 0, sizeof(unsigned));
            search_s8<Mode::fused><<<tile_blocks, threads>>>(
                grid, s8_a.data, s8_b.data, tile_valid.data, tl.tiles, s8_sc,
                {nullptr, edges.data, band.data, totals.data, unsigned(capacity),
                 unsigned(band_cap)});
            launch_refine();
            finish_exact(tot, bn, hard, rms);
        });

    run_method(
        "tc_s8_m32_ex",
        [&] {
            search_s8_m32<Mode::count>
                <<<pair_blocks, threads>>>(grid, pairs.data, int(tl.pairs.size()), s8_a.data,
                                           s8_b.data, tile_valid.data, s8_sc, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, 2 * sizeof(unsigned));
            cudaMemsetAsync(hard_cnt.data, 0, sizeof(unsigned));
            search_s8_m32<Mode::fused>
                <<<pair_blocks, threads>>>(grid, pairs.data, int(tl.pairs.size()), s8_a.data,
                                           s8_b.data, tile_valid.data, s8_sc,
                                           {nullptr, edges.data, band.data, totals.data,
                                            unsigned(capacity), unsigned(band_cap)});
            launch_refine();
            finish_exact(tot, bn, hard, rms);
        });

    run_method(
        "tc_f16_exact",
        [&] {
            search_f16<Mode::count, true><<<tile_blocks, threads>>>(grid, f16_a.data, f16_b.data,
                                                                    tile_valid.data, tl.tiles,
                                                                    f16_exact_sc, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, 2 * sizeof(unsigned));
            cudaMemsetAsync(hard_cnt.data, 0, sizeof(unsigned));
            search_f16<Mode::fused, true><<<tile_blocks, threads>>>(
                grid, f16_a.data, f16_b.data, tile_valid.data, tl.tiles, f16_exact_sc,
                {nullptr, edges.data, band.data, totals.data, unsigned(capacity),
                 unsigned(band_cap)});
            launch_refine();
            finish_exact(tot, bn, hard, rms);
        });

    run_method(
        "tc_f16_m32_ex",
        [&] {
            search_f16_m32<Mode::count, true><<<pair_blocks, threads>>>(
                grid, pairs.data, int(tl.pairs.size()), f16_a.data, f16_b.data, tile_valid.data,
                f16_exact_sc, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, 2 * sizeof(unsigned));
            cudaMemsetAsync(hard_cnt.data, 0, sizeof(unsigned));
            search_f16_m32<Mode::fused, true>
                <<<pair_blocks, threads>>>(grid, pairs.data, int(tl.pairs.size()), f16_a.data,
                                           f16_b.data, tile_valid.data, f16_exact_sc,
                                           {nullptr, edges.data, band.data, totals.data,
                                            unsigned(capacity), unsigned(band_cap)});
            launch_refine();
            finish_exact(tot, bn, hard, rms);
        });

    run_method(
        "tc_f16_approx",
        [&] {
            search_f16<Mode::count, false><<<tile_blocks, threads>>>(grid, f16_a.data, f16_b.data,
                                                                     tile_valid.data, tl.tiles,
                                                                     f16_approx_sc, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, 2 * sizeof(unsigned));
            search_f16<Mode::fused, false><<<tile_blocks, threads>>>(
                grid, f16_a.data, f16_b.data, tile_valid.data, tl.tiles, f16_approx_sc,
                {nullptr, edges.data, band.data, totals.data, unsigned(capacity),
                 unsigned(band_cap)});
            cudaMemcpyAsync(host, totals.data, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost);
            check(cudaStreamSynchronize(nullptr), "f16_approx");
            tot = host[0];
            bn = 0;
            hard = 0;
            rms = 0;
        });

    run_method(
        "fp32_tile",
        [&] {
            search_fp32_tile<Mode::count><<<tile_blocks, threads>>>(
                grid, single.data, tile_valid.data, tl.tiles, cutoff2, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, sizeof(unsigned));
            search_fp32_tile<Mode::fused><<<tile_blocks, threads>>>(
                grid, single.data, tile_valid.data, tl.tiles, cutoff2,
                {nullptr, edges.data, nullptr, totals.data, unsigned(capacity), 0});
            cudaMemcpyAsync(host, totals.data, sizeof(unsigned), cudaMemcpyDeviceToHost);
            check(cudaStreamSynchronize(nullptr), "fp32_tile");
            tot = host[0];
            bn = 0;
            hard = 0;
            rms = 0;
        });

    run_method(
        "fp32_m32",
        [&] {
            search_fp32_m32<Mode::count>
                <<<pair_blocks, threads>>>(grid, pairs.data, int(tl.pairs.size()), single.data,
                                           tile_valid.data, cutoff2, {count_a.data});
        },
        [&](unsigned& tot, unsigned& bn, unsigned& hard, double& rms) {
            cudaMemsetAsync(totals.data, 0, sizeof(unsigned));
            search_fp32_m32<Mode::fused><<<pair_blocks, threads>>>(
                grid, pairs.data, int(tl.pairs.size()), single.data, tile_valid.data, cutoff2,
                {nullptr, edges.data, nullptr, totals.data, unsigned(capacity), 0});
            cudaMemcpyAsync(host, totals.data, sizeof(unsigned), cudaMemcpyDeviceToHost);
            check(cudaStreamSynchronize(nullptr), "fp32_m32");
            tot = host[0];
            bn = 0;
            hard = 0;
            rms = 0;
        });
}
