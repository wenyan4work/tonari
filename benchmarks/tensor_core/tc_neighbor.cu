// Experimental tensor-core neighbor search compared with FP32 searches.
//
// Tiled searches use cubic boxes of side F >= cutoff, sorted atoms padded to
// 16 per box, 16-row source tiles and 8-column target clusters over the
// 27-box stencil. Every search builds its output with count, scan and fill.
//
// int8 IMMA screen: an atom in box b has lattice coordinates u in [-63,63]^3
// around the box centre, P = o + h*(124*(b+1/2) + u), h = F/124, and
// |x - P|_inf <= e. For a source u in box b and a target v in box b+d,
// Q = |v + 124 d - u|^2 is formed exactly by one mma.m16n8k32.s8 per 16x8 tile
// through the K-slot encoding in fragment_a/fragment_b, with C = |124 d|^2 - R.
// With eps = 2 sqrt(3) e, Q >= R = ceil(((rc+eps)/h)^2) proves |D| >= rc and
// Q < A = floor(((rc-eps)/h)^2) proves |D| < rc. The remaining band is
// resolved by the exact Tonari predicate, so the output is the exact strict
// cutoff list.
//
// K slots (A = source row, B = target column; patch = per box offset):
//   k 0- 3  A [ux uy uz ux]      B [-vx -vy -vz -vx]
//   k 4- 7  A [uy uz pu ru]      B [-vy -vz 127 1]
//   k 8-11  A [127 1 127 du]     B [pv rv dv 127]
//   k16-19  A patch [dx dy dz dx] B [vx vy vz vx]
//   k20-23  A patch [dy dz 0 0]  B [vy vz 0 0]
//   k24-27  A [ux uy uz ux]      B patch [-dx -dy -dz -dx]
//   k28-31  A [uy uz 0 0]        B patch [-dy -dz 0 0]
// |u|^2 = 127 pu + ru, and dummy rows/columns set du/dv = 127 so their Q
// exceeds every threshold.
#include <tonari/neighbor_list.hpp>

#include "exact.cuh"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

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

template<class T>
struct Device {
    T* data = nullptr;
    size_t count = 0;
    explicit Device(size_t n = 0) { resize(n); }
    void resize(size_t n) {
        if (data) cudaFree(data);
        data = nullptr;
        count = n;
        if (n) check(cudaMalloc(&data, n * sizeof(T)), "cudaMalloc");
    }
    void upload(const std::vector<T>& host) {
        check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> download(size_t n) const {
        std::vector<T> host(n);
        if (n) check(cudaMemcpy(host.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return host;
    }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&) = delete;
};

__device__ __forceinline__ uint32_t pack(int a, int b, int c, int d) {
    return (uint32_t(a) & 0xff) | ((uint32_t(b) & 0xff) << 8) | ((uint32_t(c) & 0xff) << 16) |
           ((uint32_t(d) & 0xff) << 24);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1, int c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c));
}

enum class Mode { count, fill, fused };

struct Grid {
    int nb[3];
    const int* box_start;  // padded slot start of each box, size boxes + 1
    const int* tile_box;   // box of each 16-slot source tile
};

// Certified FP32 distance bounds for the int8 band: accept below, reject at or above.
struct Band {
    float accept, reject;
};

// Per-tile counts in the count pass, exclusive offsets in the fill pass.
struct Output {
    unsigned* accepted;
    unsigned* ambiguous;
    int2* edges;
    int2* band;
    unsigned* totals;  // fused pass: edge and band counters
    unsigned capacity, band_capacity;
    // Fused tensor-core pass: certified FP32 band test, with undecided pairs
    // deferred to the exact predicate.
    const float4* single;
    Band bounds;
};

__device__ __forceinline__ unsigned warp_sum(unsigned v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(full, v, o);
    return v;
}

// Append up to four pairs per lane at a warp-uniform base; returns the new base.
__device__ __forceinline__ unsigned append(unsigned bits, const int (&s)[4], const int (&t)[4], int2* out,
                                           unsigned base) {
    const int lane = threadIdx.x & 31;
    const int n = __popc(bits);
    int inclusive = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(full, inclusive, o);
        if (lane >= o) inclusive += v;
    }
    unsigned position = base + inclusive - n;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (bits >> i & 1) out[position++] = make_int2(s[i], t[i]);
    return base + __shfl_sync(full, inclusive, 31);
}

// Each block owns a contiguous run of tiles so its warps share target boxes in L1.
struct Work {
    int begin, end, step;
};

__device__ __forceinline__ Work warp_tiles(int tiles) {
    const int chunk = (tiles + gridDim.x - 1) / gridDim.x;
    const int start = blockIdx.x * chunk;
    return {start + int(threadIdx.x >> 5), min(tiles, start + chunk), int(blockDim.x >> 5)};
}

template<class Visit>
__device__ __forceinline__ void stencil(const Grid& grid, int box, Visit&& visit) {
    const int bx = box % grid.nb[0], by = (box / grid.nb[0]) % grid.nb[1], bz = box / (grid.nb[0] * grid.nb[1]);
    for (int dz = -1; dz <= 1; ++dz) {
        const int z = bz + dz;
        if (z < 0 || z >= grid.nb[2]) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            const int y = by + dy;
            if (y < 0 || y >= grid.nb[1]) continue;
            const int row = (z * grid.nb[1] + y) * grid.nb[0];
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = bx + dx;
                if (x < 0 || x >= grid.nb[0]) continue;
                visit((dz + 1) * 9 + (dy + 1) * 3 + (dx + 1), row + x);
            }
        }
    }
}

// ---------------------------------------------------------------- fragments

struct Lattice {
    double origin[3];
    double h;
    int nb[3];
};

// Fine lattice: s = rint((x - P) / (h / fine)) in [-5, 5]^3 refines P by
// h / fine, giving Q_f = fine^2 Q + 2 fine W.w + |w|^2 with W = v + d - u and
// w = s_t - s_s in fine units.
constexpr int fine = 10;

__global__ void quantize(const Pos* positions, const int* slot_box, Lattice lat, char4* u, char4* f, int slots,
                         int* bad) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < slots; s += blockDim.x * gridDim.x) {
        const Pos p = positions[s];
        if (p.w != 0) {
            u[s] = make_char4(0, 0, 0, 1);
            f[s] = make_char4(0, 0, 0, 1);
            continue;
        }
        const int b = slot_box[s];
        const int bc[3] = {b % lat.nb[0], (b / lat.nb[0]) % lat.nb[1], b / (lat.nb[0] * lat.nb[1])};
        const double x[3] = {p.x, p.y, p.z};
        int q[3], r[3];
        for (int k = 0; k < 3; ++k) {
            const double t = (x[k] - lat.origin[k]) / lat.h - (bc[k] + 0.5) * span;
            const long long c = __double2ll_rn(t);
            const long long e = __double2ll_rn((t - double(c)) * fine);
            if (c < -63 || c > 63 || e < -fine / 2 || e > fine / 2) atomicExch(bad, 1);
            q[k] = int(max(-63LL, min(63LL, c)));
            r[k] = int(max(-fine / 2LL, min(fine / 2LL, e)));
        }
        u[s] = make_char4(q[0], q[1], q[2], 0);
        f[s] = make_char4(r[0], r[1], r[2], 0);
    }
}

__device__ __forceinline__ void digits(char4 q, int& p, int& r, int& dummy) {
    const int n = q.x * q.x + q.y * q.y + q.z * q.z;
    p = q.w ? 127 : n / 127;
    r = q.w ? 127 : n % 127;
    dummy = q.w ? 127 : 0;
}

// Signed T = 127 (p1 + p2) + r with every digit in [-127, 127].
__device__ __forceinline__ void signed_digits(int value, int& p1, int& p2, int& r) {
    const int p = value / 127;
    r = value - 127 * p;
    p1 = max(-127, min(127, p));
    p2 = p - p1;
}

// Second-MMA K slots (A = source row, B = target column):
//   k 0- 3  A [-F sx, -F sy, -F sz, T1]  B [vx vy vz 127]
//   k 4- 7  A [ux uy uz T2]              B [-F tx, -F ty, -F tz, 127]
//   k 8-11  A [-2sx -2sy -2sz Tr]        B [tx ty tz 1]
//   k12-15  A [127 127 1 0]              B [C1 C2 Cr 0]
//   k16-19  A patch [dx dy dz 0]         B [F tx, F ty, F tz, 0]
//   k24-27  A [-F sx, -F sy, -F sz, 0]   B patch [dx dy dz 0]
// with F = 2 fine, row T = F u.s + |s|^2 and column C = F v.t + |t|^2.

// Registers 2/3 of lanes with tig < 2 hold the patch and are set per box.
__global__ void fragment_a(const char4* u, const char4* f, uint4* a, int tiles) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= tiles) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t r[8];
    for (int half = 0; half < 2; ++half) {
        const char4 q = u[warp * 16 + g + 8 * half], s = f[warp * 16 + g + 8 * half];
        int p, rem, dummy;
        digits(q, p, rem, dummy);
        const int term = 2 * fine * (q.x * s.x + q.y * s.y + q.z * s.z) + s.x * s.x + s.y * s.y + s.z * s.z;
        int t1, t2, tr;
        signed_digits(term, t1, t2, tr);
        const int fx = -2 * fine * s.x, fy = -2 * fine * s.y, fz = -2 * fine * s.z;
        uint32_t low = 0, high = 0, low2 = 0, high2 = 0;
        switch (t) {
        case 0:
            low = pack(q.x, q.y, q.z, q.x);
            low2 = pack(fx, fy, fz, t1);
            break;
        case 1:
            low = pack(q.y, q.z, p, rem);
            low2 = pack(q.x, q.y, q.z, t2);
            break;
        case 2:
            low = pack(127, 1, 127, dummy);
            high = pack(q.x, q.y, q.z, q.x);
            low2 = pack(-2 * s.x, -2 * s.y, -2 * s.z, tr);
            high2 = pack(fx, fy, fz, 0);
            break;
        case 3:
            high = pack(q.y, q.z, 0, 0);
            low2 = pack(127, 127, 1, 0);
            break;
        }
        r[half] = low;
        r[2 + half] = high;
        r[4 + half] = low2;
        r[6 + half] = high2;
    }
    a[2 * (warp * 32 + lane)] = make_uint4(r[0], r[1], r[2], r[3]);
    a[2 * (warp * 32 + lane) + 1] = make_uint4(r[4], r[5], r[6], r[7]);
}

// Register 1 of lanes with tig >= 2 holds the patch and is set per box.
// The fine fragment keeps one word per lane: tig 0 rebuilds its low word from
// the coarse fragment, so register 1 is the stored word there.
__global__ void fragment_b(const char4* u, const char4* f, uint2* b, uint32_t* b2, int clusters) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= clusters) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const char4 q = u[warp * 8 + g], s = f[warp * 8 + g];
    int p, rem, dummy;
    digits(q, p, rem, dummy);
    const int term = 2 * fine * (q.x * s.x + q.y * s.y + q.z * s.z) + s.x * s.x + s.y * s.y + s.z * s.z;
    int c1, c2, cr;
    signed_digits(term, c1, c2, cr);
    const int fx = 2 * fine * s.x, fy = 2 * fine * s.y, fz = 2 * fine * s.z;
    uint32_t low = 0, high = 0, low2 = 0, high2 = 0;
    switch (t) {
    case 0:
        low = pack(-q.x, -q.y, -q.z, -q.x);
        high = pack(q.x, q.y, q.z, q.x);
        low2 = pack(q.x, q.y, q.z, 127);
        high2 = pack(fx, fy, fz, 0);
        break;
    case 1:
        low = pack(-q.y, -q.z, 127, 1);
        high = pack(q.y, q.z, 0, 0);
        low2 = pack(-fx, -fy, -fz, 127);
        break;
    case 2:
        low = pack(p, rem, dummy, 127);
        low2 = pack(s.x, s.y, s.z, 1);
        break;
    case 3:
        low2 = pack(c1, c2, cr, 0);
        break;
    }
    b[warp * 32 + lane] = make_uint2(low, high);
    b2[warp * 32 + lane] = t == 0 ? high2 : low2;
}

struct Thresholds {
    int reject;  // R
    int accept;  // A - R
};

__device__ __forceinline__ bool band_inside(const float4* single, const Pos* positions, int2 pair, Band bounds,
                                            double cutoff, unsigned* hard) {
    const float4 p = single[pair.x], q = single[pair.y];
    const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
    const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
    if (d2 < bounds.accept) return true;
    if (d2 >= bounds.reject) return false;
    atomicAdd(hard, 1u);
    const Pos s4 = positions[pair.x], t4 = positions[pair.y];
    const double s[3] = {s4.x, s4.y, s4.z}, t[3] = {t4.x, t4.y, t4.z};
    const double cell[9] = {};
    const int64_t shift[3] = {};
    Decision d = tonari::cuda_detail::filter(s, t, cell, shift, cutoff);
    if (d == Decision::ambiguous)
        d = tonari::cuda_detail::exact_inside(s, t, cell, shift, cutoff) ? Decision::accept : Decision::reject;
    return d == Decision::accept;
}

__global__ void refine(const float4* single, const Pos* positions, const int2* band, unsigned count, Band bounds,
                       double cutoff, uint8_t* inside, unsigned* hard) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x)
        inside[i] = band_inside(single, positions, band[i], bounds, cutoff, hard);
}

// Fused-pass refinement: reads the band size on the device and appends
// accepted pairs after the certified int8 accepts.
__global__ void refine_append(const float4* single, const Pos* positions, const int2* band, unsigned* totals,
                              unsigned band_capacity, unsigned capacity, Band bounds, double cutoff, int2* edges,
                              unsigned* hard) {
    const unsigned count = min(totals[1], band_capacity);
    const int lane = threadIdx.x & 31;
    const unsigned stride = blockDim.x * gridDim.x;
    for (unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) & ~31u; first < count; first += stride) {
        const unsigned i = first + lane;
        const int2 pair = i < count ? band[i] : make_int2(0, 0);
        const bool keep = i < count && band_inside(single, positions, pair, bounds, cutoff, hard);
        const unsigned vote = __ballot_sync(full, keep);
        unsigned base = 0;
        if (lane == 0 && vote) base = atomicAdd(totals, __popc(vote));
        base = __shfl_sync(full, base, 0);
        const unsigned position = base + __popc(vote & ((1u << lane) - 1));
        if (keep && position < capacity) edges[position] = pair;
    }
}

// --------------------------------------------------------- tiled searches

// Lanes 0..26 each own one stencil box. Items are (cluster << 5 | offset) and
// are staged per warp in shared memory so loads for several clusters overlap.
constexpr int item_capacity = 64;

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
        if (lane >= o) inclusive += v;
    }
    s.prefix = inclusive - s.count;
    s.total = __shfl_sync(full, inclusive, 31);
    return s;
}

// Calls run(m) for each staged chunk of m items; m is even because boxes hold
// an even number of clusters.
template<class Body>
__device__ __forceinline__ void for_items(const Stencil& s, int* items, Body&& body) {
    const int lane = threadIdx.x & 31;
    for (int base = 0; base < s.total; base += item_capacity) {
        const int lo = max(0, base - s.prefix), hi = min(s.count, base + item_capacity - s.prefix);
        for (int j = lo; j < hi; ++j) items[s.prefix + j - base] = (s.first + j) << 5 | lane;
        __syncwarp();
        body(min(item_capacity, s.total - base));
        __syncwarp();
    }
}

// Coarse and fine int8 thresholds: reject at or above 0, accept below the
// accept offset. The coarse accumulator holds Q - R; the fine one holds
// fine^2 Q + (second MMA) - R_f.
struct Screen {
    int coarse_reject, coarse_accept, fine_reject, fine_accept;
};

// Writes the replayed masks of one staged chunk: low nibble = accepted pairs,
// high nibble = pairs left to the exact predicate.
__device__ __forceinline__ void replay(const uint8_t (*masks)[32], const int* items, int m, int row0, int t,
                                       unsigned chunk, const Output& out) {
    const int lane = threadIdx.x & 31;
    unsigned edge_base = 0;
    if (lane == 0) edge_base = atomicAdd(out.totals, chunk);
    edge_base = __shfl_sync(full, edge_base, 0);
    if (edge_base + chunk > out.capacity) return;
    __syncwarp();
    const int sr[4] = {row0, row0, row0 + 8, row0 + 8};
    for (int i = 0; i < m; ++i) {
        const unsigned bits = masks[i][lane];
        if (!__any_sync(full, bits)) continue;
        const int col0 = (items[i] >> 5) * 8 + 2 * t;
        const int tr[4] = {col0, col0 + 1, col0, col0 + 1};
        edge_base = append(bits & 15, sr, tr, out.edges, edge_base);
        if (__any_sync(full, bits >> 4))
            for (int k = 0; k < 4; ++k)
                if (bits >> (4 + k) & 1) {
                    const unsigned at = atomicAdd(out.totals + 1, 1u);
                    if (at < out.band_capacity) out.band[at] = make_int2(sr[k], tr[k]);
                }
    }
}

// Tensor-core search. One coarse MMA decides most pairs exactly; only warps
// holding a coarse-band pair load the fine fragment and issue the second MMA,
// and the rare fine-band pairs take a certified FP32 test. Count mode writes
// per-tile accepted and undecided counts; fused mode writes the edge list.
template<Mode M>
__global__ void __launch_bounds__(256) search_tc(Grid grid, const uint4* frag_a, const uint2* frag_b,
                                                 const uint32_t* frag_b2, const uint8_t* tile_valid, int tiles,
                                                 Screen sc, Output out) {
    static_assert(M != Mode::fill);
    __shared__ uint32_t patch[27 * 4], patch2[27 * 4];
    __shared__ int constant[27];
    __shared__ int staged[8][item_capacity];
    __shared__ uint8_t masks[M == Mode::fused ? 8 : 1][M == Mode::fused ? item_capacity : 1][32];
    for (int i = threadIdx.x; i < 27; i += blockDim.x) {
        const int x = span * (i % 3 - 1), y = span * ((i / 3) % 3 - 1), z = span * (i / 9 - 1);
        patch[4 * i + 0] = pack(x, y, z, x);
        patch[4 * i + 1] = pack(y, z, 0, 0);
        patch[4 * i + 2] = pack(-x, -y, -z, -x);
        patch[4 * i + 3] = pack(-y, -z, 0, 0);
        patch2[4 * i + 0] = pack(x, y, z, 0);
        patch2[4 * i + 1] = 0;
        patch2[4 * i + 2] = pack(x, y, z, 0);
        patch2[4 * i + 3] = 0;
        constant[i] = x * x + y * y + z * z - sc.coarse_reject;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool low = t < 2;
    int* items = staged[warp];
    const Work work = warp_tiles(tiles);
    for (int tile = work.begin; tile < work.end; tile += work.step) {
        const uint4 a = frag_a[2 * (tile * 32 + lane)], a2 = frag_a[2 * (tile * 32 + lane) + 1];
        const int row0 = tile * 16 + g, row1 = row0 + 8;
        unsigned yes_count = 0, hard_count = 0;
        const Stencil s = gather(grid, grid.tile_box[tile]);
        for_items(s, items, [&](int m) {
            unsigned chunk = 0;
            auto handle = [&](int i, int item, uint32_t p, uint32_t w, uint2 b, const int (&d)[4]) {
                const int off = item & 31;
                unsigned keep = unsigned(d[0]) >> 31 | (unsigned(d[1]) >> 31) << 1 | (unsigned(d[2]) >> 31) << 2 |
                                (unsigned(d[3]) >> 31) << 3;
                const int col0 = (item >> 5) * 8 + 2 * t;
                if (off == 13)
                    keep &= ~(unsigned(row0 == col0) | unsigned(row0 == col0 + 1) << 1 |
                              unsigned(row1 == col0) << 2 | unsigned(row1 == col0 + 1) << 3);
                unsigned in = keep & (unsigned(d[0] < sc.coarse_accept) | unsigned(d[1] < sc.coarse_accept) << 1 |
                                      unsigned(d[2] < sc.coarse_accept) << 2 |
                                      unsigned(d[3] < sc.coarse_accept) << 3);
                unsigned band = keep ^ in, hard = 0;
                if (__any_sync(full, band)) {
                    const uint32_t q = patch2[4 * off + t];
                    const uint32_t b2x = t == 0 ? (b.y & 0x00ffffffu) | 0x7f000000u : w;
                    const uint32_t b2y = t == 0 ? w : t == 1 ? 0u : q;
                    int e[4];
                    mma_s8(e, a2.x, a2.y, low ? q : a2.z, low ? q : a2.w, b2x, b2y, -sc.fine_reject);
                    unsigned fine_band = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        // fine^2 Q - R_f with Q = d + R; exact in int32.
                        const int f = fine * fine * (d[k] + sc.coarse_reject) + e[k];
                        if (!(band >> k & 1) || f >= 0) continue;
                        if (f < sc.fine_accept) in |= 1u << k;
                        else fine_band |= 1u << k;
                    }
                    if (__any_sync(full, fine_band)) {
                        const float4 p0 = out.single[row0], p1 = out.single[row1];
                        const float4 q0 = out.single[col0], q1 = out.single[col0 + 1];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (!(fine_band >> k & 1)) continue;
                            const float4 ps = k < 2 ? p0 : p1, qt = k & 1 ? q1 : q0;
                            const float ex = qt.x - ps.x, ey = qt.y - ps.y, ez = qt.z - ps.z;
                            const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
                            if (d2 < out.bounds.accept) in |= 1u << k;
                            else if (d2 < out.bounds.reject) hard |= 1u << k;
                        }
                    }
                }
                if constexpr (M == Mode::count) {
                    yes_count += __popc(in);
                    hard_count += __popc(hard);
                } else {
                    chunk += __popc(in);
                    masks[warp][i][lane] = uint8_t(in | hard << 4);
                }
                (void)p;
            };
            auto screen = [&](int item, uint2 b, int (&d)[4]) {
                const int off = item & 31;
                const uint32_t p = patch[4 * off + t];
                mma_s8(d, a.x, a.y, low ? p : a.z, low ? p : a.w, b.x, low ? b.y : p, constant[off]);
                return p;
            };
            for (int i = 0; i < m; i += 4) {
                // The last pair of a chunk may be absent; its loads are clamped and its results skipped.
                const bool four = i + 2 < m;
                const int i0 = items[i], i1 = items[i + 1];
                const int i2 = items[four ? i + 2 : i], i3 = items[four ? i + 3 : i + 1];
                const uint2 b0 = frag_b[(i0 >> 5) * 32 + lane], b1 = frag_b[(i1 >> 5) * 32 + lane];
                const uint2 b2 = frag_b[(i2 >> 5) * 32 + lane], b3 = frag_b[(i3 >> 5) * 32 + lane];
                const uint32_t w0 = frag_b2[(i0 >> 5) * 32 + lane], w1 = frag_b2[(i1 >> 5) * 32 + lane];
                const uint32_t w2 = frag_b2[(i2 >> 5) * 32 + lane], w3 = frag_b2[(i3 >> 5) * 32 + lane];
                int d0[4], d1[4], d2[4], d3[4];
                const uint32_t p0 = screen(i0, b0, d0), p1 = screen(i1, b1, d1);
                const uint32_t p2 = screen(i2, b2, d2), p3 = screen(i3, b3, d3);
                handle(i, i0, p0, w0, b0, d0);
                handle(i + 1, i1, p1, w1, b1, d1);
                if (four) {
                    handle(i + 2, i2, p2, w2, b2, d2);
                    handle(i + 3, i3, p3, w3, b3, d3);
                }
            }
            if constexpr (M == Mode::fused) replay(masks[warp], items, m, row0, t, warp_sum(chunk), out);
        });
        if constexpr (M == Mode::count) {
            yes_count = warp_sum(yes_count);
            hard_count = warp_sum(hard_count);
            if (lane == 0) {
                out.accepted[tile] = yes_count;
                out.ambiguous[tile] = hard_count;
            }
        }
    }
}

// FP32 search on the same tiles, items, work order and output passes.
template<Mode M>
__global__ void __launch_bounds__(256) search_fp32_tile(Grid grid, const float4* positions,
                                                        const uint8_t* tile_valid, int tiles, float cutoff2,
                                                        Output out) {
    static_assert(M != Mode::fill);
    __shared__ int staged[8][item_capacity];
    __shared__ uint8_t masks[M == Mode::fused ? 8 : 1][M == Mode::fused ? item_capacity : 1][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane & 15, half = lane >> 4;
    int* items = staged[warp];
    const Work work = warp_tiles(tiles);
    for (int tile = work.begin; tile < work.end; tile += work.step) {
        const int source = tile * 16 + row;
        const float4 p = positions[source];
        unsigned found = 0;
        const Stencil s = gather(grid, grid.tile_box[tile]);
        for_items(s, items, [&](int m) {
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
                        if constexpr (M == Mode::count) keep[k] += d2 < cutoff2;
                        else keep[k] |= unsigned(d2 < cutoff2 && target != source) << j;
                    }
                }
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if constexpr (M == Mode::count) {
                        found += keep[k];
                    } else {
                        chunk += __popc(keep[k]);
                        masks[warp][i + k][lane] = uint8_t(keep[k]);
                    }
                }
            }
            if constexpr (M == Mode::fused) {
                chunk = warp_sum(chunk);
                unsigned edge_base = 0;
                if (lane == 0) edge_base = atomicAdd(out.totals, chunk);
                edge_base = __shfl_sync(full, edge_base, 0);
                if (edge_base + chunk > out.capacity) return;
                __syncwarp();
                const int sr[4] = {source, source, source, source};
                for (int i = 0; i < m; ++i) {
                    const unsigned bits = masks[warp][i][lane];
                    if (!__any_sync(full, bits)) continue;
                    const int c = (items[i] >> 5) * 8 + half * 4;
                    const int tr[4] = {c, c + 1, c + 2, c + 3};
                    edge_base = append(bits, sr, tr, out.edges, edge_base);
                }
            }
        });
        if constexpr (M == Mode::count) {
            found = warp_sum(found);
            if (lane == 0) out.accepted[tile] = found - tile_valid[tile];
        }
    }
}

// Conventional FP32 cell list: one thread per atom over cell-sorted atoms.
template<Mode M>
__global__ void __launch_bounds__(128) search_fp32_cell(const float4* positions, const int* cell_start, int3 nc,
                                                        float inverse, float3 origin, int reach, int atoms,
                                                        float cutoff2, unsigned* counts, int2* edges) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < atoms; i += blockDim.x * gridDim.x) {
        const float4 p = positions[i];
        const int cx = min(nc.x - 1, max(0, int((p.x - origin.x) * inverse)));
        const int cy = min(nc.y - 1, max(0, int((p.y - origin.y) * inverse)));
        const int cz = min(nc.z - 1, max(0, int((p.z - origin.z) * inverse)));
        unsigned position = M == Mode::fill ? counts[i] : 0;
        for (int z = max(0, cz - reach); z <= min(nc.z - 1, cz + reach); ++z)
            for (int y = max(0, cy - reach); y <= min(nc.y - 1, cy + reach); ++y) {
                const int row = (z * nc.y + y) * nc.x;
                const int first = cell_start[row + max(0, cx - reach)];
                const int last = cell_start[row + min(nc.x - 1, cx + reach) + 1];
                for (int j = first; j < last; ++j) {
                    const float4 q = positions[j];
                    const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
                    if (fmaf(ez, ez, fmaf(ey, ey, ex * ex)) < cutoff2 && j != i) {
                        if constexpr (M == Mode::fill) edges[position] = make_int2(i, j);
                        ++position;
                    }
                }
            }
        if constexpr (M == Mode::count) counts[i] = position;
    }
}

// -------------------------------------------------------------- self test

__global__ void mma_probe(const int8_t* a, const int8_t* b, int* d) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    auto word = [](const int8_t* p) { return pack(p[0], p[1], p[2], p[3]); };
    const uint32_t a0 = word(a + g * 32 + 4 * t), a1 = word(a + (g + 8) * 32 + 4 * t);
    const uint32_t a2 = word(a + g * 32 + 16 + 4 * t), a3 = word(a + (g + 8) * 32 + 16 + 4 * t);
    int8_t bc[8];
    for (int i = 0; i < 4; ++i) {
        bc[i] = b[(4 * t + i) * 8 + g];
        bc[4 + i] = b[(16 + 4 * t + i) * 8 + g];
    }
    int r[4];
    mma_s8(r, a0, a1, a2, a3, word(bc), word(bc + 4), 7);
    d[g * 8 + 2 * t] = r[0];
    d[g * 8 + 2 * t + 1] = r[1];
    d[(g + 8) * 8 + 2 * t] = r[2];
    d[(g + 8) * 8 + 2 * t + 1] = r[3];
}

bool self_test() {
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::vector<int8_t> a(16 * 32), b(32 * 8);
    for (auto& x : a) x = int8_t(dist(rng));
    for (auto& x : b) x = int8_t(dist(rng));
    Device<int8_t> da(a.size()), db(b.size());
    Device<int> dd(128);
    da.upload(a);
    db.upload(b);
    mma_probe<<<1, 32>>>(da.data, db.data, dd.data);
    auto d = dd.download(128);
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 8; ++j) {
            int sum = 7;
            for (int k = 0; k < 32; ++k) sum += a[i * 32 + k] * b[k * 8 + j];
            if (sum != d[i * 8 + j]) return false;
        }
    return true;
}

// ------------------------------------------------------------------ host

struct Timer {
    cudaEvent_t start, stop;
    Timer() { cudaEventCreate(&start); cudaEventCreate(&stop); }
    template<class F>
    double best(F&& f, int reps) {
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
        check(cudaGetLastError(), "timed kernels");
        return best_ms;
    }
};

using Keys = std::vector<std::pair<int, int>>;

Keys keys_from(const std::vector<int2>& edges, const std::vector<int>& original) {
    Keys keys;
    keys.reserve(edges.size());
    for (const int2& e : edges) keys.emplace_back(original[e.x], original[e.y]);
    std::sort(keys.begin(), keys.end());
    return keys;
}

struct Comparison {
    size_t missing = 0, extra = 0, duplicates = 0;
};

Comparison compare(const Keys& got, const Keys& truth) {
    Comparison c;
    for (size_t i = 1; i < got.size(); ++i) c.duplicates += got[i] == got[i - 1];
    size_t i = 0, j = 0;
    while (i < got.size() || j < truth.size()) {
        if (j == truth.size() || (i < got.size() && got[i] < truth[j])) { ++c.extra; ++i; }
        else if (i == got.size() || truth[j] < got[i]) { ++c.missing; ++j; }
        else { ++i; ++j; }
    }
    return c;
}

struct Tiles {
    Lattice lattice{};
    std::vector<int> box_start, tile_box, slot_box, original;
    std::vector<uint8_t> tile_valid;
    std::vector<Pos> exact;
    std::vector<float4> single;
    int slots = 0, tiles = 0, clusters = 0;
};

Tiles build_tiles(const std::vector<double>& pos, double box) {
    const int n = int(pos.size() / 3);
    Tiles tl;
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) { lo[k] = 1e300; hi[k] = -1e300; }
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], pos[3 * i + k]);
            hi[k] = std::max(hi[k], pos[3 * i + k]);
        }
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
            c[k] = std::min(nb[k] - 1, std::max(0, int(std::floor((pos[3 * i + k] - lo[k]) / box))));
        owner[i] = (c[2] * nb[1] + c[1]) * nb[0] + c[0];
        ++count[owner[i]];
    }
    tl.box_start.assign(boxes + 1, 0);
    for (int b = 0; b < boxes; ++b) tl.box_start[b + 1] = tl.box_start[b] + (count[b] + 15) / 16 * 16;
    tl.slots = tl.box_start[boxes];
    tl.tiles = tl.slots / 16;
    tl.clusters = tl.slots / 8;
    tl.original.assign(tl.slots, -1);
    tl.slot_box.resize(tl.slots);
    tl.exact.assign(tl.slots, Pos{0, 0, 0, 1});
    tl.tile_box.resize(tl.tiles);
    for (int b = 0; b < boxes; ++b) {
        for (int s = tl.box_start[b]; s < tl.box_start[b + 1]; ++s) tl.slot_box[s] = b;
        for (int s = tl.box_start[b]; s < tl.box_start[b + 1]; s += 16) tl.tile_box[s / 16] = b;
    }
    std::vector<int> fill(tl.box_start.begin(), tl.box_start.end() - 1);
    for (int i = 0; i < n; ++i) {
        const int s = fill[owner[i]]++;
        tl.original[s] = i;
        tl.exact[s] = Pos{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], 0};
    }
    tl.tile_valid.assign(tl.tiles, 0);
    for (int s = 0; s < tl.slots; ++s) tl.tile_valid[s / 16] += tl.original[s] >= 0;
    tl.single.resize(tl.slots);
    const float nan = __builtin_nanf("");
    for (int s = 0; s < tl.slots; ++s)
        tl.single[s] = tl.original[s] < 0
            ? make_float4(nan, nan, nan, 0)
            : make_float4(float(tl.exact[s].x), float(tl.exact[s].y), float(tl.exact[s].z), 0);
    return tl;
}

// Integer thresholds for one lattice step: R = ceil(((rc + eps)/h)^2) and
// A = floor(((rc - eps)/h)^2), each with an outward integer margin.
std::pair<int, int> bounds(long double h, long double e, double cutoff) {
    const long double eps = 2 * std::sqrt(3.0L) * e * (1 + 1e-12L);
    const long double outer = (cutoff + eps) / h, inner = (cutoff - eps) / h;
    const int reject = int(std::ceil(outer * outer * (1 + 1e-15L))) + 1;
    const int accept = inner > 0 ? std::max(0, int(std::floor(inner * inner * (1 - 1e-15L))) - 1) : 0;
    return {reject, accept};
}

// Coarse step h: e covers nearest rounding plus the FP64 error of
// t = (x - o)/h - 124 (b + 1/2). Fine step h/fine: e also covers the FP64
// error of fine * (t - u).
Screen thresholds(const Tiles& tl, double cutoff, double extent) {
    const long double h = tl.lattice.h;
    const long double tmax = extent / h + 4 * span;
    const auto [coarse_reject, coarse_accept] = bounds(h, h * (0.5L + tmax * 0x1p-52L + 0x1p-40L), cutoff);
    const long double hf = h / fine;
    const auto [fine_reject, fine_accept] =
        bounds(hf, hf * (0.5L + fine * (tmax * 0x1p-51L + 0x1p-40L)), cutoff);
    return {coarse_reject, coarse_accept - coarse_reject, fine_reject, fine_accept - fine_reject};
}

Keys reference(const std::vector<double>& pos, double cutoff, const std::string& cache, double& cpu_ms) {
    Keys truth;
    std::ifstream in(cache, std::ios::binary);
    if (in) {
        size_t n = 0;
        in.read(reinterpret_cast<char*>(&n), sizeof n);
        truth.resize(n);
        in.read(reinterpret_cast<char*>(truth.data()), std::streamsize(n * sizeof(truth[0])));
        cpu_ms = -1;
        return truth;
    }
    const int64_t atoms = int64_t(pos.size() / 3);
    std::vector<int64_t> offsets{0, atoms};
    std::array<double, 9> cell{};
    std::array<uint8_t, 3> pbc{};
    tonari::SearchOptions options{.cutoff = cutoff};
    options.budget.edges = int64_t(1) << 31;
    options.budget.nodes = int64_t(1) << 31;
    const auto t0 = std::chrono::steady_clock::now();
    const auto list = tonari::neighbor_list(tonari::BatchView<double>{pos, offsets, cell, pbc}, options,
                                            tonari::CpuExecution{16});
    cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    truth.reserve(list.edges.size());
    for (const auto& e : list.edges) truth.emplace_back(int(e.source), int(e.target));
    std::sort(truth.begin(), truth.end());
    std::ofstream outf(cache, std::ios::binary);
    const size_t n = truth.size();
    outf.write(reinterpret_cast<const char*>(&n), sizeof n);
    outf.write(reinterpret_cast<const char*>(truth.data()), std::streamsize(n * sizeof(truth[0])));
    return truth;
}

// Exclusive scan of per-item counts plus the grand total, synchronizing the host.
struct Scanner {
    Device<std::byte> workspace;
    unsigned* host = nullptr;
    explicit Scanner(size_t items) {
        size_t bytes = 0, select = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, (unsigned*)nullptr, (unsigned*)nullptr, int(items));
        cub::DeviceSelect::Flagged(nullptr, select, (int2*)nullptr, (uint8_t*)nullptr, (int2*)nullptr,
                                   (unsigned*)nullptr, int(items * 64));
        workspace.resize(std::max(bytes, select) + 256);
        check(cudaMallocHost(&host, 4 * sizeof(unsigned)), "pinned");
    }
    void scan(const unsigned* counts, unsigned* offsets, int items) {
        size_t bytes = workspace.count;
        check(cub::DeviceScan::ExclusiveSum(workspace.data, bytes, counts, offsets, items), "scan");
    }
};

}  // namespace

int main(int argc, char** argv) {
    int n = 65536, reps = 10, warps = 8, blocks_per_sm = 6;
    double density = 128.0 / 216.0, cutoff = 3.0, scale = 1.0;
    bool verify = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--n") n = std::atoi(argv[++i]);
        else if (arg == "--density") density = std::atof(argv[++i]);
        else if (arg == "--cutoff") cutoff = std::atof(argv[++i]);
        else if (arg == "--box-scale") scale = std::atof(argv[++i]);
        else if (arg == "--reps") reps = std::atoi(argv[++i]);
        else if (arg == "--warps") warps = std::atoi(argv[++i]);
        else if (arg == "--blocks-per-sm") blocks_per_sm = std::atoi(argv[++i]);
        else if (arg == "--no-verify") verify = false;
    }
    if (!self_test()) {
        std::printf("{\"error\": \"mma fragment self-test failed\"}\n");
        return 1;
    }
    const double side = std::cbrt(n / density);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> uniform(0, side);
    std::vector<double> pos(3 * size_t(n));
    for (auto& x : pos) x = uniform(rng);

    Keys truth;
    double cpu_ms = 0;
    if (verify) {
        char name[256];
        std::snprintf(name, sizeof name, ".artifacts/tc/truth_n%d_c%.4f_d%.6f.bin", n, cutoff, density);
        truth = reference(pos, cutoff, name, cpu_ms);
    }

    // The small factor keeps every pair inside the cutoff within adjacent boxes
    // despite rounding in box assignment.
    const double box = cutoff * scale * (1 + 1e-9);
    Tiles tl = build_tiles(pos, box);
    const Screen th = thresholds(tl, cutoff, side);
    // FP32 band bounds. Rounded positions err by at most 2^-24 X per
    // coordinate; band pairs have |D_k| <= 1.1 rc; the FMA chain adds a
    // relative error below 4u.
    Band band_bounds{};
    {
        long double x_max = 0;
        for (double v : pos) x_max = std::max<long double>(x_max, std::fabs(v));
        const long double u = 0x1p-24L;
        const long double eta = std::sqrt(3.0L) * (2.0001L * u * x_max + u * 1.1L * cutoff);
        const long double lo = (cutoff - eta) * (cutoff - eta) / (1 + 4 * u) * (1 - 1e-6L);
        const long double hi = (cutoff + eta) * (cutoff + eta) / (1 - 4 * u) * (1 + 1e-6L);
        band_bounds = {std::nextafter(float(lo), 0.0f), std::nextafter(float(hi), 1e30f)};
    }
    const size_t expected = verify ? truth.size() : size_t(n * 4.19 * density * std::pow(cutoff, 3));
    const size_t capacity = expected + expected / 4 + (1u << 20);

    Device<int> box_start(tl.box_start.size()), tile_box(tl.tiles), slot_box(tl.slots), bad(1);
    Device<uint8_t> tile_valid(tl.tiles);
    Device<unsigned> hard(1);
    Device<Pos> exact(tl.slots);
    Device<float4> single(tl.slots);
    Device<char4> u(tl.slots), f(tl.slots);
    Device<uint4> frag_a(size_t(tl.tiles) * 64);
    Device<uint2> frag_b(size_t(tl.clusters) * 32);
    Device<uint32_t> frag_b2(size_t(tl.clusters) * 32);
    Device<int2> edges(capacity), band(capacity / 2);
    Device<uint8_t> inside(capacity / 2);
    const int items = std::max(tl.tiles, n) + 1;
    Device<unsigned> count_a(items), count_b(items), offset_a(items), offset_b(items), selected(1);
    box_start.upload(tl.box_start);
    tile_box.upload(tl.tile_box);
    tile_valid.upload(tl.tile_valid);
    slot_box.upload(tl.slot_box);
    exact.upload(tl.exact);
    single.upload(tl.single);
    check(cudaMemset(bad.data, 0, sizeof(int)), "memset");
    Grid grid{{tl.lattice.nb[0], tl.lattice.nb[1], tl.lattice.nb[2]}, box_start.data, tile_box.data};
    Scanner scanner(items);
    unsigned* host = scanner.host;

    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    warps = std::min(warps, 8);
    const int threads = 32 * warps;

    const int tile_blocks = std::min((tl.tiles + warps - 1) / warps, sms * blocks_per_sm);
    Timer timer;
    auto totals = [&](int m) {
        cudaMemcpyAsync(host, offset_a.data + m - 1, sizeof(unsigned), cudaMemcpyDeviceToHost);
        cudaMemcpyAsync(host + 1, count_a.data + m - 1, sizeof(unsigned), cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(nullptr), "totals");
        return host[0] + host[1];
    };

    auto prepare_tc = [&] {
        quantize<<<(tl.slots + 255) / 256, 256>>>(exact.data, slot_box.data, tl.lattice, u.data, f.data, tl.slots,
                                                  bad.data);
        fragment_a<<<(tl.tiles * 32 + 127) / 128, 128>>>(u.data, f.data, frag_a.data, tl.tiles);
        fragment_b<<<(tl.clusters * 32 + 127) / 128, 128>>>(u.data, f.data, frag_b.data, frag_b2.data, tl.clusters);
    };
    auto count_tc = [&] {
        search_tc<Mode::count><<<tile_blocks, threads>>>(grid, frag_a.data, frag_b.data, frag_b2.data,
                                                         tile_valid.data, tl.tiles, th,
            {count_a.data, count_b.data, nullptr, nullptr, nullptr, 0, 0, single.data, band_bounds});
    };
    Device<unsigned> fused_totals(2);
    unsigned tc_total = 0, tc_hard = 0;
    auto run_tc = [&] {
        cudaMemsetAsync(fused_totals.data, 0, 2 * sizeof(unsigned));
        cudaMemsetAsync(hard.data, 0, sizeof(unsigned));
        search_tc<Mode::fused><<<tile_blocks, threads>>>(
            grid, frag_a.data, frag_b.data, frag_b2.data, tile_valid.data, tl.tiles, th,
            {nullptr, nullptr, edges.data, band.data, fused_totals.data, unsigned(capacity), unsigned(capacity / 2),
             single.data, band_bounds});
        // Pairs undecided by the FP32 band test are resolved exactly and appended.
        refine_append<<<sms * 4, 128>>>(single.data, exact.data, band.data, fused_totals.data, unsigned(capacity / 2),
                                        unsigned(capacity), Band{-1.0f, __builtin_inff()}, cutoff, edges.data,
                                        hard.data);
        cudaMemcpyAsync(host, fused_totals.data, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(nullptr), "fused tc");
        tc_total = host[0];
        tc_hard = host[1];
    };

    const float cutoff2 = float(cutoff * cutoff);
    unsigned tile_total = 0;
    auto count_tile = [&] {
        search_fp32_tile<Mode::count><<<tile_blocks, threads>>>(grid, single.data, tile_valid.data, tl.tiles,
                                                                cutoff2, {count_a.data});
    };
    auto run_tile = [&] {
        cudaMemsetAsync(fused_totals.data, 0, sizeof(unsigned));
        search_fp32_tile<Mode::fused><<<tile_blocks, threads>>>(
            grid, single.data, tile_valid.data, tl.tiles, cutoff2,
            {nullptr, nullptr, edges.data, nullptr, fused_totals.data, unsigned(capacity), 0});
        cudaMemcpyAsync(host, fused_totals.data, sizeof(unsigned), cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(nullptr), "fused tile");
        tile_total = host[0];
    };

    std::printf("{\"n\": %d, \"density\": %.6f, \"cutoff\": %.4f, \"box_scale\": %.3f, \"boxes\": [%d, %d, %d], "
                "\"slots\": %d, \"fill\": %.3f, \"coarse\": [%d, %d], \"fine\": [%d, %d], \"warps\": %d, "
                "\"blocks\": %d, \"cpu16_ms\": %.1f, \"edges\": %zu,\n",
                n, density, cutoff, scale, tl.lattice.nb[0], tl.lattice.nb[1], tl.lattice.nb[2], tl.slots,
                double(n) / tl.slots, th.coarse_reject, th.coarse_accept + th.coarse_reject, th.fine_reject,
                th.fine_accept + th.fine_reject, warps, tile_blocks, cpu_ms, truth.size());

    const double prep_ms = timer.best(prepare_tc, reps);
    int bad_host = 0;
    check(cudaMemcpy(&bad_host, bad.data, sizeof(int), cudaMemcpyDeviceToHost), "bad");
    if (bad_host) {
        std::printf("\"error\": \"lattice coordinate outside its range\"}\n");
        return 1;
    }
    // Screened pairs: every tile against every cluster of its 27-box stencil.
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
    auto verdict = [&](const std::vector<int2>& got, const std::vector<int>& original) {
        if (!verify) return std::string("\"not verified\"");
        const auto c = compare(keys_from(got, original), truth);
        char buffer[160];
        std::snprintf(buffer, sizeof buffer, "{\"missing\": %zu, \"extra\": %zu, \"duplicates\": %zu}", c.missing,
                      c.extra, c.duplicates);
        return std::string(buffer);
    };
    // Count-pass totals: accepted + ambiguous per tile, minus self pairs.
    auto count_total = [&](bool two) {
        auto a = count_a.download(tl.tiles);
        size_t sum = 0;
        for (unsigned v : a) sum += v;
        if (two) for (unsigned v : count_b.download(tl.tiles)) sum += v;
        return sum;
    };

    std::printf("  \"screened_pairs\": %.0f,\n", screened);
    const double tc_count_ms = timer.best(count_tc, reps);
    const size_t tc_survivors = count_total(true);
    const double tc_ms = timer.best(run_tc, reps);
    std::printf("  \"tc_exact\": {\"prepare_ms\": %.4f, \"count_ms\": %.4f, \"count_survivors\": %zu, "
                "\"total_ms\": %.4f, \"edges\": %u, \"fp64_band\": %u, \"screen_pairs_per_s\": %.3e, "
                "\"check\": %s},\n",
                prep_ms, tc_count_ms, tc_survivors, tc_ms, tc_total, tc_hard, screened / (tc_count_ms * 1e-3),
                verdict(edges.download(tc_total), tl.original).c_str());

    const double tile_count_ms = timer.best(count_tile, reps);
    const size_t tile_counted = count_total(false);
    const double tile_ms = timer.best(run_tile, reps);
    std::printf("  \"fp32_tile\": {\"count_ms\": %.4f, \"count_edges\": %zu, \"total_ms\": %.4f, \"edges\": %u, "
                "\"screen_pairs_per_s\": %.3e, \"check\": %s},\n",
                tile_count_ms, tile_counted, tile_ms, tile_total, screened / (tile_count_ms * 1e-3),
                verdict(edges.download(tile_total), tl.original).c_str());

    // Conventional FP32 cell lists with cells of cutoff/k.
    for (int k = 1; k <= 2; ++k) {
        const double width = cutoff / k * (1 + 1e-6);
        int nc[3];
        const double* lo = tl.lattice.origin;
        for (int a = 0; a < 3; ++a) nc[a] = std::max(1, int(std::floor(side / width)) + 1);
        const int cells = nc[0] * nc[1] * nc[2];
        std::vector<int> cell_of(n), start(cells + 1, 0), order(n);
        std::vector<float4> fpos(n);
        const float inv = float(1.0 / width);
        for (int i = 0; i < n; ++i) {
            const float pv[3] = {float(pos[3 * i]), float(pos[3 * i + 1]), float(pos[3 * i + 2])};
            int c[3];
            for (int a = 0; a < 3; ++a) c[a] = std::min(nc[a] - 1, std::max(0, int((pv[a] - float(lo[a])) * inv)));
            cell_of[i] = (c[2] * nc[1] + c[1]) * nc[0] + c[0];
            ++start[cell_of[i] + 1];
        }
        for (int c = 0; c < cells; ++c) start[c + 1] += start[c];
        std::vector<int> cursor(start.begin(), start.end() - 1);
        for (int i = 0; i < n; ++i) {
            const int s = cursor[cell_of[i]]++;
            order[s] = i;
            fpos[s] = make_float4(float(pos[3 * i]), float(pos[3 * i + 1]), float(pos[3 * i + 2]), 0);
        }
        Device<float4> dpos(n);
        Device<int> dstart(cells + 1);
        dpos.upload(fpos);
        dstart.upload(start);
        const int blocks = std::min((n + 127) / 128, sms * 32);
        const int3 ncell = make_int3(nc[0], nc[1], nc[2]);
        const float3 origin = make_float3(float(lo[0]), float(lo[1]), float(lo[2]));
        unsigned cell_total = 0;
        auto run_cell = [&] {
            search_fp32_cell<Mode::count><<<blocks, 128>>>(dpos.data, dstart.data, ncell, inv, origin, k, n, cutoff2,
                                                           count_a.data, nullptr);
            scanner.scan(count_a.data, offset_a.data, n);
            cell_total = totals(n);
            if (cell_total > capacity) std::exit(1);
            search_fp32_cell<Mode::fill><<<blocks, 128>>>(dpos.data, dstart.data, ncell, inv, origin, k, n, cutoff2,
                                                          offset_a.data, edges.data);
            check(cudaStreamSynchronize(nullptr), "cell fill");
        };
        auto count_cell = [&] {
            search_fp32_cell<Mode::count><<<blocks, 128>>>(dpos.data, dstart.data, ncell, inv, origin, k, n, cutoff2,
                                                           count_a.data, nullptr);
        };
        const double cell_count_ms = timer.best(count_cell, reps);
        const double cell_ms = timer.best(run_cell, reps);
        std::printf("  \"fp32_cell_%d\": {\"count_ms\": %.4f, \"total_ms\": %.4f, \"edges\": %u, \"check\": %s}%s\n", k,
                    cell_count_ms, cell_ms, cell_total, verdict(edges.download(cell_total), order).c_str(),
                    k == 2 ? "" : ",");
    }
    std::printf("}\n");
}
