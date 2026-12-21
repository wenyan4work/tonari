#pragma once

// Exact-integer INT8 Tensor Core (PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// Euclidean distance screening primitives for sm_80+ GPUs.
//
// Each atom's quantized signed 8-bit coordinates q in [-127, +127]^3 are packed
// into 16 bytes (uint4) occupying k = 0..15 of m16n8k32 (k = 16..31 are zero):
//   A = [-sx,-sy,-sz, -sx,-sy,-sz, sv0,sv1,sv2,sv3,sv4, 127,127,127,127,1]
//   B = [ tx, ty, tz,  tx, ty, tz, 127,127,127,127,1,  tv0,tv1,tv2,tv3,tv4]
// where 127*(sv0+sv1+sv2+sv3) + sv4 == ||q_s||^2 - r_rej2
// and   127*(tv0+tv1+tv2+tv3) + tv4 == ||q_t||^2.
//
// The single MMA instruction computes the exact int32 matrix
//   C[i, j] = ||q_s[i] - q_t[j]||^2 - r_rej2
// with zero floating-point rounding error and zero shared-memory accumulator
// round-trip; warp-wide rejection is a 2-cycle __any_sync(min4 <= 0).
// Included inside namespace gpu_native in csrc/cuda/gpu_native.cuh.

__global__ void tc_s8_arch_probe_kernel() {}

inline bool device_supports_tc_s8() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return false;
    }
    auto query = [dev]() -> int {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            attr < 8) {
            return -1;
        }
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, tc_s8_arch_probe_kernel) != cudaSuccess ||
            fa.binaryVersion < 80 || (fa.ptxVersion > 0 && fa.ptxVersion < 80)) {
            cudaGetLastError();
            return -1;
        }
        return 1;
    };
    static std::atomic<int> cached_ok[64]{};
    if (dev < 64) {
        int v = cached_ok[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            v = query();
            cached_ok[dev].store(v, std::memory_order_relaxed);
        }
        return v > 0;
    }
    return query() > 0;
}

__device__ __forceinline__ uint32_t pack4_s8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// Exact signed 5-byte base-(-128) decomposition for any v in [-65024, +64639]:
//   (-128) * (out[0] + out[1] + out[2] + out[3]) + out[4] == v,
// with every out[k] guaranteed in [-127, +127]. Zero divisions/multiplies!
__device__ __forceinline__ void encode_tc_s8_5bytes(int32_t v, int8_t out[5]) {
    const int32_t k = -(v >> 7);
    const int32_t r = v & 127;
    const int32_t base = k >> 2;
    const int32_t rem = k & 3;
    out[0] = static_cast<int8_t>(base + (rem > 0));
    out[1] = static_cast<int8_t>(base + (rem > 1));
    out[2] = static_cast<int8_t>(base + (rem > 2));
    out[3] = static_cast<int8_t>(base);
    out[4] = static_cast<int8_t>(r);
}

__device__ __forceinline__ uint4 pack_tc_s8_a_row(int8_t sx, int8_t sy, int8_t sz, int32_t r_rej2) {
    const int32_t s_n2 = static_cast<int32_t>(sx) * static_cast<int32_t>(sx) +
                         static_cast<int32_t>(sy) * static_cast<int32_t>(sy) +
                         static_cast<int32_t>(sz) * static_cast<int32_t>(sz) - r_rej2;
    int8_t v[5];
    encode_tc_s8_5bytes(s_n2, v);
    const int8_t nsx = static_cast<int8_t>(-sx);
    const int8_t nsy = static_cast<int8_t>(-sy);
    const int8_t nsz = static_cast<int8_t>(-sz);
    constexpr int8_t kM128 = static_cast<int8_t>(-128);
    return make_uint4(pack4_s8(nsx, nsy, nsz, nsx), pack4_s8(nsy, nsz, v[0], v[1]),
                      pack4_s8(v[2], v[3], v[4], kM128), pack4_s8(kM128, kM128, kM128, 1));
}

__device__ __forceinline__ uint4 pack_tc_s8_b_col(int8_t tx, int8_t ty, int8_t tz) {
    const int32_t t_n2 = static_cast<int32_t>(tx) * static_cast<int32_t>(tx) +
                         static_cast<int32_t>(ty) * static_cast<int32_t>(ty) +
                         static_cast<int32_t>(tz) * static_cast<int32_t>(tz);
    int8_t v[5];
    encode_tc_s8_5bytes(t_n2, v);
    constexpr int8_t kM128 = static_cast<int8_t>(-128);
    return make_uint4(pack4_s8(tx, ty, tz, tx), pack4_s8(ty, tz, kM128, kM128),
                      pack4_s8(kM128, kM128, 1, v[0]), pack4_s8(v[1], v[2], v[3], v[4]));
}

// Sentinel rows/cols whose dot product with any valid B/A (with r_rej2 <= 64514)
// is strictly positive (> 0), preventing spurious hit-branch execution on
// padded tile lanes.
__device__ __forceinline__ uint4 pack_tc_s8_dummy_a() {
    int8_t v[5];
    encode_tc_s8_5bytes(64515, v);
    constexpr int8_t kM128 = static_cast<int8_t>(-128);
    return make_uint4(0U, pack4_s8(0, 0, v[0], v[1]), pack4_s8(v[2], v[3], v[4], kM128),
                      pack4_s8(kM128, kM128, kM128, 1));
}

__device__ __forceinline__ uint4 pack_tc_s8_dummy_b() {
    int8_t v[5];
    encode_tc_s8_5bytes(64515, v);
    constexpr int8_t kM128 = static_cast<int8_t>(-128);
    return make_uint4(0U, pack4_s8(0, 0, kM128, kM128), pack4_s8(kM128, kM128, 1, v[0]),
                      pack4_s8(v[1], v[2], v[3], v[4]));
}

// Extract (qx, qy, qz) directly from packed B word 0 (zero extra tc_q array!).
__device__ __forceinline__ char4 unpack_tc_s8_q(uint32_t b_word0) {
    return make_char4(static_cast<int8_t>(b_word0 & 0xFFU),
                      static_cast<int8_t>((b_word0 >> 8) & 0xFFU),
                      static_cast<int8_t>((b_word0 >> 16) & 0xFFU), 0);
}

// 100% coalesced linear quantization & B-packing pass over sorted_fmid
// (~800 GB/s vs scattered writes during scatter).
__global__ void pack_tc_b_linear_kernel(const SortedFmid* __restrict__ sorted_fmid, int64_t count,
                                        float inv_bin_f, uint4* __restrict__ sorted_tc_b) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const SortedFmid sf = sorted_fmid[i];
        const float sx = __fmul_rn(sf.x, inv_bin_f);
        const float sy = __fmul_rn(sf.y, inv_bin_f);
        const float sz = __fmul_rn(sf.z, inv_bin_f);
        const float ux = (sx - floorf(sx)) - 0.5f;
        const float uy = (sy - floorf(sy)) - 0.5f;
        const float uz = (sz - floorf(sz)) - 0.5f;
        const int8_t qx = static_cast<int8_t>(max(-40, min(40, __float2int_rn(ux * 80.0f))));
        const int8_t qy = static_cast<int8_t>(max(-40, min(40, __float2int_rn(uy * 80.0f))));
        const int8_t qz = static_cast<int8_t>(max(-40, min(40, __float2int_rn(uz * 80.0f))));
        sorted_tc_b[i] = pack_tc_s8_b_col(qx, qy, qz);
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(uint32_t a0, uint32_t a1, uint32_t b0, int32_t& c0,
                                                int32_t& c1, int32_t& c2, int32_t& c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t zero = 0U;
    c0 = 0;
    c1 = 0;
    c2 = 0;
    c3 = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(zero), "r"(zero), "r"(b0), "r"(zero));
#else
    (void)a0;
    (void)a1;
    (void)b0;
    c0 = 0;
    c1 = 0;
    c2 = 0;
    c3 = 0;
#endif
}

// Cell-local quantization: 80 ticks per coarse cell width (q in [-40, +40]).
// Shifting source q by -80 * Delta for Delta in {-1, 0, +1} keeps q' in
// [-120, +120] inside int8_t without overflow, so target B is pre-packed once
// during scatter and reused across all 14/27 neighbor directions.
constexpr int kTcCellTicks = 80;
constexpr int kTcCellHalfTicks = 40;

struct alignas(16) TcCellTile {
    int32_t cell_id;
    int32_t s_begin;
    int32_t cell_end;
    int32_t s_len;
};

__device__ __forceinline__ char4 quantize_cell_local_s8(const float f[3], const GridGeom& g,
                                                        int32_t cx, int32_t cy, int32_t cz) {
    const float u0 = __fmul_rn(f[0], g.inv_bin_f) - static_cast<float>(cx + g.grid_lo[0]) - 0.5f;
    const float u1 = __fmul_rn(f[1], g.inv_bin_f) - static_cast<float>(cy + g.grid_lo[1]) - 0.5f;
    const float u2 = __fmul_rn(f[2], g.inv_bin_f) - static_cast<float>(cz + g.grid_lo[2]) - 0.5f;
    const int8_t qx = static_cast<int8_t>(
        max(-kTcCellHalfTicks, min(kTcCellHalfTicks, __float2int_rn(u0 * 80.0f))));
    const int8_t qy = static_cast<int8_t>(
        max(-kTcCellHalfTicks, min(kTcCellHalfTicks, __float2int_rn(u1 * 80.0f))));
    const int8_t qz = static_cast<int8_t>(
        max(-kTcCellHalfTicks, min(kTcCellHalfTicks, __float2int_rn(u2 * 80.0f))));
    return make_char4(qx, qy, qz, 0);
}

inline bool build_tc_s8_cell_screen_params(double max_err, double cutoff, float r_pad_f,
                                           const GridGeom& g, int32_t& out_r_rej2) {
    if (!device_supports_tc_s8() || !std::isfinite(max_err) || !std::isfinite(cutoff) ||
        cutoff <= 0.0 || !std::isfinite(r_pad_f) || !std::isfinite(g.inv_bin_f) ||
        g.inv_bin_f <= 0.0f) {
        return false;
    }
    const double inv_bin_d = static_cast<double>(g.inv_bin_f);
    double max_grid_coord = 1.0;
    for (int c = 0; c < 3; ++c) {
        const double lo_abs = std::abs(static_cast<double>(g.grid_lo[c]));
        const double hi_abs =
            std::abs(static_cast<double>(g.grid_lo[c]) + static_cast<double>(g.grid_dim[c]));
        max_grid_coord = std::max(max_grid_coord, std::max(lo_abs, hi_abs));
    }
    // Guarantee |floor(fl(f_t * inv_bin_f)) - floor(fl(f_s * inv_bin_f))| <= 1
    // along every axis, including float32 RN product rounding across powers of 2.
    const double max_cell_delta =
        static_cast<double>(r_pad_f) * inv_bin_d + 0x1p-23 * (max_grid_coord + 1.0) + 0x1p-12;
    if (!std::isfinite(max_cell_delta) || max_cell_delta > 0.999) {
        return false;
    }
    // Proven per-coordinate tick error:
    //   2 * 0.5 (endpoint rounding) + 80 * 2 * (max_err * inv_bin_d + 2^-24 * (max_grid_coord +
    //   1)).
    const double eta_c =
        1.0 + 160.0 * (max_err * inv_bin_d + 0x1p-24 * (max_grid_coord + 1.0)) + 0x1p-12;
    if (!std::isfinite(eta_c) || eta_c > 8.0) {
        return false;
    }
    const double r_rej_q = 80.0 * inv_bin_d * cutoff + 1.7321 * eta_c;
    const double r_rej2_d = std::ceil(r_rej_q * r_rej_q * (1.0 + 0x1p-36));
    if (!std::isfinite(r_rej2_d) || r_rej2_d < 0.0 || r_rej2_d > 64514.0) {
        return false;
    }
    out_r_rej2 = static_cast<int32_t>(r_rej2_d);
    return true;
}
