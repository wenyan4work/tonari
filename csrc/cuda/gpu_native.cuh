#pragma once

// GPU-native exact neighbor search fast path for CUDA 13+.
// Included inside tonari::cuda_detail anonymous namespace in csrc/cuda/search.cu.

namespace gpu_native {

constexpr int kSmemImages = 128;
constexpr uint64_t kMaxDenseGridCells = 200'000'000ULL;

struct alignas(16) SortedFmid {
    float x;
    float y;
    float z;
    int32_t atom;
};

struct alignas(32) SortedPosD {
    double x;
    double y;
    double z;
    double pad;
};

struct alignas(16) SortedPubImg {
    int32_t x;
    int32_t y;
    int32_t z;
    int32_t is_zero;
};

struct AmbiguousPair {
    int32_t source;
    int32_t target;
    int64_t shift[3];
    uint8_t emit_both;
};

struct WrapParams {
    double cell[9];
    double approx_origin[3];
    double dual_mid[3][3];
    float cell_f[9];
    float approx_origin_f[3];
    float dual_mid_f[3][3];
    float dual_rad_f[3][3];
    float origin_frac_mid_f[3];
    float origin_frac_rad_f[3];
    float frac_halo_f[3];
    double cutoff;
    uint32_t active_mask;
};

struct WrapSummary {
    unsigned long long src_min_ord[3];
    unsigned long long src_max_ord[3];
    unsigned long long frac_min_ord[3];
    unsigned long long frac_max_ord[3];
    unsigned long long max_err_ord;
    unsigned long long max_mag_ord;
    int max_abs_wrap;
    int boundary_count;
    int pre_grid_miss;
    int bad_input;
    int fallback;
};

struct GpuImage {
    int32_t img[3];
    int32_t is_zero;
    uint32_t req_mask;
    float sh_mid_f[3];
    float sh_err_f[3];
    float cut_lo_f[3];
    float cut_hi_f[3];
};

struct CountSummary {
    unsigned long long max_err_ord;
    unsigned long long max_mag_ord;
    int fallback;
};

struct GridGeom {
    double origin[3];
    float origin_f[3];
    float inv_bin_f;
    int32_t grid_lo[3];
    int32_t grid_dim[3];
};

struct DenseSearchParams {
    double cell[9];
    float cell_f[9];
    double cutoff;
    float inv_bin_f;
    float r_pad_f;
    int32_t grid_lo[3];
    int32_t grid_dim[3];
    int64_t structure_offset;
    float fast_reject_r2;
    float fast_accept_r2;
    bool fast_fp32;
    bool exact_fmid_coords;
    bool periodic;
    bool half_list;
    bool include_self;
    bool need_vectors;
    bool need_distances;
};

struct MinMaxBoxD {
    double smin[3];
    double smax[3];
    int bad;
    int fallback;
};

struct MinMaxBoxDOp {
    __device__ __forceinline__ MinMaxBoxD operator()(const MinMaxBoxD& a,
                                                     const MinMaxBoxD& b) const {
        MinMaxBoxD out;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            out.smin[c] = fmin(a.smin[c], b.smin[c]);
            out.smax[c] = fmax(a.smax[c], b.smax[c]);
        }
        out.bad = a.bad | b.bad;
        out.fallback = a.fallback | b.fallback;
        return out;
    }
};

struct MinMaxBoxF {
    float smin[3];
    float smax[3];
    float fmin_v[3];
    float fmax_v[3];
    float max_err;
    float max_mag;
    int max_abs_wrap;
    int boundary_count;
    int pre_grid_miss;
    int bad;
    int fallback;
};

struct MinMaxBoxFOp {
    __device__ __forceinline__ MinMaxBoxF operator()(const MinMaxBoxF& a,
                                                     const MinMaxBoxF& b) const {
        MinMaxBoxF out;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            out.smin[c] = fminf(a.smin[c], b.smin[c]);
            out.smax[c] = fmaxf(a.smax[c], b.smax[c]);
            out.fmin_v[c] = fminf(a.fmin_v[c], b.fmin_v[c]);
            out.fmax_v[c] = fmaxf(a.fmax_v[c], b.fmax_v[c]);
        }
        out.max_err = fmaxf(a.max_err, b.max_err);
        out.max_mag = fmaxf(a.max_mag, b.max_mag);
        out.max_abs_wrap = max(a.max_abs_wrap, b.max_abs_wrap);
        out.boundary_count = a.boundary_count + b.boundary_count;
        out.pre_grid_miss = a.pre_grid_miss | b.pre_grid_miss;
        out.bad = a.bad | b.bad;
        out.fallback = a.fallback | b.fallback;
        return out;
    }
};

__device__ __forceinline__ bool fp32_cell_id_3d(const float f[3], const GridGeom& g, int32_t& bx,
                                                int32_t& by, int32_t& bz, int32_t& cid) {
    const float sx = __fmul_rn(f[0], g.inv_bin_f);
    const float sy = __fmul_rn(f[1], g.inv_bin_f);
    const float sz = __fmul_rn(f[2], g.inv_bin_f);
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz) || fabsf(sx) >= 0x1p22f ||
        fabsf(sy) >= 0x1p22f || fabsf(sz) >= 0x1p22f) {
        return false;
    }
    bx = __float2int_rd(sx) - g.grid_lo[0];
    by = __float2int_rd(sy) - g.grid_lo[1];
    bz = __float2int_rd(sz) - g.grid_lo[2];
    if (bx < 0 || bx >= g.grid_dim[0] || by < 0 || by >= g.grid_dim[1] || bz < 0 ||
        bz >= g.grid_dim[2]) {
        return false;
    }
    cid = (bx * g.grid_dim[1] + by) * g.grid_dim[2] + bz;
    return true;
}

__device__ __forceinline__ bool fp32_cell_id(const float f[3], const GridGeom& g, int32_t& cid) {
    int32_t bx, by, bz;
    return fp32_cell_id_3d(f, g, bx, by, bz, cid);
}

#include "gpu_tc_s8_common.cuh"

// Pure-FP32 nonperiodic bounds kernel for float inputs (zero FP64 ops!).
__global__ void bounds_0p_f32_kernel(const float* __restrict__ positions, int64_t count,
                                     WrapSummary* __restrict__ summary) {
    MinMaxBoxF acc;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        acc.smin[c] = INFINITY;
        acc.smax[c] = -INFINITY;
        acc.fmin_v[c] = 0.0f;
        acc.fmax_v[c] = 0.0f;
    }
    acc.max_err = 0.0f;
    acc.max_mag = 0.0f;
    acc.max_abs_wrap = 0;
    acc.boundary_count = 0;
    acc.pre_grid_miss = 0;
    acc.bad = 0;
    acc.fallback = 0;

    constexpr float kFastLimit = 0x1p38f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float p0 = positions[3 * i];
        const float p1 = positions[3 * i + 1];
        const float p2 = positions[3 * i + 2];
        if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2)) {
            acc.bad = 1;
            continue;
        }
        if (fabsf(p0) > kFastLimit || fabsf(p1) > kFastLimit || fabsf(p2) > kFastLimit) {
            acc.fallback = 1;
            continue;
        }
        acc.smin[0] = fminf(acc.smin[0], p0);
        acc.smax[0] = fmaxf(acc.smax[0], p0);
        acc.smin[1] = fminf(acc.smin[1], p1);
        acc.smax[1] = fmaxf(acc.smax[1], p1);
        acc.smin[2] = fminf(acc.smin[2], p2);
        acc.smax[2] = fmaxf(acc.smax[2], p2);
    }
    using BlockReduce = cub::BlockReduce<MinMaxBoxF, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const MinMaxBoxF reduced = BlockReduce(smem).Reduce(acc, MinMaxBoxFOp{});
    if (threadIdx.x == 0) {
        if (reduced.bad) {
            atomicExch(&summary->bad_input, 1);
        }
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        for (int c = 0; c < 3; ++c) {
            if (isfinite(reduced.smin[c])) {
                atomicMin(&summary->src_min_ord[c],
                          double_to_ordered(static_cast<double>(reduced.smin[c])));
            }
            if (isfinite(reduced.smax[c])) {
                atomicMax(&summary->src_max_ord[c],
                          double_to_ordered(static_cast<double>(reduced.smax[c])));
            }
        }
    }
}

__global__ void bounds_0p_f64_kernel(const double* __restrict__ positions, int64_t count,
                                     WrapSummary* __restrict__ summary) {
    MinMaxBoxD acc;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        acc.smin[c] = INFINITY;
        acc.smax[c] = -INFINITY;
    }
    acc.bad = 0;
    acc.fallback = 0;

    constexpr double kFastLimit = 0x1p38;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const double p0 = positions[3 * i];
        const double p1 = positions[3 * i + 1];
        const double p2 = positions[3 * i + 2];
        if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2)) {
            acc.bad = 1;
            continue;
        }
        if (fabs(p0) > kFastLimit || fabs(p1) > kFastLimit || fabs(p2) > kFastLimit) {
            acc.fallback = 1;
            continue;
        }
        acc.smin[0] = fmin(acc.smin[0], p0);
        acc.smax[0] = fmax(acc.smax[0], p0);
        acc.smin[1] = fmin(acc.smin[1], p1);
        acc.smax[1] = fmax(acc.smax[1], p1);
        acc.smin[2] = fmin(acc.smin[2], p2);
        acc.smax[2] = fmax(acc.smax[2], p2);
    }
    using BlockReduce = cub::BlockReduce<MinMaxBoxD, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const MinMaxBoxD reduced = BlockReduce(smem).Reduce(acc, MinMaxBoxDOp{});
    if (threadIdx.x == 0) {
        if (reduced.bad) {
            atomicExch(&summary->bad_input, 1);
        }
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        for (int c = 0; c < 3; ++c) {
            if (isfinite(reduced.smin[c])) {
                atomicMin(&summary->src_min_ord[c], double_to_ordered(reduced.smin[c]));
            }
            if (isfinite(reduced.smax[c])) {
                atomicMax(&summary->src_max_ord[c], double_to_ordered(reduced.smax[c]));
            }
        }
    }
}

// Periodic wrap & bounds kernel: pure-FP32 reduction & tight proven error bounds,
// keeping wrap=0 whenever frac is already inside [0, 1]. Optionally fuses 3P core
// cell-counting + boundary-atom compaction in the same single pass when pre_counts != nullptr.
template <class T>
__global__ void
wrap_periodic_kernel(const T* __restrict__ positions, int64_t count, WrapParams params,
                     float4* __restrict__ w_f4_out, int4* __restrict__ wraps4_out,
                     WrapSummary* __restrict__ summary, GridGeom pre_g,
                     int32_t* __restrict__ pre_counts, int32_t* __restrict__ pre_boundary_atoms,
                     int32_t* __restrict__ pre_boundary_cursor) {
    MinMaxBoxF acc;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        acc.smin[c] = INFINITY;
        acc.smax[c] = -INFINITY;
        acc.fmin_v[c] = INFINITY;
        acc.fmax_v[c] = -INFINITY;
    }
    acc.max_err = 0.0f;
    acc.max_mag = 0.0f;
    acc.max_abs_wrap = 0;
    acc.boundary_count = 0;
    acc.pre_grid_miss = 0;
    acc.bad = 0;
    acc.fallback = 0;

    constexpr double kFastLimit = 0x1p38;
    constexpr float kFracSlack = 1.0e-3f;
    const float max_we_limit = static_cast<float>(1.0e-4 * params.cutoff);

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const T r0 = positions[3 * i];
        const T r1 = positions[3 * i + 1];
        const T r2 = positions[3 * i + 2];
        const float f0 = static_cast<float>(r0);
        const float f1 = static_cast<float>(r1);
        const float f2 = static_cast<float>(r2);

        if constexpr (std::is_same_v<T, float>) {
            if (!isfinite(f0) || !isfinite(f1) || !isfinite(f2)) {
                acc.bad = 1;
                continue;
            }
            if (fabsf(f0) > 0x1p38f || fabsf(f1) > 0x1p38f || fabsf(f2) > 0x1p38f) {
                acc.fallback = 1;
                continue;
            }
        } else {
            if (!isfinite(r0) || !isfinite(r1) || !isfinite(r2)) {
                acc.bad = 1;
                continue;
            }
            if (fabs(r0) > kFastLimit || fabs(r1) > kFastLimit || fabs(r2) > kFastLimit) {
                acc.fallback = 1;
                continue;
            }
        }

        int32_t wrap[3] = {0, 0, 0};
        bool ok = true;
        if (fabsf(f0) < 0x1p20f && fabsf(f1) < 0x1p20f && fabsf(f2) < 0x1p20f) {
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                if ((params.active_mask & (1U << a)) == 0U) {
                    continue;
                }
                const float frac = f0 * params.dual_mid_f[0][a] + f1 * params.dual_mid_f[1][a] +
                                   f2 * params.dual_mid_f[2][a];
                if (isfinite(frac) && fabsf(frac) < 0x1p22f) {
                    // Keep wrap == 0 when already inside [0, 1] (within 1e-5) so
                    // wrapped clouds avoid spurious +-1 wraps at cell faces.
                    if (frac < -1.0e-5f || frac > 1.0f + 1.0e-5f) {
                        wrap[a] = __float2int_rd(frac);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        } else {
            ok = false;
        }
        if (!ok) {
            ok = true;
            wrap[0] = wrap[1] = wrap[2] = 0;
            const double p0 = static_cast<double>(r0);
            const double p1 = static_cast<double>(r1);
            const double p2 = static_cast<double>(r2);
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                if ((params.active_mask & (1U << a)) == 0U) {
                    continue;
                }
                const double frac = p0 * params.dual_mid[0][a] + p1 * params.dual_mid[1][a] +
                                    p2 * params.dual_mid[2][a];
                if (!isfinite(frac) || fabs(frac) >= 0x1p29) {
                    ok = false;
                    break;
                }
                if (frac < -1.0e-5 || frac > 1.0 + 1.0e-5) {
                    wrap[a] = static_cast<int32_t>(floor(frac));
                }
            }
        }
        if (!ok) {
            acc.fallback = 1;
            continue;
        }

        const bool zero_wrap = (wrap[0] | wrap[1] | wrap[2]) == 0;
        float wf[3];
        float we[3];
        if constexpr (std::is_same_v<T, float>) {
            const float pf[3] = {f0, f1, f2};
            bool fp32_ok = true;
            if (zero_wrap) {
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float orig_c = params.approx_origin_f[c];
                    const float rel = pf[c] - orig_c;
                    const float err = (orig_c == 0.0f) ? 0.0f : (0x1p-24f * fabsf(rel) + 0x1p-140f);
                    if (!isfinite(rel) || fabsf(rel) > 0x1p21f || err > max_we_limit) {
                        fp32_ok = false;
                        break;
                    }
                    wf[c] = rel;
                    we[c] = err;
                }
            } else if (abs(wrap[0]) < (1 << 22) && abs(wrap[1]) < (1 << 22) &&
                       abs(wrap[2]) < (1 << 22)) {
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float val = pf[c] - params.approx_origin_f[c];
                    float scale = fabsf(pf[c]) + fabsf(params.approx_origin_f[c]);
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (wrap[a] != 0) {
                            const float term =
                                static_cast<float>(-wrap[a]) * params.cell_f[3 * a + c];
                            val += term;
                            scale += fabsf(term);
                        }
                    }
                    const float err = 0x1p-19f * scale + 0x1p-120f;
                    if (!isfinite(val) || !isfinite(err) || fabsf(val) > 0x1p21f ||
                        err > max_we_limit) {
                        fp32_ok = false;
                        break;
                    }
                    wf[c] = val;
                    we[c] = err;
                }
            } else {
                fp32_ok = false;
            }
            if (!fp32_ok) {
                const double pd[3] = {static_cast<double>(f0), static_cast<double>(f1),
                                      static_cast<double>(f2)};
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    double val = pd[c] - params.approx_origin[c];
                    double scale = fabs(pd[c]) + fabs(params.approx_origin[c]);
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (wrap[a] != 0) {
                            const double term =
                                static_cast<double>(-wrap[a]) * params.cell[3 * a + c];
                            val += term;
                            scale += fabs(term);
                        }
                    }
                    const float fv = static_cast<float>(val);
                    const float err_f =
                        0x1p-23f * fabsf(fv) +
                        __double2float_ru((zero_wrap ? 0x1p-50 * fabs(val) : 0x1p-47 * scale) +
                                          0x1p-120);
                    if (!isfinite(fv) || !isfinite(err_f) || fabsf(fv) > 0x1p21f ||
                        err_f > max_we_limit) {
                        ok = false;
                        break;
                    }
                    wf[c] = fv;
                    we[c] = err_f;
                }
            }
        } else {
            const double pd[3] = {r0, r1, r2};
            if (zero_wrap) {
                // Only 3 FP64 subtractions; IEEE-754 float cast error is bounded
                // strictly by 2^-24 * |fv| + 2^-149.
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float fv = static_cast<float>(pd[c] - params.approx_origin[c]);
                    const float err_f = 0x1p-24f * fabsf(fv) + 0x1p-140f;
                    if (!isfinite(fv) || fabsf(fv) > 0x1p21f || err_f > max_we_limit) {
                        ok = false;
                        break;
                    }
                    wf[c] = fv;
                    we[c] = err_f;
                }
            } else {
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    double val = pd[c] - params.approx_origin[c];
                    double scale = fabs(pd[c]) + fabs(params.approx_origin[c]);
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (wrap[a] != 0) {
                            const double term =
                                static_cast<double>(-wrap[a]) * params.cell[3 * a + c];
                            val += term;
                            scale += fabs(term);
                        }
                    }
                    const float fv = static_cast<float>(val);
                    const float err_f =
                        0x1p-23f * fabsf(fv) + __double2float_ru(0x1p-47 * scale + 0x1p-120);
                    if (!isfinite(fv) || !isfinite(err_f) || fabsf(fv) > 0x1p21f ||
                        err_f > max_we_limit) {
                        ok = false;
                        break;
                    }
                    wf[c] = fv;
                    we[c] = err_f;
                }
            }
        }
        if (!ok) {
            acc.fallback = 1;
            continue;
        }

        // Certified FP32 fractional bounds around origin_frac_mid_f.
        float flo[3] = {0.0f, 0.0f, 0.0f};
        float fhi[3] = {0.0f, 0.0f, 0.0f};
        uint32_t bmask = 0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) == 0U) {
                continue;
            }
            float fval = params.origin_frac_mid_f[a];
            float ferr = params.origin_frac_rad_f[a];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float dm = params.dual_mid_f[c][a];
                const float dr = params.dual_rad_f[c][a];
                const float prod = wf[c] * dm;
                fval += prod;
                ferr += fabsf(wf[c]) * dr + we[c] * (fabsf(dm) + dr) + 0x1p-20f * fabsf(prod);
            }
            ferr = (ferr + 0x1p-20f * fabsf(fval)) * (1.0f + 0x1p-18f) + 0x1p-120f;
            flo[a] = __fsub_rd(fval, 2.0f * ferr);
            fhi[a] = __fadd_ru(fval, 2.0f * ferr);
            if (!isfinite(flo[a]) || !isfinite(fhi[a])) {
                ok = false;
                break;
            }
            if (flo[a] <= kFracSlack + params.frac_halo_f[a]) {
                bmask |= (1U << (2 * a));
            }
            if (fhi[a] >= (1.0f - kFracSlack) - params.frac_halo_f[a]) {
                bmask |= (1U << (2 * a + 1));
            }
        }
        if (!ok) {
            acc.fallback = 1;
            continue;
        }

        const float max_we = fmaxf(we[0], fmaxf(we[1], we[2]));
        const float pad_f = __fmul_ru(1.01f, max_we);
        w_f4_out[i] = make_float4(wf[0], wf[1], wf[2], pad_f);
        wraps4_out[i] = make_int4(wrap[0], wrap[1], wrap[2], static_cast<int32_t>(bmask));
        if (pre_counts != nullptr) {
            int32_t cid = 0;
            if (fp32_cell_id(wf, pre_g, cid)) {
                atomicAdd(&pre_counts[cid], 1);
            } else {
                acc.pre_grid_miss = 1;
            }
            if (bmask != 0U) {
                const int32_t bpos = warp_atomic_add_i32(pre_boundary_cursor);
                pre_boundary_atoms[bpos] = static_cast<int32_t>(i);
            }
        }

        if (!zero_wrap) {
            acc.max_abs_wrap =
                max(acc.max_abs_wrap, max(abs(wrap[0]), max(abs(wrap[1]), abs(wrap[2]))));
        }
        if (bmask != 0U) {
            ++acc.boundary_count;
        }
        acc.max_err = fmaxf(acc.max_err, pad_f);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            acc.max_mag = fmaxf(acc.max_mag, fabsf(wf[c]));
            acc.smin[c] = fminf(acc.smin[c], __fsub_rd(wf[c], pad_f));
            acc.smax[c] = fmaxf(acc.smax[c], __fadd_ru(wf[c], pad_f));
        }
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) != 0U) {
                acc.fmin_v[a] = fminf(acc.fmin_v[a], flo[a]);
                acc.fmax_v[a] = fmaxf(acc.fmax_v[a], fhi[a]);
            }
        }
    }

    using BlockReduce = cub::BlockReduce<MinMaxBoxF, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const MinMaxBoxF reduced = BlockReduce(smem).Reduce(acc, MinMaxBoxFOp{});
    if (threadIdx.x == 0) {
        if (reduced.bad) {
            atomicExch(&summary->bad_input, 1);
        }
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        if (reduced.max_abs_wrap > 0) {
            atomicMax(&summary->max_abs_wrap, reduced.max_abs_wrap);
        }
        if (reduced.boundary_count > 0) {
            atomicAdd(&summary->boundary_count, reduced.boundary_count);
        }
        if (reduced.pre_grid_miss) {
            atomicExch(&summary->pre_grid_miss, 1);
        }
        if (isfinite(reduced.max_err)) {
            atomicMax(&summary->max_err_ord,
                      double_to_ordered(static_cast<double>(reduced.max_err)));
        }
        if (isfinite(reduced.max_mag)) {
            atomicMax(&summary->max_mag_ord,
                      double_to_ordered(static_cast<double>(reduced.max_mag)));
        }
        for (int c = 0; c < 3; ++c) {
            if (isfinite(reduced.smin[c])) {
                atomicMin(&summary->src_min_ord[c],
                          double_to_ordered(static_cast<double>(reduced.smin[c])));
            }
            if (isfinite(reduced.smax[c])) {
                atomicMax(&summary->src_max_ord[c],
                          double_to_ordered(static_cast<double>(reduced.smax[c])));
            }
            if ((params.active_mask & (1U << c)) != 0U) {
                if (isfinite(reduced.fmin_v[c])) {
                    atomicMin(&summary->frac_min_ord[c],
                              double_to_ordered(static_cast<double>(reduced.fmin_v[c])));
                }
                if (isfinite(reduced.fmax_v[c])) {
                    atomicMax(&summary->frac_max_ord[c],
                              double_to_ordered(static_cast<double>(reduced.fmax_v[c])));
                }
            }
        }
    }
}

struct ErrMagAcc {
    float max_err;
    float max_mag;
    int fallback;
};

struct ErrMagOp {
    __device__ __forceinline__ ErrMagAcc operator()(const ErrMagAcc& a, const ErrMagAcc& b) const {
        return {fmaxf(a.max_err, b.max_err), fmaxf(a.max_mag, b.max_mag), a.fallback | b.fallback};
    }
};

template <class T>
__global__ void count_cells_0p_kernel(const T* __restrict__ positions, int64_t count, GridGeom g,
                                      int32_t* __restrict__ cell_counts) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        float f[3];
        if constexpr (std::is_same_v<T, float>) {
            f[0] = positions[3 * i] - g.origin_f[0];
            f[1] = positions[3 * i + 1] - g.origin_f[1];
            f[2] = positions[3 * i + 2] - g.origin_f[2];
        } else {
            f[0] = static_cast<float>(positions[3 * i] - g.origin[0]);
            f[1] = static_cast<float>(positions[3 * i + 1] - g.origin[1]);
            f[2] = static_cast<float>(positions[3 * i + 2] - g.origin[2]);
        }
        int32_t cid = 0;
        if (fp32_cell_id(f, g, cid)) {
            atomicAdd(&cell_counts[cid], 1);
        }
    }
}

template <class T, bool WriteTc = false>
__global__ void
scatter_0p_kernel(const T* __restrict__ positions, int64_t count, GridGeom g,
                  int32_t* __restrict__ cell_cursor, SortedFmid* __restrict__ sorted_fmid,
                  SortedPosD* __restrict__ sorted_pos_d, uint4* __restrict__ sorted_tc_b = nullptr,
                  char4* __restrict__ sorted_tc_q = nullptr) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const T p0 = positions[3 * i];
        const T p1 = positions[3 * i + 1];
        const T p2 = positions[3 * i + 2];
        float f[3];
        if constexpr (std::is_same_v<T, float>) {
            f[0] = p0 - g.origin_f[0];
            f[1] = p1 - g.origin_f[1];
            f[2] = p2 - g.origin_f[2];
        } else {
            f[0] = static_cast<float>(p0 - g.origin[0]);
            f[1] = static_cast<float>(p1 - g.origin[1]);
            f[2] = static_cast<float>(p2 - g.origin[2]);
        }
        int32_t bx = 0, by = 0, bz = 0, cid = 0;
        if (fp32_cell_id_3d(f, g, bx, by, bz, cid)) {
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
            if constexpr (std::is_same_v<T, double>) {
                if (sorted_pos_d != nullptr) {
                    sorted_pos_d[pos] = SortedPosD{p0, p1, p2, 0.0};
                }
            }
            if constexpr (WriteTc) {
                const char4 q = quantize_cell_local_s8(f, g, bx, by, bz);
                if (sorted_tc_b != nullptr) {
                    sorted_tc_b[pos] = pack_tc_s8_b_col(q.x, q.y, q.z);
                }
                if (sorted_tc_q != nullptr) {
                    sorted_tc_q[pos] = q;
                }
            }
        }
    }
}

__global__ void count_core_and_boundary_kernel(const float4* __restrict__ w_f4,
                                               const int4* __restrict__ wraps4, int64_t count,
                                               GridGeom g, int32_t* __restrict__ cell_counts,
                                               int32_t* __restrict__ boundary_atoms,
                                               int32_t* __restrict__ boundary_cursor) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float4 wf = w_f4[i];
        const float f[3] = {wf.x, wf.y, wf.z};
        int32_t cid = 0;
        if (fp32_cell_id(f, g, cid)) {
            atomicAdd(&cell_counts[cid], 1);
        }
        if (boundary_atoms != nullptr && wraps4[i].w != 0) {
            const int32_t bpos = warp_atomic_add_i32(boundary_cursor);
            boundary_atoms[bpos] = static_cast<int32_t>(i);
        }
    }
}

template <class T, bool WriteTc = false>
__global__ void
scatter_core_kernel(const T* __restrict__ positions, const float4* __restrict__ w_f4, int64_t count,
                    GridGeom g, int32_t* __restrict__ cell_cursor,
                    SortedFmid* __restrict__ sorted_fmid, SortedPosD* __restrict__ sorted_pos_d,
                    uint4* __restrict__ sorted_tc_b = nullptr,
                    char4* __restrict__ sorted_tc_q = nullptr) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float4 wf = w_f4[i];
        const float f[3] = {wf.x, wf.y, wf.z};
        int32_t bx = 0, by = 0, bz = 0, cid = 0;
        if (fp32_cell_id_3d(f, g, bx, by, bz, cid)) {
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{wf.x, wf.y, wf.z, static_cast<int32_t>(i)};
            if constexpr (std::is_same_v<T, double>) {
                if (sorted_pos_d != nullptr) {
                    sorted_pos_d[pos] = SortedPosD{positions[3 * i], positions[3 * i + 1],
                                                   positions[3 * i + 2], 0.0};
                }
            }
            if constexpr (WriteTc) {
                const char4 q = quantize_cell_local_s8(f, g, bx, by, bz);
                if (sorted_tc_b != nullptr) {
                    sorted_tc_b[pos] = pack_tc_s8_b_col(q.x, q.y, q.z);
                }
                if (sorted_tc_q != nullptr) {
                    sorted_tc_q[pos] = q;
                }
            }
        }
    }
}

__global__ void snapshot_u64_kernel(const unsigned long long* __restrict__ src,
                                    unsigned long long* __restrict__ dst) {
    *dst = *src;
}

__global__ void
count_halo_only_kernel(const float4* __restrict__ w_f4, const int4* __restrict__ wraps4,
                       const int32_t* __restrict__ boundary_atoms, int64_t boundary_count,
                       const GpuImage* __restrict__ images, int num_images, GridGeom g,
                       int32_t* __restrict__ cell_counts, CountSummary* __restrict__ summary) {
    __shared__ GpuImage smem_images[kSmemImages];
    if (num_images <= kSmemImages) {
        for (int k = threadIdx.x; k < num_images; k += blockDim.x) {
            smem_images[k] = images[k];
        }
        __syncthreads();
    }
    const GpuImage* img_ptr = num_images <= kSmemImages ? smem_images : images;

    ErrMagAcc acc{0.0f, 0.0f, 0};
    for (int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < boundary_count; tid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t i = boundary_atoms[tid];
        const float4 wf = w_f4[i];
        const uint32_t bmask = static_cast<uint32_t>(wraps4[i].w);
        const float e = wf.w;
        const float w0_lo = __fsub_rd(wf.x, e);
        const float w0_hi = __fadd_ru(wf.x, e);
        const float w1_lo = __fsub_rd(wf.y, e);
        const float w1_hi = __fadd_ru(wf.y, e);
        const float w2_lo = __fsub_rd(wf.z, e);
        const float w2_hi = __fadd_ru(wf.z, e);

        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = img_ptr[k];
            if ((bmask & im.req_mask) != im.req_mask) {
                continue;
            }
            if (w0_hi < im.cut_lo_f[0] || w0_lo > im.cut_hi_f[0] || w1_hi < im.cut_lo_f[1] ||
                w1_lo > im.cut_hi_f[1] || w2_hi < im.cut_lo_f[2] || w2_lo > im.cut_hi_f[2]) {
                continue;
            }
            const float f[3] = {wf.x + im.sh_mid_f[0], wf.y + im.sh_mid_f[1],
                                wf.z + im.sh_mid_f[2]};
            int32_t cid = 0;
            if (!fp32_cell_id(f, g, cid)) {
                acc.fallback = 1;
                continue;
            }
            atomicAdd(&cell_counts[cid], 1);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float fa = fabsf(f[c]);
                const float err = e + im.sh_err_f[c] + 0x1p-23f * fa + 0x1p-120f;
                acc.max_err = fmaxf(acc.max_err, err);
                acc.max_mag = fmaxf(acc.max_mag, fa);
            }
        }
    }
    using BlockReduce = cub::BlockReduce<ErrMagAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const ErrMagAcc reduced = BlockReduce(smem).Reduce(acc, ErrMagOp{});
    if (threadIdx.x == 0) {
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        if (isfinite(reduced.max_err)) {
            atomicMax(&summary->max_err_ord,
                      double_to_ordered(static_cast<double>(reduced.max_err)));
        }
        if (isfinite(reduced.max_mag)) {
            atomicMax(&summary->max_mag_ord,
                      double_to_ordered(static_cast<double>(reduced.max_mag)));
        }
    }
}

template <bool WriteTc = false>
__global__ void
scatter_halo_only_kernel(const float4* __restrict__ w_f4, const int4* __restrict__ wraps4,
                         const int32_t* __restrict__ boundary_atoms, int64_t boundary_count,
                         const GpuImage* __restrict__ images, int num_images, GridGeom g,
                         int32_t* __restrict__ cell_cursor, SortedFmid* __restrict__ sorted_fmid,
                         SortedPubImg* __restrict__ sorted_pub_img,
                         uint4* __restrict__ sorted_tc_b = nullptr) {
    __shared__ GpuImage smem_images[kSmemImages];
    if (num_images <= kSmemImages) {
        for (int k = threadIdx.x; k < num_images; k += blockDim.x) {
            smem_images[k] = images[k];
        }
        __syncthreads();
    }
    const GpuImage* img_ptr = num_images <= kSmemImages ? smem_images : images;

    for (int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < boundary_count; tid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t i = boundary_atoms[tid];
        const float4 wf = w_f4[i];
        const int4 wr = wraps4[i];
        const uint32_t bmask = static_cast<uint32_t>(wr.w);
        const float e = wf.w;
        const float w0_lo = __fsub_rd(wf.x, e);
        const float w0_hi = __fadd_ru(wf.x, e);
        const float w1_lo = __fsub_rd(wf.y, e);
        const float w1_hi = __fadd_ru(wf.y, e);
        const float w2_lo = __fsub_rd(wf.z, e);
        const float w2_hi = __fadd_ru(wf.z, e);

        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = img_ptr[k];
            if ((bmask & im.req_mask) != im.req_mask) {
                continue;
            }
            if (w0_hi < im.cut_lo_f[0] || w0_lo > im.cut_hi_f[0] || w1_hi < im.cut_lo_f[1] ||
                w1_lo > im.cut_hi_f[1] || w2_hi < im.cut_lo_f[2] || w2_lo > im.cut_hi_f[2]) {
                continue;
            }
            const float f[3] = {wf.x + im.sh_mid_f[0], wf.y + im.sh_mid_f[1],
                                wf.z + im.sh_mid_f[2]};
            int32_t bx = 0, by = 0, bz = 0, cid = 0;
            if (!fp32_cell_id_3d(f, g, bx, by, bz, cid)) {
                continue;
            }
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], i};
            sorted_pub_img[pos] =
                SortedPubImg{im.img[0] - wr.x, im.img[1] - wr.y, im.img[2] - wr.z, 0};
            if constexpr (WriteTc) {
                const char4 q = quantize_cell_local_s8(f, g, bx, by, bz);
                sorted_tc_b[pos] = pack_tc_s8_b_col(q.x, q.y, q.z);
            }
        }
    }
}

__global__ void count_unified_halo_kernel(const float4* __restrict__ w_f4, int64_t count,
                                          const GpuImage* __restrict__ images, int num_images,
                                          GridGeom g, int32_t* __restrict__ cell_counts,
                                          CountSummary* __restrict__ summary) {
    __shared__ GpuImage smem_images[kSmemImages];
    if (num_images <= kSmemImages) {
        for (int k = threadIdx.x; k < num_images; k += blockDim.x) {
            smem_images[k] = images[k];
        }
        __syncthreads();
    }
    const GpuImage* img_ptr = num_images <= kSmemImages ? smem_images : images;

    ErrMagAcc acc{0.0f, 0.0f, 0};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float4 wf = w_f4[i];
        const float e = wf.w;
        const float w0_lo = __fsub_rd(wf.x, e);
        const float w0_hi = __fadd_ru(wf.x, e);
        const float w1_lo = __fsub_rd(wf.y, e);
        const float w1_hi = __fadd_ru(wf.y, e);
        const float w2_lo = __fsub_rd(wf.z, e);
        const float w2_hi = __fadd_ru(wf.z, e);

        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = img_ptr[k];
            if (!im.is_zero &&
                (w0_hi < im.cut_lo_f[0] || w0_lo > im.cut_hi_f[0] || w1_hi < im.cut_lo_f[1] ||
                 w1_lo > im.cut_hi_f[1] || w2_hi < im.cut_lo_f[2] || w2_lo > im.cut_hi_f[2])) {
                continue;
            }
            const float f[3] = {im.is_zero ? wf.x : (wf.x + im.sh_mid_f[0]),
                                im.is_zero ? wf.y : (wf.y + im.sh_mid_f[1]),
                                im.is_zero ? wf.z : (wf.z + im.sh_mid_f[2])};
            int32_t cid = 0;
            if (!fp32_cell_id(f, g, cid)) {
                acc.fallback = 1;
                continue;
            }
            atomicAdd(&cell_counts[cid], 1);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float fa = fabsf(f[c]);
                const float err =
                    e + (im.is_zero ? 0.0f : (im.sh_err_f[c] + 0x1p-23f * fa)) + 0x1p-120f;
                acc.max_err = fmaxf(acc.max_err, err);
                acc.max_mag = fmaxf(acc.max_mag, fa);
            }
        }
    }
    using BlockReduce = cub::BlockReduce<ErrMagAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const ErrMagAcc reduced = BlockReduce(smem).Reduce(acc, ErrMagOp{});
    if (threadIdx.x == 0) {
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        if (isfinite(reduced.max_err)) {
            atomicMax(&summary->max_err_ord,
                      double_to_ordered(static_cast<double>(reduced.max_err)));
        }
        if (isfinite(reduced.max_mag)) {
            atomicMax(&summary->max_mag_ord,
                      double_to_ordered(static_cast<double>(reduced.max_mag)));
        }
    }
}

template <bool WriteTc = false>
__global__ void scatter_unified_halo_kernel(
    const float4* __restrict__ w_f4, const int4* __restrict__ wraps4, int64_t count,
    const GpuImage* __restrict__ images, int num_images, GridGeom g,
    int32_t* __restrict__ cell_cursor, SortedFmid* __restrict__ sorted_fmid,
    SortedPubImg* __restrict__ sorted_pub_img, int32_t* __restrict__ zero_ords,
    int32_t* __restrict__ zero_cursor, uint4* __restrict__ sorted_tc_b = nullptr) {
    __shared__ GpuImage smem_images[kSmemImages];
    if (num_images <= kSmemImages) {
        for (int k = threadIdx.x; k < num_images; k += blockDim.x) {
            smem_images[k] = images[k];
        }
        __syncthreads();
    }
    const GpuImage* img_ptr = num_images <= kSmemImages ? smem_images : images;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float4 wf = w_f4[i];
        const int4 wr = wraps4[i];
        const float e = wf.w;
        const float w0_lo = __fsub_rd(wf.x, e);
        const float w0_hi = __fadd_ru(wf.x, e);
        const float w1_lo = __fsub_rd(wf.y, e);
        const float w1_hi = __fadd_ru(wf.y, e);
        const float w2_lo = __fsub_rd(wf.z, e);
        const float w2_hi = __fadd_ru(wf.z, e);

        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = img_ptr[k];
            if (!im.is_zero &&
                (w0_hi < im.cut_lo_f[0] || w0_lo > im.cut_hi_f[0] || w1_hi < im.cut_lo_f[1] ||
                 w1_lo > im.cut_hi_f[1] || w2_hi < im.cut_lo_f[2] || w2_lo > im.cut_hi_f[2])) {
                continue;
            }
            const float f[3] = {im.is_zero ? wf.x : (wf.x + im.sh_mid_f[0]),
                                im.is_zero ? wf.y : (wf.y + im.sh_mid_f[1]),
                                im.is_zero ? wf.z : (wf.z + im.sh_mid_f[2])};
            int32_t bx = 0, by = 0, bz = 0, cid = 0;
            if (!fp32_cell_id_3d(f, g, bx, by, bz, cid)) {
                continue;
            }
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
            sorted_pub_img[pos] = SortedPubImg{im.img[0] - wr.x, im.img[1] - wr.y, im.img[2] - wr.z,
                                               im.is_zero ? 1 : 0};
            if constexpr (WriteTc) {
                const char4 q = quantize_cell_local_s8(f, g, bx, by, bz);
                sorted_tc_b[pos] = pack_tc_s8_b_col(q.x, q.y, q.z);
            }
            if (im.is_zero) {
                const int32_t zpos = warp_atomic_add_i32(zero_cursor);
                zero_ords[zpos] = pos;
            }
        }
    }
}

// Stack-free fast geometry helper for hot search kernels (never instantiates
// the 272-byte arbitrary-precision Component buffer). Returns false on rare
// cancellation/overflow/extreme-exponent pairs so callers can route them to
// d_ambig -> refine_dense_kernel for exact integer displacement.
template <class T>
__device__ __forceinline__ bool
try_compute_fast_geometry(const T sp[3], const T tp[3], const DenseSearchParams& params,
                          const int64_t (&shift)[3], bool zero_shift, T (&vec_out)[3], T& dist_out,
                          bool need_dist) {
    if constexpr (std::is_same_v<T, float>) {
        if (zero_shift) {
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                const float df = tp[axis] - sp[axis];
                if (!isfinite(df)) {
                    return false;
                }
                vec_out[axis] = df;
            }
        } else {
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                float lo = __fsub_rd(tp[axis], sp[axis]);
                float hi = __fsub_ru(tp[axis], sp[axis]);
#pragma unroll
                for (int row = 0; row < 3; ++row) {
                    if (shift[row] != 0) {
                        const float factor = static_cast<float>(shift[row]);
                        if (static_cast<int64_t>(factor) != shift[row]) {
                            return false;
                        }
                        lo = __fmaf_rd(factor, params.cell_f[3 * row + axis], lo);
                        hi = __fmaf_ru(factor, params.cell_f[3 * row + axis], hi);
                    }
                }
                if (!isfinite(lo) || !isfinite(hi)) {
                    return false;
                }
                const float mag = fmaxf(fabsf(lo), fabsf(hi));
                if (lo != hi && fabsf(hi - lo) > 0x1p-21f * mag) {
                    return false;
                }
                vec_out[axis] = 0.5f * (lo + hi);
            }
        }
        if (need_dist) {
            const float max_abs =
                fmaxf(fabsf(vec_out[0]), fmaxf(fabsf(vec_out[1]), fabsf(vec_out[2])));
            if (max_abs == 0.0f) {
                dist_out = 0.0f;
            } else if (max_abs >= 0x1p-60f && max_abs <= 0x1p60f) {
                dist_out = sqrtf(vec_out[0] * vec_out[0] + vec_out[1] * vec_out[1] +
                                 vec_out[2] * vec_out[2]);
            } else {
                return false;
            }
        }
        return true;
    } else {
        if (zero_shift) {
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                const double dd = tp[axis] - sp[axis];
                if (!isfinite(dd)) {
                    return false;
                }
                vec_out[axis] = dd;
            }
        } else {
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                double lo = __dsub_rd(tp[axis], sp[axis]);
                double hi = __dsub_ru(tp[axis], sp[axis]);
#pragma unroll
                for (int row = 0; row < 3; ++row) {
                    if (shift[row] != 0) {
                        const double factor = static_cast<double>(shift[row]);
                        if (static_cast<int64_t>(factor) != shift[row]) {
                            return false;
                        }
                        lo = __fma_rd(factor, params.cell[3 * row + axis], lo);
                        hi = __fma_ru(factor, params.cell[3 * row + axis], hi);
                    }
                }
                if (!isfinite(lo) || !isfinite(hi)) {
                    return false;
                }
                if (lo == hi) {
                    vec_out[axis] = lo;
                } else {
                    const double mag = fmax(fabs(lo), fabs(hi));
                    if (fabs(hi - lo) > 0x1p-50 * mag) {
                        return false;
                    }
                    vec_out[axis] = 0.5 * lo + 0.5 * hi;
                }
            }
        }
        if (need_dist) {
            const double max_abs = fmax(fabs(vec_out[0]), fmax(fabs(vec_out[1]), fabs(vec_out[2])));
            if (max_abs == 0.0) {
                dist_out = 0.0;
            } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                dist_out = sqrt(vec_out[0] * vec_out[0] + vec_out[1] * vec_out[1] +
                                vec_out[2] * vec_out[2]);
            } else {
                return false;
            }
        }
        return true;
    }
}

template <class T>
__device__ __forceinline__ void
write_soa_edge_vals(const DenseSearchParams& params, int32_t s, int32_t t,
                    const int64_t (&shift)[3], const T (&d)[3], T dist, uint64_t pos,
                    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
                    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
                    T* __restrict__ out_distances, int* __restrict__ bad_shift) {
    out_source[pos] = params.structure_offset + static_cast<int64_t>(s);
    out_target[pos] = params.structure_offset + static_cast<int64_t>(t);
    if (out_shifts != nullptr) {
        bool valid = true;
        int32_t s32[3] = {0, 0, 0};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (shift[a] < INT32_MIN || shift[a] > INT32_MAX) {
                valid = false;
            } else {
                s32[a] = static_cast<int32_t>(shift[a]);
            }
        }
        if (!valid) {
            atomicExch(bad_shift, 1);
        }
        out_shifts[3 * pos] = s32[0];
        out_shifts[3 * pos + 1] = s32[1];
        out_shifts[3 * pos + 2] = s32[2];
    }
    if (params.need_vectors) {
        out_vectors[3 * pos] = d[0];
        out_vectors[3 * pos + 1] = d[1];
        out_vectors[3 * pos + 2] = d[2];
    }
    if (params.need_distances) {
        out_distances[pos] = dist;
    }
}

template <class T>
__device__ __forceinline__ void
write_soa_pair_vals(const DenseSearchParams& params, int32_t s, int32_t t,
                    const int64_t (&shift)[3], const T (&d)[3], T dist, uint64_t pos,
                    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
                    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
                    T* __restrict__ out_distances, int* __restrict__ bad_shift) {
    const int64_t s_id = params.structure_offset + static_cast<int64_t>(s);
    const int64_t t_id = params.structure_offset + static_cast<int64_t>(t);
    out_source[pos] = s_id;
    out_target[pos] = t_id;
    out_source[pos + 1] = t_id;
    out_target[pos + 1] = s_id;
    if (out_shifts != nullptr) {
        bool valid = true;
        int32_t s32[3] = {0, 0, 0};
        int32_t n32[3] = {0, 0, 0};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const int64_t v = shift[a];
            const int64_t nv = -v;
            if (v < INT32_MIN || v > INT32_MAX || nv < INT32_MIN || nv > INT32_MAX) {
                valid = false;
            } else {
                s32[a] = static_cast<int32_t>(v);
                n32[a] = static_cast<int32_t>(nv);
            }
        }
        if (!valid) {
            atomicExch(bad_shift, 1);
        }
        out_shifts[3 * pos] = s32[0];
        out_shifts[3 * pos + 1] = s32[1];
        out_shifts[3 * pos + 2] = s32[2];
        out_shifts[3 * (pos + 1)] = n32[0];
        out_shifts[3 * (pos + 1) + 1] = n32[1];
        out_shifts[3 * (pos + 1) + 2] = n32[2];
    }
    if (params.need_vectors) {
        out_vectors[3 * pos] = d[0];
        out_vectors[3 * pos + 1] = d[1];
        out_vectors[3 * pos + 2] = d[2];
        out_vectors[3 * (pos + 1)] = -d[0];
        out_vectors[3 * (pos + 1) + 1] = -d[1];
        out_vectors[3 * (pos + 1) + 2] = -d[2];
    }
    if (params.need_distances) {
        out_distances[pos] = dist;
        out_distances[pos + 1] = dist;
    }
}

// Precision-mode geometry reconstruction (full exact fallback, used by
// refine_dense_kernel only so hot search kernels remain stack-free).
template <class T>
__device__ __forceinline__ void
compute_edge_geometry(const T* __restrict__ positions, const DenseSearchParams& params, int32_t s,
                      int32_t t, const int64_t (&shift)[3], T (&vec_out)[3], T& dist_out,
                      bool need_dist) {
    const int64_t s64 = static_cast<int64_t>(s);
    const int64_t t64 = static_cast<int64_t>(t);
    if constexpr (std::is_same_v<T, float>) {
        const float sp_f[3] = {positions[3 * s64], positions[3 * s64 + 1], positions[3 * s64 + 2]};
        const float tp_f[3] = {positions[3 * t64], positions[3 * t64 + 1], positions[3 * t64 + 2]};
        const bool zero_shift = shift[0] == 0 && shift[1] == 0 && shift[2] == 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (zero_shift) {
                const float df = tp_f[axis] - sp_f[axis];
                if (isfinite(df)) {
                    vec_out[axis] = df;
                    continue;
                }
            } else {
                float lo = __fsub_rd(tp_f[axis], sp_f[axis]);
                float hi = __fsub_ru(tp_f[axis], sp_f[axis]);
                bool exact_shift = true;
                for (int row = 0; row < 3; ++row) {
                    if (shift[row] != 0) {
                        const float factor = static_cast<float>(shift[row]);
                        if (static_cast<int64_t>(factor) == shift[row]) {
                            lo = __fmaf_rd(factor, params.cell_f[3 * row + axis], lo);
                            hi = __fmaf_ru(factor, params.cell_f[3 * row + axis], hi);
                        } else {
                            exact_shift = false;
                            break;
                        }
                    }
                }
                if (exact_shift && isfinite(lo) && isfinite(hi)) {
                    const float mag = fmaxf(fabsf(lo), fabsf(hi));
                    if (lo == hi || fabsf(hi - lo) <= 0x1p-21f * mag) {
                        vec_out[axis] = 0.5f * (lo + hi);
                        continue;
                    }
                }
            }
            const double sp[3] = {static_cast<double>(sp_f[0]), static_cast<double>(sp_f[1]),
                                  static_cast<double>(sp_f[2])};
            const double tp[3] = {static_cast<double>(tp_f[0]), static_cast<double>(tp_f[1]),
                                  static_cast<double>(tp_f[2])};
            vec_out[axis] =
                static_cast<float>(as_double(displacement(sp, tp, params.cell, shift, axis)));
        }
        if (need_dist) {
            const float max_abs =
                fmaxf(fabsf(vec_out[0]), fmaxf(fabsf(vec_out[1]), fabsf(vec_out[2])));
            if (max_abs == 0.0f) {
                dist_out = 0.0f;
            } else if (max_abs >= 0x1p-60f && max_abs <= 0x1p60f) {
                dist_out = sqrtf(vec_out[0] * vec_out[0] + vec_out[1] * vec_out[1] +
                                 vec_out[2] * vec_out[2]);
            } else {
                dist_out = static_cast<float>(
                    hypot(hypot(static_cast<double>(vec_out[0]), static_cast<double>(vec_out[1])),
                          static_cast<double>(vec_out[2])));
            }
        }
    } else {
        const double sp[3] = {positions[3 * s64], positions[3 * s64 + 1], positions[3 * s64 + 2]};
        const double tp[3] = {positions[3 * t64], positions[3 * t64 + 1], positions[3 * t64 + 2]};
        for (int axis = 0; axis < 3; ++axis) {
            vec_out[axis] = fast_or_exact_displacement(sp, tp, params.cell, shift, axis);
        }
        if (need_dist) {
            const double max_abs = fmax(fabs(vec_out[0]), fmax(fabs(vec_out[1]), fabs(vec_out[2])));
            if (max_abs == 0.0) {
                dist_out = 0.0;
            } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                dist_out = sqrt(vec_out[0] * vec_out[0] + vec_out[1] * vec_out[1] +
                                vec_out[2] * vec_out[2]);
            } else {
                dist_out = hypot(hypot(vec_out[0], vec_out[1]), vec_out[2]);
            }
        }
    }
}

template <class T>
__device__ __forceinline__ void
emit_soa_edge(const T* __restrict__ positions, const DenseSearchParams& params, int32_t s,
              int32_t t, const int64_t (&shift)[3], uint64_t pos, int64_t* __restrict__ out_source,
              int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts,
              T* __restrict__ out_vectors, T* __restrict__ out_distances,
              int* __restrict__ bad_shift) {
    out_source[pos] = params.structure_offset + static_cast<int64_t>(s);
    out_target[pos] = params.structure_offset + static_cast<int64_t>(t);
    if (out_shifts != nullptr) {
        bool valid = true;
        int32_t s32[3] = {0, 0, 0};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (shift[a] < INT32_MIN || shift[a] > INT32_MAX) {
                valid = false;
            } else {
                s32[a] = static_cast<int32_t>(shift[a]);
            }
        }
        if (!valid) {
            atomicExch(bad_shift, 1);
        }
        out_shifts[3 * pos] = s32[0];
        out_shifts[3 * pos + 1] = s32[1];
        out_shifts[3 * pos + 2] = s32[2];
    }
    if (params.need_vectors || params.need_distances) {
        T d[3];
        T dist = T{0};
        compute_edge_geometry<T>(positions, params, s, t, shift, d, dist, params.need_distances);
        if (params.need_vectors) {
            out_vectors[3 * pos] = d[0];
            out_vectors[3 * pos + 1] = d[1];
            out_vectors[3 * pos + 2] = d[2];
        }
        if (params.need_distances) {
            out_distances[pos] = dist;
        }
    }
}

template <class T>
__device__ __forceinline__ void
emit_soa_pair(const T* __restrict__ positions, const DenseSearchParams& params, int32_t s,
              int32_t t, const int64_t (&shift)[3], uint64_t pos, int64_t* __restrict__ out_source,
              int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts,
              T* __restrict__ out_vectors, T* __restrict__ out_distances,
              int* __restrict__ bad_shift) {
    const int64_t s_id = params.structure_offset + static_cast<int64_t>(s);
    const int64_t t_id = params.structure_offset + static_cast<int64_t>(t);
    out_source[pos] = s_id;
    out_target[pos] = t_id;
    out_source[pos + 1] = t_id;
    out_target[pos + 1] = s_id;

    if (out_shifts != nullptr) {
        bool valid = true;
        int32_t s32[3] = {0, 0, 0};
        int32_t n32[3] = {0, 0, 0};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const int64_t v = shift[a];
            const int64_t nv = -v;
            if (v < INT32_MIN || v > INT32_MAX || nv < INT32_MIN || nv > INT32_MAX) {
                valid = false;
            } else {
                s32[a] = static_cast<int32_t>(v);
                n32[a] = static_cast<int32_t>(nv);
            }
        }
        if (!valid) {
            atomicExch(bad_shift, 1);
        }
        out_shifts[3 * pos] = s32[0];
        out_shifts[3 * pos + 1] = s32[1];
        out_shifts[3 * pos + 2] = s32[2];
        out_shifts[3 * (pos + 1)] = n32[0];
        out_shifts[3 * (pos + 1) + 1] = n32[1];
        out_shifts[3 * (pos + 1) + 2] = n32[2];
    }

    if (params.need_vectors || params.need_distances) {
        T d[3];
        T dist = T{0};
        compute_edge_geometry<T>(positions, params, s, t, shift, d, dist, params.need_distances);
        if (params.need_vectors) {
            out_vectors[3 * pos] = d[0];
            out_vectors[3 * pos + 1] = d[1];
            out_vectors[3 * pos + 2] = d[2];
            out_vectors[3 * (pos + 1)] = -d[0];
            out_vectors[3 * (pos + 1) + 1] = -d[1];
            out_vectors[3 * (pos + 1) + 2] = -d[2];
        }
        if (params.need_distances) {
            out_distances[pos] = dist;
            out_distances[pos + 1] = dist;
        }
    }
}

// Half-shell search for central image k == (0,0,0) (0P and split-periodic Core):
// - Stack-free (0 B local stack, low register count -> high SM occupancy):
//   never instantiates filter() or arbitrary-precision displacement() in the
//   hot kernel; boundary-band or cancellation pairs are pushed to d_ambig.
// - Buffers up to 8 accepted neighbor ordinals per thread in bank-conflict-free
//   shared memory for the zero-wrap fast path EVEN WHEN vectors/distances are
//   requested, flushing ONCE at thread exit via 1 warp-aggregated reserve!
// - Zero random positions[] gathers: FP32 uses exact SortedFmid directly when
//   origin == 0; FP64 uses cell-sorted SortedPosD (L1-hot).
template <class T, bool HasWraps, bool HalfList>
__global__ void search_core_halfshell_kernel(
    const T* __restrict__ positions, const int4* __restrict__ wraps4,
    const SortedFmid* __restrict__ sorted_fmid, const SortedPosD* __restrict__ sorted_pos_d,
    const int32_t* __restrict__ cell_start, int64_t first_idx, int64_t batch_n,
    DenseSearchParams params, int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    constexpr int kRegBuf = 8;
    __shared__ int32_t smem_idx[HasWraps ? 1 : kRegBuf][kBlock];
    int reg_n = 0;
    int32_t s = 0;
    float sm[3] = {0.0f, 0.0f, 0.0f};
    T sp_local[3] = {T{0}, T{0}, T{0}};
    int64_t visited = 0;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active_thread = tid < batch_n;
    const bool use_reg_buf = !HasWraps;
    const bool need_geom = params.need_vectors || params.need_distances;

    auto write_buffered_edges = [&](unsigned long long base, int n_items) {
        const int64_t s_id = params.structure_offset + static_cast<int64_t>(s);
        for (int k = 0; k < n_items; ++k) {
            const int32_t idx = smem_idx[k][threadIdx.x];
            const SortedFmid tm = sorted_fmid[idx];
            const int32_t t = tm.atom;
            const int64_t t_id = params.structure_offset + static_cast<int64_t>(t);
            T d[3] = {T{0}, T{0}, T{0}};
            T dist = T{0};
            if (need_geom) {
                if constexpr (std::is_same_v<T, float>) {
                    if (params.exact_fmid_coords) {
                        d[0] = tm.x - sm[0];
                        d[1] = tm.y - sm[1];
                        d[2] = tm.z - sm[2];
                    } else {
                        const int64_t t64 = static_cast<int64_t>(t);
                        d[0] = positions[3 * t64] - sp_local[0];
                        d[1] = positions[3 * t64 + 1] - sp_local[1];
                        d[2] = positions[3 * t64 + 2] - sp_local[2];
                    }
                    if (params.need_distances) {
                        const float max_abs = fmaxf(fabsf(d[0]), fmaxf(fabsf(d[1]), fabsf(d[2])));
                        if (max_abs == 0.0f) {
                            dist = 0.0f;
                        } else if (max_abs >= 0x1p-60f && max_abs <= 0x1p60f) {
                            dist = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        } else {
                            dist = static_cast<float>(
                                hypot(hypot(static_cast<double>(d[0]), static_cast<double>(d[1])),
                                      static_cast<double>(d[2])));
                        }
                    }
                } else {
                    if (sorted_pos_d != nullptr) {
                        const SortedPosD tp = sorted_pos_d[idx];
                        d[0] = tp.x - sp_local[0];
                        d[1] = tp.y - sp_local[1];
                        d[2] = tp.z - sp_local[2];
                    } else {
                        const int64_t t64 = static_cast<int64_t>(t);
                        d[0] = positions[3 * t64] - sp_local[0];
                        d[1] = positions[3 * t64 + 1] - sp_local[1];
                        d[2] = positions[3 * t64 + 2] - sp_local[2];
                    }
                    if (params.need_distances) {
                        const double max_abs = fmax(fabs(d[0]), fmax(fabs(d[1]), fabs(d[2])));
                        if (max_abs == 0.0) {
                            dist = 0.0;
                        } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                            dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        } else {
                            dist = hypot(hypot(d[0], d[1]), d[2]);
                        }
                    }
                }
            }
            if constexpr (HalfList) {
                const uint64_t p = base + static_cast<uint64_t>(k);
                const bool swap_st = t_id < s_id;
                out_source[p] = swap_st ? t_id : s_id;
                out_target[p] = swap_st ? s_id : t_id;
                if (out_shifts != nullptr) {
                    out_shifts[3 * p] = 0;
                    out_shifts[3 * p + 1] = 0;
                    out_shifts[3 * p + 2] = 0;
                }
                if (params.need_vectors) {
                    out_vectors[3 * p] = swap_st ? -d[0] : d[0];
                    out_vectors[3 * p + 1] = swap_st ? -d[1] : d[1];
                    out_vectors[3 * p + 2] = swap_st ? -d[2] : d[2];
                }
                if (params.need_distances) {
                    out_distances[p] = dist;
                }
            } else {
                const uint64_t p = base + 2ULL * static_cast<uint64_t>(k);
                out_source[p] = s_id;
                out_target[p] = t_id;
                out_source[p + 1] = t_id;
                out_target[p + 1] = s_id;
                if (out_shifts != nullptr) {
                    out_shifts[3 * p] = 0;
                    out_shifts[3 * p + 1] = 0;
                    out_shifts[3 * p + 2] = 0;
                    out_shifts[3 * (p + 1)] = 0;
                    out_shifts[3 * (p + 1) + 1] = 0;
                    out_shifts[3 * (p + 1) + 2] = 0;
                }
                if (params.need_vectors) {
                    out_vectors[3 * p] = d[0];
                    out_vectors[3 * p + 1] = d[1];
                    out_vectors[3 * p + 2] = d[2];
                    out_vectors[3 * (p + 1)] = -d[0];
                    out_vectors[3 * (p + 1) + 1] = -d[1];
                    out_vectors[3 * (p + 1) + 2] = -d[2];
                }
                if (params.need_distances) {
                    out_distances[p] = dist;
                    out_distances[p + 1] = dist;
                }
            }
        }
    };

    if (active_thread) {
        const int64_t ord = first_idx + tid;
        const SortedFmid sf = sorted_fmid[ord];
        s = sf.atom;
        sm[0] = sf.x;
        sm[1] = sf.y;
        sm[2] = sf.z;
        const int64_t s64 = static_cast<int64_t>(s);
        if (need_geom) {
            if constexpr (std::is_same_v<T, float>) {
                if (params.exact_fmid_coords && !HasWraps) {
                    sp_local[0] = sm[0];
                    sp_local[1] = sm[1];
                    sp_local[2] = sm[2];
                } else {
                    sp_local[0] = positions[3 * s64];
                    sp_local[1] = positions[3 * s64 + 1];
                    sp_local[2] = positions[3 * s64 + 2];
                }
            } else {
                if (sorted_pos_d != nullptr) {
                    const SortedPosD sp = sorted_pos_d[ord];
                    sp_local[0] = sp.x;
                    sp_local[1] = sp.y;
                    sp_local[2] = sp.z;
                } else {
                    sp_local[0] = positions[3 * s64];
                    sp_local[1] = positions[3 * s64 + 1];
                    sp_local[2] = positions[3 * s64 + 2];
                }
            }
        }
        int4 sw{0, 0, 0, 0};
        if constexpr (HasWraps) {
            sw = wraps4[s64];
        }

        if (params.include_self) {
            ++visited;
            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
            if (pos < static_cast<unsigned long long>(out_cap)) {
                const int64_t zshift[3] = {0, 0, 0};
                const T zd[3] = {T{0}, T{0}, T{0}};
                write_soa_edge_vals<T>(params, s, s, zshift, zd, T{0}, pos, out_source, out_target,
                                       out_shifts, out_vectors, out_distances, bad_shift);
            } else {
                atomicExch(&status[3], 1ULL);
            }
        }

        const int32_t cx = __float2int_rd(__fmul_rn(sm[0], params.inv_bin_f)) - params.grid_lo[0];
        const int32_t cy = __float2int_rd(__fmul_rn(sm[1], params.inv_bin_f)) - params.grid_lo[1];
        const int32_t cz = __float2int_rd(__fmul_rn(sm[2], params.inv_bin_f)) - params.grid_lo[2];

        int32_t lo[3];
        int32_t hi[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float rlo = __fsub_rd(sm[c], params.r_pad_f);
            const float rhi = __fadd_ru(sm[c], params.r_pad_f);
            const int32_t qlo =
                __float2int_rd(__fmul_rn(rlo, params.inv_bin_f)) - params.grid_lo[c];
            const int32_t qhi =
                __float2int_rd(__fmul_rn(rhi, params.inv_bin_f)) - params.grid_lo[c];
            lo[c] = max(0, qlo);
            hi[c] = min(params.grid_dim[c] - 1, qhi);
        }

        const int32_t dy = params.grid_dim[1];
        const int32_t dz = params.grid_dim[2];
        const float rej_r2 = params.fast_reject_r2;
        const float acc_r2 = params.fast_accept_r2;
        bool aborted = false;

        auto flush_reg_overflow = [&]() -> bool {
            const unsigned int mult = HalfList ? 1U : 2U;
            const unsigned int need = static_cast<unsigned int>(reg_n) * mult;
            const unsigned long long base =
                atomicAdd(&status[2], static_cast<unsigned long long>(need));
            if (base + need > static_cast<unsigned long long>(out_cap)) {
                atomicExch(&status[3], 1ULL);
                reg_n = 0;
                return false;
            }
            write_buffered_edges(base, reg_n);
            reg_n = 0;
            return true;
        };

        auto scan_range = [&](int32_t begin, int32_t end) {
            if (begin >= end) {
                return;
            }
            visited += static_cast<int64_t>(end - begin) * (HalfList ? 1 : 2);
            for (int32_t idx = begin; idx < end; ++idx) {
                const SortedFmid tm = sorted_fmid[idx];
                const float dx = tm.x - sm[0];
                const float dy_f = tm.y - sm[1];
                const float dz_f = tm.z - sm[2];
                const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                if (d2 > rej_r2) {
                    continue;
                }
                const int32_t t = tm.atom;
                const bool fast_acc = d2 < acc_r2;
                if constexpr (!HasWraps) {
                    if (fast_acc) {
                        smem_idx[reg_n++][threadIdx.x] = idx;
                        if (reg_n == kRegBuf) {
                            if (!flush_reg_overflow()) {
                                aborted = true;
                                return;
                            }
                        }
                        continue;
                    }
                    const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                    if (pos < static_cast<unsigned long long>(ambig_cap)) {
                        if constexpr (HalfList) {
                            const bool swap_st = t < s;
                            ambig_out[pos] =
                                AmbiguousPair{swap_st ? t : s, swap_st ? s : t, {0, 0, 0}, 0U};
                        } else {
                            ambig_out[pos] = AmbiguousPair{s, t, {0, 0, 0}, 1U};
                        }
                    } else {
                        atomicExch(&status[3], 1ULL);
                        aborted = true;
                        return;
                    }
                } else {
                    const int4 tw = wraps4[static_cast<int64_t>(t)];
                    const int64_t shift[3] = {
                        static_cast<int64_t>(sw.x) - static_cast<int64_t>(tw.x),
                        static_cast<int64_t>(sw.y) - static_cast<int64_t>(tw.y),
                        static_cast<int64_t>(sw.z) - static_cast<int64_t>(tw.z)};
                    const bool zshift = (shift[0] | shift[1] | shift[2]) == 0;
                    bool defer_ambig = !fast_acc;
                    T d_out[3] = {T{0}, T{0}, T{0}};
                    T dist_out = T{0};
                    if (!defer_ambig && need_geom) {
                        T tp_local[3];
                        if constexpr (std::is_same_v<T, double>) {
                            if (sorted_pos_d != nullptr) {
                                const SortedPosD tp = sorted_pos_d[idx];
                                tp_local[0] = tp.x;
                                tp_local[1] = tp.y;
                                tp_local[2] = tp.z;
                            } else {
                                const int64_t t64 = static_cast<int64_t>(t);
                                tp_local[0] = positions[3 * t64];
                                tp_local[1] = positions[3 * t64 + 1];
                                tp_local[2] = positions[3 * t64 + 2];
                            }
                        } else {
                            const int64_t t64 = static_cast<int64_t>(t);
                            tp_local[0] = positions[3 * t64];
                            tp_local[1] = positions[3 * t64 + 1];
                            tp_local[2] = positions[3 * t64 + 2];
                        }
                        if (!try_compute_fast_geometry<T>(sp_local, tp_local, params, shift, zshift,
                                                          d_out, dist_out, params.need_distances)) {
                            defer_ambig = true;
                        }
                    }
                    if (!defer_ambig) {
                        if constexpr (HalfList) {
                            const bool swap_st = t < s;
                            const int32_t a = swap_st ? t : s;
                            const int32_t b = swap_st ? s : t;
                            const int64_t hshift[3] = {swap_st ? -shift[0] : shift[0],
                                                       swap_st ? -shift[1] : shift[1],
                                                       swap_st ? -shift[2] : shift[2]};
                            const T hd[3] = {swap_st ? -d_out[0] : d_out[0],
                                             swap_st ? -d_out[1] : d_out[1],
                                             swap_st ? -d_out[2] : d_out[2]};
                            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                write_soa_edge_vals<T>(params, a, b, hshift, hd, dist_out, pos,
                                                       out_source, out_target, out_shifts,
                                                       out_vectors, out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                return;
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                            if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out, pos,
                                                       out_source, out_target, out_shifts,
                                                       out_vectors, out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                return;
                            }
                        }
                    } else {
                        const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                        if (pos < static_cast<unsigned long long>(ambig_cap)) {
                            if constexpr (HalfList) {
                                const bool swap_st = t < s;
                                ambig_out[pos] = AmbiguousPair{swap_st ? t : s,
                                                               swap_st ? s : t,
                                                               {swap_st ? -shift[0] : shift[0],
                                                                swap_st ? -shift[1] : shift[1],
                                                                swap_st ? -shift[2] : shift[2]},
                                                               0U};
                            } else {
                                ambig_out[pos] =
                                    AmbiguousPair{s, t, {shift[0], shift[1], shift[2]}, 1U};
                            }
                        } else {
                            atomicExch(&status[3], 1ULL);
                            aborted = true;
                            return;
                        }
                    }
                }
            }
        };

        // 1. Same (cx, cy), same cell after ord + forward z cells.
        if (!aborted && cz <= hi[2]) {
            const int32_t row_base = (cx * dy + cy) * dz;
            scan_range(static_cast<int32_t>(ord) + 1, cell_start[row_base + hi[2] + 1]);
        }
        // 2. Same cx, y > cy.
        for (int32_t y = cy + 1; y <= hi[1] && !aborted; ++y) {
            const int32_t row_base = (cx * dy + y) * dz;
            scan_range(cell_start[row_base + lo[2]], cell_start[row_base + hi[2] + 1]);
        }
        // 3. Forward x > cx.
        for (int32_t x = cx + 1; x <= hi[0] && !aborted; ++x) {
            const int32_t x_base = x * dy;
            for (int32_t y = lo[1]; y <= hi[1] && !aborted; ++y) {
                const int32_t row_base = (x_base + y) * dz;
                scan_range(cell_start[row_base + lo[2]], cell_start[row_base + hi[2] + 1]);
            }
        }
    }

    // Single warp-aggregated flush for all buffered edges across all 32 lanes!
    if (use_reg_buf) {
        const unsigned int mult = HalfList ? 1U : 2U;
        const unsigned int need = static_cast<unsigned int>(reg_n) * mult;
        const unsigned long long base = warp_reserve_full(&status[2], need);
        if (reg_n > 0) {
            if (base + need > static_cast<unsigned long long>(out_cap)) {
                atomicExch(&status[3], 1ULL);
            } else {
                write_buffered_edges(base, reg_n);
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

template <class T, bool HalfList>
__global__ void search_halo_only_kernel(
    const T* __restrict__ positions, const float4* __restrict__ w_f4,
    const int4* __restrict__ wraps4, const int32_t* __restrict__ boundary_atoms,
    const SortedFmid* __restrict__ halo_fmid, const SortedPubImg* __restrict__ halo_pub_img,
    const int32_t* __restrict__ halo_cell_start, int64_t first_idx, int64_t batch_n,
    DenseSearchParams params, int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    int64_t visited = 0;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < batch_n) {
        const int32_t s = boundary_atoms[first_idx + tid];
        const int64_t s64 = static_cast<int64_t>(s);
        const float4 sf = w_f4[s64];
        const float sm[3] = {sf.x, sf.y, sf.z};
        const bool need_geom = params.need_vectors || params.need_distances;
        T sp_local[3] = {T{0}, T{0}, T{0}};
        if (need_geom) {
            sp_local[0] = positions[3 * s64];
            sp_local[1] = positions[3 * s64 + 1];
            sp_local[2] = positions[3 * s64 + 2];
        }

        int32_t lo[3];
        int32_t hi[3];
        bool empty_query = false;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float rlo = __fsub_rd(sm[c], params.r_pad_f);
            const float rhi = __fadd_ru(sm[c], params.r_pad_f);
            const int32_t qlo =
                __float2int_rd(__fmul_rn(rlo, params.inv_bin_f)) - params.grid_lo[c];
            const int32_t qhi =
                __float2int_rd(__fmul_rn(rhi, params.inv_bin_f)) - params.grid_lo[c];
            if (qhi < 0 || qlo >= params.grid_dim[c]) {
                empty_query = true;
                break;
            }
            lo[c] = max(0, qlo);
            hi[c] = min(params.grid_dim[c] - 1, qhi);
        }

        if (!empty_query) {
            const int4 sw = wraps4[s64];
            const int32_t dy = params.grid_dim[1];
            const int32_t dz = params.grid_dim[2];
            const float rej_r2 = params.fast_reject_r2;
            const float acc_r2 = params.fast_accept_r2;
            bool aborted = false;

            for (int32_t x = lo[0]; x <= hi[0] && !aborted; ++x) {
                const int32_t x_base = x * dy;
                for (int32_t y = lo[1]; y <= hi[1] && !aborted; ++y) {
                    const int32_t row_base = (x_base + y) * dz;
                    const int32_t begin = halo_cell_start[row_base + lo[2]];
                    const int32_t end = halo_cell_start[row_base + hi[2] + 1];
                    for (int32_t idx = begin; idx < end; ++idx) {
                        const SortedFmid tm = halo_fmid[idx];
                        const int32_t t = tm.atom;
                        if (t < s) {
                            continue;
                        }
                        int64_t shift[3];
                        bool shift_loaded = false;
                        if (t == s) {
                            const SortedPubImg pi = halo_pub_img[idx];
                            shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                            shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                            shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                            shift_loaded = true;
                            const int64_t first_nz =
                                shift[0] != 0 ? shift[0] : (shift[1] != 0 ? shift[1] : shift[2]);
                            if (first_nz >= 0) {
                                continue;
                            }
                        }

                        visited += HalfList ? 1 : 2;
                        const float dx = tm.x - sm[0];
                        const float dy_f = tm.y - sm[1];
                        const float dz_f = tm.z - sm[2];
                        const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                        if (d2 > rej_r2) {
                            continue;
                        }
                        if (!shift_loaded) {
                            const SortedPubImg pi = halo_pub_img[idx];
                            shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                            shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                            shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                        }
                        bool defer_ambig = !(d2 < acc_r2);
                        T d_out[3] = {T{0}, T{0}, T{0}};
                        T dist_out = T{0};
                        if (!defer_ambig && need_geom) {
                            const int64_t t64 = static_cast<int64_t>(t);
                            const T tp_local[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                                   positions[3 * t64 + 2]};
                            const bool zshift = (shift[0] | shift[1] | shift[2]) == 0;
                            if (!try_compute_fast_geometry<T>(sp_local, tp_local, params, shift,
                                                              zshift, d_out, dist_out,
                                                              params.need_distances)) {
                                defer_ambig = true;
                            }
                        }
                        if (!defer_ambig) {
                            if constexpr (HalfList) {
                                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                                if (pos < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_edge_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target, out_shifts,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            } else {
                                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target, out_shifts,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                            if (pos < static_cast<unsigned long long>(ambig_cap)) {
                                ambig_out[pos] = AmbiguousPair{
                                    s, t, {shift[0], shift[1], shift[2]}, HalfList ? 0U : 1U};
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

// Unified periodic symmetric search (for multi-image r_c > L): launches ONLY
// over compacted central-image source ordinals (count threads, not node_count!),
// stack-free (0 B local stack) with boundary/cancellation pairs routed to d_ambig.
template <class T, bool HalfList>
__global__ void search_unified_periodic_kernel(
    const T* __restrict__ positions, const int32_t* __restrict__ zero_ords,
    const SortedFmid* __restrict__ sorted_fmid, const SortedPubImg* __restrict__ sorted_pub_img,
    const int32_t* __restrict__ cell_start, int64_t first_idx, int64_t batch_n,
    DenseSearchParams params, int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    int64_t visited = 0;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < batch_n) {
        const int32_t ord = zero_ords[first_idx + tid];
        const SortedPubImg spi = sorted_pub_img[ord];
        const SortedFmid sf = sorted_fmid[ord];
        const int32_t s = sf.atom;
        const int64_t s64 = static_cast<int64_t>(s);
        const float sm[3] = {sf.x, sf.y, sf.z};
        const int32_t sw[3] = {-spi.x, -spi.y, -spi.z};
        const bool need_geom = params.need_vectors || params.need_distances;
        T sp_local[3] = {T{0}, T{0}, T{0}};
        if (need_geom) {
            sp_local[0] = positions[3 * s64];
            sp_local[1] = positions[3 * s64 + 1];
            sp_local[2] = positions[3 * s64 + 2];
        }

        int32_t lo[3];
        int32_t hi[3];
        bool empty_query = false;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float rlo = __fsub_rd(sm[c], params.r_pad_f);
            const float rhi = __fadd_ru(sm[c], params.r_pad_f);
            const int32_t qlo =
                __float2int_rd(__fmul_rn(rlo, params.inv_bin_f)) - params.grid_lo[c];
            const int32_t qhi =
                __float2int_rd(__fmul_rn(rhi, params.inv_bin_f)) - params.grid_lo[c];
            if (qhi < 0 || qlo >= params.grid_dim[c]) {
                empty_query = true;
                break;
            }
            lo[c] = max(0, qlo);
            hi[c] = min(params.grid_dim[c] - 1, qhi);
        }

        if (!empty_query) {
            const int32_t dy = params.grid_dim[1];
            const int32_t dz = params.grid_dim[2];
            const float rej_r2 = params.fast_reject_r2;
            const float acc_r2 = params.fast_accept_r2;
            bool aborted = false;

            for (int32_t x = lo[0]; x <= hi[0] && !aborted; ++x) {
                const int32_t x_base = x * dy;
                for (int32_t y = lo[1]; y <= hi[1] && !aborted; ++y) {
                    const int32_t row_base = (x_base + y) * dz;
                    const int32_t begin = cell_start[row_base + lo[2]];
                    const int32_t end = cell_start[row_base + hi[2] + 1];
                    for (int32_t idx = begin; idx < end; ++idx) {
                        const SortedFmid tm = sorted_fmid[idx];
                        const int32_t t = tm.atom;
                        if (t < s) {
                            continue;
                        }
                        int64_t shift[3];
                        bool shift_loaded = false;
                        bool zero_self = false;
                        if (t == s) {
                            const SortedPubImg pi = sorted_pub_img[idx];
                            shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                            shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                            shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                            shift_loaded = true;
                            if (shift[0] == 0 && shift[1] == 0 && shift[2] == 0) {
                                if (!params.include_self) {
                                    continue;
                                }
                                zero_self = true;
                            } else {
                                const int64_t first_nz =
                                    shift[0] != 0 ? shift[0]
                                                  : (shift[1] != 0 ? shift[1] : shift[2]);
                                if (first_nz > 0) {
                                    continue;
                                }
                            }
                        }

                        if (zero_self) {
                            ++visited;
                            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                const T zd[3] = {T{0}, T{0}, T{0}};
                                write_soa_edge_vals<T>(params, s, s, shift, zd, T{0}, pos,
                                                       out_source, out_target, out_shifts,
                                                       out_vectors, out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                break;
                            }
                            continue;
                        }

                        visited += HalfList ? 1 : 2;
                        const float dx = tm.x - sm[0];
                        const float dy_f = tm.y - sm[1];
                        const float dz_f = tm.z - sm[2];
                        const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                        if (d2 > rej_r2) {
                            continue;
                        }
                        if (!shift_loaded) {
                            const SortedPubImg pi = sorted_pub_img[idx];
                            shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                            shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                            shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                        }
                        bool defer_ambig = !(d2 < acc_r2);
                        T d_out[3] = {T{0}, T{0}, T{0}};
                        T dist_out = T{0};
                        if (!defer_ambig && need_geom) {
                            const int64_t t64 = static_cast<int64_t>(t);
                            const T tp_local[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                                   positions[3 * t64 + 2]};
                            const bool zshift = (shift[0] | shift[1] | shift[2]) == 0;
                            if (!try_compute_fast_geometry<T>(sp_local, tp_local, params, shift,
                                                              zshift, d_out, dist_out,
                                                              params.need_distances)) {
                                defer_ambig = true;
                            }
                        }
                        if (!defer_ambig) {
                            if constexpr (HalfList) {
                                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                                if (pos < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_edge_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target, out_shifts,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            } else {
                                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target, out_shifts,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                            if (pos < static_cast<unsigned long long>(ambig_cap)) {
                                ambig_out[pos] = AmbiguousPair{
                                    s, t, {shift[0], shift[1], shift[2]}, HalfList ? 0U : 1U};
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

template <class T>
__global__ void
refine_dense_kernel(const T* __restrict__ positions, const AmbiguousPair* __restrict__ ambig,
                    int64_t ambig_count, DenseSearchParams params, int64_t* __restrict__ out_source,
                    int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts,
                    T* __restrict__ out_vectors, T* __restrict__ out_distances, int64_t out_cap,
                    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < ambig_count; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const AmbiguousPair p = ambig[idx];
        const int64_t s64 = static_cast<int64_t>(p.source);
        const int64_t t64 = static_cast<int64_t>(p.target);
        const double sp[3] = {static_cast<double>(positions[3 * s64]),
                              static_cast<double>(positions[3 * s64 + 1]),
                              static_cast<double>(positions[3 * s64 + 2])};
        const double tp[3] = {static_cast<double>(positions[3 * t64]),
                              static_cast<double>(positions[3 * t64 + 1]),
                              static_cast<double>(positions[3 * t64 + 2])};
        const int64_t shift[3] = {p.shift[0], p.shift[1], p.shift[2]};
        const Decision fdec = filter(sp, tp, params.cell, shift, params.cutoff);
        bool inside = false;
        if (fdec == Decision::accept) {
            inside = true;
        } else if (fdec == Decision::ambiguous) {
            atomicAdd(&status[4], 1ULL);
            inside = exact_inside(sp, tp, params.cell, shift, params.cutoff);
        }
        if (inside) {
            if (p.emit_both) {
                const unsigned long long pos = atomicAdd(&status[2], 2ULL);
                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                    emit_soa_pair<T>(positions, params, p.source, p.target, shift, pos, out_source,
                                     out_target, out_shifts, out_vectors, out_distances, bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                }
            } else {
                const unsigned long long pos = atomicAdd(&status[2], 1ULL);
                if (pos < static_cast<unsigned long long>(out_cap)) {
                    emit_soa_edge<T>(positions, params, p.source, p.target, shift, pos, out_source,
                                     out_target, out_shifts, out_vectors, out_distances, bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                }
            }
        }
    }
}

inline double compute_domain_volume(const double src_min[3], const double src_max[3],
                                    const std::array<double, 9>& cell, uint32_t active_mask) {
    if (active_mask == 7U) {
        const double det = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                           cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                           cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
        if (std::isfinite(det) && std::abs(det) > 0.0) {
            return std::abs(det);
        }
    }
    double vol = 1.0;
    for (int c = 0; c < 3; ++c) {
        vol *= std::max(src_max[c] - src_min[c], 1.0e-6);
    }
    return vol;
}

inline int64_t estimate_output_capacity(size_t count, double volume, double cutoff, bool half_list,
                                        bool include_self, uint64_t remaining_budget,
                                        uint64_t max_batch_edges) {
    constexpr double kFourThirdsPi = 4.1887902047863909846;
    const double r3 = cutoff * cutoff * cutoff;
    double est = 0.0;
    if (std::isfinite(volume) && volume > 0.0 && std::isfinite(r3)) {
        est = static_cast<double>(count) *
              (static_cast<double>(count) * kFourThirdsPi * r3 / volume) * (half_list ? 0.5 : 1.0);
    }
    if (include_self) {
        est += static_cast<double>(count);
    }
    uint64_t est_u64 = 0;
    if (std::isfinite(est) && est > 0.0) {
        est_u64 = static_cast<uint64_t>(
            std::min<double>(est * 1.6 + 65536.0, static_cast<double>(max_batch_edges)));
    }
    const uint64_t min_cap = count >= 32768U ? std::max<uint64_t>(uint64_t{1} << 21, count * 6ULL)
                                             : std::max<uint64_t>(uint64_t{1} << 14, count * 16ULL);
    const uint64_t desired =
        std::min<uint64_t>(std::max<uint64_t>(min_cap, est_u64), max_batch_edges);
    return static_cast<int64_t>(
        std::min<uint64_t>(std::max<uint64_t>(remaining_budget, 1ULL), desired));
}

inline bool build_grid_geom(const double src_min[3], const double src_max[3], double cutoff,
                            bool periodic, size_t count, const double approx_origin[3], GridGeom& g,
                            uint64_t& total_cells, bool tensor_core = false, double dom_vol = 0.0) {
    const double pad = periodic ? 1.05 * cutoff : 0.05 * cutoff;
    double raw_cells = 1.0;
    for (int c = 0; c < 3; ++c) {
        double ext = 0.0;
        if (periodic) {
            g.origin[c] = approx_origin[c];
            g.origin_f[c] = static_cast<float>(approx_origin[c]);
            ext = (src_max[c] - src_min[c]) + 2.0 * pad;
        } else {
            const double max_abs_c = std::max(std::abs(src_min[c]), std::abs(src_max[c]));
            if (max_abs_c <= std::min(0x1p16 * std::max(cutoff, 1.0), 0x1p18)) {
                g.origin[c] = 0.0;
                g.origin_f[c] = 0.0f;
            } else {
                const double mid = 0.5 * (src_min[c] + src_max[c]);
                const float mid_f = static_cast<float>(mid);
                g.origin[c] = static_cast<double>(mid_f);
                g.origin_f[c] = mid_f;
            }
            ext = (src_max[c] - src_min[c]) + 2.0 * pad;
        }
        raw_cells *= std::max(1.0, ext / cutoff + 4.0);
    }

    // Keep bin_scale = 1.0 up to ~10M cells for scalar search; for sm_80+ INT8
    // Tensor Core search, size coarse cells adaptively toward ~16 atoms/cell
    // (bin_scale in [1.005, 3.0]), shrinking cell_start 5x-27x into L1/L2 while
    // m16n8k32.s8 screens 128 pairs per MMA instruction.
    double bin_scale = 1.0;
    constexpr double kL2Cells = 10'000'000.0;
    constexpr double kMaxIdealCells = 64'000'000.0;
    if (raw_cells > kMaxIdealCells) {
        bin_scale = std::clamp(std::cbrt(raw_cells / kMaxIdealCells), 1.0, 2.0);
    } else if (raw_cells > kL2Cells) {
        bin_scale = std::clamp(std::cbrt(raw_cells / kL2Cells), 1.0, 1.35);
    }
    if (tensor_core && device_supports_tc_s8()) {
        double vol = dom_vol;
        if (!std::isfinite(vol) || vol <= 0.0) {
            vol = 1.0;
            for (int c = 0; c < 3; ++c) {
                vol *= std::max(src_max[c] - src_min[c], 1.0e-6);
            }
        }
        const double r3 = cutoff * cutoff * cutoff;
        const double lambda =
            (std::isfinite(r3) && r3 > 0.0) ? ((static_cast<double>(count) / vol) * r3) : 1.0;
        const double tc_scale = std::clamp(std::cbrt(20.0 / std::max(lambda, 1.0e-12)), 1.005, 3.2);
        bin_scale = std::max(bin_scale, tc_scale);
    }
    const float inv_bin_f = static_cast<float>(1.0 / (bin_scale * cutoff));
    if (!std::isfinite(inv_bin_f) || inv_bin_f <= 0.0f) {
        return false;
    }
    g.inv_bin_f = inv_bin_f;
    total_cells = 1;
    const uint64_t max_cells_est =
        std::min<uint64_t>(kMaxDenseGridCells, std::max<uint64_t>(8ULL * count, 4'194'304ULL));
    for (int c = 0; c < 3; ++c) {
        const double lo_v = (periodic ? src_min[c] : (src_min[c] - g.origin[c])) - pad;
        const double hi_v = (periodic ? src_max[c] : (src_max[c] - g.origin[c])) + pad;
        const double slo = lo_v * static_cast<double>(inv_bin_f);
        const double shi = hi_v * static_cast<double>(inv_bin_f);
        if (!std::isfinite(slo) || !std::isfinite(shi) || std::abs(slo) >= 0x1p21 ||
            std::abs(shi) >= 0x1p21) {
            return false;
        }
        const int32_t glo = static_cast<int32_t>(std::floor(slo)) - 2;
        const int32_t ghi = static_cast<int32_t>(std::floor(shi)) + 2;
        const int64_t span = static_cast<int64_t>(ghi) - static_cast<int64_t>(glo) + 1;
        if (span <= 0 || span > INT32_MAX ||
            static_cast<uint64_t>(span) > max_cells_est / total_cells) {
            return false;
        }
        g.grid_lo[c] = glo;
        g.grid_dim[c] = static_cast<int32_t>(span);
        total_cells *= static_cast<uint64_t>(span);
    }
    return true;
}

inline bool build_fp32_screen_params(double max_err, double max_mag, double cutoff, float& r_pad_f,
                                     bool& fast_fp32, float& fast_reject_r2,
                                     float& fast_accept_r2) {
    (void)max_mag;
    if (!std::isfinite(max_err) || max_err >= 0.25 * cutoff) {
        return false;
    }
    r_pad_f =
        std::nextafter(static_cast<float>(cutoff + 2.0 * max_err * (1.0 + 0x1p-40) + 0x1p-110),
                       std::numeric_limits<float>::infinity());
    if (!std::isfinite(r_pad_f)) {
        return false;
    }
    fast_fp32 = false;
    fast_reject_r2 = 0.0f;
    fast_accept_r2 = -1.0f;
    // Proven IEEE-754 bound on fl(tm - sm) and d2 = fl(dx^2 + dy^2 + dz^2):
    // - |tm.c - sm.c - true_diff_c| <= 2 * max_err
    // - subtraction rounding |fl(tm.c - sm.c) - (tm.c - sm.c)| <= 2^-24 * |tm.c - sm.c| + 2^-149
    //   (depends ONLY on |tm.c - sm.c| <= cutoff + 2*max_err, NOT on max_mag!).
    // - 3D norm error <= sqrt(3) * (2*max_err + 2^-24 * (cutoff + 2*max_err) + 2^-149)
    //                 <= 3.6 * max_err + 4 * 2^-24 * cutoff + 2^-120.
    // - squared-norm evaluation error <= 4 * 2^-24 * d2 (bounded with 4x safety by 2^-20).
    const double err = 3.6 * max_err + 4.0 * 0x1p-24 * cutoff + 0x1p-120;
    if (std::isfinite(err) && err < 0.25 * cutoff) {
        const double r_hi = cutoff + err;
        const double r_lo = cutoff - err;
        const double rej = r_hi * r_hi * (1.0 + 0x1p-20) + 0x1p-110;
        const double acc = std::max(0.0, r_lo * r_lo * (1.0 - 0x1p-20) - 0x1p-110);
        if (std::isfinite(rej) && std::isfinite(acc) && rej <= 1e35) {
            const float f_rej =
                std::nextafter(static_cast<float>(rej), std::numeric_limits<float>::infinity());
            const float f_acc =
                std::nextafter(static_cast<float>(acc), -std::numeric_limits<float>::infinity());
            if (std::isfinite(f_rej) && std::isfinite(f_acc)) {
                fast_reject_r2 = f_rej;
                fast_accept_r2 = f_acc;
                fast_fp32 = true;
            }
        }
    }
    return true;
}

// Reusable 4 KiB pinned host control page for low-latency metadata/status DMA.
struct PinnedCtrlPage {
    struct Layout {
        WrapSummary wrap;
        CountSummary csum;
        unsigned long long status[6];
        int shift_err;
        int32_t count_a;
        int32_t count_b;
    };
    static_assert(sizeof(Layout) <= 4096U);

    Layout* ptr = nullptr;
    bool pinned = false;
    cudaStream_t stream = nullptr;
    int uncaught = std::uncaught_exceptions();
    Layout fallback{};

    explicit PinnedCtrlPage(cudaStream_t active_stream = nullptr) : stream(active_stream) {
        void* p = PinnedHostPool::instance().acquire_ctrl();
        if (p != nullptr) {
            ptr = static_cast<Layout*>(p);
            pinned = true;
        } else {
            ptr = &fallback;
        }
    }
    ~PinnedCtrlPage() {
        if (pinned) {
            if (std::uncaught_exceptions() > uncaught) {
                cudaStreamSynchronize(stream);
                cudaGetLastError();
            }
            PinnedHostPool::instance().release_ctrl(ptr);
        }
    }
    PinnedCtrlPage(const PinnedCtrlPage&) = delete;
    PinnedCtrlPage& operator=(const PinnedCtrlPage&) = delete;

    Layout& get() noexcept { return *ptr; }
};

#include "gpu_quadratic.cuh"
#include "gpu_tensor_core.cuh"

// Returns true if handled completely on GPU; sets gpu_sorted=true when the
// requested ordering has already been applied on GPU.
template <Coordinate T, class Sink>
bool try_run_gpu_native(const T* d_pos_ptr, const T* host_first_point, size_t count,
                        const std::array<double, 9>& cell, const uint8_t* pbc,
                        const std::array<std::array<Interval, 3>, 3>& dual, int64_t offset,
                        uint64_t remaining_image_budget, const SearchOptions& options,
                        CudaExecution execution, bool single_batch, DeviceStorage& storage,
                        Sink& sink, bool& gpu_sorted) {
    gpu_sorted = false;
    if (count == 0) {
        return true;
    }
    if (count > static_cast<size_t>(INT32_MAX)) {
        return false;
    }
    constexpr double kSafeLimit = 0x1p38;
    if (!std::isfinite(options.cutoff) || options.cutoff < 0x1p-38 || options.cutoff > kSafeLimit) {
        return false;
    }

    std::array<bool, 3> active{};
    uint32_t active_mask = 0;
    for (int a = 0; a < 3; ++a) {
        active[a] = pbc[a] != 0;
        if (active[a]) {
            active_mask |= (1U << a);
        }
    }
    const bool periodic = active_mask != 0U;
    const bool quadratic_algo = options.algorithm == Algorithm::brute_force;
    for (int i = 0; i < 9; ++i) {
        if (std::abs(cell[i]) > kSafeLimit) {
            return false;
        }
    }

    WrapParams wrap_params{};
    std::copy(cell.begin(), cell.end(), wrap_params.cell);
    for (int i = 0; i < 9; ++i) {
        wrap_params.cell_f[i] = static_cast<float>(cell[i]);
    }
    wrap_params.cutoff = options.cutoff;
    wrap_params.active_mask = active_mask;

    std::array<double, 3> approx_origin{0.0, 0.0, 0.0};
    if (periodic) {
        if (active_mask == 7U || host_first_point == nullptr) {
            double max_cell_abs = 0.0;
            for (int c = 0; c < 3; ++c) {
                double sum_abs = 0.0;
                for (int a = 0; a < 3; ++a) {
                    if (active[a]) {
                        sum_abs += std::abs(cell[3 * a + c]);
                    }
                }
                max_cell_abs = std::max(max_cell_abs, sum_abs);
            }
            // Keep approx_origin == 0 when cell dimensions are moderate so FP32
            // wrapped coordinates match raw positions bit-for-bit when wrap == 0.
            if (active_mask == 7U &&
                max_cell_abs <= std::min(0x1p16 * std::max(options.cutoff, 1.0), 0x1p18)) {
                approx_origin = {0.0, 0.0, 0.0};
            } else {
                for (int c = 0; c < 3; ++c) {
                    double mid = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        if (active[a]) {
                            mid += 0.5 * cell[3 * a + c];
                        }
                    }
                    approx_origin[c] = static_cast<double>(static_cast<float>(mid));
                }
            }
        } else {
            const double p0[3] = {static_cast<double>(host_first_point[0]),
                                  static_cast<double>(host_first_point[1]),
                                  static_cast<double>(host_first_point[2])};
            if (std::isfinite(p0[0]) && std::isfinite(p0[1]) && std::isfinite(p0[2]) &&
                std::abs(p0[0]) <= kSafeLimit && std::abs(p0[1]) <= kSafeLimit &&
                std::abs(p0[2]) <= kSafeLimit) {
                double w0[3] = {p0[0], p0[1], p0[2]};
                for (int a = 0; a < 3; ++a) {
                    if (!active[a]) {
                        continue;
                    }
                    double frac = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        frac += p0[c] * static_cast<double>(0.5L * (dual[c][a].lo + dual[c][a].hi));
                    }
                    if (std::isfinite(frac) && std::abs(frac) < 0x1p28) {
                        const double wr = std::floor(frac);
                        for (int c = 0; c < 3; ++c) {
                            w0[c] -= wr * cell[3 * a + c];
                        }
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    if (std::isfinite(w0[c]) && std::abs(w0[c]) <= kSafeLimit) {
                        approx_origin[c] = static_cast<double>(static_cast<float>(w0[c]));
                    }
                }
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        wrap_params.approx_origin[c] = approx_origin[c];
        wrap_params.approx_origin_f[c] = static_cast<float>(approx_origin[c]);
    }

    std::array<Interval, 3> dual_norm_l2{};
    for (int a = 0; a < 3; ++a) {
        if (!active[a]) {
            continue;
        }
        Interval ofrac;
        Interval norm2;
        for (int c = 0; c < 3; ++c) {
            const Interval d = dual[c][a];
            if (!detail::finite(d) || std::abs(d.lo) > kSafeLimit || std::abs(d.hi) > kSafeLimit) {
                return false;
            }
            const auto mid = static_cast<double>(0.5L * (d.lo + d.hi));
            const auto rad =
                static_cast<double>(std::max(std::abs(d.hi - mid), std::abs(mid - d.lo))) *
                    (1.0 + 0x1p-48) +
                0x1p-48 * std::abs(mid) + 0x1p-950;
            if (!std::isfinite(mid) || !std::isfinite(rad)) {
                return false;
            }
            wrap_params.dual_mid[c][a] = mid;
            const float mid_f = static_cast<float>(mid);
            const float rad_f = static_cast<float>(
                (rad + std::abs(mid - static_cast<double>(mid_f))) * (1.0 + 0x1p-20) + 0x1p-120);
            if (!std::isfinite(mid_f) || !std::isfinite(rad_f)) {
                return false;
            }
            wrap_params.dual_mid_f[c][a] = mid_f;
            wrap_params.dual_rad_f[c][a] = rad_f;
            ofrac = ofrac + Interval(approx_origin[c]) * d;
            const long double dm = detail::magnitude(d);
            norm2 = norm2 + Interval(dm) * Interval(dm);
        }
        if (!detail::finite(ofrac) || !detail::finite(norm2) || norm2.hi < 0.0L) {
            return false;
        }
        const auto omid = static_cast<double>(0.5L * (ofrac.lo + ofrac.hi));
        const float omid_f = static_cast<float>(omid);
        const double orad =
            static_cast<double>(std::max(std::abs(ofrac.hi - omid), std::abs(omid - ofrac.lo))) +
            std::abs(omid - static_cast<double>(omid_f));
        wrap_params.origin_frac_mid_f[a] = omid_f;
        wrap_params.origin_frac_rad_f[a] = static_cast<float>(orad * (1.0 + 0x1p-20) + 0x1p-120);
        const long double norm_hi =
            std::nextafter(std::sqrt(norm2.hi), std::numeric_limits<long double>::infinity());
        dual_norm_l2[a] = Interval(0.0L, norm_hi);
        const double fhalo =
            static_cast<double>(Interval(options.cutoff).hi * norm_hi) * (1.0 + 0x1p-20) + 0x1p-120;
        wrap_params.frac_halo_f[a] =
            std::nextafter(static_cast<float>(fhalo), std::numeric_limits<float>::infinity());
        if (!std::isfinite(wrap_params.frac_halo_f[a])) {
            return false;
        }
    }

    cudaStream_t stream = execution.stream;
    const StreamOnError guard(stream);

    GpuStep3Timer step3_timer;
    step3_timer.begin(stream);

    DeviceBuffer<float4> d_w_f4(storage, periodic ? count : 0);
    DeviceBuffer<int4> d_wraps4(storage, periodic ? count : 0);
    DeviceBuffer<WrapSummary> d_wrap_summary(storage, 1);

    // For 3P periodic cell-list search, precompute the unit-cell GridGeom on
    // host and fuse core cell-counting + boundary-atom compaction directly into
    // wrap_periodic_kernel (saving an entire pass over w_f4/wraps4).
    const bool want_tc_s8 = options.tensor_core && device_supports_tc_s8();
    GridGeom pre_g{};
    uint64_t pre_total_cells = 0;
    bool use_fused_3p_count = false;
    if (active_mask == 7U && !quadratic_algo && (!options.tensor_core || want_tc_s8) &&
        count >= 1024U) {
        double u_min[3] = {std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity()};
        double u_max[3] = {-std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
        for (int mask = 0; mask < 8; ++mask) {
            for (int c = 0; c < 3; ++c) {
                double v = -approx_origin[c];
                for (int a = 0; a < 3; ++a) {
                    if ((mask & (1 << a)) != 0) {
                        v += cell[3 * a + c];
                    }
                }
                u_min[c] = std::min(u_min[c], v);
                u_max[c] = std::max(u_max[c], v);
            }
        }
        const double slack = 0.02 * options.cutoff;
        for (int c = 0; c < 3; ++c) {
            u_min[c] -= slack;
            u_max[c] += slack;
        }
        const double pre_vol = compute_domain_volume(u_min, u_max, cell, 7U);
        use_fused_3p_count =
            build_grid_geom(u_min, u_max, options.cutoff, true, count, approx_origin.data(), pre_g,
                            pre_total_cells, want_tc_s8, pre_vol);
    }
    DeviceBuffer<int32_t> d_pre_counts(storage, use_fused_3p_count ? pre_total_cells + 1 : 0);
    DeviceBuffer<int32_t> d_pre_boundary(storage, use_fused_3p_count ? count : 0);
    DeviceBuffer<int32_t> d_pre_bcursor(storage, use_fused_3p_count ? 1 : 0);
    if (use_fused_3p_count) {
        check(cudaMemsetAsync(d_pre_counts.data(), 0, (pre_total_cells + 1) * sizeof(int32_t),
                              stream),
              "clear CUDA fused 3P cell counts");
        check(cudaMemsetAsync(d_pre_bcursor.data(), 0, sizeof(int32_t), stream),
              "clear CUDA fused 3P boundary cursor");
    }

    PinnedCtrlPage ctrl_page(stream);
    auto& ctrl = ctrl_page.get();

    WrapSummary& init_wrap = ctrl.wrap;
    init_wrap = WrapSummary{};
    const uint64_t pos_inf_ord = double_to_ordered(std::numeric_limits<double>::infinity());
    const uint64_t neg_inf_ord = double_to_ordered(-std::numeric_limits<double>::infinity());
    for (int c = 0; c < 3; ++c) {
        init_wrap.src_min_ord[c] = pos_inf_ord;
        init_wrap.src_max_ord[c] = neg_inf_ord;
        init_wrap.frac_min_ord[c] = pos_inf_ord;
        init_wrap.frac_max_ord[c] = neg_inf_ord;
    }
    init_wrap.max_err_ord = double_to_ordered(0.0);
    init_wrap.max_mag_ord = double_to_ordered(0.0);
    upload(d_wrap_summary.data(), std::span<const WrapSummary>(&init_wrap, 1), stream);
    const unsigned atom_blocks = static_cast<unsigned>((count + kBlock - 1) / kBlock);
    if (periodic) {
        wrap_periodic_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), wrap_params, d_w_f4.data(), d_wraps4.data(),
            d_wrap_summary.data(), pre_g, use_fused_3p_count ? d_pre_counts.data() : nullptr,
            use_fused_3p_count ? d_pre_boundary.data() : nullptr,
            use_fused_3p_count ? d_pre_bcursor.data() : nullptr);
    } else if constexpr (std::is_same_v<T, float>) {
        bounds_0p_f32_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), d_wrap_summary.data());
    } else {
        bounds_0p_f64_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), d_wrap_summary.data());
    }
    check(cudaGetLastError(), "launch CUDA GPU wrap and bounds");
    WrapSummary& wrap_summary = ctrl.wrap;
    download(std::span<WrapSummary>(&wrap_summary, 1), d_wrap_summary.data(), stream);
    finish(stream);

    require_input(wrap_summary.bad_input == 0, "positions must contain only finite values");
    if (wrap_summary.fallback != 0) {
        return false;
    }

    double src_min[3];
    double src_max[3];
    for (int c = 0; c < 3; ++c) {
        src_min[c] = ordered_to_double(wrap_summary.src_min_ord[c]);
        src_max[c] = ordered_to_double(wrap_summary.src_max_ord[c]);
        if (!std::isfinite(src_min[c]) || !std::isfinite(src_max[c])) {
            return false;
        }
    }

    std::array<int64_t, 3> lower{};
    std::array<int64_t, 3> upper{};
    int64_t image_count = 1;
    bool split_ok = periodic;
    for (int a = 0; a < 3; ++a) {
        if (!active[a]) {
            continue;
        }
        const double fmin = ordered_to_double(wrap_summary.frac_min_ord[a]);
        const double fmax = ordered_to_double(wrap_summary.frac_max_ord[a]);
        if (!std::isfinite(fmin) || !std::isfinite(fmax)) {
            return false;
        }
        if (fmin < -1.0e-3 || fmax > 1.001) {
            split_ok = false;
        }
        const Interval extent =
            Interval(fmax) - Interval(fmin) + Interval(options.cutoff) * dual_norm_l2[a];
        const long double bound = std::floor(extent.hi);
        require_search(std::isfinite(bound) && bound >= 0.0L && bound < 0x1p50L,
                       "geometry-certification failed: image range exceeds checked integer range");
        upper[a] = static_cast<int64_t>(bound);
        lower[a] = -upper[a];
        const uint64_t factor = static_cast<uint64_t>(2 * upper[a] + 1);
        require_search(factor <= remaining_image_budget &&
                           static_cast<uint64_t>(image_count) <= remaining_image_budget / factor,
                       "resource limit exceeded: periodic images");
        image_count *= static_cast<int64_t>(factor);
    }
    require_search(static_cast<uint64_t>(image_count) <= remaining_image_budget,
                   "resource limit exceeded: periodic images");
    if (image_count > 16384) {
        return false;
    }

    if (!periodic && (quadratic_algo || !choose_cells(options, count, count))) {
        return try_run_gpu_quadratic_0p<T>(d_pos_ptr, count, cell, src_min, src_max, offset,
                                           options, single_batch, storage, stream, step3_timer,
                                           sink, gpu_sorted);
    }

    const double domain_vol = compute_domain_volume(src_min, src_max, cell, active_mask);
    GridGeom g{};
    uint64_t total_cells = 0;
    if (!build_grid_geom(src_min, src_max, options.cutoff, periodic, count, approx_origin.data(), g,
                         total_cells, want_tc_s8, domain_vol)) {
        return false;
    }

    // =========================================================================
    // FAST PATH 1: NONPERIODIC (0P) — ZERO EXTRA SYNC, ZERO d_out_shifts!
    // =========================================================================
    if (!periodic) {
        require_search(static_cast<uint64_t>(count) <= options.budget.nodes,
                       "resource limit exceeded: target-image nodes");
        if (!choose_cells(options, count, count)) {
            return false;
        }
        double max_mag_0p = options.cutoff;
        for (int c = 0; c < 3; ++c) {
            max_mag_0p = std::max(max_mag_0p, std::max(std::abs(src_min[c] - g.origin[c]),
                                                       std::abs(src_max[c] - g.origin[c])));
        }
        if (!std::isfinite(max_mag_0p) || max_mag_0p > 0x1p21) {
            return false;
        }
        const bool exact_0p_f32 =
            std::is_same_v<T, float> &&
            (g.origin_f[0] == 0.0f && g.origin_f[1] == 0.0f && g.origin_f[2] == 0.0f);
        const double max_err_0p = exact_0p_f32 ? 0.0 : (0x1p-24 * max_mag_0p + 0x1p-140);
        float r_pad_f = 0.0f;
        bool fast_fp32 = false;
        float fast_reject_r2 = 0.0f;
        float fast_accept_r2 = -1.0f;
        if (!build_fp32_screen_params(max_err_0p, max_mag_0p, options.cutoff, r_pad_f, fast_fp32,
                                      fast_reject_r2, fast_accept_r2)) {
            return false;
        }
        int32_t tc_s8_r_rej2 = 0;
        const bool use_tc_s8_0p =
            want_tc_s8 && fast_fp32 &&
            build_tc_s8_cell_screen_params(max_err_0p, options.cutoff, r_pad_f, g, tc_s8_r_rej2);
        if (!options.tensor_core && !fast_fp32) {
            return false;
        }

        // Only allocate 32-byte SortedPosD for FP64 when positions exceed L2
        // capacity (~48 MiB on RTX 5070 Ti -> count >= 2M); below 2M direct L2
        // hits avoid extra scatter bandwidth.
        const bool use_sorted_pos_d =
            std::is_same_v<T, double> && (!options.tensor_core || use_tc_s8_0p) &&
            (options.vectors || options.distances) && count >= (2ULL << 20);
        DeviceBuffer<int32_t> d_cell_start(storage, total_cells + 1);
        DeviceBuffer<SortedFmid> d_sorted_fmid(storage, count);
        DeviceBuffer<SortedPosD> d_sorted_pos_d(storage, use_sorted_pos_d ? count : 0);
        DeviceBuffer<uint4> d_sorted_tc_b(storage, use_tc_s8_0p ? count : 0);
        DeviceBuffer<int32_t> d_tile_offsets(storage, 0);
        DeviceBuffer<TcCellTile> d_tiles(storage, 0);
        size_t max_tc_tiles = 0;
        {
            DeviceBuffer<int32_t> d_cell_counts(storage, total_cells + 1);
            DeviceBuffer<int32_t> d_cell_cursor(storage, total_cells + 1);
            check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t),
                                  stream),
                  "clear CUDA 0P cell counts");
            count_cells_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
                d_pos_ptr, static_cast<int64_t>(count), g, d_cell_counts.data());
            check(cudaGetLastError(), "launch CUDA 0P cell count");
            size_t scan_bytes = 0;
            check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_cell_counts.data(),
                                                d_cell_start.data(),
                                                static_cast<int64_t>(total_cells + 1), stream),
                  "size CUDA 0P scan workspace");
            DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
            check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_cell_counts.data(),
                                                d_cell_start.data(),
                                                static_cast<int64_t>(total_cells + 1), stream),
                  "scan CUDA 0P cell offsets");
            check(cudaMemcpyAsync(d_cell_cursor.data(), d_cell_start.data(),
                                  (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                  stream),
                  "copy CUDA 0P cell cursors");
            scatter_0p_kernel<T, false><<<atom_blocks, kBlock, 0, stream>>>(
                d_pos_ptr, static_cast<int64_t>(count), g, d_cell_cursor.data(),
                d_sorted_fmid.data(), d_sorted_pos_d.data());
            check(cudaGetLastError(), "launch CUDA 0P cell scatter");
            if (use_tc_s8_0p) {
                pack_tc_b_linear_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                    d_sorted_fmid.data(), static_cast<int64_t>(count), g.inv_bin_f,
                    d_sorted_tc_b.data());
                check(cudaGetLastError(), "launch CUDA 0P linear TC pack");
                max_tc_tiles = build_tc_cell_tiles_async(d_cell_start.data(), total_cells, count,
                                                         d_tile_offsets, d_tiles, storage, stream);
            }
        }

        if (options.tensor_core && !use_tc_s8_0p) {
            return try_run_tc_brick_cell_list<T, false>(
                d_pos_ptr, d_sorted_fmid.data(), nullptr, nullptr, d_cell_start.data(), count,
                static_cast<int64_t>(count), 1, 0, max_err_0p, r_pad_f, g, cell, offset, options,
                single_batch, storage, stream, step3_timer, sink, gpu_sorted);
        }

        sink.diagnostics().images += 1ULL;
        sink.diagnostics().target_nodes =
            std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(count));
        sink.diagnostics().cell_list_sources += count;
        if (use_tc_s8_0p) {
            sink.diagnostics().tensor_core_sources += count;
        }

        DenseSearchParams sp{};
        std::copy(cell.begin(), cell.end(), sp.cell);
        for (int i = 0; i < 9; ++i) {
            sp.cell_f[i] = static_cast<float>(cell[i]);
        }
        sp.cutoff = options.cutoff;
        sp.inv_bin_f = g.inv_bin_f;
        sp.r_pad_f = r_pad_f;
        for (int c = 0; c < 3; ++c) {
            sp.grid_lo[c] = g.grid_lo[c];
            sp.grid_dim[c] = g.grid_dim[c];
        }
        sp.structure_offset = offset;
        sp.fast_reject_r2 = fast_reject_r2;
        sp.fast_accept_r2 = fast_accept_r2;
        sp.fast_fp32 = fast_fp32;
        sp.exact_fmid_coords =
            (g.origin_f[0] == 0.0f && g.origin_f[1] == 0.0f && g.origin_f[2] == 0.0f);
        sp.periodic = false;
        sp.half_list = options.half_list;
        sp.include_self = options.include_self;
        sp.need_vectors = options.vectors;
        sp.need_distances = options.distances;

        const uint64_t init_budget = options.budget.edges - sink.current_edges();
        const uint64_t max_batch_edges =
            (Sink::kIsDeviceSink && count >= (8ULL << 20)) ? (48ULL << 20) : (16ULL << 20);
        int64_t out_cap =
            estimate_output_capacity(count, domain_vol, options.cutoff, options.half_list,
                                     options.include_self, init_budget, max_batch_edges);
        int64_t ambig_cap = std::min<int64_t>(std::max<int64_t>(out_cap, 1 << 14), 1 << 19);

        // Nonperiodic shifts are identically (0, 0, 0): skip GPU d_out_shifts!
        DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int32_t> d_out_shifts(storage, 0);
        DeviceBuffer<T> d_out_vectors(storage,
                                      options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<T> d_out_distances(storage,
                                        options.distances ? static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
        DeviceBuffer<unsigned long long> d_status(storage, 6);
        DeviceBuffer<int> d_bad_shift(storage, 1);

        auto try_grow_0p = [&](uint64_t status_ambig, uint64_t status_edges, uint64_t rem_budget) {
            const uint64_t per_unit_limit = (use_tc_s8_0p ? 32ULL : 1ULL) * uint64_t{UINT32_MAX};
            if (status_edges > rem_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            if (status_edges > per_unit_limit) {
                throw SearchError(
                    "resource limit exceeded: per-point neighbor count exceeds UINT32_MAX");
            }
            bool grew = false;
            const uint64_t max_out = std::min(rem_budget, per_unit_limit);
            const uint64_t cur_out = static_cast<uint64_t>(out_cap);
            const uint64_t cur_ambig = static_cast<uint64_t>(ambig_cap);
            if ((status_edges > cur_out || status_ambig < cur_ambig) && cur_out < max_out) {
                const uint64_t next_out =
                    std::min<uint64_t>(max_out, std::max<uint64_t>(cur_out * 2ULL, status_edges));
                out_cap = static_cast<int64_t>(next_out);
                DeviceBuffer<int64_t> ns(storage, static_cast<size_t>(next_out));
                DeviceBuffer<int64_t> nt(storage, static_cast<size_t>(next_out));
                DeviceBuffer<T> nv(storage,
                                   options.vectors ? 3 * static_cast<size_t>(next_out) : 0);
                DeviceBuffer<T> ndist(storage,
                                      options.distances ? static_cast<size_t>(next_out) : 0);
                d_out_source.swap(ns);
                d_out_target.swap(nt);
                d_out_vectors.swap(nv);
                d_out_distances.swap(ndist);
                grew = true;
            }
            if (status_ambig >= cur_ambig && cur_ambig < per_unit_limit) {
                const uint64_t next_ambig = std::min<uint64_t>(
                    per_unit_limit, std::max<uint64_t>(cur_ambig * 2ULL, status_ambig + 1024ULL));
                ambig_cap = static_cast<int64_t>(next_ambig);
                DeviceBuffer<AmbiguousPair> na(storage, static_cast<size_t>(next_ambig));
                d_ambig.swap(na);
                grew = true;
            }
            if (!grew) {
                throw SearchError("resource limit exceeded: output edges");
            }
        };

        size_t total_items = use_tc_s8_0p ? max_tc_tiles : count;
        size_t batch_size = use_tc_s8_0p ? total_items
                                         : ((Sink::kIsDeviceSink && count >= (8ULL << 20))
                                                ? count
                                                : std::min<size_t>(count, 4'194'304U));
        bool tc_tiles_exact_known = false;
        size_t first = 0;
        bool reserved_estimate = false;
        while (first < total_items) {
            step3_timer.begin(stream);
            const size_t n = std::min(batch_size, total_items - first);
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
            check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
                  "clear CUDA 0P search status");
            check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                  "clear CUDA shift status");
            if (use_tc_s8_0p) {
                const unsigned blocks =
                    static_cast<unsigned>((n + kTcCellWarps - 1) / kTcCellWarps);
                if (options.half_list) {
                    tc_s8_core_halfshell_kernel<T, false, true>
                        <<<blocks, kTcCellThreads, 0, stream>>>(
                            d_pos_ptr, nullptr, d_sorted_fmid.data(), d_sorted_pos_d.data(),
                            d_sorted_tc_b.data(), d_cell_start.data(), d_tiles.data(),
                            d_tile_offsets.data(), static_cast<int64_t>(total_cells),
                            static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2, sp,
                            d_out_source.data(), d_out_target.data(), nullptr, d_out_vectors.data(),
                            d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap,
                            d_status.data(), d_bad_shift.data());
                } else {
                    tc_s8_core_halfshell_kernel<T, false, false>
                        <<<blocks, kTcCellThreads, 0, stream>>>(
                            d_pos_ptr, nullptr, d_sorted_fmid.data(), d_sorted_pos_d.data(),
                            d_sorted_tc_b.data(), d_cell_start.data(), d_tiles.data(),
                            d_tile_offsets.data(), static_cast<int64_t>(total_cells),
                            static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2, sp,
                            d_out_source.data(), d_out_target.data(), nullptr, d_out_vectors.data(),
                            d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap,
                            d_status.data(), d_bad_shift.data());
                }
                check(cudaGetLastError(), "launch CUDA 0P INT8 TC half-shell search");
            } else {
                const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
                if (options.half_list) {
                    search_core_halfshell_kernel<T, false, true><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_sorted_fmid.data(), d_sorted_pos_d.data(),
                        d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), nullptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                } else {
                    search_core_halfshell_kernel<T, false, false><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_sorted_fmid.data(), d_sorted_pos_d.data(),
                        d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), nullptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                }
                check(cudaGetLastError(), "launch CUDA 0P half-shell search");
            }
            unsigned long long* status_host = ctrl.status;
            int& shift_err = ctrl.shift_err;
            download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);

            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (use_tc_s8_0p && !tc_tiles_exact_known) {
                    download(std::span<int32_t>(&ctrl.count_a, 1),
                             d_tile_offsets.data() + total_cells, stream);
                    finish(stream);
                    total_items = static_cast<size_t>(std::max(0, ctrl.count_a));
                    tc_tiles_exact_known = true;
                    batch_size = std::max<size_t>(1, total_items / 2U);
                    continue;
                }
                if (n > 1) {
                    batch_size = std::max<size_t>(1, n / 2U);
                    continue;
                }
                try_grow_0p(status_host[1], status_host[2], remaining_budget);
                continue;
            }
            if (status_host[1] > 0ULL) {
                const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
                const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
                refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(),
                    d_out_target.data(), nullptr, d_out_vectors.data(), d_out_distances.data(),
                    out_cap, d_status.data(), d_bad_shift.data());
                check(cudaGetLastError(), "launch CUDA exact refinement");
                download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
                download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
                finish(stream);
                if (status_host[3] != 0ULL) {
                    if (status_host[2] > remaining_budget) {
                        throw SearchError("resource limit exceeded: output edges");
                    }
                    if (use_tc_s8_0p && !tc_tiles_exact_known) {
                        download(std::span<int32_t>(&ctrl.count_a, 1),
                                 d_tile_offsets.data() + total_cells, stream);
                        finish(stream);
                        total_items = static_cast<size_t>(std::max(0, ctrl.count_a));
                        tc_tiles_exact_known = true;
                        batch_size = std::max<size_t>(1, total_items / 2U);
                        continue;
                    }
                    if (n > 1) {
                        batch_size = std::max<size_t>(1, n / 2U);
                        continue;
                    }
                    try_grow_0p(status_host[1], status_host[2], remaining_budget);
                    continue;
                }
            }
            require_search(shift_err != -2, "INT8 Tensor Core kernel was not compiled for sm_80+");
            require_search(shift_err == 0,
                           "a cell shift required by the neighbor list exceeds the int32 output "
                           "range");
            require_search(status_host[2] <= remaining_budget,
                           "resource limit exceeded: output edges");
            sink.diagnostics().candidates += status_host[0];
            sink.diagnostics().exact_resolutions += status_host[4];
            const int64_t edge_count = static_cast<int64_t>(status_host[2]);
            const bool is_whole_single_batch =
                single_batch && first == 0 && first + n == total_items;
            if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
                gpu_sorted = sort_soa_on_device<T>(
                    edge_count, options.ordering, offset + static_cast<int64_t>(count), true,
                    d_out_source, d_out_target, d_out_shifts, d_out_vectors, d_out_distances,
                    options.vectors, options.distances, storage, stream);
            }
            if (!reserved_estimate && first + n < total_items && edge_count > 0) {
                const uint64_t projected =
                    sink.current_edges() +
                    std::min<uint64_t>(
                        remaining_budget,
                        static_cast<uint64_t>(
                            static_cast<double>(edge_count) *
                            (static_cast<double>(total_items) / static_cast<double>(n)) * 1.1));
                sink.reserve_hint(projected, options.vectors, options.distances);
                reserved_estimate = true;
            }
            if constexpr (Sink::kIsDeviceSink) {
                const bool adopted =
                    is_whole_single_batch &&
                    sink.try_adopt(edge_count, d_out_source, d_out_target, d_out_shifts, false,
                                   d_out_vectors, d_out_distances, options.vectors,
                                   options.distances, storage, stream);
                if (!adopted) {
                    sink.receive(edge_count, d_out_source.data(), d_out_target.data(), nullptr,
                                 options.vectors ? d_out_vectors.data() : nullptr,
                                 options.distances ? d_out_distances.data() : nullptr, storage,
                                 stream);
                }
                step3_timer.end_before_d2h(stream);
                finish(stream);
                step3_timer.commit(sink.diagnostics().gpu_search_ns);
            } else {
                step3_timer.end_before_d2h(stream);
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(), nullptr,
                             options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
                step3_timer.commit(sink.diagnostics().gpu_search_ns, edge_count == 0);
            }
            first += n;
        }
        return true;
    }

    // =========================================================================
    // PERIODIC: Pre-prune active images on host (with 6-bit face req_mask)
    // =========================================================================
    std::vector<GpuImage> active_images;
    std::vector<GpuImage> halo_images;
    {
        std::array<long double, 3> box_lo{};
        std::array<long double, 3> box_hi{};
        std::array<double, 3> d_box_lo{};
        std::array<double, 3> d_box_hi{};
        for (int c = 0; c < 3; ++c) {
            box_lo[c] = (Interval(src_min[c]) - Interval(options.cutoff)).lo;
            box_hi[c] = (Interval(src_max[c]) + Interval(options.cutoff)).hi;
            if (!std::isfinite(box_lo[c]) || !std::isfinite(box_hi[c]) ||
                std::abs(box_lo[c]) > kSafeLimit || std::abs(box_hi[c]) > kSafeLimit) {
                return false;
            }
            const auto lo_d = static_cast<double>(box_lo[c]);
            const auto hi_d = static_cast<double>(box_hi[c]);
            d_box_lo[c] = lo_d - (0x1p-48 * std::abs(lo_d) + 0x1p-900);
            d_box_hi[c] = hi_d + (0x1p-48 * std::abs(hi_d) + 0x1p-900);
        }
        active_images.push_back(GpuImage{{0, 0, 0}, 1, 0U, {}, {}, {}, {}});
        const auto widen_lo = [](double a, double b) {
            const double diff = a - b;
            return diff - (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
        };
        const auto widen_hi = [](double a, double b) {
            const double diff = a - b;
            return diff + (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
        };
        for (int64_t x = lower[0]; x <= upper[0]; ++x) {
            for (int64_t y = lower[1]; y <= upper[1]; ++y) {
                for (int64_t z = lower[2]; z <= upper[2]; ++z) {
                    if (x == 0 && y == 0 && z == 0) {
                        continue;
                    }
                    if (std::abs(x) >= 0x1p29 || std::abs(y) >= 0x1p29 || std::abs(z) >= 0x1p29) {
                        return false;
                    }
                    const int64_t img[3] = {x, y, z};
                    uint32_t req_mask = 0;
                    for (int a = 0; a < 3; ++a) {
                        if (active[a]) {
                            if (img[a] > 0) {
                                req_mask |= (1U << (2 * a));
                            } else if (img[a] < 0) {
                                req_mask |= (1U << (2 * a + 1));
                            }
                        }
                    }
                    std::array<Interval, 3> shift_pos{};
                    for (int c = 0; c < 3; ++c) {
                        for (int a = 0; a < 3; ++a) {
                            if (active[a] && img[a] != 0) {
                                shift_pos[c] =
                                    shift_pos[c] + Interval(static_cast<long double>(img[a])) *
                                                       Interval(cell[3 * a + c]);
                            }
                        }
                    }
                    bool possible = true;
                    GpuImage gi{
                        {static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z)},
                        0,
                        req_mask,
                        {},
                        {},
                        {},
                        {}};
                    for (int c = 0; c < 3; ++c) {
                        if (!detail::finite(shift_pos[c]) ||
                            std::abs(shift_pos[c].lo) > kSafeLimit ||
                            std::abs(shift_pos[c].hi) > kSafeLimit) {
                            return false;
                        }
                        const Interval img_range = Interval(src_min[c], src_max[c]) + shift_pos[c];
                        if (detail::finite(img_range) &&
                            (img_range.hi < box_lo[c] || img_range.lo > box_hi[c])) {
                            possible = false;
                            break;
                        }
                        const auto lo_d = static_cast<double>(shift_pos[c].lo);
                        const auto hi_d = static_cast<double>(shift_pos[c].hi);
                        const double sh_lo = lo_d - (0x1p-50 * std::abs(lo_d) + 0x1p-950);
                        const double sh_hi = hi_d + (0x1p-50 * std::abs(hi_d) + 0x1p-950);
                        const double sh_mid = 0.5 * (sh_lo + sh_hi);
                        const float sh_mid_f = static_cast<float>(sh_mid);
                        const double sh_err = 0.5 * (sh_hi - sh_lo) +
                                              std::abs(sh_mid - static_cast<double>(sh_mid_f)) +
                                              0x1p-48 * std::abs(sh_mid) + 0x1p-950;
                        if (!std::isfinite(sh_mid_f) || !std::isfinite(sh_err)) {
                            return false;
                        }
                        gi.sh_mid_f[c] = sh_mid_f;
                        gi.sh_err_f[c] = std::nextafter(static_cast<float>(sh_err),
                                                        std::numeric_limits<float>::infinity());
                        const double clo = widen_lo(d_box_lo[c], sh_hi);
                        const double chi = widen_hi(d_box_hi[c], sh_lo);
                        gi.cut_lo_f[c] = std::nextafter(static_cast<float>(clo),
                                                        -std::numeric_limits<float>::infinity());
                        gi.cut_hi_f[c] = std::nextafter(static_cast<float>(chi),
                                                        std::numeric_limits<float>::infinity());
                    }
                    if (possible) {
                        active_images.push_back(gi);
                        halo_images.push_back(gi);
                    }
                }
            }
        }
        if (active_images.size() > 4096U) {
            return false;
        }
    }

    // =========================================================================
    // FAST PATH 1B: PERIODIC GPU-NATIVE BRUTE FORCE (small N / explicit brute_force)
    // =========================================================================
    const size_t est_periodic_nodes =
        active_images.size() <= (std::numeric_limits<size_t>::max() / std::max<size_t>(count, 1U))
            ? count * active_images.size()
            : std::numeric_limits<size_t>::max();
    if (options.algorithm == Algorithm::brute_force ||
        (options.algorithm == Algorithm::automatic &&
         !choose_cells(options, count, est_periodic_nodes))) {
        if (options.tensor_core) {
            return false;
        }
        const int64_t bf_max_shift = std::max({upper[0], upper[1], upper[2]}) +
                                     2LL * static_cast<int64_t>(wrap_summary.max_abs_wrap);
        if (try_run_gpu_brute_force_periodic<T>(d_pos_ptr, d_w_f4.data(), d_wraps4.data(), count,
                                                cell, active_images, image_count, bf_max_shift,
                                                wrap_summary, offset, options, single_batch,
                                                storage, stream, step3_timer, sink, gpu_sorted)) {
            return true;
        }
        if (options.algorithm == Algorithm::brute_force) {
            return false;
        }
    }

    const size_t boundary_count = static_cast<size_t>(std::max(0, wrap_summary.boundary_count));
    const bool use_split_core_halo =
        (!options.tensor_core || want_tc_s8) && split_ok && boundary_count <= count / 2U;

    // =========================================================================
    // FAST PATH 2: SPLIT CORE-HALO PERIODIC
    // =========================================================================
    if (use_split_core_halo) {
        const bool use_tc_s8_split = want_tc_s8;
        const bool fused_ready = use_fused_3p_count && wrap_summary.pre_grid_miss == 0;
        if (fused_ready) {
            g = pre_g;
            total_cells = pre_total_cells;
        }
        const bool use_sorted_pos_d = std::is_same_v<T, double> &&
                                      (options.vectors || options.distances) &&
                                      count >= (2ULL << 20);
        DeviceBuffer<int32_t> d_core_start(storage, total_cells + 1);
        DeviceBuffer<SortedFmid> d_core_fmid(storage, count);
        DeviceBuffer<SortedPosD> d_core_pos_d(storage, use_sorted_pos_d ? count : 0);
        DeviceBuffer<uint4> d_core_tc_b(storage, use_tc_s8_split ? count : 0);
        DeviceBuffer<int32_t> d_core_tile_offsets(storage, 0);
        DeviceBuffer<TcCellTile> d_core_tiles(storage, 0);
        size_t max_core_tc_tiles = 0;
        DeviceBuffer<int32_t> d_halo_q_tile_offsets(storage, 0);
        DeviceBuffer<TcCellTile> d_halo_q_tiles(storage, 0);
        size_t max_halo_q_tc_tiles = 0;
        DeviceBuffer<int32_t> d_boundary_atoms(storage, fused_ready ? 0 : boundary_count);
        if (fused_ready) {
            d_boundary_atoms.swap(d_pre_boundary);
        }
        DeviceBuffer<int32_t> d_halo_start(
            storage, boundary_count > 0 && !halo_images.empty() ? total_cells + 1 : 0);
        DeviceBuffer<SortedFmid> d_halo_fmid(storage, 0);
        DeviceBuffer<SortedPubImg> d_halo_pub_img(storage, 0);
        DeviceBuffer<uint4> d_halo_tc_b(storage, 0);

        int64_t halo_node_count = 0;
        CountSummary& halo_csum = ctrl.csum;
        halo_csum = CountSummary{double_to_ordered(0.0), double_to_ordered(0.0), 0};
        {
            DeviceBuffer<int32_t> d_cell_counts(storage, fused_ready ? 0 : total_cells + 1);
            if (fused_ready) {
                d_cell_counts.swap(d_pre_counts);
            }
            DeviceBuffer<int32_t> d_cell_cursor(storage, total_cells + 1);
            if (!fused_ready) {
                DeviceBuffer<int32_t> d_bcursor(storage, boundary_count > 0 ? 1 : 0);
                check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t),
                                      stream),
                      "clear CUDA core cell counts");
                if (boundary_count > 0) {
                    check(cudaMemsetAsync(d_bcursor.data(), 0, sizeof(int32_t), stream),
                          "clear CUDA boundary cursor");
                }
                count_core_and_boundary_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                    d_w_f4.data(), d_wraps4.data(), static_cast<int64_t>(count), g,
                    d_cell_counts.data(), boundary_count > 0 ? d_boundary_atoms.data() : nullptr,
                    boundary_count > 0 ? d_bcursor.data() : nullptr);
                check(cudaGetLastError(), "launch CUDA core count and boundary collect");
            }

            size_t scan_bytes = 0;
            check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_cell_counts.data(),
                                                d_core_start.data(),
                                                static_cast<int64_t>(total_cells + 1), stream),
                  "size CUDA core scan workspace");
            DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
            check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_cell_counts.data(),
                                                d_core_start.data(),
                                                static_cast<int64_t>(total_cells + 1), stream),
                  "scan CUDA core cell offsets");
            check(cudaMemcpyAsync(d_cell_cursor.data(), d_core_start.data(),
                                  (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                  stream),
                  "copy CUDA core scatter cursors");
            scatter_core_kernel<T, false><<<atom_blocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_w_f4.data(), static_cast<int64_t>(count), g, d_cell_cursor.data(),
                d_core_fmid.data(), d_core_pos_d.data());
            check(cudaGetLastError(), "launch CUDA core scatter");
            if (use_tc_s8_split) {
                pack_tc_b_linear_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                    d_core_fmid.data(), static_cast<int64_t>(count), g.inv_bin_f,
                    d_core_tc_b.data());
                check(cudaGetLastError(), "launch CUDA core linear TC pack");
                max_core_tc_tiles =
                    build_tc_cell_tiles_async(d_core_start.data(), total_cells, count,
                                              d_core_tile_offsets, d_core_tiles, storage, stream);
            }

            if (boundary_count > 0 && !halo_images.empty()) {
                DeviceBuffer<GpuImage> d_halo_images(storage, halo_images.size());
                DeviceBuffer<CountSummary> d_csum(storage, 1);
                upload(d_halo_images.data(), std::span<const GpuImage>(halo_images), stream);
                upload(d_csum.data(), std::span<const CountSummary>(&halo_csum, 1), stream);
                check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t),
                                      stream),
                      "clear CUDA halo cell counts");
                if (boundary_count >
                    static_cast<size_t>(INT32_MAX) / std::max<size_t>(1, halo_images.size())) {
                    return false;
                }
                const unsigned bblocks =
                    static_cast<unsigned>((boundary_count + kBlock - 1) / kBlock);
                count_halo_only_kernel<<<bblocks, kBlock, 0, stream>>>(
                    d_w_f4.data(), d_wraps4.data(), d_boundary_atoms.data(),
                    static_cast<int64_t>(boundary_count), d_halo_images.data(),
                    static_cast<int>(halo_images.size()), g, d_cell_counts.data(), d_csum.data());
                check(cudaGetLastError(), "launch CUDA boundary halo count");
                check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes,
                                                    d_cell_counts.data(), d_halo_start.data(),
                                                    static_cast<int64_t>(total_cells + 1), stream),
                      "scan CUDA halo cell offsets");
                int32_t& halo_n32 = ctrl.count_a;
                halo_n32 = 0;
                download(std::span<CountSummary>(&halo_csum, 1), d_csum.data(), stream);
                download(std::span<int32_t>(&halo_n32, 1), d_halo_start.data() + total_cells,
                         stream);
                finish(stream);
                if (halo_csum.fallback != 0 || halo_n32 < 0) {
                    return false;
                }
                halo_node_count = static_cast<int64_t>(halo_n32);
                const uint64_t total_nodes =
                    static_cast<uint64_t>(count) + static_cast<uint64_t>(halo_node_count);
                require_search(total_nodes <= options.budget.nodes,
                               "resource limit exceeded: target-image nodes");
                if (halo_node_count > 0) {
                    DeviceBuffer<SortedFmid> built_hf(storage,
                                                      static_cast<size_t>(halo_node_count));
                    DeviceBuffer<SortedPubImg> built_hp(storage,
                                                        static_cast<size_t>(halo_node_count));
                    DeviceBuffer<uint4> built_hb(
                        storage, use_tc_s8_split ? static_cast<size_t>(halo_node_count) : 0U);
                    check(cudaMemcpyAsync(d_cell_cursor.data(), d_halo_start.data(),
                                          (total_cells + 1) * sizeof(int32_t),
                                          cudaMemcpyDeviceToDevice, stream),
                          "copy CUDA halo scatter cursors");
                    scatter_halo_only_kernel<false><<<bblocks, kBlock, 0, stream>>>(
                        d_w_f4.data(), d_wraps4.data(), d_boundary_atoms.data(),
                        static_cast<int64_t>(boundary_count), d_halo_images.data(),
                        static_cast<int>(halo_images.size()), g, d_cell_cursor.data(),
                        built_hf.data(), built_hp.data());
                    check(cudaGetLastError(), "launch CUDA boundary halo scatter");
                    if (use_tc_s8_split) {
                        const unsigned hblocks = static_cast<unsigned>(
                            (static_cast<size_t>(halo_node_count) + kBlock - 1) / kBlock);
                        pack_tc_b_linear_kernel<<<hblocks, kBlock, 0, stream>>>(
                            built_hf.data(), halo_node_count, g.inv_bin_f, built_hb.data());
                        check(cudaGetLastError(), "launch CUDA halo linear TC pack");
                        max_halo_q_tc_tiles = build_tc_halo_query_tiles_async(
                            d_core_start.data(), d_halo_start.data(), total_cells, g, count,
                            d_halo_q_tile_offsets, d_halo_q_tiles, storage, stream);
                    }
                    d_halo_fmid.swap(built_hf);
                    d_halo_pub_img.swap(built_hp);
                    d_halo_tc_b.swap(built_hb);
                }
            } else {
                require_search(static_cast<uint64_t>(count) <= options.budget.nodes,
                               "resource limit exceeded: target-image nodes");
            }
        }

        const double max_err = std::max(ordered_to_double(wrap_summary.max_err_ord),
                                        ordered_to_double(halo_csum.max_err_ord));
        const double max_mag =
            std::max({options.cutoff, ordered_to_double(wrap_summary.max_mag_ord),
                      ordered_to_double(halo_csum.max_mag_ord)});
        float r_pad_f = 0.0f;
        bool fast_fp32 = false;
        float fast_reject_r2 = 0.0f;
        float fast_accept_r2 = -1.0f;
        if (!build_fp32_screen_params(max_err, max_mag, options.cutoff, r_pad_f, fast_fp32,
                                      fast_reject_r2, fast_accept_r2) ||
            !fast_fp32) {
            return false;
        }
        int32_t tc_s8_r_rej2 = 0;
        if (use_tc_s8_split &&
            !build_tc_s8_cell_screen_params(max_err, options.cutoff, r_pad_f, g, tc_s8_r_rej2)) {
            return false;
        }

        const int64_t total_nodes = static_cast<int64_t>(count) + halo_node_count;
        sink.diagnostics().images += static_cast<uint64_t>(image_count);
        sink.diagnostics().target_nodes =
            std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(total_nodes));
        sink.diagnostics().cell_list_sources += count;
        if (use_tc_s8_split) {
            sink.diagnostics().tensor_core_sources += count;
        }

        DenseSearchParams sp{};
        std::copy(cell.begin(), cell.end(), sp.cell);
        for (int i = 0; i < 9; ++i) {
            sp.cell_f[i] = static_cast<float>(cell[i]);
        }
        sp.cutoff = options.cutoff;
        sp.inv_bin_f = g.inv_bin_f;
        sp.r_pad_f = r_pad_f;
        for (int c = 0; c < 3; ++c) {
            sp.grid_lo[c] = g.grid_lo[c];
            sp.grid_dim[c] = g.grid_dim[c];
        }
        sp.structure_offset = offset;
        sp.fast_reject_r2 = fast_reject_r2;
        sp.fast_accept_r2 = fast_accept_r2;
        sp.fast_fp32 = fast_fp32;
        sp.exact_fmid_coords =
            (approx_origin[0] == 0.0 && approx_origin[1] == 0.0 && approx_origin[2] == 0.0);
        sp.periodic = true;
        sp.half_list = options.half_list;
        sp.include_self = options.include_self;
        sp.need_vectors = options.vectors;
        sp.need_distances = options.distances;

        const bool has_nonzero_wraps = wrap_summary.max_abs_wrap > 0;
        const bool combine_for_device = Sink::kIsDeviceSink;
        const bool skip_core_shifts =
            !has_nonzero_wraps && !combine_for_device && options.ordering == Ordering::unspecified;

        const uint64_t init_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        const uint64_t max_batch_edges =
            (Sink::kIsDeviceSink && count >= (8ULL << 20)) ? (48ULL << 20) : (16ULL << 20);
        const double dom_vol = compute_domain_volume(src_min, src_max, cell, active_mask);
        int64_t out_cap =
            estimate_output_capacity(count, dom_vol, options.cutoff, options.half_list,
                                     options.include_self, init_budget, max_batch_edges);
        int64_t ambig_cap = std::min<int64_t>(std::max<int64_t>(out_cap, 1 << 14), 1 << 19);

        DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int32_t> d_out_shifts(
            storage,
            skip_core_shifts
                ? (halo_node_count > 0
                       ? 3 * static_cast<size_t>(std::min<int64_t>(
                                 out_cap, std::max<int64_t>(
                                              1 << 20, static_cast<int64_t>(boundary_count) * 12)))
                       : 0U)
                : 3 * static_cast<size_t>(out_cap));
        int64_t halo_out_cap =
            skip_core_shifts
                ? static_cast<int64_t>(d_out_shifts.size_bytes() / (3 * sizeof(int32_t)))
                : out_cap;
        DeviceBuffer<T> d_out_vectors(storage,
                                      options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<T> d_out_distances(storage,
                                        options.distances ? static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
        DeviceBuffer<unsigned long long> d_status(storage, 6);
        DeviceBuffer<int> d_bad_shift(storage, 1);

        auto try_grow_split = [&](bool is_halo_pass) {
            const uint64_t rem_budget = options.budget.edges - sink.current_edges();
            const uint64_t status_ambig = ctrl.status[1];
            const uint64_t status_edges = ctrl.status[2];
            const uint64_t per_unit_limit = (use_tc_s8_split ? 32ULL : 1ULL) * uint64_t{UINT32_MAX};
            if (status_edges > rem_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            if (status_edges > per_unit_limit) {
                throw SearchError(
                    "resource limit exceeded: per-point neighbor count exceeds UINT32_MAX");
            }
            bool grew = false;
            const uint64_t max_out = std::min(rem_budget, per_unit_limit);
            const uint64_t cur_cap = static_cast<uint64_t>(is_halo_pass ? halo_out_cap : out_cap);
            const uint64_t cur_ambig = static_cast<uint64_t>(ambig_cap);
            if ((status_edges > cur_cap || status_ambig < cur_ambig) && cur_cap < max_out) {
                const uint64_t next_cap =
                    std::min<uint64_t>(max_out, std::max<uint64_t>(cur_cap * 2ULL, status_edges));
                if (next_cap > static_cast<uint64_t>(out_cap)) {
                    out_cap = static_cast<int64_t>(next_cap);
                    DeviceBuffer<int64_t> ns(storage, static_cast<size_t>(next_cap));
                    DeviceBuffer<int64_t> nt(storage, static_cast<size_t>(next_cap));
                    DeviceBuffer<T> nv(storage,
                                       options.vectors ? 3 * static_cast<size_t>(next_cap) : 0);
                    DeviceBuffer<T> ndist(storage,
                                          options.distances ? static_cast<size_t>(next_cap) : 0);
                    d_out_source.swap(ns);
                    d_out_target.swap(nt);
                    d_out_vectors.swap(nv);
                    d_out_distances.swap(ndist);
                }
                if (!skip_core_shifts || is_halo_pass) {
                    const uint64_t next_sh =
                        skip_core_shifts ? next_cap : static_cast<uint64_t>(out_cap);
                    DeviceBuffer<int32_t> nsh(storage, 3 * static_cast<size_t>(next_sh));
                    d_out_shifts.swap(nsh);
                    halo_out_cap = static_cast<int64_t>(next_sh);
                }
                grew = true;
            }
            if (status_ambig >= cur_ambig && cur_ambig < per_unit_limit) {
                const uint64_t next_ambig = std::min<uint64_t>(
                    per_unit_limit, std::max<uint64_t>(cur_ambig * 2ULL, status_ambig + 1024ULL));
                ambig_cap = static_cast<int64_t>(next_ambig);
                DeviceBuffer<AmbiguousPair> na(storage, static_cast<size_t>(next_ambig));
                d_ambig.swap(na);
                grew = true;
            }
            if (!grew) {
                throw SearchError("resource limit exceeded: output edges");
            }
        };

        const int64_t max_shift_est = std::max({upper[0], upper[1], upper[2]}) +
                                      2LL * static_cast<int64_t>(wrap_summary.max_abs_wrap);

        auto launch_core = [&](size_t first, size_t n, int32_t* shifts_ptr) {
            if (use_tc_s8_split) {
                const unsigned blocks =
                    static_cast<unsigned>((n + kTcCellWarps - 1) / kTcCellWarps);
                if (has_nonzero_wraps) {
                    if (options.half_list) {
                        tc_s8_core_halfshell_kernel<T, true, true>
                            <<<blocks, kTcCellThreads, 0, stream>>>(
                                d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_pos_d.data(),
                                d_core_tc_b.data(), d_core_start.data(), d_core_tiles.data(),
                                d_core_tile_offsets.data(), static_cast<int64_t>(total_cells),
                                static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2,
                                sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                                d_out_vectors.data(), d_out_distances.data(), out_cap,
                                d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
                    } else {
                        tc_s8_core_halfshell_kernel<T, true, false>
                            <<<blocks, kTcCellThreads, 0, stream>>>(
                                d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_pos_d.data(),
                                d_core_tc_b.data(), d_core_start.data(), d_core_tiles.data(),
                                d_core_tile_offsets.data(), static_cast<int64_t>(total_cells),
                                static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2,
                                sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                                d_out_vectors.data(), d_out_distances.data(), out_cap,
                                d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
                    }
                } else {
                    if (options.half_list) {
                        tc_s8_core_halfshell_kernel<T, false, true>
                            <<<blocks, kTcCellThreads, 0, stream>>>(
                                d_pos_ptr, nullptr, d_core_fmid.data(), d_core_pos_d.data(),
                                d_core_tc_b.data(), d_core_start.data(), d_core_tiles.data(),
                                d_core_tile_offsets.data(), static_cast<int64_t>(total_cells),
                                static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2,
                                sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                                d_out_vectors.data(), d_out_distances.data(), out_cap,
                                d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
                    } else {
                        tc_s8_core_halfshell_kernel<T, false, false>
                            <<<blocks, kTcCellThreads, 0, stream>>>(
                                d_pos_ptr, nullptr, d_core_fmid.data(), d_core_pos_d.data(),
                                d_core_tc_b.data(), d_core_start.data(), d_core_tiles.data(),
                                d_core_tile_offsets.data(), static_cast<int64_t>(total_cells),
                                static_cast<int32_t>(first), static_cast<int32_t>(n), tc_s8_r_rej2,
                                sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                                d_out_vectors.data(), d_out_distances.data(), out_cap,
                                d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
                    }
                }
                check(cudaGetLastError(), "launch CUDA split core INT8 TC half-shell search");
                return;
            }
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            if (has_nonzero_wraps) {
                if (options.half_list) {
                    search_core_halfshell_kernel<T, true, true><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_pos_d.data(),
                        d_core_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                        d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                        ambig_cap, d_status.data(), d_bad_shift.data());
                } else {
                    search_core_halfshell_kernel<T, true, false><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_pos_d.data(),
                        d_core_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                        d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                        ambig_cap, d_status.data(), d_bad_shift.data());
                }
            } else {
                if (options.half_list) {
                    search_core_halfshell_kernel<T, false, true><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_core_fmid.data(), d_core_pos_d.data(),
                        d_core_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                        d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                        ambig_cap, d_status.data(), d_bad_shift.data());
                } else {
                    search_core_halfshell_kernel<T, false, false><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_core_fmid.data(), d_core_pos_d.data(),
                        d_core_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n),
                        sp, d_out_source.data(), d_out_target.data(), shifts_ptr,
                        d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                        ambig_cap, d_status.data(), d_bad_shift.data());
                }
            }
            check(cudaGetLastError(), "launch CUDA split core half-shell search");
        };

        auto launch_halo = [&](size_t first, size_t n, int64_t cap) {
            if (n == 0 || halo_node_count == 0) {
                return;
            }
            if (use_tc_s8_split) {
                const unsigned blocks =
                    static_cast<unsigned>((n + kTcCellWarps - 1) / kTcCellWarps);
                if (options.half_list) {
                    tc_s8_periodic_27_kernel<T, false, true><<<blocks, kTcCellThreads, 0, stream>>>(
                        d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_halo_q_tiles.data(),
                        d_halo_q_tile_offsets.data(), static_cast<int64_t>(total_cells),
                        static_cast<int32_t>(first), static_cast<int32_t>(n), d_halo_fmid.data(),
                        d_halo_pub_img.data(), d_halo_tc_b.data(), d_halo_start.data(),
                        tc_s8_r_rej2, sp, d_out_source.data(), d_out_target.data(),
                        d_out_shifts.data(), d_out_vectors.data(), d_out_distances.data(), cap,
                        d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
                } else {
                    tc_s8_periodic_27_kernel<T, false, false>
                        <<<blocks, kTcCellThreads, 0, stream>>>(
                            d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_halo_q_tiles.data(),
                            d_halo_q_tile_offsets.data(), static_cast<int64_t>(total_cells),
                            static_cast<int32_t>(first), static_cast<int32_t>(n),
                            d_halo_fmid.data(), d_halo_pub_img.data(), d_halo_tc_b.data(),
                            d_halo_start.data(), tc_s8_r_rej2, sp, d_out_source.data(),
                            d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                            d_out_distances.data(), cap, d_ambig.data(), ambig_cap, d_status.data(),
                            d_bad_shift.data());
                }
                check(cudaGetLastError(), "launch CUDA split boundary INT8 TC halo search");
                return;
            }
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            if (options.half_list) {
                search_halo_only_kernel<T, true><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_w_f4.data(), d_wraps4.data(), d_boundary_atoms.data(),
                    d_halo_fmid.data(), d_halo_pub_img.data(), d_halo_start.data(),
                    static_cast<int64_t>(first), static_cast<int64_t>(n), sp, d_out_source.data(),
                    d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                    d_out_distances.data(), cap, d_ambig.data(), ambig_cap, d_status.data(),
                    d_bad_shift.data());
            } else {
                search_halo_only_kernel<T, false><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_w_f4.data(), d_wraps4.data(), d_boundary_atoms.data(),
                    d_halo_fmid.data(), d_halo_pub_img.data(), d_halo_start.data(),
                    static_cast<int64_t>(first), static_cast<int64_t>(n), sp, d_out_source.data(),
                    d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                    d_out_distances.data(), cap, d_ambig.data(), ambig_cap, d_status.data(),
                    d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA split boundary halo search");
        };

        auto finish_search_batch = [&](int32_t* shifts_ptr, int64_t cap, bool is_whole_single_batch,
                                       bool zero_core_prefix, bool allow_reserve_hint,
                                       size_t done_fraction_num, size_t done_fraction_den,
                                       double extra_halo_factor, bool& reserved_est,
                                       bool& overflowed) {
            overflowed = false;
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
            unsigned long long* status_host = ctrl.status;
            int& shift_err = ctrl.shift_err;
            download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                overflowed = true;
                return;
            }
            if (zero_core_prefix && status_host[5] > 0ULL && shifts_ptr != nullptr) {
                check(cudaMemsetAsync(shifts_ptr, 0,
                                      3 * static_cast<size_t>(status_host[5]) * sizeof(int32_t),
                                      stream),
                      "zero CUDA combined core shifts");
            }
            if (status_host[1] > 0ULL) {
                const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
                const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
                refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(),
                    d_out_target.data(), shifts_ptr, d_out_vectors.data(), d_out_distances.data(),
                    cap, d_status.data(), d_bad_shift.data());
                check(cudaGetLastError(), "launch CUDA exact refinement");
                download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
                download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
                finish(stream);
                if (status_host[3] != 0ULL) {
                    if (status_host[2] > remaining_budget) {
                        throw SearchError("resource limit exceeded: output edges");
                    }
                    overflowed = true;
                    return;
                }
            }
            require_search(shift_err != -2, "INT8 Tensor Core kernel was not compiled for sm_80+");
            require_search(shift_err == 0,
                           "a cell shift required by the neighbor list exceeds the int32 output "
                           "range");
            require_search(status_host[2] <= remaining_budget,
                           "resource limit exceeded: output edges");
            sink.diagnostics().candidates += status_host[0];
            sink.diagnostics().exact_resolutions += status_host[4];
            const int64_t edge_count = static_cast<int64_t>(status_host[2]);
            if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
                gpu_sorted = sort_soa_on_device<T>(
                    edge_count, options.ordering, offset + static_cast<int64_t>(count),
                    max_shift_est <= 127LL, d_out_source, d_out_target, d_out_shifts, d_out_vectors,
                    d_out_distances, options.vectors, options.distances, storage, stream);
            }
            if (allow_reserve_hint && !reserved_est && edge_count > 0 &&
                (done_fraction_num < done_fraction_den || extra_halo_factor > 1.0)) {
                const uint64_t projected =
                    sink.current_edges() +
                    std::min<uint64_t>(
                        remaining_budget,
                        static_cast<uint64_t>(static_cast<double>(edge_count) *
                                              (static_cast<double>(done_fraction_den) /
                                               static_cast<double>(done_fraction_num)) *
                                              extra_halo_factor));
                sink.reserve_hint(projected, options.vectors, options.distances);
                reserved_est = true;
            }
            if constexpr (Sink::kIsDeviceSink) {
                const bool adopted =
                    is_whole_single_batch &&
                    sink.try_adopt(edge_count, d_out_source, d_out_target, d_out_shifts,
                                   shifts_ptr != nullptr, d_out_vectors, d_out_distances,
                                   options.vectors, options.distances, storage, stream);
                if (!adopted) {
                    sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                                 shifts_ptr != nullptr ? d_out_shifts.data() : nullptr,
                                 options.vectors ? d_out_vectors.data() : nullptr,
                                 options.distances ? d_out_distances.data() : nullptr, storage,
                                 stream);
                }
                step3_timer.end_before_d2h(stream);
                finish(stream);
                step3_timer.commit(sink.diagnostics().gpu_search_ns);
            } else {
                step3_timer.end_before_d2h(stream);
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                             shifts_ptr != nullptr ? d_out_shifts.data() : nullptr,
                             options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
                step3_timer.commit(sink.diagnostics().gpu_search_ns, edge_count == 0);
            }
        };

        bool done_combined = false;
        bool reserved_estimate = false;
        const size_t core_total_init = use_tc_s8_split ? max_core_tc_tiles : count;
        const size_t halo_total_init = use_tc_s8_split ? max_halo_q_tc_tiles : boundary_count;
        // Combine Core + Halo in ONE GPU pass whenever GPU-resident, ordered, or
        // non-zero wraps, avoiding extra host syncs and DeviceSink reallocations.
        if (!skip_core_shifts && (Sink::kIsDeviceSink || count <= 4'194'304U)) {
            step3_timer.begin(stream);
            check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
                  "clear CUDA combined search status");
            check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                  "clear CUDA shift status");
            const bool defer_core_zero_shifts = !has_nonzero_wraps;
            launch_core(0, core_total_init, defer_core_zero_shifts ? nullptr : d_out_shifts.data());
            if (defer_core_zero_shifts) {
                snapshot_u64_kernel<<<1, 1, 0, stream>>>(&d_status.data()[2], &d_status.data()[5]);
                check(cudaGetLastError(), "snapshot CUDA core edge count");
            }
            launch_halo(0, halo_total_init, out_cap);
            bool overflowed = false;
            finish_search_batch(d_out_shifts.data(), out_cap, single_batch, defer_core_zero_shifts,
                                false, count, count, 1.0, reserved_estimate, overflowed);
            if (!overflowed) {
                done_combined = true;
            }
        }

        if (!done_combined) {
            size_t core_items = core_total_init;
            size_t halo_items = halo_total_init;
            if (use_tc_s8_split) {
                ctrl.count_a = 0;
                ctrl.count_b = 0;
                download(std::span<int32_t>(&ctrl.count_a, 1),
                         d_core_tile_offsets.data() + total_cells, stream);
                if (halo_node_count > 0) {
                    download(std::span<int32_t>(&ctrl.count_b, 1),
                             d_halo_q_tile_offsets.data() + total_cells, stream);
                }
                finish(stream);
                core_items = static_cast<size_t>(std::max(0, ctrl.count_a));
                halo_items = static_cast<size_t>(std::max(0, ctrl.count_b));
            }
            int32_t* core_shifts_ptr = skip_core_shifts ? nullptr : d_out_shifts.data();
            size_t batch_size = std::min<size_t>(core_items, 4'194'304U);
            if (!skip_core_shifts && count <= 4'194'304U) {
                batch_size = std::max<size_t>(1, core_items / 2U);
            }
            const double halo_headroom = halo_node_count > 0 ? 1.15 : 1.0;
            for (size_t first = 0; first < core_items;) {
                step3_timer.begin(stream);
                const size_t n = std::min(batch_size, core_items - first);
                check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
                      "clear CUDA core search status");
                check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                      "clear CUDA shift status");
                int32_t* core_shifts_ptr = skip_core_shifts ? nullptr : d_out_shifts.data();
                launch_core(first, n, core_shifts_ptr);
                bool overflowed = false;
                finish_search_batch(core_shifts_ptr, out_cap, false, false, true, n, core_items,
                                    halo_headroom, reserved_estimate, overflowed);
                if (overflowed) {
                    if (n > 1) {
                        batch_size = std::max<size_t>(1, n / 2U);
                        continue;
                    }
                    try_grow_split(false);
                    continue;
                }
                first += n;
            }
            if (halo_node_count > 0 && halo_items > 0) {
                size_t hbatch = std::min<size_t>(halo_items, 4'194'304U);
                for (size_t first = 0; first < halo_items;) {
                    step3_timer.begin(stream);
                    const size_t n = std::min(hbatch, halo_items - first);
                    check(
                        cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
                        "clear CUDA halo search status");
                    check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                          "clear CUDA shift status");
                    launch_halo(first, n, halo_out_cap);
                    bool overflowed = false;
                    finish_search_batch(d_out_shifts.data(), halo_out_cap, false, false, false, n,
                                        halo_items, 1.0, reserved_estimate, overflowed);
                    if (overflowed) {
                        if (n > 1) {
                            hbatch = std::max<size_t>(1, n / 2U);
                            continue;
                        }
                        try_grow_split(true);
                        continue;
                    }
                    first += n;
                }
            }
        }
        return true;
    }

    // =========================================================================
    // FAST PATH 3: UNIFIED PERIODIC (multi-image r_c > L, dense boundary, etc.)
    // =========================================================================
    DeviceBuffer<int32_t> d_cell_start(storage, total_cells + 1);
    DeviceBuffer<SortedFmid> d_sorted_fmid(storage, 0);
    DeviceBuffer<SortedPubImg> d_sorted_pub_img(storage, 0);
    DeviceBuffer<uint4> d_sorted_tc_b(storage, 0);
    DeviceBuffer<int32_t> d_zero_ords(storage, count);
    int64_t node_count = 0;
    CountSummary& count_summary = ctrl.csum;
    count_summary = CountSummary{double_to_ordered(0.0), double_to_ordered(0.0), 0};
    {
        DeviceBuffer<int32_t> d_cell_counts(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_cell_cursor(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_zero_cursor(storage, 1);
        DeviceBuffer<GpuImage> d_images(storage, active_images.size());
        DeviceBuffer<CountSummary> d_csum(storage, 1);

        upload(d_csum.data(), std::span<const CountSummary>(&count_summary, 1), stream);
        upload(d_images.data(), std::span<const GpuImage>(active_images), stream);
        check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t), stream),
              "clear CUDA unified cell counts");
        check(cudaMemsetAsync(d_zero_cursor.data(), 0, sizeof(int32_t), stream),
              "clear CUDA zero-ord cursor");
        if (count > static_cast<size_t>(INT32_MAX) / std::max<size_t>(1, active_images.size())) {
            return false;
        }
        count_unified_halo_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_w_f4.data(), static_cast<int64_t>(count), d_images.data(),
            static_cast<int>(active_images.size()), g, d_cell_counts.data(), d_csum.data());
        check(cudaGetLastError(), "launch CUDA unified halo count");

        size_t scan_bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_cell_counts.data(),
                                            d_cell_start.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "size CUDA unified scan workspace");
        DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
        check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_cell_counts.data(),
                                            d_cell_start.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "scan CUDA unified cell offsets");

        int32_t& node_count_32 = ctrl.count_a;
        node_count_32 = 0;
        download(std::span<CountSummary>(&count_summary, 1), d_csum.data(), stream);
        download(std::span<int32_t>(&node_count_32, 1), d_cell_start.data() + total_cells, stream);
        finish(stream);

        if (count_summary.fallback != 0 || node_count_32 < 0) {
            return false;
        }
        node_count = static_cast<int64_t>(node_count_32);
        require_search(static_cast<uint64_t>(node_count) <= options.budget.nodes,
                       "resource limit exceeded: target-image nodes");

        DeviceBuffer<SortedFmid> built_fmid(storage, static_cast<size_t>(node_count));
        DeviceBuffer<SortedPubImg> built_pub(storage, static_cast<size_t>(node_count));
        DeviceBuffer<uint4> built_tc_b(storage, want_tc_s8 ? static_cast<size_t>(node_count) : 0U);
        check(cudaMemcpyAsync(d_cell_cursor.data(), d_cell_start.data(),
                              (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                              stream),
              "copy CUDA unified scatter cursors");
        scatter_unified_halo_kernel<false><<<atom_blocks, kBlock, 0, stream>>>(
            d_w_f4.data(), d_wraps4.data(), static_cast<int64_t>(count), d_images.data(),
            static_cast<int>(active_images.size()), g, d_cell_cursor.data(), built_fmid.data(),
            built_pub.data(), d_zero_ords.data(), d_zero_cursor.data());
        check(cudaGetLastError(), "launch CUDA unified halo scatter");
        if (want_tc_s8 && node_count > 0) {
            const unsigned nblocks =
                static_cast<unsigned>((static_cast<size_t>(node_count) + kBlock - 1) / kBlock);
            pack_tc_b_linear_kernel<<<nblocks, kBlock, 0, stream>>>(built_fmid.data(), node_count,
                                                                    g.inv_bin_f, built_tc_b.data());
            check(cudaGetLastError(), "launch CUDA unified linear TC pack");
        }
        d_sorted_fmid.swap(built_fmid);
        d_sorted_pub_img.swap(built_pub);
        d_sorted_tc_b.swap(built_tc_b);
    }

    const double max_err = ordered_to_double(count_summary.max_err_ord);
    const double max_mag = std::max(options.cutoff, ordered_to_double(count_summary.max_mag_ord));
    float r_pad_f = 0.0f;
    bool fast_fp32 = false;
    float fast_reject_r2 = 0.0f;
    float fast_accept_r2 = -1.0f;
    if (!build_fp32_screen_params(max_err, max_mag, options.cutoff, r_pad_f, fast_fp32,
                                  fast_reject_r2, fast_accept_r2)) {
        return false;
    }

    int32_t tc_s8_r_rej2 = 0;
    const bool use_tc_s8_uni =
        want_tc_s8 && fast_fp32 &&
        build_tc_s8_cell_screen_params(max_err, options.cutoff, r_pad_f, g, tc_s8_r_rej2);

    DeviceBuffer<SortedFmid> d_src_fmid(storage, use_tc_s8_uni ? count : 0U);
    DeviceBuffer<int32_t> d_src_tile_offsets(storage, 0);
    DeviceBuffer<TcCellTile> d_src_tiles(storage, 0);
    size_t max_uni_tc_tiles = 0;
    if (use_tc_s8_uni) {
        DeviceBuffer<int32_t> d_src_counts(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_src_start(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_src_cursor(storage, total_cells + 1);
        check(cudaMemsetAsync(d_src_counts.data(), 0, (total_cells + 1) * sizeof(int32_t), stream),
              "clear CUDA unified TC source counts");
        count_core_and_boundary_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_w_f4.data(), d_wraps4.data(), static_cast<int64_t>(count), g, d_src_counts.data(),
            nullptr, nullptr);
        check(cudaGetLastError(), "launch CUDA unified TC source count");
        size_t scan_bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_src_counts.data(),
                                            d_src_start.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "size CUDA unified TC source scan");
        DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
        check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_src_counts.data(),
                                            d_src_start.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "scan CUDA unified TC source offsets");
        check(cudaMemcpyAsync(d_src_cursor.data(), d_src_start.data(),
                              (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                              stream),
              "copy CUDA unified TC source cursors");
        scatter_core_kernel<T, false><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, d_w_f4.data(), static_cast<int64_t>(count), g, d_src_cursor.data(),
            d_src_fmid.data(), nullptr);
        check(cudaGetLastError(), "launch CUDA unified TC source scatter");
        max_uni_tc_tiles =
            build_tc_cell_tiles_async(d_src_start.data(), total_cells, count, d_src_tile_offsets,
                                      d_src_tiles, storage, stream);
    }

    {
        DeviceBuffer<float4> empty_wf(storage, 0);
        d_w_f4.swap(empty_wf);
        if (!use_tc_s8_uni) {
            DeviceBuffer<int4> empty_wr(storage, 0);
            d_wraps4.swap(empty_wr);
        }
    }

    const int64_t max_shift_est = std::max({upper[0], upper[1], upper[2]}) +
                                  2LL * static_cast<int64_t>(wrap_summary.max_abs_wrap);
    if (options.tensor_core && !use_tc_s8_uni) {
        return try_run_tc_brick_cell_list<T, true>(
            d_pos_ptr, d_sorted_fmid.data(), d_sorted_pub_img.data(), d_zero_ords.data(),
            d_cell_start.data(), count, node_count, image_count, max_shift_est, max_err, r_pad_f, g,
            cell, offset, options, single_batch, storage, stream, step3_timer, sink, gpu_sorted);
    }
    if (!fast_fp32) {
        return false;
    }

    sink.diagnostics().images += static_cast<uint64_t>(image_count);
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(node_count));
    sink.diagnostics().cell_list_sources += count;
    if (use_tc_s8_uni) {
        sink.diagnostics().tensor_core_sources += count;
    }

    DenseSearchParams sp{};
    std::copy(cell.begin(), cell.end(), sp.cell);
    for (int i = 0; i < 9; ++i) {
        sp.cell_f[i] = static_cast<float>(cell[i]);
    }
    sp.cutoff = options.cutoff;
    sp.inv_bin_f = g.inv_bin_f;
    sp.r_pad_f = r_pad_f;
    for (int c = 0; c < 3; ++c) {
        sp.grid_lo[c] = g.grid_lo[c];
        sp.grid_dim[c] = g.grid_dim[c];
    }
    sp.structure_offset = offset;
    sp.fast_reject_r2 = fast_reject_r2;
    sp.fast_accept_r2 = fast_accept_r2;
    sp.fast_fp32 = fast_fp32;
    sp.periodic = true;
    sp.half_list = options.half_list;
    sp.include_self = options.include_self;
    sp.need_vectors = options.vectors;
    sp.need_distances = options.distances;

    const uint64_t init_budget = options.budget.edges - sink.current_edges();
    const uint64_t max_batch_edges =
        (Sink::kIsDeviceSink && count >= (8ULL << 20)) ? (48ULL << 20) : (16ULL << 20);
    int64_t out_cap = estimate_output_capacity(count, domain_vol, options.cutoff, options.half_list,
                                               options.include_self, init_budget, max_batch_edges);
    int64_t ambig_cap = std::min<int64_t>(std::max<int64_t>(out_cap, 1 << 14), 1 << 19);

    DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int32_t> d_out_shifts(storage, 3 * static_cast<size_t>(out_cap));
    DeviceBuffer<T> d_out_vectors(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_distances(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
    DeviceBuffer<unsigned long long> d_status(storage, 6);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    auto try_grow_uni = [&](uint64_t status_ambig, uint64_t status_edges, uint64_t rem_budget) {
        const uint64_t per_unit_limit = (use_tc_s8_uni ? 32ULL : 1ULL) * uint64_t{UINT32_MAX};
        if (status_edges > rem_budget) {
            throw SearchError("resource limit exceeded: output edges");
        }
        if (status_edges > per_unit_limit) {
            throw SearchError(
                "resource limit exceeded: per-point neighbor count exceeds UINT32_MAX");
        }
        bool grew = false;
        const uint64_t max_out = std::min(rem_budget, per_unit_limit);
        const uint64_t cur_out = static_cast<uint64_t>(out_cap);
        const uint64_t cur_ambig = static_cast<uint64_t>(ambig_cap);
        if ((status_edges > cur_out || status_ambig < cur_ambig) && cur_out < max_out) {
            const uint64_t next_out =
                std::min<uint64_t>(max_out, std::max<uint64_t>(cur_out * 2ULL, status_edges));
            out_cap = static_cast<int64_t>(next_out);
            DeviceBuffer<int64_t> ns(storage, static_cast<size_t>(next_out));
            DeviceBuffer<int64_t> nt(storage, static_cast<size_t>(next_out));
            DeviceBuffer<int32_t> nsh(storage, 3 * static_cast<size_t>(next_out));
            DeviceBuffer<T> nv(storage, options.vectors ? 3 * static_cast<size_t>(next_out) : 0);
            DeviceBuffer<T> ndist(storage, options.distances ? static_cast<size_t>(next_out) : 0);
            d_out_source.swap(ns);
            d_out_target.swap(nt);
            d_out_shifts.swap(nsh);
            d_out_vectors.swap(nv);
            d_out_distances.swap(ndist);
            grew = true;
        }
        if (status_ambig >= cur_ambig && cur_ambig < per_unit_limit) {
            const uint64_t next_ambig = std::min<uint64_t>(
                per_unit_limit, std::max<uint64_t>(cur_ambig * 2ULL, status_ambig + 1024ULL));
            ambig_cap = static_cast<int64_t>(next_ambig);
            DeviceBuffer<AmbiguousPair> na(storage, static_cast<size_t>(next_ambig));
            d_ambig.swap(na);
            grew = true;
        }
        if (!grew) {
            throw SearchError("resource limit exceeded: output edges");
        }
    };

    size_t uni_total_items = use_tc_s8_uni ? max_uni_tc_tiles : count;
    size_t batch_size = use_tc_s8_uni ? uni_total_items
                                      : ((Sink::kIsDeviceSink && count >= (8ULL << 20))
                                             ? count
                                             : std::min<size_t>(count, 4'194'304U));
    bool uni_tiles_exact_known = false;
    size_t first = 0;
    bool reserved_estimate = false;
    while (first < uni_total_items) {
        step3_timer.begin(stream);
        const size_t n = std::min(batch_size, uni_total_items - first);
        const uint64_t remaining_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
              "clear CUDA unified search status");
        check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
              "clear CUDA shift status");
        if (use_tc_s8_uni) {
            const unsigned blocks = static_cast<unsigned>((n + kTcCellWarps - 1) / kTcCellWarps);
            if (options.half_list) {
                tc_s8_periodic_27_kernel<T, true, true><<<blocks, kTcCellThreads, 0, stream>>>(
                    d_pos_ptr, d_wraps4.data(), d_src_fmid.data(), d_src_tiles.data(),
                    d_src_tile_offsets.data(), static_cast<int64_t>(total_cells),
                    static_cast<int32_t>(first), static_cast<int32_t>(n), d_sorted_fmid.data(),
                    d_sorted_pub_img.data(), d_sorted_tc_b.data(), d_cell_start.data(),
                    tc_s8_r_rej2, sp, d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                    d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                    ambig_cap, d_status.data(), d_bad_shift.data());
            } else {
                tc_s8_periodic_27_kernel<T, true, false><<<blocks, kTcCellThreads, 0, stream>>>(
                    d_pos_ptr, d_wraps4.data(), d_src_fmid.data(), d_src_tiles.data(),
                    d_src_tile_offsets.data(), static_cast<int64_t>(total_cells),
                    static_cast<int32_t>(first), static_cast<int32_t>(n), d_sorted_fmid.data(),
                    d_sorted_pub_img.data(), d_sorted_tc_b.data(), d_cell_start.data(),
                    tc_s8_r_rej2, sp, d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                    d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                    ambig_cap, d_status.data(), d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA unified INT8 TC periodic search");
        } else {
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            if (options.half_list) {
                search_unified_periodic_kernel<T, true><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_zero_ords.data(), d_sorted_fmid.data(), d_sorted_pub_img.data(),
                    d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                    d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                    d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                    ambig_cap, d_status.data(), d_bad_shift.data());
            } else {
                search_unified_periodic_kernel<T, false><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_zero_ords.data(), d_sorted_fmid.data(), d_sorted_pub_img.data(),
                    d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                    d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                    d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(),
                    ambig_cap, d_status.data(), d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA unified periodic search");
        }

        unsigned long long* status_host = ctrl.status;
        int& shift_err = ctrl.shift_err;
        download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
        download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
        finish(stream);

        if (status_host[3] != 0ULL) {
            if (status_host[2] > remaining_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            if (use_tc_s8_uni && !uni_tiles_exact_known) {
                download(std::span<int32_t>(&ctrl.count_a, 1),
                         d_src_tile_offsets.data() + total_cells, stream);
                finish(stream);
                uni_total_items = static_cast<size_t>(std::max(0, ctrl.count_a));
                uni_tiles_exact_known = true;
                batch_size = std::max<size_t>(1, uni_total_items / 2U);
                continue;
            }
            if (n > 1) {
                batch_size = std::max<size_t>(1, n / 2U);
                continue;
            }
            try_grow_uni(status_host[1], status_host[2], remaining_budget);
            continue;
        }
        if (status_host[1] > 0ULL) {
            const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
            const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
            refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(), d_out_target.data(),
                d_out_shifts.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                d_status.data(), d_bad_shift.data());
            check(cudaGetLastError(), "launch CUDA exact refinement");
            download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (use_tc_s8_uni && !uni_tiles_exact_known) {
                    download(std::span<int32_t>(&ctrl.count_a, 1),
                             d_src_tile_offsets.data() + total_cells, stream);
                    finish(stream);
                    uni_total_items = static_cast<size_t>(std::max(0, ctrl.count_a));
                    uni_tiles_exact_known = true;
                    batch_size = std::max<size_t>(1, uni_total_items / 2U);
                    continue;
                }
                if (n > 1) {
                    batch_size = std::max<size_t>(1, n / 2U);
                    continue;
                }
                try_grow_uni(status_host[1], status_host[2], remaining_budget);
                continue;
            }
        }
        require_search(shift_err != -2, "INT8 Tensor Core kernel was not compiled for sm_80+");
        require_search(shift_err == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");
        sink.diagnostics().candidates += status_host[0];
        sink.diagnostics().exact_resolutions += status_host[4];

        const int64_t edge_count = static_cast<int64_t>(status_host[2]);
        const bool is_whole_single_batch =
            single_batch && first == 0 && first + n == uni_total_items;
        if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
            gpu_sorted = sort_soa_on_device<T>(
                edge_count, options.ordering, offset + static_cast<int64_t>(count),
                max_shift_est <= 127LL, d_out_source, d_out_target, d_out_shifts, d_out_vectors,
                d_out_distances, options.vectors, options.distances, storage, stream);
        }
        if (!reserved_estimate && first + n < uni_total_items && edge_count > 0) {
            const uint64_t projected =
                sink.current_edges() +
                std::min<uint64_t>(
                    remaining_budget,
                    static_cast<uint64_t>(
                        static_cast<double>(edge_count) *
                        (static_cast<double>(uni_total_items) / static_cast<double>(n)) * 1.1));
            sink.reserve_hint(projected, options.vectors, options.distances);
            reserved_estimate = true;
        }
        if constexpr (Sink::kIsDeviceSink) {
            const bool adopted =
                is_whole_single_batch &&
                sink.try_adopt(edge_count, d_out_source, d_out_target, d_out_shifts, true,
                               d_out_vectors, d_out_distances, options.vectors, options.distances,
                               storage, stream);
            if (!adopted) {
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                             d_out_shifts.data(), options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
            }
            step3_timer.end_before_d2h(stream);
            finish(stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns);
        } else {
            step3_timer.end_before_d2h(stream);
            sink.receive(edge_count, d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                         options.vectors ? d_out_vectors.data() : nullptr,
                         options.distances ? d_out_distances.data() : nullptr, storage, stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns, edge_count == 0);
        }
        first += n;
    }
    return true;
}

} // namespace gpu_native
