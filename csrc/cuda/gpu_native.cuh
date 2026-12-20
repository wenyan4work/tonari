#pragma once

// GPU-native exact neighbor search fast path for CUDA 13+.
// Included inside tonari::cuda_detail anonymous namespace in csrc/cuda/search.cu.

namespace gpu_native {

constexpr int kBlock = 256;
constexpr int kSmemImages = 128;
constexpr uint64_t kMaxDenseGridCells = 200'000'000ULL;

struct alignas(16) SortedFmid {
    float x;
    float y;
    float z;
    int32_t atom;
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
    bool periodic;
    bool half_list;
    bool include_self;
    bool need_vectors;
    bool need_distances;
};

struct LexKey {
    int64_t source;
    int64_t target;
    int32_t sx;
    int32_t sy;
    int32_t sz;
};

struct LexKeyDecomposer {
    __host__ __device__ auto operator()(LexKey& k) const {
        return cuda::std::tie(k.source, k.target, k.sx, k.sy, k.sz);
    }
};

__host__ __device__ __forceinline__ uint64_t double_to_ordered(double v) {
#ifdef __CUDA_ARCH__
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
#else
    const uint64_t bits = std::bit_cast<uint64_t>(v);
#endif
    return (bits & 0x8000000000000000ULL) ? ~bits : (bits ^ 0x8000000000000000ULL);
}

__host__ __device__ __forceinline__ double ordered_to_double(uint64_t ord) {
    const uint64_t bits = (ord & 0x8000000000000000ULL) ? (ord ^ 0x8000000000000000ULL) : ~ord;
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return std::bit_cast<double>(bits);
#endif
}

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
        out.bad = a.bad | b.bad;
        out.fallback = a.fallback | b.fallback;
        return out;
    }
};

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

// Periodic wrap & bounds kernel: pure-FP32 reduction & error bounds (minimal FP64
// ops even in FP64 mode), keeping wrap=0 whenever frac is already inside [0, 1].
template <class T>
__global__ void wrap_periodic_kernel(const T* __restrict__ positions, int64_t count,
                                     WrapParams params, float4* __restrict__ w_f4_out,
                                     int4* __restrict__ wraps4_out,
                                     WrapSummary* __restrict__ summary) {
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
                    const float rel = pf[c] - params.approx_origin_f[c];
                    const float err = 0x1p-23f * fabsf(rel) + 0x1p-120f;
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
                // strictly by 2^-24 * |fv| + 2^-150, certified in pure FP32!
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float fv = static_cast<float>(pd[c] - params.approx_origin[c]);
                    const float err_f = 0x1p-23f * fabsf(fv) + 0x1p-120f;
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
        const float pad_f = __fmul_ru(2.0f, max_we);
        w_f4_out[i] = make_float4(wf[0], wf[1], wf[2], pad_f);
        wraps4_out[i] = make_int4(wrap[0], wrap[1], wrap[2], static_cast<int32_t>(bmask));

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

__device__ __forceinline__ bool fp32_cell_id(const float f[3], const GridGeom& g, int32_t& cid) {
    const float sx = __fmul_rn(f[0], g.inv_bin_f);
    const float sy = __fmul_rn(f[1], g.inv_bin_f);
    const float sz = __fmul_rn(f[2], g.inv_bin_f);
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz) || fabsf(sx) >= 0x1p22f ||
        fabsf(sy) >= 0x1p22f || fabsf(sz) >= 0x1p22f) {
        return false;
    }
    const int32_t bx = __float2int_rd(sx) - g.grid_lo[0];
    const int32_t by = __float2int_rd(sy) - g.grid_lo[1];
    const int32_t bz = __float2int_rd(sz) - g.grid_lo[2];
    if (bx < 0 || bx >= g.grid_dim[0] || by < 0 || by >= g.grid_dim[1] || bz < 0 ||
        bz >= g.grid_dim[2]) {
        return false;
    }
    cid = (bx * g.grid_dim[1] + by) * g.grid_dim[2] + bz;
    return true;
}

__device__ __forceinline__ int32_t warp_atomic_add_i32(int32_t* counter) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    const int count = __popc(mask);
    const int rank = __popc(mask & ((1U << lane) - 1U));
    int32_t base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, count);
    }
    return __shfl_sync(mask, base, leader) + rank;
}

__device__ __forceinline__ unsigned long long warp_atomic_add(unsigned long long* counter,
                                                              unsigned long long delta) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    const unsigned int count = __popc(mask);
    const unsigned int rank = __popc(mask & ((1U << lane) - 1U));
    unsigned long long base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, static_cast<unsigned long long>(count) * delta);
    }
    return __shfl_sync(mask, base, leader) + static_cast<unsigned long long>(rank) * delta;
}

// Warp-level variable-count reservation (called by all 32 lanes of a warp):
// performs at most 1 global atomicAdd per warp.
__device__ __forceinline__ unsigned long long warp_reserve_full(unsigned long long* counter,
                                                                unsigned int my_count) {
    const int lane = threadIdx.x & 31;
    unsigned int val = my_count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned int n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= offset) {
            val += n;
        }
    }
    const unsigned int excl = val - my_count;
    const unsigned int total = __shfl_sync(0xffffffffu, val, 31);
    unsigned long long base = 0;
    if (lane == 31 && total > 0U) {
        base = atomicAdd(counter, static_cast<unsigned long long>(total));
    }
    base = __shfl_sync(0xffffffffu, base, 31);
    return base + static_cast<unsigned long long>(excl);
}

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

template <class T>
__global__ void scatter_0p_kernel(const T* __restrict__ positions, int64_t count, GridGeom g,
                                  int32_t* __restrict__ cell_cursor,
                                  SortedFmid* __restrict__ sorted_fmid) {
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
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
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

__global__ void scatter_core_kernel(const float4* __restrict__ w_f4, int64_t count, GridGeom g,
                                    int32_t* __restrict__ cell_cursor,
                                    SortedFmid* __restrict__ sorted_fmid) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float4 wf = w_f4[i];
        const float f[3] = {wf.x, wf.y, wf.z};
        int32_t cid = 0;
        if (fp32_cell_id(f, g, cid)) {
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{wf.x, wf.y, wf.z, static_cast<int32_t>(i)};
        }
    }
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

__global__ void
scatter_halo_only_kernel(const float4* __restrict__ w_f4, const int4* __restrict__ wraps4,
                         const int32_t* __restrict__ boundary_atoms, int64_t boundary_count,
                         const GpuImage* __restrict__ images, int num_images, GridGeom g,
                         int32_t* __restrict__ cell_cursor, SortedFmid* __restrict__ sorted_fmid,
                         SortedPubImg* __restrict__ sorted_pub_img) {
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
            int32_t cid = 0;
            if (!fp32_cell_id(f, g, cid)) {
                continue;
            }
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], i};
            sorted_pub_img[pos] =
                SortedPubImg{im.img[0] - wr.x, im.img[1] - wr.y, im.img[2] - wr.z, 0};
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

__global__ void scatter_unified_halo_kernel(const float4* __restrict__ w_f4,
                                            const int4* __restrict__ wraps4, int64_t count,
                                            const GpuImage* __restrict__ images, int num_images,
                                            GridGeom g, int32_t* __restrict__ cell_cursor,
                                            SortedFmid* __restrict__ sorted_fmid,
                                            SortedPubImg* __restrict__ sorted_pub_img,
                                            int32_t* __restrict__ zero_ords,
                                            int32_t* __restrict__ zero_cursor) {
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
            int32_t cid = 0;
            if (!fp32_cell_id(f, g, cid)) {
                continue;
            }
            const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
            sorted_fmid[pos] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
            sorted_pub_img[pos] = SortedPubImg{im.img[0] - wr.x, im.img[1] - wr.y, im.img[2] - wr.z,
                                               im.is_zero ? 1 : 0};
            if (im.is_zero) {
                const int32_t zpos = warp_atomic_add_i32(zero_cursor);
                zero_ords[zpos] = pos;
            }
        }
    }
}

// Precision-mode geometry reconstruction:
// - FP32 mode (T = float): certified directed FP32 displacement + sqrtf (exact fallback).
// - FP64 mode (T = double): certified directed FP64 displacement + sqrt (exact fallback).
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
// - Registers buffer up to 12 accepted neighbors per thread for zero-wrap fast
//   path, flushing ONCE at thread exit via 1 warp-aggregated atomicAdd!
// - Skips writing out_shifts completely when out_shifts == nullptr!
template <class T, bool HasWraps, bool HalfList>
__global__ void search_core_halfshell_kernel(
    const T* __restrict__ positions, const int4* __restrict__ wraps4,
    const SortedFmid* __restrict__ sorted_fmid, const int32_t* __restrict__ cell_start,
    int64_t first_idx, int64_t batch_n, DenseSearchParams params, int64_t* __restrict__ out_source,
    int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
    T* __restrict__ out_distances, int64_t out_cap, AmbiguousPair* __restrict__ ambig_out,
    int64_t ambig_cap, unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    constexpr int kRegBuf = 12;
    int32_t reg_t[kRegBuf];
    int reg_n = 0;
    int32_t s = 0;
    int64_t visited = 0;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active_thread = tid < batch_n;
    const bool use_reg_buf = !HasWraps && !params.need_vectors && !params.need_distances;

    if (active_thread) {
        const int64_t ord = first_idx + tid;
        const SortedFmid sf = sorted_fmid[ord];
        s = sf.atom;
        const int64_t s64 = static_cast<int64_t>(s);
        int4 sw{0, 0, 0, 0};
        if constexpr (HasWraps) {
            sw = wraps4[s64];
        }

        if (params.include_self) {
            ++visited;
            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
            if (pos < static_cast<unsigned long long>(out_cap)) {
                const int64_t zshift[3] = {0, 0, 0};
                emit_soa_edge<T>(positions, params, s, s, zshift, pos, out_source, out_target,
                                 out_shifts, out_vectors, out_distances, bad_shift);
            } else {
                atomicExch(&status[3], 1ULL);
            }
        }

        const float sm[3] = {sf.x, sf.y, sf.z};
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
        const bool use_fp32 = params.fast_fp32;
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
            const int64_t s_id = params.structure_offset + static_cast<int64_t>(s);
            for (int k = 0; k < reg_n; ++k) {
                const int64_t t_id = params.structure_offset + static_cast<int64_t>(reg_t[k]);
                if constexpr (HalfList) {
                    const uint64_t p = base + static_cast<uint64_t>(k);
                    out_source[p] = s_id < t_id ? s_id : t_id;
                    out_target[p] = s_id < t_id ? t_id : s_id;
                    if (out_shifts != nullptr) {
                        out_shifts[3 * p] = 0;
                        out_shifts[3 * p + 1] = 0;
                        out_shifts[3 * p + 2] = 0;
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
                }
            }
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
                Decision dec = Decision::reject;
                if (use_fp32) {
                    const float dx = tm.x - sm[0];
                    const float dy_f = tm.y - sm[1];
                    const float dz_f = tm.z - sm[2];
                    const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                    if (d2 > rej_r2) {
                        continue;
                    }
                    if (d2 < acc_r2) {
                        dec = Decision::accept;
                    }
                }
                const int32_t t = tm.atom;
                if (dec == Decision::accept && use_reg_buf) {
                    reg_t[reg_n++] = t;
                    if (reg_n == kRegBuf) {
                        if (!flush_reg_overflow()) {
                            aborted = true;
                            return;
                        }
                    }
                    continue;
                }
                int64_t shift[3] = {0, 0, 0};
                if constexpr (HasWraps) {
                    const int4 tw = wraps4[static_cast<int64_t>(t)];
                    shift[0] = static_cast<int64_t>(sw.x) - static_cast<int64_t>(tw.x);
                    shift[1] = static_cast<int64_t>(sw.y) - static_cast<int64_t>(tw.y);
                    shift[2] = static_cast<int64_t>(sw.z) - static_cast<int64_t>(tw.z);
                }
                if (dec == Decision::reject) {
                    const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                          static_cast<double>(positions[3 * s64 + 1]),
                                          static_cast<double>(positions[3 * s64 + 2])};
                    const int64_t t64 = static_cast<int64_t>(t);
                    const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                          static_cast<double>(positions[3 * t64 + 1]),
                                          static_cast<double>(positions[3 * t64 + 2])};
                    dec = filter(sp, tp, params.cell, shift, params.cutoff);
                }
                if (dec == Decision::accept) {
                    if (use_reg_buf) {
                        reg_t[reg_n++] = t;
                        if (reg_n == kRegBuf) {
                            if (!flush_reg_overflow()) {
                                aborted = true;
                                return;
                            }
                        }
                    } else if constexpr (HalfList) {
                        const bool swap_st = t < s;
                        const int32_t a = swap_st ? t : s;
                        const int32_t b = swap_st ? s : t;
                        const int64_t hshift[3] = {swap_st ? -shift[0] : shift[0],
                                                   swap_st ? -shift[1] : shift[1],
                                                   swap_st ? -shift[2] : shift[2]};
                        const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                        if (pos < static_cast<unsigned long long>(out_cap)) {
                            emit_soa_edge<T>(positions, params, a, b, hshift, pos, out_source,
                                             out_target, out_shifts, out_vectors, out_distances,
                                             bad_shift);
                        } else {
                            atomicExch(&status[3], 1ULL);
                            aborted = true;
                            return;
                        }
                    } else {
                        const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                        if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                            emit_soa_pair<T>(positions, params, s, t, shift, pos, out_source,
                                             out_target, out_shifts, out_vectors, out_distances,
                                             bad_shift);
                        } else {
                            atomicExch(&status[3], 1ULL);
                            aborted = true;
                            return;
                        }
                    }
                } else if (dec == Decision::ambiguous) {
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
                const int64_t s_id = params.structure_offset + static_cast<int64_t>(s);
                for (int k = 0; k < reg_n; ++k) {
                    const int64_t t_id = params.structure_offset + static_cast<int64_t>(reg_t[k]);
                    if constexpr (HalfList) {
                        const uint64_t p = base + static_cast<uint64_t>(k);
                        out_source[p] = s_id < t_id ? s_id : t_id;
                        out_target[p] = s_id < t_id ? t_id : s_id;
                        if (out_shifts != nullptr) {
                            out_shifts[3 * p] = 0;
                            out_shifts[3 * p + 1] = 0;
                            out_shifts[3 * p + 2] = 0;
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
            const bool use_fp32 = params.fast_fp32;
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
                        Decision dec = Decision::reject;
                        if (use_fp32) {
                            const float dx = tm.x - sm[0];
                            const float dy_f = tm.y - sm[1];
                            const float dz_f = tm.z - sm[2];
                            const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                            if (d2 > rej_r2) {
                                continue;
                            }
                            if (d2 < acc_r2) {
                                dec = Decision::accept;
                            }
                        }
                        if (dec == Decision::reject) {
                            if (!shift_loaded) {
                                const SortedPubImg pi = halo_pub_img[idx];
                                shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                                shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                                shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                                shift_loaded = true;
                            }
                            const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                                  static_cast<double>(positions[3 * s64 + 1]),
                                                  static_cast<double>(positions[3 * s64 + 2])};
                            const int64_t t64 = static_cast<int64_t>(t);
                            const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                                  static_cast<double>(positions[3 * t64 + 1]),
                                                  static_cast<double>(positions[3 * t64 + 2])};
                            dec = filter(sp, tp, params.cell, shift, params.cutoff);
                        }
                        if (dec == Decision::accept) {
                            if (!shift_loaded) {
                                const SortedPubImg pi = halo_pub_img[idx];
                                shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                                shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                                shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                            }
                            if constexpr (HalfList) {
                                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                                if (pos < static_cast<unsigned long long>(out_cap)) {
                                    emit_soa_edge<T>(positions, params, s, t, shift, pos,
                                                     out_source, out_target, out_shifts,
                                                     out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            } else {
                                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                    emit_soa_pair<T>(positions, params, s, t, shift, pos,
                                                     out_source, out_target, out_shifts,
                                                     out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            }
                        } else if (dec == Decision::ambiguous) {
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
// over compacted central-image source ordinals (count threads, not node_count!).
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
            const bool use_fp32 = params.fast_fp32;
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
                                emit_soa_edge<T>(positions, params, s, s, shift, pos, out_source,
                                                 out_target, out_shifts, out_vectors, out_distances,
                                                 bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                break;
                            }
                            continue;
                        }

                        visited += HalfList ? 1 : 2;
                        Decision dec = Decision::reject;
                        if (use_fp32) {
                            const float dx = tm.x - sm[0];
                            const float dy_f = tm.y - sm[1];
                            const float dz_f = tm.z - sm[2];
                            const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                            if (d2 > rej_r2) {
                                continue;
                            }
                            if (d2 < acc_r2) {
                                dec = Decision::accept;
                            }
                        }
                        if (dec == Decision::reject) {
                            if (!shift_loaded) {
                                const SortedPubImg pi = sorted_pub_img[idx];
                                shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                                shift_loaded = true;
                            }
                            const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                                  static_cast<double>(positions[3 * s64 + 1]),
                                                  static_cast<double>(positions[3 * s64 + 2])};
                            const int64_t t64 = static_cast<int64_t>(t);
                            const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                                  static_cast<double>(positions[3 * t64 + 1]),
                                                  static_cast<double>(positions[3 * t64 + 2])};
                            dec = filter(sp, tp, params.cell, shift, params.cutoff);
                        }

                        if (dec == Decision::accept) {
                            if (!shift_loaded) {
                                const SortedPubImg pi = sorted_pub_img[idx];
                                shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                            }
                            if constexpr (HalfList) {
                                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                                if (pos < static_cast<unsigned long long>(out_cap)) {
                                    emit_soa_edge<T>(positions, params, s, t, shift, pos,
                                                     out_source, out_target, out_shifts,
                                                     out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            } else {
                                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                    emit_soa_pair<T>(positions, params, s, t, shift, pos,
                                                     out_source, out_target, out_shifts,
                                                     out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    aborted = true;
                                    break;
                                }
                            }
                        } else if (dec == Decision::ambiguous) {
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
        if (exact_inside(sp, tp, params.cell, shift, params.cutoff)) {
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

__global__ void build_lex_keys_kernel(const int64_t* __restrict__ source,
                                      const int64_t* __restrict__ target,
                                      const int32_t* __restrict__ shifts, int64_t count,
                                      LexKey* __restrict__ keys, int32_t* __restrict__ indices) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t sx = shifts != nullptr ? shifts[3 * i] : 0;
        const int32_t sy = shifts != nullptr ? shifts[3 * i + 1] : 0;
        const int32_t sz = shifts != nullptr ? shifts[3 * i + 2] : 0;
        keys[i] = LexKey{source[i], target[i], sx, sy, sz};
        indices[i] = static_cast<int32_t>(i);
    }
}

__global__ void build_packed64_lex_keys_kernel(const int64_t* __restrict__ source,
                                               const int64_t* __restrict__ target,
                                               const int32_t* __restrict__ shifts, int64_t count,
                                               uint64_t* __restrict__ keys,
                                               int32_t* __restrict__ indices,
                                               int* __restrict__ overflow) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const uint64_t s = static_cast<uint64_t>(source[i]);
        const uint64_t t = static_cast<uint64_t>(target[i]);
        const int32_t sx = (shifts != nullptr ? shifts[3 * i] : 0) + 128;
        const int32_t sy = (shifts != nullptr ? shifts[3 * i + 1] : 0) + 128;
        const int32_t sz = (shifts != nullptr ? shifts[3 * i + 2] : 0) + 128;
        if (overflow != nullptr && (s >= (1ULL << 20) || t >= (1ULL << 20) || sx < 0 || sx > 255 ||
                                    sy < 0 || sy > 255 || sz < 0 || sz > 255)) {
            atomicExch(overflow, 1);
        }
        keys[i] = (s << 44U) | (t << 24U) | (static_cast<uint64_t>(sx & 255) << 16U) |
                  (static_cast<uint64_t>(sy & 255) << 8U) | static_cast<uint64_t>(sz & 255);
        indices[i] = static_cast<int32_t>(i);
    }
}

__global__ void iota32_kernel(int32_t* __restrict__ out, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        out[i] = static_cast<int32_t>(i);
    }
}

template <class T>
__global__ void
gather_soa_kernel(const int32_t* __restrict__ perm, int64_t count,
                  const int64_t* __restrict__ in_source, const int64_t* __restrict__ in_target,
                  const int32_t* __restrict__ in_shifts, const T* __restrict__ in_vectors,
                  const T* __restrict__ in_distances, int64_t* __restrict__ out_source,
                  int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts,
                  T* __restrict__ out_vectors, T* __restrict__ out_distances) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t src = static_cast<int64_t>(perm[i]);
        out_source[i] = in_source[src];
        out_target[i] = in_target[src];
        if (out_shifts != nullptr) {
            out_shifts[3 * i] = in_shifts[3 * src];
            out_shifts[3 * i + 1] = in_shifts[3 * src + 1];
            out_shifts[3 * i + 2] = in_shifts[3 * src + 2];
        }
        if (out_vectors != nullptr) {
            out_vectors[3 * i] = in_vectors[3 * src];
            out_vectors[3 * i + 1] = in_vectors[3 * src + 1];
            out_vectors[3 * i + 2] = in_vectors[3 * src + 2];
        }
        if (out_distances != nullptr) {
            out_distances[i] = in_distances[src];
        }
    }
}

template <class T>
bool sort_soa_on_device(int64_t count, Ordering ordering, int64_t max_atom_id,
                        bool known_small_shifts, DeviceBuffer<int64_t>& d_source,
                        DeviceBuffer<int64_t>& d_target, DeviceBuffer<int32_t>& d_shifts,
                        DeviceBuffer<T>& d_vectors, DeviceBuffer<T>& d_distances, bool need_vectors,
                        bool need_distances, DeviceStorage& storage, cudaStream_t stream) {
    if (ordering == Ordering::unspecified || count <= 1) {
        return true;
    }
    if (count > INT32_MAX) {
        return false;
    }
    const size_t n = static_cast<size_t>(count);
    const bool has_shifts = d_shifts.data() != nullptr;
    const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
    DeviceBuffer<int32_t> d_perm_in(storage, n);
    DeviceBuffer<int32_t> d_perm_out(storage, n);

    if (ordering == Ordering::source) {
        iota32_kernel<<<blocks, kBlock, 0, stream>>>(d_perm_in.data(), count);
        check(cudaGetLastError(), "iota CUDA source sort indices");
        DeviceBuffer<int64_t> d_key_out(storage, n);
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_source.data(),
                                              d_key_out.data(), d_perm_in.data(), d_perm_out.data(),
                                              count, 0, 64, stream),
              "size CUDA source radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_source.data(),
                                              d_key_out.data(), d_perm_in.data(), d_perm_out.data(),
                                              count, 0, 64, stream),
              "run CUDA source radix sort");
    } else {
        bool used_fast64 = false;
        if (max_atom_id < (1LL << 20)) {
            DeviceBuffer<uint64_t> d_k_in(storage, n);
            DeviceBuffer<uint64_t> d_k_out(storage, n);
            const bool skip_ovf = known_small_shifts || !has_shifts;
            DeviceBuffer<int> d_ovf(storage, skip_ovf ? 0 : 1);
            int ovf = 0;
            if (!skip_ovf) {
                check(cudaMemsetAsync(d_ovf.data(), 0, sizeof(int), stream),
                      "clear CUDA lex overflow");
            }
            build_packed64_lex_keys_kernel<<<blocks, kBlock, 0, stream>>>(
                d_source.data(), d_target.data(), d_shifts.data(), count, d_k_in.data(),
                d_perm_in.data(), skip_ovf ? nullptr : d_ovf.data());
            check(cudaGetLastError(), "build CUDA packed 64-bit lex keys");
            if (!skip_ovf) {
                download(std::span<int>(&ovf, 1), d_ovf.data(), stream);
                finish(stream);
            }
            if (ovf == 0) {
                size_t sort_bytes = 0;
                check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_k_in.data(),
                                                      d_k_out.data(), d_perm_in.data(),
                                                      d_perm_out.data(), count, 0, 64, stream),
                      "size CUDA 64-bit lex radix sort");
                DeviceBuffer<std::byte> ws(storage, sort_bytes);
                check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_k_in.data(),
                                                      d_k_out.data(), d_perm_in.data(),
                                                      d_perm_out.data(), count, 0, 64, stream),
                      "run CUDA 64-bit lex radix sort");
                used_fast64 = true;
            }
        }
        if (!used_fast64) {
            DeviceBuffer<LexKey> d_k_in(storage, n);
            DeviceBuffer<LexKey> d_k_out(storage, n);
            build_lex_keys_kernel<<<blocks, kBlock, 0, stream>>>(d_source.data(), d_target.data(),
                                                                 d_shifts.data(), count,
                                                                 d_k_in.data(), d_perm_in.data());
            check(cudaGetLastError(), "build CUDA full lex keys");
            size_t sort_bytes = 0;
            check(cub::DeviceRadixSort::SortPairs(
                      nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), count, LexKeyDecomposer{}, stream),
                  "size CUDA full lex radix sort");
            DeviceBuffer<std::byte> ws(storage, sort_bytes);
            check(cub::DeviceRadixSort::SortPairs(
                      ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), count, LexKeyDecomposer{}, stream),
                  "run CUDA full lex radix sort");
        }
    }

    DeviceBuffer<int64_t> s_out(storage, n);
    DeviceBuffer<int64_t> t_out(storage, n);
    DeviceBuffer<int32_t> sh_out(storage, has_shifts ? 3 * n : 0);
    DeviceBuffer<T> v_out(storage, need_vectors ? 3 * n : 0);
    DeviceBuffer<T> d_out(storage, need_distances ? n : 0);
    gather_soa_kernel<T><<<blocks, kBlock, 0, stream>>>(
        d_perm_out.data(), count, d_source.data(), d_target.data(), d_shifts.data(),
        need_vectors ? d_vectors.data() : nullptr, need_distances ? d_distances.data() : nullptr,
        s_out.data(), t_out.data(), sh_out.data(), need_vectors ? v_out.data() : nullptr,
        need_distances ? d_out.data() : nullptr);
    check(cudaGetLastError(), "gather CUDA sorted SoA edges");
    d_source.swap(s_out);
    d_target.swap(t_out);
    if (has_shifts) {
        d_shifts.swap(sh_out);
    }
    if (need_vectors) {
        d_vectors.swap(v_out);
    }
    if (need_distances) {
        d_distances.swap(d_out);
    }
    return true;
}

__global__ void fill_i64_kernel(int64_t* __restrict__ dst, int64_t n, int64_t val) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        dst[i] = val;
    }
}

struct MultiLexKey {
    int64_t structure;
    int64_t source;
    int64_t target;
    int32_t sx;
    int32_t sy;
    int32_t sz;
};

struct MultiLexKeyDecomposer {
    __host__ __device__ auto operator()(MultiLexKey& k) const {
        return cuda::std::tie(k.structure, k.source, k.target, k.sx, k.sy, k.sz);
    }
};

struct MultiSrcKey {
    int64_t structure;
    int64_t source;
};

struct MultiSrcKeyDecomposer {
    __host__ __device__ auto operator()(MultiSrcKey& k) const {
        return cuda::std::tie(k.structure, k.source);
    }
};

__global__ void build_multi_lex_keys_kernel(const int64_t* __restrict__ structure,
                                            const int64_t* __restrict__ source,
                                            const int64_t* __restrict__ target,
                                            const int32_t* __restrict__ shifts, int64_t count,
                                            MultiLexKey* __restrict__ keys,
                                            int32_t* __restrict__ perm) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = MultiLexKey{structure[i],      source[i],         target[i],
                              shifts[3 * i + 0], shifts[3 * i + 1], shifts[3 * i + 2]};
        perm[i] = static_cast<int32_t>(i);
    }
}

__global__ void build_multi_src_keys_kernel(const int64_t* __restrict__ structure,
                                            const int64_t* __restrict__ source, int64_t count,
                                            MultiSrcKey* __restrict__ keys,
                                            int32_t* __restrict__ perm) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        keys[i] = MultiSrcKey{structure[i], source[i]};
        perm[i] = static_cast<int32_t>(i);
    }
}

template <class T>
__global__ void gather_device_list_kernel(
    const int32_t* __restrict__ perm, int64_t count, const int64_t* __restrict__ in_structure,
    const int64_t* __restrict__ in_source, const int64_t* __restrict__ in_target,
    const int32_t* __restrict__ in_shifts, const T* __restrict__ in_vectors,
    const T* __restrict__ in_distances, int64_t* __restrict__ out_structure,
    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t src = static_cast<int64_t>(perm[i]);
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
    }
}

template <Coordinate T>
void sort_device_neighbor_list(DeviceNeighborList<T>& result, Ordering ordering, int device,
                               cudaStream_t stream) {
    if (ordering == Ordering::unspecified || result.edge_count <= 1U) {
        return;
    }
    require_search(result.edge_count <= static_cast<size_t>(INT32_MAX),
                   "CUDA device sort edge count exceeds checked range");
    const size_t n = result.edge_count;
    const int64_t count = static_cast<int64_t>(n);
    const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
    const bool async_pool = device_supports_async_pool(device);
    DeviceStorage storage{0, result.diagnostics.device_storage_bytes, stream, async_pool};
    DeviceBuffer<int32_t> d_perm_in(storage, n);
    DeviceBuffer<int32_t> d_perm_out(storage, n);
    if (ordering == Ordering::source) {
        DeviceBuffer<MultiSrcKey> d_k_in(storage, n);
        DeviceBuffer<MultiSrcKey> d_k_out(storage, n);
        build_multi_src_keys_kernel<<<blocks, kBlock, 0, stream>>>(
            result.structure.data(), result.source.data(), count, d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "build CUDA device source sort keys");
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), count,
                                              MultiSrcKeyDecomposer{}, stream),
              "size CUDA device source radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), count,
                                              MultiSrcKeyDecomposer{}, stream),
              "run CUDA device source radix sort");
    } else {
        DeviceBuffer<MultiLexKey> d_k_in(storage, n);
        DeviceBuffer<MultiLexKey> d_k_out(storage, n);
        build_multi_lex_keys_kernel<<<blocks, kBlock, 0, stream>>>(
            result.structure.data(), result.source.data(), result.target.data(),
            result.shifts.data(), count, d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "build CUDA device lex sort keys");
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), count,
                                              MultiLexKeyDecomposer{}, stream),
              "size CUDA device lex radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), count,
                                              MultiLexKeyDecomposer{}, stream),
              "run CUDA device lex radix sort");
    }

    auto alloc_exact = [&]<class U>(size_t elems) {
        if (elems == 0) {
            return DeviceArray<U>(nullptr, 0, 0, device, stream, false);
        }
        bool ap = false;
        void* raw = allocate_device_bytes(elems * sizeof(U), device, stream, ap);
        return DeviceArray<U>(static_cast<U*>(raw), elems, elems, device, stream, ap);
    };
    const bool has_vec = !result.vectors.empty();
    const bool has_dist = !result.distances.empty();
    auto out_structure = alloc_exact.template operator()<int64_t>(n);
    auto out_source = alloc_exact.template operator()<int64_t>(n);
    auto out_target = alloc_exact.template operator()<int64_t>(n);
    auto out_shifts = alloc_exact.template operator()<int32_t>(3 * n);
    auto out_vectors = alloc_exact.template operator()<T>(has_vec ? 3 * n : 0);
    auto out_distances = alloc_exact.template operator()<T>(has_dist ? n : 0);
    gather_device_list_kernel<T><<<blocks, kBlock, 0, stream>>>(
        d_perm_out.data(), count, result.structure.data(), result.source.data(),
        result.target.data(), result.shifts.data(), has_vec ? result.vectors.data() : nullptr,
        has_dist ? result.distances.data() : nullptr, out_structure.data(), out_source.data(),
        out_target.data(), out_shifts.data(), has_vec ? out_vectors.data() : nullptr,
        has_dist ? out_distances.data() : nullptr);
    check(cudaGetLastError(), "gather CUDA sorted device neighbor list");
    result.structure = std::move(out_structure);
    result.source = std::move(out_source);
    result.target = std::move(out_target);
    result.shifts = std::move(out_shifts);
    if (has_vec) {
        result.vectors = std::move(out_vectors);
    }
    if (has_dist) {
        result.distances = std::move(out_distances);
    }
}

template <class T>
__global__ void pack_edges_aos_kernel(int64_t structure, const int64_t* __restrict__ source,
                                      const int64_t* __restrict__ target,
                                      const int32_t* __restrict__ shifts, int64_t count,
                                      Edge* __restrict__ out_edges) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (shifts != nullptr) {
            out_edges[i] = Edge{structure,
                                source[i],
                                target[i],
                                {shifts[3 * i], shifts[3 * i + 1], shifts[3 * i + 2]}};
        } else {
            out_edges[i] = Edge{structure, source[i], target[i], {0, 0, 0}};
        }
    }
}

class LocalCopyTeam {
public:
    explicit LocalCopyTeam(int num_threads) : n_(std::max(1, num_threads)) {
        if (n_ <= 1) {
            return;
        }
        workers_.reserve(static_cast<size_t>(n_ - 1));
        for (int t = 1; t < n_; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }
    LocalCopyTeam(const LocalCopyTeam&) = delete;
    ~LocalCopyTeam() {
        if (n_ > 1) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            workers_.clear();
        }
    }

    void copy(void* dst, const void* src, size_t bytes) {
        if (n_ <= 1 || bytes < 2ULL * 1024ULL * 1024ULL) {
            std::memcpy(dst, src, bytes);
            return;
        }
        dispatch(0, static_cast<std::byte*>(dst), static_cast<const std::byte*>(src), bytes,
                 nullptr, 0);
    }

    void zero_two(void* p1, size_t b1, void* p2, size_t b2) {
        if (n_ <= 1 || b1 + b2 < 8ULL * 1024ULL * 1024ULL) {
            if (b1 > 0) {
                std::memset(p1, 0, b1);
            }
            if (b2 > 0) {
                std::memset(p2, 0, b2);
            }
            return;
        }
        dispatch(1, static_cast<std::byte*>(p1), nullptr, b1, static_cast<std::byte*>(p2), b2);
    }

private:
    void dispatch(int mode, std::byte* d1, const std::byte* s1, size_t b1, std::byte* d2,
                  size_t b2) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            mode_ = mode;
            dst_ = d1;
            src_ = s1;
            bytes_ = b1;
            dst2_ = d2;
            bytes2_ = b2;
            remaining_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        run_slice(0);
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [&] { return remaining_ == 0; });
    }

    void run_slice(int tid) {
        if (mode_ == 0) {
            const size_t chunk = (bytes_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes_) {
                std::memcpy(dst_ + off, src_ + off, std::min(chunk, bytes_ - off));
            }
            return;
        }
        if (bytes_ > 0) {
            const size_t chunk = (bytes_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes_) {
                std::memset(dst_ + off, 0, std::min(chunk, bytes_ - off));
            }
        }
        if (bytes2_ > 0) {
            const size_t chunk = (bytes2_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes2_) {
                std::memset(dst2_ + off, 0, std::min(chunk, bytes2_ - off));
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return gen_ != seen; });
                if (stop_) {
                    return;
                }
                seen = gen_;
            }
            run_slice(tid);
            std::lock_guard<std::mutex> lock(mu_);
            if (--remaining_ == 0) {
                done_cv_.notify_one();
            }
        }
    }

    int n_ = 1;
    int mode_ = 0;
    std::byte* dst_ = nullptr;
    const std::byte* src_ = nullptr;
    size_t bytes_ = 0;
    std::byte* dst2_ = nullptr;
    size_t bytes2_ = 0;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::jthread> workers_;
};

inline void download_fast_bytes(void* dst, bool dst_pinned, const void* dev_src, size_t bytes,
                                cudaStream_t stream, LocalCopyTeam* team = nullptr) {
    if (bytes == 0) {
        return;
    }
    if (dst_pinned || bytes < 16ULL * 1024ULL * 1024ULL) {
        check(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream),
              "download CUDA output buffer");
        return;
    }
    auto staging = PinnedHostPool::instance().acquire_staging();
    if (staging.buf[0] == nullptr) {
        check(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream),
              "download CUDA output buffer");
        return;
    }
    struct StagingGuard {
        PinnedHostPool::StagingPair pair;
        ~StagingGuard() { PinnedHostPool::instance().release_staging(pair); }
    } sg{staging};

    cudaEvent_t ev[2]{};
    check(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "create D2H event 0");
    check(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "create D2H event 1");
    struct EventGuard {
        cudaEvent_t e[2];
        ~EventGuard() {
            cudaEventDestroy(e[0]);
            cudaEventDestroy(e[1]);
        }
    } eg{{ev[0], ev[1]}};

    auto* out = static_cast<std::byte*>(dst);
    const auto* src = static_cast<const std::byte*>(dev_src);
    constexpr size_t kChunk = PinnedHostPool::StagingPair::kChunkBytes;
    int cur = 0;
    size_t prev_off = 0;
    size_t prev_len = 0;
    auto do_copy = [&](void* d, const void* s, size_t len) {
        if (team != nullptr) {
            team->copy(d, s, len);
        } else {
            std::memcpy(d, s, len);
        }
    };
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t len = std::min(kChunk, bytes - off);
        check(cudaMemcpyAsync(staging.buf[cur], src + off, len, cudaMemcpyDeviceToHost, stream),
              "pipeline CUDA pinned D2H chunk");
        check(cudaEventRecord(ev[cur], stream), "record CUDA D2H chunk event");
        if (prev_len > 0) {
            check(cudaEventSynchronize(ev[1 - cur]), "sync CUDA D2H chunk event");
            do_copy(out + prev_off, staging.buf[1 - cur], prev_len);
        }
        prev_off = off;
        prev_len = len;
        cur = 1 - cur;
    }
    if (prev_len > 0) {
        check(cudaEventSynchronize(ev[1 - cur]), "sync final CUDA D2H chunk event");
        do_copy(out + prev_off, staging.buf[1 - cur], prev_len);
    }
}

template <class U> void ensure_host_buffer_capacity(HostBuffer<U>& buf, size_t needed_elements) {
    if (needed_elements <= buf.capacity_elements()) {
        return;
    }
    const size_t needed_bytes = needed_elements * sizeof(U);
    auto slab = PinnedHostPool::instance().acquire(needed_bytes);
    HostBuffer<U> fresh(static_cast<U*>(slab.ptr), buf.size(), slab.bytes, slab.pinned);
    if (buf.size() > 0) {
        std::memcpy(fresh.data(), buf.data(), buf.size() * sizeof(U));
    }
    buf = std::move(fresh);
}

template <Coordinate T> struct AosSink {
    static constexpr bool kIsDeviceSink = false;
    NeighborList<T>& result;
    int64_t structure;

    uint64_t current_edges() const { return result.edges.size(); }
    Diagnostics& diagnostics() { return result.diagnostics; }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        if (total_edges > result.edges.capacity()) {
            result.edges.reserve(static_cast<size_t>(total_edges));
            if (need_vectors) {
                result.vectors.reserve(static_cast<size_t>(total_edges));
            }
            if (need_distances) {
                result.distances.reserve(static_cast<size_t>(total_edges));
            }
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances,
                 DeviceStorage& storage, cudaStream_t stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.edges.size();
        const size_t n = static_cast<size_t>(count);
        DeviceBuffer<Edge> d_edges(storage, n);
        const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
        pack_edges_aos_kernel<T><<<blocks, kBlock, 0, stream>>>(structure, d_source, d_target,
                                                                d_shifts, count, d_edges.data());
        check(cudaGetLastError(), "pack CUDA AoS edges");
        result.edges.resize(old_n + n);
        LocalCopyTeam team(n * sizeof(Edge) >= 32ULL * 1024ULL * 1024ULL ? 4 : 1);
        const StreamOnError guard(stream);
        download_fast_bytes(result.edges.data() + old_n, false, d_edges.data(), n * sizeof(Edge),
                            stream, &team);
        if (d_vectors != nullptr) {
            result.vectors.resize(old_n + n);
            download_fast_bytes(result.vectors.data() + old_n, false, d_vectors, 3 * n * sizeof(T),
                                stream, &team);
        }
        if (d_distances != nullptr) {
            result.distances.resize(old_n + n);
            download_fast_bytes(result.distances.data() + old_n, false, d_distances, n * sizeof(T),
                                stream, &team);
        }
        finish(stream);
    }
};

template <Coordinate T> struct SoaSink {
    static constexpr bool kIsDeviceSink = false;
    SoaNeighborList<T>& result;
    int64_t structure;

    uint64_t current_edges() const { return result.source.size(); }
    Diagnostics& diagnostics() { return result.diagnostics; }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        const auto cap = static_cast<size_t>(total_edges);
        ensure_host_buffer_capacity(result.structure, cap);
        ensure_host_buffer_capacity(result.source, cap);
        ensure_host_buffer_capacity(result.target, cap);
        ensure_host_buffer_capacity(result.shifts, 3 * cap);
        if (need_vectors) {
            ensure_host_buffer_capacity(result.vectors, 3 * cap);
        }
        if (need_distances) {
            ensure_host_buffer_capacity(result.distances, cap);
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances, DeviceStorage&,
                 cudaStream_t stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.source.size();
        const size_t n = static_cast<size_t>(count);
        const size_t total = old_n + n;
        ensure_host_buffer_capacity(result.source, total);
        ensure_host_buffer_capacity(result.target, total);
        ensure_host_buffer_capacity(result.shifts, 3 * total);
        ensure_host_buffer_capacity(result.structure, total);
        if (d_vectors != nullptr) {
            ensure_host_buffer_capacity(result.vectors, 3 * total);
        }
        if (d_distances != nullptr) {
            ensure_host_buffer_capacity(result.distances, total);
        }

        const bool any_large_pageable =
            (!result.source.is_pinned() && n * sizeof(int64_t) >= 16ULL * 1024ULL * 1024ULL) ||
            (!result.shifts.is_pinned() && 3 * n * sizeof(int32_t) >= 16ULL * 1024ULL * 1024ULL) ||
            (d_vectors != nullptr && !result.vectors.is_pinned() &&
             3 * n * sizeof(T) >= 16ULL * 1024ULL * 1024ULL);
        LocalCopyTeam team(any_large_pageable ? 4 : 1);

        const StreamOnError guard(stream);
        download_fast_bytes(result.source.data() + old_n, result.source.is_pinned(), d_source,
                            n * sizeof(int64_t), stream, &team);
        download_fast_bytes(result.target.data() + old_n, result.target.is_pinned(), d_target,
                            n * sizeof(int64_t), stream, &team);
        if (d_shifts != nullptr) {
            download_fast_bytes(result.shifts.data() + 3 * old_n, result.shifts.is_pinned(),
                                d_shifts, 3 * n * sizeof(int32_t), stream, &team);
        }
        if (d_vectors != nullptr) {
            download_fast_bytes(result.vectors.data() + 3 * old_n, result.vectors.is_pinned(),
                                d_vectors, 3 * n * sizeof(T), stream, &team);
            result.vectors.set_size(3 * total);
        }
        if (d_distances != nullptr) {
            download_fast_bytes(result.distances.data() + old_n, result.distances.is_pinned(),
                                d_distances, n * sizeof(T), stream, &team);
            result.distances.set_size(total);
        }
        // Zero all-zero shifts and structure IDs concurrently with async D2H.
        // Keep per-thread memset chunks above glibc's non-temporal threshold
        // (~24 MiB) so warm pinned slabs avoid read-for-ownership traffic!
        void* z1 =
            d_shifts == nullptr ? static_cast<void*>(result.shifts.data() + 3 * old_n) : nullptr;
        const size_t b1 = d_shifts == nullptr ? 3 * n * sizeof(int32_t) : 0U;
        void* z2 = structure == 0 ? static_cast<void*>(result.structure.data() + old_n) : nullptr;
        const size_t b2 = structure == 0 ? n * sizeof(int64_t) : 0U;
        if (b1 > 0 || b2 > 0) {
            if (any_large_pageable) {
                team.zero_two(z1, b1, z2, b2);
            } else if (b1 >= 48ULL * 1024ULL * 1024ULL && b2 >= 32ULL * 1024ULL * 1024ULL) {
                std::jthread zero_worker([z2, b2] { std::memset(z2, 0, b2); });
                std::memset(z1, 0, b1);
            } else {
                if (b1 > 0) {
                    std::memset(z1, 0, b1);
                }
                if (b2 > 0) {
                    std::memset(z2, 0, b2);
                }
            }
        }
        if (structure != 0) {
            std::fill_n(result.structure.data() + old_n, n, structure);
        }
        result.structure.set_size(total);
        result.source.set_size(total);
        result.target.set_size(total);
        result.shifts.set_size(3 * total);
        finish(stream);
    }
};

template <class U>
void ensure_device_array_capacity(DeviceArray<U>& buf, size_t needed_elements, int device,
                                  cudaStream_t stream) {
    if (needed_elements <= buf.capacity()) {
        return;
    }
    const size_t new_cap = buf.capacity() == 0
                               ? needed_elements
                               : std::max(needed_elements, buf.capacity() + buf.capacity() / 2U);
    require_search(new_cap <= std::numeric_limits<size_t>::max() / sizeof(U),
                   "CUDA device result allocation exceeds checked range");
    bool async_pool = false;
    void* raw = allocate_device_bytes(new_cap * sizeof(U), device, stream, async_pool);
    DeviceArray<U> fresh(static_cast<U*>(raw), buf.size(), new_cap, device, stream, async_pool);
    if (buf.size() > 0) {
        check(cudaMemcpyAsync(fresh.data(), buf.data(), buf.size_bytes(), cudaMemcpyDeviceToDevice,
                              stream),
              "grow CUDA device result array");
    }
    buf = std::move(fresh);
}

template <Coordinate T> struct DeviceSink {
    static constexpr bool kIsDeviceSink = true;
    DeviceNeighborList<T>& result;
    int64_t structure;
    int device;
    cudaStream_t stream;

    uint64_t current_edges() const { return result.edge_count; }
    Diagnostics& diagnostics() { return result.diagnostics; }

    uint64_t resident_bytes() const {
        return result.structure.capacity_bytes() + result.source.capacity_bytes() +
               result.target.capacity_bytes() + result.shifts.capacity_bytes() +
               result.vectors.capacity_bytes() + result.distances.capacity_bytes();
    }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        const auto cap = static_cast<size_t>(total_edges);
        ensure_device_array_capacity(result.structure, cap, device, stream);
        ensure_device_array_capacity(result.source, cap, device, stream);
        ensure_device_array_capacity(result.target, cap, device, stream);
        ensure_device_array_capacity(result.shifts, 3 * cap, device, stream);
        if (need_vectors) {
            ensure_device_array_capacity(result.vectors, 3 * cap, device, stream);
        }
        if (need_distances) {
            ensure_device_array_capacity(result.distances, cap, device, stream);
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances,
                 DeviceStorage& storage, cudaStream_t active_stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.edge_count;
        const size_t n = static_cast<size_t>(count);
        const size_t total = old_n + n;
        ensure_device_array_capacity(result.structure, total, device, active_stream);
        ensure_device_array_capacity(result.source, total, device, active_stream);
        ensure_device_array_capacity(result.target, total, device, active_stream);
        ensure_device_array_capacity(result.shifts, 3 * total, device, active_stream);
        if (d_vectors != nullptr) {
            ensure_device_array_capacity(result.vectors, 3 * total, device, active_stream);
        }
        if (d_distances != nullptr) {
            ensure_device_array_capacity(result.distances, total, device, active_stream);
        }

        storage.peak = std::max(storage.peak, storage.active + resident_bytes());

        if (structure == 0) {
            check(cudaMemsetAsync(result.structure.data() + old_n, 0, n * sizeof(int64_t),
                                  active_stream),
                  "zero CUDA device structure IDs");
        } else {
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            fill_i64_kernel<<<blocks, kBlock, 0, active_stream>>>(result.structure.data() + old_n,
                                                                  count, structure);
            check(cudaGetLastError(), "fill CUDA device structure IDs");
        }
        check(cudaMemcpyAsync(result.source.data() + old_n, d_source, n * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, active_stream),
              "copy CUDA device source IDs");
        check(cudaMemcpyAsync(result.target.data() + old_n, d_target, n * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, active_stream),
              "copy CUDA device target IDs");
        if (d_shifts != nullptr) {
            check(cudaMemcpyAsync(result.shifts.data() + 3 * old_n, d_shifts,
                                  3 * n * sizeof(int32_t), cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device shifts");
        } else {
            check(cudaMemsetAsync(result.shifts.data() + 3 * old_n, 0, 3 * n * sizeof(int32_t),
                                  active_stream),
                  "zero CUDA device shifts");
        }
        if (d_vectors != nullptr) {
            check(cudaMemcpyAsync(result.vectors.data() + 3 * old_n, d_vectors, 3 * n * sizeof(T),
                                  cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device vectors");
            result.vectors.set_size(3 * total);
        }
        if (d_distances != nullptr) {
            check(cudaMemcpyAsync(result.distances.data() + old_n, d_distances, n * sizeof(T),
                                  cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device distances");
            result.distances.set_size(total);
        }
        result.structure.set_size(total);
        result.source.set_size(total);
        result.target.set_size(total);
        result.shifts.set_size(3 * total);
        result.edge_count = total;
    }
};

inline bool build_grid_geom(const double src_min[3], const double src_max[3], double cutoff,
                            bool periodic, size_t count, const double approx_origin[3], GridGeom& g,
                            uint64_t& total_cells) {
    const double pad = periodic ? 1.05 * cutoff : 0.05 * cutoff;
    double raw_cells = 1.0;
    for (int c = 0; c < 3; ++c) {
        double ext = 0.0;
        if (periodic) {
            g.origin[c] = approx_origin[c];
            g.origin_f[c] = static_cast<float>(approx_origin[c]);
            ext = (src_max[c] - src_min[c]) + 2.0 * pad;
        } else {
            const double mid = 0.5 * (src_min[c] + src_max[c]);
            const float mid_f = static_cast<float>(mid);
            g.origin[c] = static_cast<double>(mid_f);
            g.origin_f[c] = mid_f;
            ext = (src_max[c] - src_min[c]) + 2.0 * pad;
        }
        raw_cells *= std::max(1.0, ext / cutoff + 4.0);
    }

    // Keep bin_scale = 1.0 up to ~10M cells; gently scale up to 1.20 for
    // 10M..64M cells so cell_start stays L2-resident without hurting search,
    // and up to 2.0 above 64M cells on ultra-large N >= 32M clouds.
    double bin_scale = 1.0;
    constexpr double kL2Cells = 10'000'000.0;
    constexpr double kMaxIdealCells = 64'000'000.0;
    if (raw_cells > kMaxIdealCells) {
        bin_scale = std::clamp(std::cbrt(raw_cells / kMaxIdealCells), 1.0, 2.0);
    } else if (raw_cells > kL2Cells) {
        bin_scale = std::clamp(std::cbrt(raw_cells / kL2Cells), 1.0, 1.20);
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
    const double err = 4.0 * max_err + 64.0 * 0x1p-23 * (max_mag + cutoff) + 0x1p-110;
    if (std::isfinite(err) && err < 0.25 * cutoff) {
        const double r_hi = cutoff + err;
        const double r_lo = cutoff - err;
        const double rej = r_hi * r_hi * (1.0 + 0x1p-18) + 0x1p-110;
        const double acc = std::max(0.0, r_lo * r_lo * (1.0 - 0x1p-18) - 0x1p-110);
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

#include "gpu_quadratic.cuh"

// Returns true if handled completely on GPU; sets gpu_sorted=true when the
// requested ordering has already been applied on GPU.
template <Coordinate T, class Sink>
bool try_run_gpu_native(std::span<const T> positions, const std::array<double, 9>& cell,
                        const uint8_t* pbc, int64_t offset, int64_t remaining_image_budget,
                        const SearchOptions& options, CudaExecution execution, bool single_batch,
                        Sink& sink, bool& gpu_sorted) {
    gpu_sorted = false;
    const size_t count = positions.size() / 3;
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
    const bool quadratic_algo = options.algorithm == Algorithm::brute_force ||
                                options.algorithm == Algorithm::experimental_tensor_core;
    if (options.algorithm == Algorithm::experimental_tensor_core && periodic) {
        return false;
    }
    for (int i = 0; i < 9; ++i) {
        require_input(std::isfinite(cell[i]), "cell must contain only finite values");
        if (std::abs(cell[i]) > kSafeLimit) {
            return false;
        }
    }

    const auto dual = detail::certify_dual(cell, active);
    WrapParams wrap_params{};
    std::copy(cell.begin(), cell.end(), wrap_params.cell);
    for (int i = 0; i < 9; ++i) {
        wrap_params.cell_f[i] = static_cast<float>(cell[i]);
    }
    wrap_params.cutoff = options.cutoff;
    wrap_params.active_mask = active_mask;

    std::array<double, 3> approx_origin{0.0, 0.0, 0.0};
    if (periodic) {
        if (active_mask == 7U || execution.positions == PositionMemory::device) {
            for (int c = 0; c < 3; ++c) {
                double mid = 0.0;
                for (int a = 0; a < 3; ++a) {
                    if (active[a]) {
                        mid += 0.5 * cell[3 * a + c];
                    }
                }
                approx_origin[c] = static_cast<double>(static_cast<float>(mid));
            }
        } else {
            const double p0[3] = {static_cast<double>(positions[0]),
                                  static_cast<double>(positions[1]),
                                  static_cast<double>(positions[2])};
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
    DeviceStorage storage{0, sink.diagnostics().device_storage_bytes, stream,
                          device_supports_async_pool(execution.device)};

    const T* d_pos_ptr = nullptr;
    DeviceBuffer<T> d_pos_owned(storage,
                                execution.positions == PositionMemory::host ? positions.size() : 0);
    const StreamOnError guard(stream);
    if (execution.positions == PositionMemory::device) {
        cudaPointerAttributes attr{};
        check(cudaPointerGetAttributes(&attr, positions.data()), "inspect CUDA device positions");
        require_input(attr.type == cudaMemoryTypeDevice && attr.device == execution.device,
                      "device positions must belong to the execution device");
        d_pos_ptr = positions.data();
    } else {
        require_host(positions);
        upload(d_pos_owned.data(), positions, stream);
        d_pos_ptr = d_pos_owned.data();
    }
    sink.diagnostics().device_source_bytes =
        std::max<uint64_t>(sink.diagnostics().device_source_bytes, positions.size_bytes());

    GpuStep3Timer step3_timer;
    step3_timer.begin(stream);

    DeviceBuffer<float4> d_w_f4(storage, periodic ? count : 0);
    DeviceBuffer<int4> d_wraps4(storage, periodic ? count : 0);
    DeviceBuffer<WrapSummary> d_wrap_summary(storage, 1);

    WrapSummary init_wrap{};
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
            d_wrap_summary.data());
    } else if constexpr (std::is_same_v<T, float>) {
        bounds_0p_f32_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), d_wrap_summary.data());
    } else {
        bounds_0p_f64_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), d_wrap_summary.data());
    }
    check(cudaGetLastError(), "launch CUDA GPU wrap and bounds");
    WrapSummary wrap_summary{};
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
        const int64_t factor = 2 * upper[a] + 1;
        require_search(factor <= remaining_image_budget &&
                           image_count <= remaining_image_budget / factor,
                       "resource limit exceeded: periodic images");
        image_count *= factor;
    }
    require_search(image_count <= remaining_image_budget,
                   "resource limit exceeded: periodic images");
    if (image_count > 16384) {
        return false;
    }

    if (!periodic && (quadratic_algo || !choose_cells(options, count, count))) {
        return try_run_gpu_quadratic_0p<T>(d_pos_ptr, count, cell, src_min, src_max, offset,
                                           options, single_batch, storage, stream, step3_timer,
                                           sink, gpu_sorted);
    }

    GridGeom g{};
    uint64_t total_cells = 0;
    if (!build_grid_geom(src_min, src_max, options.cutoff, periodic, count, approx_origin.data(), g,
                         total_cells)) {
        return false;
    }

    // =========================================================================
    // FAST PATH 1: NONPERIODIC (0P) — ZERO EXTRA SYNC, ZERO d_out_shifts!
    // =========================================================================
    if (!periodic) {
        require_search(static_cast<int64_t>(count) <= options.budget.nodes,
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
        const double max_err_0p = 0x1p-22 * max_mag_0p + 0x1p-115;
        float r_pad_f = 0.0f;
        bool fast_fp32 = false;
        float fast_reject_r2 = 0.0f;
        float fast_accept_r2 = -1.0f;
        if (!build_fp32_screen_params(max_err_0p, max_mag_0p, options.cutoff, r_pad_f, fast_fp32,
                                      fast_reject_r2, fast_accept_r2)) {
            return false;
        }

        DeviceBuffer<int32_t> d_cell_start(storage, total_cells + 1);
        DeviceBuffer<SortedFmid> d_sorted_fmid(storage, count);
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
            scatter_0p_kernel<T>
                <<<atom_blocks, kBlock, 0, stream>>>(d_pos_ptr, static_cast<int64_t>(count), g,
                                                     d_cell_cursor.data(), d_sorted_fmid.data());
            check(cudaGetLastError(), "launch CUDA 0P cell scatter");
        }

        sink.diagnostics().images += 1ULL;
        sink.diagnostics().target_nodes =
            std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(count));
        sink.diagnostics().cell_list_sources += count;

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
        sp.periodic = false;
        sp.half_list = options.half_list;
        sp.include_self = options.include_self;
        sp.need_vectors = options.vectors;
        sp.need_distances = options.distances;

        const uint64_t init_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        constexpr uint64_t kMaxBatchEdges = 1ULL << 24;
        const uint64_t desired_cap =
            std::max<uint64_t>(uint64_t{1} << 19, std::min<uint64_t>(count * 6ULL, kMaxBatchEdges));
        const int64_t out_cap = static_cast<int64_t>(std::min<uint64_t>(
            std::max<uint64_t>(init_budget, 1ULL), std::min(desired_cap, kMaxBatchEdges)));
        const int64_t ambig_cap = std::min<int64_t>(out_cap, 1 << 18);

        // Nonperiodic shifts are identically (0, 0, 0): skip GPU d_out_shifts!
        DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
        DeviceBuffer<int32_t> d_out_shifts(storage, 0);
        DeviceBuffer<T> d_out_vectors(storage,
                                      options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<T> d_out_distances(storage,
                                        options.distances ? static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
        DeviceBuffer<unsigned long long> d_status(storage, 4);
        DeviceBuffer<int> d_bad_shift(storage, 1);

        size_t batch_size = std::min<size_t>(count, 4'194'304U);
        size_t first = 0;
        bool reserved_estimate = false;
        while (first < count) {
            step3_timer.begin(stream);
            const size_t n = std::min(batch_size, count - first);
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
            check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
                  "clear CUDA 0P search status");
            check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                  "clear CUDA shift status");
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            if (options.half_list) {
                search_core_halfshell_kernel<T, false, true><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, nullptr, d_sorted_fmid.data(), d_cell_start.data(),
                    static_cast<int64_t>(first), static_cast<int64_t>(n), sp, d_out_source.data(),
                    d_out_target.data(), nullptr, d_out_vectors.data(), d_out_distances.data(),
                    out_cap, d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            } else {
                search_core_halfshell_kernel<T, false, false><<<blocks, kBlock, 0, stream>>>(
                    d_pos_ptr, nullptr, d_sorted_fmid.data(), d_cell_start.data(),
                    static_cast<int64_t>(first), static_cast<int64_t>(n), sp, d_out_source.data(),
                    d_out_target.data(), nullptr, d_out_vectors.data(), d_out_distances.data(),
                    out_cap, d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA 0P half-shell search");
            unsigned long long status_host[4]{};
            int shift_err = 0;
            download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);

            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (n > 1) {
                    batch_size = std::max<size_t>(1, n / 2U);
                    continue;
                }
                throw SearchError("resource limit exceeded: output edges");
            }
            if (status_host[1] > 0ULL) {
                const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
                const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
                refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(),
                    d_out_target.data(), nullptr, d_out_vectors.data(), d_out_distances.data(),
                    out_cap, d_status.data(), d_bad_shift.data());
                check(cudaGetLastError(), "launch CUDA exact refinement");
                download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
                download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
                finish(stream);
                if (status_host[3] != 0ULL) {
                    if (status_host[2] > remaining_budget) {
                        throw SearchError("resource limit exceeded: output edges");
                    }
                    if (n > 1) {
                        batch_size = std::max<size_t>(1, n / 2U);
                        continue;
                    }
                    throw SearchError("resource limit exceeded: output edges");
                }
            }
            require_search(shift_err == 0,
                           "a cell shift required by the neighbor list exceeds the int32 output "
                           "range");
            require_search(status_host[2] <= remaining_budget,
                           "resource limit exceeded: output edges");
            sink.diagnostics().candidates += status_host[0];
            sink.diagnostics().exact_resolutions += status_host[1];
            const int64_t edge_count = static_cast<int64_t>(status_host[2]);
            const bool is_whole_single_batch = single_batch && first == 0 && first + n == count;
            if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
                gpu_sorted = sort_soa_on_device<T>(
                    edge_count, options.ordering, offset + static_cast<int64_t>(count), true,
                    d_out_source, d_out_target, d_out_shifts, d_out_vectors, d_out_distances,
                    options.vectors, options.distances, storage, stream);
            }
            if (!reserved_estimate && first + n < count && edge_count > 0) {
                const uint64_t projected =
                    sink.current_edges() +
                    std::min<uint64_t>(remaining_budget,
                                       static_cast<uint64_t>(
                                           static_cast<double>(edge_count) *
                                           (static_cast<double>(count) / static_cast<double>(n)) *
                                           1.1));
                sink.reserve_hint(projected, options.vectors, options.distances);
                reserved_estimate = true;
            }
            if constexpr (Sink::kIsDeviceSink) {
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(), nullptr,
                             options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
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
                        const Interval img_range =
                            fast_add_interval(Interval(src_min[c], src_max[c]), shift_pos[c]);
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
    const bool use_split_core_halo = split_ok && boundary_count <= count / 2U;

    // =========================================================================
    // FAST PATH 2: SPLIT CORE-HALO PERIODIC
    // =========================================================================
    if (use_split_core_halo) {
        DeviceBuffer<int32_t> d_core_start(storage, total_cells + 1);
        DeviceBuffer<SortedFmid> d_core_fmid(storage, count);
        DeviceBuffer<int32_t> d_boundary_atoms(storage, boundary_count);
        DeviceBuffer<int32_t> d_halo_start(
            storage, boundary_count > 0 && !halo_images.empty() ? total_cells + 1 : 0);
        DeviceBuffer<SortedFmid> d_halo_fmid(storage, 0);
        DeviceBuffer<SortedPubImg> d_halo_pub_img(storage, 0);

        int64_t halo_node_count = 0;
        CountSummary halo_csum{double_to_ordered(0.0), double_to_ordered(0.0), 0};
        {
            DeviceBuffer<int32_t> d_cell_counts(storage, total_cells + 1);
            DeviceBuffer<int32_t> d_cell_cursor(storage, total_cells + 1);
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
            scatter_core_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                d_w_f4.data(), static_cast<int64_t>(count), g, d_cell_cursor.data(),
                d_core_fmid.data());
            check(cudaGetLastError(), "launch CUDA core scatter");

            if (boundary_count > 0 && !halo_images.empty()) {
                DeviceBuffer<GpuImage> d_halo_images(storage, halo_images.size());
                DeviceBuffer<CountSummary> d_csum(storage, 1);
                upload(d_halo_images.data(), std::span<const GpuImage>(halo_images), stream);
                upload(d_csum.data(), std::span<const CountSummary>(&halo_csum, 1), stream);
                check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t),
                                      stream),
                      "clear CUDA halo cell counts");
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
                int32_t halo_n32 = 0;
                download(std::span<CountSummary>(&halo_csum, 1), d_csum.data(), stream);
                download(std::span<int32_t>(&halo_n32, 1), d_halo_start.data() + total_cells,
                         stream);
                finish(stream);
                if (halo_csum.fallback != 0 || halo_n32 < 0) {
                    return false;
                }
                halo_node_count = static_cast<int64_t>(halo_n32);
                const int64_t total_nodes = static_cast<int64_t>(count) + halo_node_count;
                require_search(total_nodes <= options.budget.nodes,
                               "resource limit exceeded: target-image nodes");
                if (halo_node_count > 0) {
                    DeviceBuffer<SortedFmid> built_hf(storage,
                                                      static_cast<size_t>(halo_node_count));
                    DeviceBuffer<SortedPubImg> built_hp(storage,
                                                        static_cast<size_t>(halo_node_count));
                    check(cudaMemcpyAsync(d_cell_cursor.data(), d_halo_start.data(),
                                          (total_cells + 1) * sizeof(int32_t),
                                          cudaMemcpyDeviceToDevice, stream),
                          "copy CUDA halo scatter cursors");
                    scatter_halo_only_kernel<<<bblocks, kBlock, 0, stream>>>(
                        d_w_f4.data(), d_wraps4.data(), d_boundary_atoms.data(),
                        static_cast<int64_t>(boundary_count), d_halo_images.data(),
                        static_cast<int>(halo_images.size()), g, d_cell_cursor.data(),
                        built_hf.data(), built_hp.data());
                    check(cudaGetLastError(), "launch CUDA boundary halo scatter");
                    d_halo_fmid.swap(built_hf);
                    d_halo_pub_img.swap(built_hp);
                }
            } else {
                require_search(static_cast<int64_t>(count) <= options.budget.nodes,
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
                                      fast_reject_r2, fast_accept_r2)) {
            return false;
        }

        const int64_t total_nodes = static_cast<int64_t>(count) + halo_node_count;
        sink.diagnostics().images += static_cast<uint64_t>(image_count);
        sink.diagnostics().target_nodes =
            std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(total_nodes));
        sink.diagnostics().cell_list_sources += count;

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

        const bool has_nonzero_wraps = wrap_summary.max_abs_wrap > 0;
        const bool skip_core_shifts =
            !has_nonzero_wraps && options.ordering == Ordering::unspecified;

        const uint64_t init_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        constexpr uint64_t kMaxBatchEdges = 1ULL << 24;
        const uint64_t desired_cap =
            std::max<uint64_t>(uint64_t{1} << 19, std::min<uint64_t>(count * 6ULL, kMaxBatchEdges));
        const int64_t out_cap = static_cast<int64_t>(std::min<uint64_t>(
            std::max<uint64_t>(init_budget, 1ULL), std::min(desired_cap, kMaxBatchEdges)));
        const int64_t ambig_cap = std::min<int64_t>(out_cap, 1 << 18);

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
        const int64_t halo_out_cap =
            skip_core_shifts
                ? static_cast<int64_t>(d_out_shifts.size_bytes() / (3 * sizeof(int32_t)))
                : out_cap;
        DeviceBuffer<T> d_out_vectors(storage,
                                      options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<T> d_out_distances(storage,
                                        options.distances ? static_cast<size_t>(out_cap) : 0);
        DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
        DeviceBuffer<unsigned long long> d_status(storage, 4);
        DeviceBuffer<int> d_bad_shift(storage, 1);

        const int64_t max_shift_est = std::max({upper[0], upper[1], upper[2]}) +
                                      2LL * static_cast<int64_t>(wrap_summary.max_abs_wrap);

        auto launch_core = [&](size_t first, size_t n, int32_t* shifts_ptr) {
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            if (has_nonzero_wraps) {
                if (options.half_list) {
                    search_core_halfshell_kernel<T, true, true><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_start.data(),
                        static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                        d_out_source.data(), d_out_target.data(), shifts_ptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                } else {
                    search_core_halfshell_kernel<T, true, false><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, d_wraps4.data(), d_core_fmid.data(), d_core_start.data(),
                        static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                        d_out_source.data(), d_out_target.data(), shifts_ptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                }
            } else {
                if (options.half_list) {
                    search_core_halfshell_kernel<T, false, true><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_core_fmid.data(), d_core_start.data(),
                        static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                        d_out_source.data(), d_out_target.data(), shifts_ptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                } else {
                    search_core_halfshell_kernel<T, false, false><<<blocks, kBlock, 0, stream>>>(
                        d_pos_ptr, nullptr, d_core_fmid.data(), d_core_start.data(),
                        static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                        d_out_source.data(), d_out_target.data(), shifts_ptr, d_out_vectors.data(),
                        d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                        d_bad_shift.data());
                }
            }
            check(cudaGetLastError(), "launch CUDA split core half-shell search");
        };

        auto launch_halo = [&](size_t first, size_t n, int64_t cap) {
            if (n == 0 || halo_node_count == 0) {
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
                                       bool allow_reserve_hint, size_t done_fraction_num,
                                       size_t done_fraction_den, double extra_halo_factor,
                                       bool& reserved_est, bool& overflowed) {
            overflowed = false;
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
            unsigned long long status_host[4]{};
            int shift_err = 0;
            download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                overflowed = true;
                return;
            }
            if (status_host[1] > 0ULL) {
                const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
                const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
                refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                    d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(),
                    d_out_target.data(), shifts_ptr, d_out_vectors.data(), d_out_distances.data(),
                    cap, d_status.data(), d_bad_shift.data());
                check(cudaGetLastError(), "launch CUDA exact refinement");
                download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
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
            require_search(shift_err == 0,
                           "a cell shift required by the neighbor list exceeds the int32 output "
                           "range");
            require_search(status_host[2] <= remaining_budget,
                           "resource limit exceeded: output edges");
            sink.diagnostics().candidates += status_host[0];
            sink.diagnostics().exact_resolutions += status_host[1];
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
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                             shifts_ptr != nullptr ? d_out_shifts.data() : nullptr,
                             options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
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
        // When ordering is requested or wraps are non-zero, combine Core + Halo in
        // one GPU pass (so sort_soa_on_device sorts the full edge list in one shot).
        if (!skip_core_shifts && count <= 4'194'304U) {
            step3_timer.begin(stream);
            check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
                  "clear CUDA combined search status");
            check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                  "clear CUDA shift status");
            launch_core(0, count, d_out_shifts.data());
            launch_halo(0, boundary_count, out_cap);
            bool overflowed = false;
            finish_search_batch(d_out_shifts.data(), out_cap, single_batch, false, count, count,
                                1.0, reserved_estimate, overflowed);
            if (!overflowed) {
                done_combined = true;
            }
        }

        if (!done_combined) {
            int32_t* core_shifts_ptr = skip_core_shifts ? nullptr : d_out_shifts.data();
            size_t batch_size = std::min<size_t>(count, 4'194'304U);
            if (!skip_core_shifts && count <= 4'194'304U) {
                batch_size = std::max<size_t>(1, count / 2U);
            }
            const double halo_headroom = halo_node_count > 0 ? 1.15 : 1.0;
            for (size_t first = 0; first < count;) {
                step3_timer.begin(stream);
                const size_t n = std::min(batch_size, count - first);
                check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
                      "clear CUDA core search status");
                check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                      "clear CUDA shift status");
                launch_core(first, n, core_shifts_ptr);
                bool overflowed = false;
                finish_search_batch(core_shifts_ptr, out_cap, false, true, n, count, halo_headroom,
                                    reserved_estimate, overflowed);
                if (overflowed) {
                    if (n > 1) {
                        batch_size = std::max<size_t>(1, n / 2U);
                        continue;
                    }
                    throw SearchError("resource limit exceeded: output edges");
                }
                first += n;
            }
            if (halo_node_count > 0 && boundary_count > 0) {
                size_t hbatch = std::min<size_t>(boundary_count, 4'194'304U);
                for (size_t first = 0; first < boundary_count;) {
                    step3_timer.begin(stream);
                    const size_t n = std::min(hbatch, boundary_count - first);
                    check(
                        cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
                        "clear CUDA halo search status");
                    check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
                          "clear CUDA shift status");
                    launch_halo(first, n, halo_out_cap);
                    bool overflowed = false;
                    finish_search_batch(d_out_shifts.data(), halo_out_cap, false, false, n,
                                        boundary_count, 1.0, reserved_estimate, overflowed);
                    if (overflowed) {
                        if (n > 1) {
                            hbatch = std::max<size_t>(1, n / 2U);
                            continue;
                        }
                        throw SearchError("resource limit exceeded: output edges");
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
    DeviceBuffer<int32_t> d_zero_ords(storage, count);
    int64_t node_count = 0;
    CountSummary count_summary{double_to_ordered(0.0), double_to_ordered(0.0), 0};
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

        int32_t node_count_32 = 0;
        download(std::span<CountSummary>(&count_summary, 1), d_csum.data(), stream);
        download(std::span<int32_t>(&node_count_32, 1), d_cell_start.data() + total_cells, stream);
        finish(stream);

        if (count_summary.fallback != 0 || node_count_32 < 0) {
            return false;
        }
        node_count = static_cast<int64_t>(node_count_32);
        require_search(node_count <= options.budget.nodes,
                       "resource limit exceeded: target-image nodes");

        DeviceBuffer<SortedFmid> built_fmid(storage, static_cast<size_t>(node_count));
        DeviceBuffer<SortedPubImg> built_pub(storage, static_cast<size_t>(node_count));
        check(cudaMemcpyAsync(d_cell_cursor.data(), d_cell_start.data(),
                              (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                              stream),
              "copy CUDA unified scatter cursors");
        scatter_unified_halo_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_w_f4.data(), d_wraps4.data(), static_cast<int64_t>(count), d_images.data(),
            static_cast<int>(active_images.size()), g, d_cell_cursor.data(), built_fmid.data(),
            built_pub.data(), d_zero_ords.data(), d_zero_cursor.data());
        check(cudaGetLastError(), "launch CUDA unified halo scatter");
        d_sorted_fmid.swap(built_fmid);
        d_sorted_pub_img.swap(built_pub);
    }

    {
        DeviceBuffer<float4> empty_wf(storage, 0);
        DeviceBuffer<int4> empty_wr(storage, 0);
        d_w_f4.swap(empty_wf);
        d_wraps4.swap(empty_wr);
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

    sink.diagnostics().images += static_cast<uint64_t>(image_count);
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(node_count));
    sink.diagnostics().cell_list_sources += count;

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

    const uint64_t init_budget = static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
    constexpr uint64_t kMaxBatchEdges = 1ULL << 24;
    const uint64_t desired_cap = std::max<uint64_t>(
        uint64_t{1} << 22,
        std::min<uint64_t>(static_cast<uint64_t>(node_count) * 4ULL, kMaxBatchEdges));
    const int64_t out_cap = static_cast<int64_t>(std::min<uint64_t>(
        std::max<uint64_t>(init_budget, 1ULL), std::min(desired_cap, kMaxBatchEdges)));
    const int64_t ambig_cap = std::min<int64_t>(out_cap, 1 << 18);

    DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int32_t> d_out_shifts(storage, 3 * static_cast<size_t>(out_cap));
    DeviceBuffer<T> d_out_vectors(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_distances(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
    DeviceBuffer<unsigned long long> d_status(storage, 4);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    size_t batch_size = std::min<size_t>(count, 4'194'304U);
    size_t first = 0;
    bool reserved_estimate = false;
    const int64_t max_shift_est = std::max({upper[0], upper[1], upper[2]}) +
                                  2LL * static_cast<int64_t>(wrap_summary.max_abs_wrap);
    while (first < count) {
        step3_timer.begin(stream);
        const size_t n = std::min(batch_size, count - first);
        const uint64_t remaining_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
              "clear CUDA unified search status");
        check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
              "clear CUDA shift status");
        const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
        if (options.half_list) {
            search_unified_periodic_kernel<T, true><<<blocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_zero_ords.data(), d_sorted_fmid.data(), d_sorted_pub_img.data(),
                d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                d_out_source.data(), d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                d_bad_shift.data());
        } else {
            search_unified_periodic_kernel<T, false><<<blocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_zero_ords.data(), d_sorted_fmid.data(), d_sorted_pub_img.data(),
                d_cell_start.data(), static_cast<int64_t>(first), static_cast<int64_t>(n), sp,
                d_out_source.data(), d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                d_bad_shift.data());
        }
        check(cudaGetLastError(), "launch CUDA unified periodic search");

        unsigned long long status_host[4]{};
        int shift_err = 0;
        download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
        download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
        finish(stream);

        if (status_host[3] != 0ULL) {
            if (status_host[2] > remaining_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            if (n > 1) {
                batch_size = std::max<size_t>(1, n / 2U);
                continue;
            }
            throw SearchError("resource limit exceeded: output edges");
        }
        if (status_host[1] > 0ULL) {
            const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
            const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
            refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(), d_out_target.data(),
                d_out_shifts.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                d_status.data(), d_bad_shift.data());
            check(cudaGetLastError(), "launch CUDA exact refinement");
            download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (n > 1) {
                    batch_size = std::max<size_t>(1, n / 2U);
                    continue;
                }
                throw SearchError("resource limit exceeded: output edges");
            }
        }
        require_search(shift_err == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");
        sink.diagnostics().candidates += status_host[0];
        sink.diagnostics().exact_resolutions += status_host[1];

        const int64_t edge_count = static_cast<int64_t>(status_host[2]);
        const bool is_whole_single_batch = single_batch && first == 0 && first + n == count;
        if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
            gpu_sorted = sort_soa_on_device<T>(
                edge_count, options.ordering, offset + static_cast<int64_t>(count),
                max_shift_est <= 127LL, d_out_source, d_out_target, d_out_shifts, d_out_vectors,
                d_out_distances, options.vectors, options.distances, storage, stream);
        }
        if (!reserved_estimate && first + n < count && edge_count > 0) {
            const uint64_t projected =
                sink.current_edges() +
                std::min<uint64_t>(
                    remaining_budget,
                    static_cast<uint64_t>(static_cast<double>(edge_count) *
                                          (static_cast<double>(count) / static_cast<double>(n)) *
                                          1.1));
            sink.reserve_hint(projected, options.vectors, options.distances);
            reserved_estimate = true;
        }
        if constexpr (Sink::kIsDeviceSink) {
            sink.receive(edge_count, d_out_source.data(), d_out_target.data(), d_out_shifts.data(),
                         options.vectors ? d_out_vectors.data() : nullptr,
                         options.distances ? d_out_distances.data() : nullptr, storage, stream);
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
