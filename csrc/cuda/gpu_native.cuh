#pragma once

// GPU-native exact neighbor search fast path for CUDA 13+.
// Included inside tonari::cuda_detail anonymous namespace in csrc/cuda/search.cu.

namespace gpu_native {

constexpr int kBlock = 256;
constexpr uint64_t kMaxDenseGridCells = 200'000'000ULL; // covers up to N=64M clouds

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
    int32_t pad;
};

struct AmbiguousPair {
    int32_t source;
    int32_t target;
    int64_t shift[3];
};

struct WrapParams {
    double cell[9];
    double dual_mid[3][3];
    double dual_rad[3][3];
    double cutoff;
    uint32_t active_mask;
};

struct WrapSummary {
    unsigned long long src_min_ord[3];
    unsigned long long src_max_ord[3];
    unsigned long long frac_min_ord[3];
    unsigned long long frac_max_ord[3];
    int bad_input;
    int fallback;
};

struct GpuImage {
    int32_t img[3];
    int32_t is_zero;
    double sh_mid[3];
    double sh_err[3];
    double cut_lo[3];
    double cut_hi[3];
};

struct BinSummary {
    long long min_bin[3];
    long long max_bin[3];
    unsigned long long max_unc_ord[3];
    unsigned long long max_err_ord;
    unsigned long long max_mag_ord;
    int fallback;
};

struct DenseSearchParams {
    double cell[9];
    double cutoff;
    double unc[3];
    int64_t grid_lo[3];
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

template <class T>
__global__ void
wrap_and_bounds_kernel(const T* __restrict__ positions, int64_t count, WrapParams params,
                       double* __restrict__ w_val_out, float* __restrict__ w_err_out,
                       int32_t* __restrict__ wraps_out, WrapSummary* __restrict__ summary) {
    double local_smin[3] = {INFINITY, INFINITY, INFINITY};
    double local_smax[3] = {-INFINITY, -INFINITY, -INFINITY};
    double local_fmin[3] = {INFINITY, INFINITY, INFINITY};
    double local_fmax[3] = {-INFINITY, -INFINITY, -INFINITY};
    int local_bad = 0;
    int local_fallback = 0;

    constexpr double kFastLimit = 0x1p38;
    const bool periodic = params.active_mask != 0U;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const double p0 = static_cast<double>(positions[3 * i]);
        const double p1 = static_cast<double>(positions[3 * i + 1]);
        const double p2 = static_cast<double>(positions[3 * i + 2]);
        if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2)) {
            local_bad = 1;
            continue;
        }
        if (fabs(p0) > kFastLimit || fabs(p1) > kFastLimit || fabs(p2) > kFastLimit) {
            local_fallback = 1;
            continue;
        }

        if (!periodic) {
            local_smin[0] = fmin(local_smin[0], p0);
            local_smax[0] = fmax(local_smax[0], p0);
            local_smin[1] = fmin(local_smin[1], p1);
            local_smax[1] = fmax(local_smax[1], p1);
            local_smin[2] = fmin(local_smin[2], p2);
            local_smax[2] = fmax(local_smax[2], p2);
            continue;
        }

        int32_t wrap[3] = {0, 0, 0};
        bool ok = true;
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) == 0U) {
                continue;
            }
            const double frac = p0 * params.dual_mid[0][a] + p1 * params.dual_mid[1][a] +
                                p2 * params.dual_mid[2][a];
            if (!isfinite(frac) || fabs(frac) >= 0x1p30) {
                ok = false;
                break;
            }
            wrap[a] = static_cast<int32_t>(floor(frac));
        }
        if (!ok) {
            local_fallback = 1;
            continue;
        }

        double wv[3] = {p0, p1, p2};
        double we[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < 3; ++c) {
            double val = wv[c];
            double scale = fabs(val);
            for (int a = 0; a < 3; ++a) {
                if (wrap[a] != 0) {
                    const double term = static_cast<double>(-wrap[a]) * params.cell[3 * a + c];
                    val += term;
                    scale += fabs(term);
                }
            }
            const double err = 0x1p-47 * scale + 0x1p-890;
            if (!isfinite(val) || !isfinite(err) || fabs(val) > kFastLimit ||
                err > 1e-6 * params.cutoff) {
                ok = false;
                break;
            }
            wv[c] = val;
            we[c] = err;
        }
        if (!ok) {
            local_fallback = 1;
            continue;
        }

        double flo[3] = {0.0, 0.0, 0.0};
        double fhi[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) == 0U) {
                continue;
            }
            double fval = 0.0;
            double ferr = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double dm = params.dual_mid[c][a];
                const double dr = params.dual_rad[c][a];
                const double prod = wv[c] * dm;
                fval += prod;
                ferr += fabs(wv[c]) * dr + we[c] * (fabs(dm) + dr) + 0x1p-48 * fabs(prod);
            }
            ferr = (ferr + 0x1p-48 * fabs(fval)) * (1.0 + 0x1p-45) + 0x1p-890;
            flo[a] = __dsub_rd(fval, 2.0 * ferr);
            fhi[a] = __dadd_ru(fval, 2.0 * ferr);
            if (!isfinite(flo[a]) || !isfinite(fhi[a])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            local_fallback = 1;
            continue;
        }

        wraps_out[3 * i] = wrap[0];
        wraps_out[3 * i + 1] = wrap[1];
        wraps_out[3 * i + 2] = wrap[2];
        for (int c = 0; c < 3; ++c) {
            const float pad_f = __double2float_ru(2.0 * we[c]);
            w_val_out[3 * i + c] = wv[c];
            w_err_out[3 * i + c] = pad_f;
            const double pad = static_cast<double>(pad_f);
            local_smin[c] = fmin(local_smin[c], __dsub_rd(wv[c], pad));
            local_smax[c] = fmax(local_smax[c], __dadd_ru(wv[c], pad));
        }
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) != 0U) {
                local_fmin[a] = fmin(local_fmin[a], flo[a]);
                local_fmax[a] = fmax(local_fmax[a], fhi[a]);
            }
        }
    }

    using ReduceD = cub::BlockReduce<double, kBlock>;
    using ReduceI = cub::BlockReduce<int, kBlock>;
    __shared__ union {
        typename ReduceD::TempStorage d_tmp;
        typename ReduceI::TempStorage i_tmp;
    } smem;

    const int any_bad = ReduceI(smem.i_tmp).Sum(local_bad);
    __syncthreads();
    if (threadIdx.x == 0 && any_bad > 0) {
        atomicExch(&summary->bad_input, 1);
    }
    const int any_fb = ReduceI(smem.i_tmp).Sum(local_fallback);
    __syncthreads();
    if (threadIdx.x == 0 && any_fb > 0) {
        atomicExch(&summary->fallback, 1);
    }

    for (int c = 0; c < 3; ++c) {
        const double bmin = ReduceD(smem.d_tmp).Reduce(local_smin[c], cuda::minimum<>{});
        __syncthreads();
        const double bmax = ReduceD(smem.d_tmp).Reduce(local_smax[c], cuda::maximum<>{});
        __syncthreads();
        if (threadIdx.x == 0) {
            if (isfinite(bmin)) {
                atomicMin(&summary->src_min_ord[c], double_to_ordered(bmin));
            }
            if (isfinite(bmax)) {
                atomicMax(&summary->src_max_ord[c], double_to_ordered(bmax));
            }
        }
    }
    if (periodic) {
        for (int a = 0; a < 3; ++a) {
            if ((params.active_mask & (1U << a)) == 0U) {
                continue;
            }
            const double fmin_b = ReduceD(smem.d_tmp).Reduce(local_fmin[a], cuda::minimum<>{});
            __syncthreads();
            const double fmax_b = ReduceD(smem.d_tmp).Reduce(local_fmax[a], cuda::maximum<>{});
            __syncthreads();
            if (threadIdx.x == 0) {
                if (isfinite(fmin_b)) {
                    atomicMin(&summary->frac_min_ord[a], double_to_ordered(fmin_b));
                }
                if (isfinite(fmax_b)) {
                    atomicMax(&summary->frac_max_ord[a], double_to_ordered(fmax_b));
                }
            }
        }
    }
}

__global__ void count_halo_kernel(const double* __restrict__ w_val, const float* __restrict__ w_err,
                                  int64_t count, const GpuImage* __restrict__ images,
                                  int num_images, int64_t* __restrict__ counts_out) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const double w0 = w_val[3 * i];
        const double w1 = w_val[3 * i + 1];
        const double w2 = w_val[3 * i + 2];
        const double e0 = static_cast<double>(w_err[3 * i]);
        const double e1 = static_cast<double>(w_err[3 * i + 1]);
        const double e2 = static_cast<double>(w_err[3 * i + 2]);
        const double lo0 = __dsub_rd(w0, e0);
        const double hi0 = __dadd_ru(w0, e0);
        const double lo1 = __dsub_rd(w1, e1);
        const double hi1 = __dadd_ru(w1, e1);
        const double lo2 = __dsub_rd(w2, e2);
        const double hi2 = __dadd_ru(w2, e2);
        int64_t kept = 0;
        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = images[k];
            if (im.is_zero || !(hi0 < im.cut_lo[0] || lo0 > im.cut_hi[0] || hi1 < im.cut_lo[1] ||
                                lo1 > im.cut_hi[1] || hi2 < im.cut_lo[2] || lo2 > im.cut_hi[2])) {
                ++kept;
            }
        }
        counts_out[i] = kept;
    }
}

__device__ __forceinline__ bool encode_point_and_bin(double t_val[3], double t_err[3],
                                                     const double origin[3], double cutoff,
                                                     float f_out[3], int64_t bin_out[3],
                                                     double& max_err, double& max_mag,
                                                     double unc[3]) {
    constexpr double kSafe = 0x1p38;
    for (int c = 0; c < 3; ++c) {
        const double t_lo = __dsub_rd(t_val[c], t_err[c]);
        const double t_hi = __dadd_ru(t_val[c], t_err[c]);
        if (!isfinite(t_lo) || !isfinite(t_hi)) {
            return false;
        }
        const double scaled = __ddiv_rn(t_lo, cutoff);
        if (!isfinite(scaled) || fabs(scaled) >= static_cast<double>(kCoordinateLimit)) {
            return false;
        }
        bin_out[c] = static_cast<int64_t>(floor(scaled));
        unc[c] = fmax(unc[c], __dsub_ru(t_hi, t_lo));

        const double rel = t_val[c] - origin[c];
        const double rel_err = t_err[c] + 0x1p-48 * (fabs(t_val[c]) + fabs(origin[c])) + 0x1p-900;
        if (!isfinite(rel) || !isfinite(rel_err) || fabs(rel) > kSafe) {
            return false;
        }
        const float f = static_cast<float>(rel);
        if (!isfinite(f)) {
            return false;
        }
        f_out[c] = f;
        const double ferr =
            rel_err + fabs(rel - static_cast<double>(f)) + 0x1p-48 * fabs(rel) + 0x1p-120;
        max_err = fmax(max_err, ferr);
        max_mag = fmax(max_mag, fabs(static_cast<double>(f)));
    }
    return true;
}

__device__ __forceinline__ void reduce_bin_summary(int local_fb, long long lmin[3],
                                                   long long lmax[3], double lunc[3], double lerr,
                                                   double lmag, BinSummary* summary) {
    using ReduceD = cub::BlockReduce<double, kBlock>;
    using ReduceLL = cub::BlockReduce<long long, kBlock>;
    using ReduceI = cub::BlockReduce<int, kBlock>;
    __shared__ union {
        typename ReduceD::TempStorage d_tmp;
        typename ReduceLL::TempStorage ll_tmp;
        typename ReduceI::TempStorage i_tmp;
    } smem;

    const int any_fb = ReduceI(smem.i_tmp).Sum(local_fb);
    __syncthreads();
    if (threadIdx.x == 0 && any_fb > 0) {
        atomicExch(&summary->fallback, 1);
    }
    for (int c = 0; c < 3; ++c) {
        const long long bmin = ReduceLL(smem.ll_tmp).Reduce(lmin[c], cuda::minimum<>{});
        __syncthreads();
        const long long bmax = ReduceLL(smem.ll_tmp).Reduce(lmax[c], cuda::maximum<>{});
        __syncthreads();
        const double bunc = ReduceD(smem.d_tmp).Reduce(lunc[c], cuda::maximum<>{});
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicMin(&summary->min_bin[c], bmin);
            atomicMax(&summary->max_bin[c], bmax);
            if (isfinite(bunc)) {
                atomicMax(&summary->max_unc_ord[c], double_to_ordered(bunc));
            }
        }
    }
    const double berr = ReduceD(smem.d_tmp).Reduce(lerr, cuda::maximum<>{});
    __syncthreads();
    const double bmag = ReduceD(smem.d_tmp).Reduce(lmag, cuda::maximum<>{});
    __syncthreads();
    if (threadIdx.x == 0) {
        if (isfinite(berr)) {
            atomicMax(&summary->max_err_ord, double_to_ordered(berr));
        }
        if (isfinite(bmag)) {
            atomicMax(&summary->max_mag_ord, double_to_ordered(bmag));
        }
    }
}

template <class T>
__global__ void
bin_single_image_kernel(const T* __restrict__ positions, const double* __restrict__ w_val,
                        const float* __restrict__ w_err, const int32_t* __restrict__ wraps,
                        int64_t count, double origin0, double origin1, double origin2,
                        double cutoff, Float3* __restrict__ source_fmid,
                        SortedFmid* __restrict__ node_fmid, SortedPubImg* __restrict__ node_pub_img,
                        int64_t* __restrict__ node_bx, int64_t* __restrict__ node_by,
                        int64_t* __restrict__ node_bz, BinSummary* __restrict__ summary) {
    const double origin[3] = {origin0, origin1, origin2};
    long long lmin[3] = {LLONG_MAX, LLONG_MAX, LLONG_MAX};
    long long lmax[3] = {LLONG_MIN, LLONG_MIN, LLONG_MIN};
    double lunc[3] = {0.0, 0.0, 0.0};
    double lerr = 0.0;
    double lmag = 0.0;
    int local_fb = 0;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        double tv[3];
        double te[3];
        if (w_val != nullptr) {
            tv[0] = w_val[3 * i];
            tv[1] = w_val[3 * i + 1];
            tv[2] = w_val[3 * i + 2];
            te[0] = static_cast<double>(w_err[3 * i]);
            te[1] = static_cast<double>(w_err[3 * i + 1]);
            te[2] = static_cast<double>(w_err[3 * i + 2]);
        } else {
            tv[0] = static_cast<double>(positions[3 * i]);
            tv[1] = static_cast<double>(positions[3 * i + 1]);
            tv[2] = static_cast<double>(positions[3 * i + 2]);
            te[0] = te[1] = te[2] = 0.0;
        }
        float f[3];
        int64_t bin[3];
        if (!encode_point_and_bin(tv, te, origin, cutoff, f, bin, lerr, lmag, lunc)) {
            local_fb = 1;
            continue;
        }
        if (source_fmid != nullptr) {
            source_fmid[i] = Float3{f[0], f[1], f[2]};
        }
        node_fmid[i] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
        if (node_pub_img != nullptr) {
            node_pub_img[i] = SortedPubImg{-wraps[3 * i], -wraps[3 * i + 1], -wraps[3 * i + 2], 0};
        }
        node_bx[i] = bin[0];
        node_by[i] = bin[1];
        node_bz[i] = bin[2];
        for (int c = 0; c < 3; ++c) {
            lmin[c] = min(lmin[c], static_cast<long long>(bin[c]));
            lmax[c] = max(lmax[c], static_cast<long long>(bin[c]));
        }
    }
    reduce_bin_summary(local_fb, lmin, lmax, lunc, lerr, lmag, summary);
}

__global__ void emit_halo_and_bin_kernel(
    const double* __restrict__ w_val, const float* __restrict__ w_err,
    const int32_t* __restrict__ wraps, const int64_t* __restrict__ halo_offsets, int64_t count,
    const GpuImage* __restrict__ images, int num_images, double origin0, double origin1,
    double origin2, double cutoff, Float3* __restrict__ source_fmid,
    SortedFmid* __restrict__ node_fmid, SortedPubImg* __restrict__ node_pub_img,
    int64_t* __restrict__ src_bx, int64_t* __restrict__ src_by, int64_t* __restrict__ src_bz,
    int64_t* __restrict__ node_bx, int64_t* __restrict__ node_by, int64_t* __restrict__ node_bz,
    BinSummary* __restrict__ summary) {
    const double origin[3] = {origin0, origin1, origin2};
    long long lmin[3] = {LLONG_MAX, LLONG_MAX, LLONG_MAX};
    long long lmax[3] = {LLONG_MIN, LLONG_MIN, LLONG_MIN};
    double lunc[3] = {0.0, 0.0, 0.0};
    double lerr = 0.0;
    double lmag = 0.0;
    int local_fb = 0;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const double w[3] = {w_val[3 * i], w_val[3 * i + 1], w_val[3 * i + 2]};
        const double e[3] = {static_cast<double>(w_err[3 * i]),
                             static_cast<double>(w_err[3 * i + 1]),
                             static_cast<double>(w_err[3 * i + 2])};
        const double lo0 = __dsub_rd(w[0], e[0]);
        const double hi0 = __dadd_ru(w[0], e[0]);
        const double lo1 = __dsub_rd(w[1], e[1]);
        const double hi1 = __dadd_ru(w[1], e[1]);
        const double lo2 = __dsub_rd(w[2], e[2]);
        const double hi2 = __dadd_ru(w[2], e[2]);
        const int32_t wr0 = wraps[3 * i];
        const int32_t wr1 = wraps[3 * i + 1];
        const int32_t wr2 = wraps[3 * i + 2];

        int64_t out_pos = halo_offsets[i];
        for (int k = 0; k < num_images; ++k) {
            const GpuImage& im = images[k];
            if (!im.is_zero && (hi0 < im.cut_lo[0] || lo0 > im.cut_hi[0] || hi1 < im.cut_lo[1] ||
                                lo1 > im.cut_hi[1] || hi2 < im.cut_lo[2] || lo2 > im.cut_hi[2])) {
                continue;
            }
            double tv[3];
            double te[3];
            if (im.is_zero) {
                tv[0] = w[0];
                tv[1] = w[1];
                tv[2] = w[2];
                te[0] = e[0];
                te[1] = e[1];
                te[2] = e[2];
            } else {
                for (int c = 0; c < 3; ++c) {
                    tv[c] = w[c] + im.sh_mid[c];
                    te[c] = e[c] + im.sh_err[c] + 0x1p-48 * (fabs(w[c]) + fabs(im.sh_mid[c])) +
                            0x1p-900;
                }
            }
            float f[3];
            int64_t bin[3];
            if (!encode_point_and_bin(tv, te, origin, cutoff, f, bin, lerr, lmag, lunc)) {
                local_fb = 1;
                continue;
            }
            if (im.is_zero) {
                source_fmid[i] = Float3{f[0], f[1], f[2]};
                src_bx[i] = bin[0];
                src_by[i] = bin[1];
                src_bz[i] = bin[2];
            }
            node_fmid[out_pos] = SortedFmid{f[0], f[1], f[2], static_cast<int32_t>(i)};
            node_pub_img[out_pos] =
                SortedPubImg{im.img[0] - wr0, im.img[1] - wr1, im.img[2] - wr2, 0};
            node_bx[out_pos] = bin[0];
            node_by[out_pos] = bin[1];
            node_bz[out_pos] = bin[2];
            for (int c = 0; c < 3; ++c) {
                lmin[c] = min(lmin[c], static_cast<long long>(bin[c]));
                lmax[c] = max(lmax[c], static_cast<long long>(bin[c]));
            }
            ++out_pos;
        }
    }
    reduce_bin_summary(local_fb, lmin, lmax, lunc, lerr, lmag, summary);
}

__global__ void count_cells_kernel(const int64_t* __restrict__ bx, const int64_t* __restrict__ by,
                                   const int64_t* __restrict__ bz, int64_t count, int64_t lo0,
                                   int64_t lo1, int64_t lo2, int32_t dy, int32_t dz,
                                   int32_t* __restrict__ cell_counts) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t cx = static_cast<int32_t>(bx[i] - lo0);
        const int32_t cy = static_cast<int32_t>(by[i] - lo1);
        const int32_t cz = static_cast<int32_t>(bz[i] - lo2);
        const int32_t cid = (cx * dy + cy) * dz + cz;
        atomicAdd(&cell_counts[cid], 1);
    }
}

__global__ void scatter_nodes_kernel(const int64_t* __restrict__ bx, const int64_t* __restrict__ by,
                                     const int64_t* __restrict__ bz,
                                     const SortedFmid* __restrict__ in_fmid,
                                     const SortedPubImg* __restrict__ in_pub_img, int64_t count,
                                     int64_t lo0, int64_t lo1, int64_t lo2, int32_t dy, int32_t dz,
                                     int32_t* __restrict__ cell_cursor,
                                     SortedFmid* __restrict__ out_fmid,
                                     SortedPubImg* __restrict__ out_pub_img) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t cx = static_cast<int32_t>(bx[i] - lo0);
        const int32_t cy = static_cast<int32_t>(by[i] - lo1);
        const int32_t cz = static_cast<int32_t>(bz[i] - lo2);
        const int32_t cid = (cx * dy + cy) * dz + cz;
        const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
        out_fmid[pos] = in_fmid[i];
        if (out_pub_img != nullptr) {
            out_pub_img[pos] = in_pub_img[i];
        }
    }
}

__global__ void scatter_sources_kernel(const int64_t* __restrict__ bx,
                                       const int64_t* __restrict__ by,
                                       const int64_t* __restrict__ bz, int64_t count, int64_t lo0,
                                       int64_t lo1, int64_t lo2, int32_t dy, int32_t dz,
                                       int32_t* __restrict__ cell_cursor,
                                       int32_t* __restrict__ sorted_sources) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t cx = static_cast<int32_t>(bx[i] - lo0);
        const int32_t cy = static_cast<int32_t>(by[i] - lo1);
        const int32_t cz = static_cast<int32_t>(bz[i] - lo2);
        const int32_t cid = (cx * dy + cy) * dz + cz;
        const int32_t pos = atomicAdd(&cell_cursor[cid], 1);
        sorted_sources[pos] = static_cast<int32_t>(i);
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
    bool valid = true;
    int32_t s32[3] = {0, 0, 0};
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
    if (params.need_vectors || params.need_distances) {
        const double sp[3] = {static_cast<double>(positions[3 * static_cast<int64_t>(s)]),
                              static_cast<double>(positions[3 * static_cast<int64_t>(s) + 1]),
                              static_cast<double>(positions[3 * static_cast<int64_t>(s) + 2])};
        const double tp[3] = {static_cast<double>(positions[3 * static_cast<int64_t>(t)]),
                              static_cast<double>(positions[3 * static_cast<int64_t>(t) + 1]),
                              static_cast<double>(positions[3 * static_cast<int64_t>(t) + 2])};
        double d[3];
        for (int axis = 0; axis < 3; ++axis) {
            d[axis] = fast_or_exact_displacement(sp, tp, params.cell, shift, axis);
            if (params.need_vectors) {
                out_vectors[3 * pos + axis] = static_cast<T>(d[axis]);
            }
        }
        if (params.need_distances) {
            const double max_abs = fmax(fabs(d[0]), fmax(fabs(d[1]), fabs(d[2])));
            double dist = 0.0;
            if (max_abs > 0.0) {
                if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                    dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                } else {
                    dist = hypot(hypot(d[0], d[1]), d[2]);
                }
            }
            out_distances[pos] = static_cast<T>(dist);
        }
    }
}

__device__ __forceinline__ unsigned long long warp_atomic_inc(unsigned long long* counter) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    const int count = __popc(mask);
    const int rank = __popc(mask & ((1U << lane) - 1U));
    unsigned long long base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, static_cast<unsigned long long>(count));
    }
    return __shfl_sync(mask, base, leader) + static_cast<unsigned long long>(rank);
}

template <class T, bool HalfList, bool Periodic>
__global__ void search_dense_grid_kernel(
    const T* __restrict__ positions, const double* __restrict__ w_val,
    const float* __restrict__ w_err, const int32_t* __restrict__ wraps,
    const Float3* __restrict__ source_fmid, const int32_t* __restrict__ sorted_sources,
    const SortedFmid* __restrict__ sorted_fmid, const SortedPubImg* __restrict__ sorted_pub_img,
    const int32_t* __restrict__ cell_start, int64_t first_idx, int64_t batch_n,
    DenseSearchParams params, int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    int64_t visited = 0;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < batch_n) {
        const int64_t ord = first_idx + tid;
        const int32_t s = Periodic ? sorted_sources[ord] : sorted_fmid[ord].atom;
        const int64_t s64 = static_cast<int64_t>(s);
        const int64_t s_id = params.structure_offset + s64;

        double s_lo[3];
        double s_hi[3];
        if constexpr (Periodic) {
            for (int c = 0; c < 3; ++c) {
                const double wv = w_val[3 * s64 + c];
                const double we = static_cast<double>(w_err[3 * s64 + c]);
                s_lo[c] = __dsub_rd(wv, we);
                s_hi[c] = __dadd_ru(wv, we);
            }
        } else {
            for (int c = 0; c < 3; ++c) {
                const double p = static_cast<double>(positions[3 * s64 + c]);
                s_lo[c] = p;
                s_hi[c] = p;
            }
        }

        int32_t lo[3];
        int32_t hi[3];
        bool empty_query = false;
        for (int c = 0; c < 3; ++c) {
            const double rlo = __dsub_rd(__dsub_rd(s_lo[c], params.cutoff), params.unc[c]);
            const double rhi = __dadd_ru(s_hi[c], params.cutoff);
            const int64_t qlo = static_cast<int64_t>(floor(__ddiv_rn(rlo, params.cutoff)));
            const int64_t qhi = static_cast<int64_t>(floor(__ddiv_rn(rhi, params.cutoff)));
            const int64_t glo = params.grid_lo[c];
            const int64_t ghi = glo + static_cast<int64_t>(params.grid_dim[c]) - 1;
            if (qhi < glo || qlo > ghi) {
                empty_query = true;
                break;
            }
            lo[c] = static_cast<int32_t>(max(qlo, glo) - glo);
            hi[c] = static_cast<int32_t>(min(qhi, ghi) - glo);
        }

        if (!empty_query) {
            Float3 sm;
            if constexpr (Periodic) {
                sm = source_fmid[s64];
            } else {
                const SortedFmid sf = sorted_fmid[ord];
                sm = Float3{sf.x, sf.y, sf.z};
            }
            int32_t sw[3] = {0, 0, 0};
            if constexpr (Periodic) {
                sw[0] = wraps[3 * s64];
                sw[1] = wraps[3 * s64 + 1];
                sw[2] = wraps[3 * s64 + 2];
            }

            const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                  static_cast<double>(positions[3 * s64 + 1]),
                                  static_cast<double>(positions[3 * s64 + 2])};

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
                        int64_t shift[3] = {0, 0, 0};
                        bool shift_loaded = false;

                        if constexpr (HalfList) {
                            if constexpr (Periodic) {
                                const SortedPubImg pi = sorted_pub_img[idx];
                                shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                            }
                            shift_loaded = true;
                            const int64_t t_id = params.structure_offset + static_cast<int64_t>(t);
                            using namespace tonari::detail;
                            if (is_zero_shift_self_pair(s_id, t_id, shift)) {
                                if (!params.include_self) {
                                    continue;
                                }
                            } else if (!is_canonical_half_pair(s_id, t_id, shift)) {
                                continue;
                            }
                        } else {
                            if (t == s) {
                                if constexpr (Periodic) {
                                    const SortedPubImg pi = sorted_pub_img[idx];
                                    shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                    shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                    shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                                }
                                shift_loaded = true;
                                if (shift[0] == 0 && shift[1] == 0 && shift[2] == 0 &&
                                    !params.include_self) {
                                    continue;
                                }
                            }
                        }

                        ++visited;
                        Decision dec = Decision::reject;
                        if (use_fp32) {
                            const float dx = tm.x - sm.x;
                            const float dy_f = tm.y - sm.y;
                            const float dz_f = tm.z - sm.z;
                            const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                            if (d2 > rej_r2) {
                                continue;
                            }
                            if (d2 < acc_r2) {
                                dec = Decision::accept;
                            }
                        }
                        if (dec == Decision::reject) {
                            if constexpr (Periodic) {
                                if (!shift_loaded) {
                                    const SortedPubImg pi = sorted_pub_img[idx];
                                    shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                    shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                    shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                                    shift_loaded = true;
                                }
                            }
                            const int64_t t64 = static_cast<int64_t>(t);
                            const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                                  static_cast<double>(positions[3 * t64 + 1]),
                                                  static_cast<double>(positions[3 * t64 + 2])};
                            dec = filter(sp, tp, params.cell, shift, params.cutoff);
                        }

                        if (dec == Decision::accept) {
                            if constexpr (Periodic) {
                                if (!shift_loaded) {
                                    const SortedPubImg pi = sorted_pub_img[idx];
                                    shift[0] = static_cast<int64_t>(pi.x) + sw[0];
                                    shift[1] = static_cast<int64_t>(pi.y) + sw[1];
                                    shift[2] = static_cast<int64_t>(pi.z) + sw[2];
                                }
                            }
                            const unsigned long long pos = warp_atomic_inc(&status[2]);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                emit_soa_edge<T>(positions, params, s, t, shift, pos, out_source,
                                                 out_target, out_shifts, out_vectors, out_distances,
                                                 bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted = true;
                                break;
                            }
                        } else if (dec == Decision::ambiguous) {
                            const unsigned long long pos = warp_atomic_inc(&status[1]);
                            if (pos < static_cast<unsigned long long>(ambig_cap)) {
                                ambig_out[pos] =
                                    AmbiguousPair{s, t, {shift[0], shift[1], shift[2]}};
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

template <class T>
__global__ void pack_edges_aos_kernel(int64_t structure, const int64_t* __restrict__ source,
                                      const int64_t* __restrict__ target,
                                      const int32_t* __restrict__ shifts, int64_t count,
                                      Edge* __restrict__ out_edges) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        out_edges[i] = Edge{
            structure, source[i], target[i], {shifts[3 * i], shifts[3 * i + 1], shifts[3 * i + 2]}};
    }
}

// Output adapters so both C++ NeighborList<T> and Python SoaNeighborList<T>
// share one GPU-native implementation with zero redundant copies.
template <Coordinate T> struct AosSink {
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
        const StreamOnError guard(stream);
        download(std::span<Edge>(result.edges.data() + old_n, n), d_edges.data(), stream);
        if (d_vectors != nullptr) {
            result.vectors.resize(old_n + n);
            check(cudaMemcpyAsync(result.vectors.data() + old_n, d_vectors, 3 * n * sizeof(T),
                                  cudaMemcpyDeviceToHost, stream),
                  "download CUDA vectors");
        }
        if (d_distances != nullptr) {
            result.distances.resize(old_n + n);
            download(std::span<T>(result.distances.data() + old_n, n), d_distances, stream);
        }
        finish(stream);
    }
};

template <Coordinate T> struct SoaSink {
    SoaNeighborList<T>& result;
    int64_t structure;

    uint64_t current_edges() const { return result.source.size(); }
    Diagnostics& diagnostics() { return result.diagnostics; }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        if (total_edges > result.source.capacity()) {
            const auto cap = static_cast<size_t>(total_edges);
            result.structure.reserve(cap);
            result.source.reserve(cap);
            result.target.reserve(cap);
            result.shifts.reserve(3 * cap);
            if (need_vectors) {
                result.vectors.reserve(3 * cap);
            }
            if (need_distances) {
                result.distances.reserve(cap);
            }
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
        result.source.resize(old_n + n);
        result.target.resize(old_n + n);
        result.shifts.resize(3 * (old_n + n));
        const StreamOnError guard(stream);
        download(std::span<int64_t>(result.source.data() + old_n, n), d_source, stream);
        download(std::span<int64_t>(result.target.data() + old_n, n), d_target, stream);
        download(std::span<int32_t>(result.shifts.data() + 3 * old_n, 3 * n), d_shifts, stream);
        if (d_vectors != nullptr) {
            result.vectors.resize(3 * (old_n + n));
            download(std::span<T>(result.vectors.data() + 3 * old_n, 3 * n), d_vectors, stream);
        }
        if (d_distances != nullptr) {
            result.distances.resize(old_n + n);
            download(std::span<T>(result.distances.data() + old_n, n), d_distances, stream);
        }
        // Fill structure IDs on CPU while async D2H transfers are in flight.
        result.structure.resize(old_n + n);
        std::fill_n(result.structure.data() + old_n, n, structure);
        finish(stream);
    }
};

// Returns true if handled completely on GPU; returns false to fall back to the
// general host-prepared path (e.g. brute_force, experimental_tensor_core,
// extreme exponents/cancellation, or ultra-sparse vacuum bounding boxes).
template <Coordinate T, class Sink>
bool try_run_gpu_native(std::span<const T> positions, const std::array<double, 9>& cell,
                        const uint8_t* pbc, int64_t offset, int64_t remaining_image_budget,
                        const SearchOptions& options, CudaExecution execution, Sink& sink) {
    if (options.algorithm != Algorithm::automatic && options.algorithm != Algorithm::cell_list) {
        return false;
    }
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
    for (int i = 0; i < 9; ++i) {
        require_input(std::isfinite(cell[i]), "cell must contain only finite values");
        if (std::abs(cell[i]) > kSafeLimit) {
            return false;
        }
    }

    const auto dual = detail::certify_dual(cell, active);
    WrapParams wrap_params{};
    std::copy(cell.begin(), cell.end(), wrap_params.cell);
    wrap_params.cutoff = options.cutoff;
    wrap_params.active_mask = active_mask;
    for (int a = 0; a < 3; ++a) {
        if (!active[a]) {
            continue;
        }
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
            wrap_params.dual_rad[c][a] = rad;
        }
    }

    cudaStream_t stream = execution.stream;
    int mem_pools = 0;
    int current_device = 0;
    check(cudaGetDevice(&current_device), "get active CUDA device");
    check(cudaDeviceGetAttribute(&mem_pools, cudaDevAttrMemoryPoolsSupported, current_device),
          "query CUDA stream-ordered memory pool support");
    DeviceStorage storage{0, sink.diagnostics().device_storage_bytes, stream, mem_pools != 0};

    // Stage raw T[3*N] positions directly (zero-copy when already on device).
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

    const bool periodic = active_mask != 0U;
    DeviceBuffer<double> d_w_val(storage, periodic ? 3 * count : 0);
    DeviceBuffer<float> d_w_err(storage, periodic ? 3 * count : 0);
    DeviceBuffer<int32_t> d_wraps(storage, periodic ? 3 * count : 0);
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
    upload(d_wrap_summary.data(), std::span<const WrapSummary>(&init_wrap, 1), stream);
    const unsigned atom_blocks = static_cast<unsigned>((count + kBlock - 1) / kBlock);
    wrap_and_bounds_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
        d_pos_ptr, static_cast<int64_t>(count), wrap_params, d_w_val.data(), d_w_err.data(),
        d_wraps.data(), d_wrap_summary.data());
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

    // Compute exact certified periodic image limits on host (3x3 math).
    std::array<int64_t, 3> lower{};
    std::array<int64_t, 3> upper{};
    int64_t image_count = 1;
    for (int a = 0; a < 3; ++a) {
        if (!active[a]) {
            continue;
        }
        const double fmin = ordered_to_double(wrap_summary.frac_min_ord[a]);
        const double fmax = ordered_to_double(wrap_summary.frac_max_ord[a]);
        if (!std::isfinite(fmin) || !std::isfinite(fmax)) {
            return false;
        }
        Interval norm;
        for (int c = 0; c < 3; ++c) {
            norm = norm + Interval(detail::magnitude(dual[c][a]));
        }
        const Interval extent = Interval(fmax) - Interval(fmin) + Interval(options.cutoff) * norm;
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

    // Build pre-pruned active image list on host using certified box bounds.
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

    std::vector<GpuImage> active_images;
    active_images.push_back(GpuImage{{0, 0, 0}, 1, {}, {}, {}, {}});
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
                if (std::abs(x) >= 0x1p30 || std::abs(y) >= 0x1p30 || std::abs(z) >= 0x1p30) {
                    return false;
                }
                const int64_t img[3] = {x, y, z};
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
                    {},
                    {},
                    {},
                    {}};
                for (int c = 0; c < 3; ++c) {
                    if (!detail::finite(shift_pos[c]) || std::abs(shift_pos[c].lo) > kSafeLimit ||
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
                    gi.sh_mid[c] = 0.5 * (sh_lo + sh_hi);
                    gi.sh_err[c] =
                        0.5 * (sh_hi - sh_lo) + 0x1p-48 * std::abs(gi.sh_mid[c]) + 0x1p-950;
                    gi.cut_lo[c] = widen_lo(d_box_lo[c], sh_hi);
                    gi.cut_hi[c] = widen_hi(d_box_hi[c], sh_lo);
                }
                if (possible) {
                    active_images.push_back(gi);
                }
            }
        }
    }
    if (active_images.size() > 4096U) {
        return false;
    }

    const bool multi_image = active_images.size() > 1U;
    int64_t node_count = static_cast<int64_t>(count);
    DeviceBuffer<GpuImage> d_images(storage, multi_image ? active_images.size() : 0);
    DeviceBuffer<int64_t> d_halo_offsets(storage, multi_image ? count + 1 : 0);
    if (multi_image) {
        DeviceBuffer<int64_t> d_halo_counts(storage, count + 1);
        upload(d_images.data(), std::span<const GpuImage>(active_images), stream);
        check(cudaMemsetAsync(d_halo_counts.data() + count, 0, sizeof(int64_t), stream),
              "zero CUDA halo count sentinel");
        count_halo_kernel<<<atom_blocks, kBlock, 0, stream>>>(
            d_w_val.data(), d_w_err.data(), static_cast<int64_t>(count), d_images.data(),
            static_cast<int>(active_images.size()), d_halo_counts.data());
        check(cudaGetLastError(), "launch CUDA GPU halo count");
        size_t scan_bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_halo_counts.data(),
                                            d_halo_offsets.data(), static_cast<int64_t>(count + 1),
                                            stream),
              "size CUDA halo scan workspace");
        DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
        check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_halo_counts.data(),
                                            d_halo_offsets.data(), static_cast<int64_t>(count + 1),
                                            stream),
              "scan CUDA halo offsets");
        download(std::span<int64_t>(&node_count, 1), d_halo_offsets.data() + count, stream);
        finish(stream);
    }

    require_search(node_count <= options.budget.nodes,
                   "resource limit exceeded: target-image nodes");
    if (!choose_cells(options, count, static_cast<size_t>(node_count))) {
        return false;
    }

    const double origin[3] = {0.5 * (src_min[0] + src_max[0]), 0.5 * (src_min[1] + src_max[1]),
                              0.5 * (src_min[2] + src_max[2])};

    // Outputs of the build phase that stay alive for the search phase.
    DeviceBuffer<Float3> d_source_fmid(storage, periodic ? count : 0);
    DeviceBuffer<SortedFmid> d_sorted_fmid(storage, static_cast<size_t>(node_count));
    DeviceBuffer<SortedPubImg> d_sorted_pub_img(storage,
                                                periodic ? static_cast<size_t>(node_count) : 0);
    DeviceBuffer<int32_t> d_sorted_sources(storage, periodic ? count : 0);
    DeviceBuffer<int32_t> d_cell_start(storage, 0);

    BinSummary bin_summary{};
    int64_t grid_lo[3]{};
    int32_t grid_dim[3]{};
    bool fast_fp32 = false;
    float fast_reject_r2 = 0.0f;
    float fast_accept_r2 = -1.0f;

    {
        // Emit halo nodes, origin-centered FP32 coords, and exact monotonic bin coords.
        DeviceBuffer<SortedFmid> d_node_fmid(storage, static_cast<size_t>(node_count));
        DeviceBuffer<SortedPubImg> d_node_pub_img(storage,
                                                  periodic ? static_cast<size_t>(node_count) : 0);
        DeviceBuffer<int64_t> d_src_bx(storage, multi_image ? count : 0);
        DeviceBuffer<int64_t> d_src_by(storage, multi_image ? count : 0);
        DeviceBuffer<int64_t> d_src_bz(storage, multi_image ? count : 0);
        DeviceBuffer<int64_t> d_node_bx(storage, static_cast<size_t>(node_count));
        DeviceBuffer<int64_t> d_node_by(storage, static_cast<size_t>(node_count));
        DeviceBuffer<int64_t> d_node_bz(storage, static_cast<size_t>(node_count));
        DeviceBuffer<BinSummary> d_bin_summary(storage, 1);

        BinSummary init_bin{};
        const uint64_t zero_ord = double_to_ordered(0.0);
        for (int c = 0; c < 3; ++c) {
            init_bin.min_bin[c] = LLONG_MAX;
            init_bin.max_bin[c] = LLONG_MIN;
            init_bin.max_unc_ord[c] = zero_ord;
        }
        init_bin.max_err_ord = zero_ord;
        init_bin.max_mag_ord = zero_ord;
        upload(d_bin_summary.data(), std::span<const BinSummary>(&init_bin, 1), stream);

        if (multi_image) {
            emit_halo_and_bin_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                d_w_val.data(), d_w_err.data(), d_wraps.data(), d_halo_offsets.data(),
                static_cast<int64_t>(count), d_images.data(),
                static_cast<int>(active_images.size()), origin[0], origin[1], origin[2],
                options.cutoff, d_source_fmid.data(), d_node_fmid.data(), d_node_pub_img.data(),
                d_src_bx.data(), d_src_by.data(), d_src_bz.data(), d_node_bx.data(),
                d_node_by.data(), d_node_bz.data(), d_bin_summary.data());
            check(cudaGetLastError(), "launch CUDA GPU halo emit and bin");
        } else {
            bin_single_image_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
                d_pos_ptr, periodic ? d_w_val.data() : nullptr, periodic ? d_w_err.data() : nullptr,
                periodic ? d_wraps.data() : nullptr, static_cast<int64_t>(count), origin[0],
                origin[1], origin[2], options.cutoff, periodic ? d_source_fmid.data() : nullptr,
                d_node_fmid.data(), periodic ? d_node_pub_img.data() : nullptr, d_node_bx.data(),
                d_node_by.data(), d_node_bz.data(), d_bin_summary.data());
            check(cudaGetLastError(), "launch CUDA GPU single-image bin");
        }
        download(std::span<BinSummary>(&bin_summary, 1), d_bin_summary.data(), stream);
        finish(stream);

        if (bin_summary.fallback != 0) {
            return false;
        }

        uint64_t total_cells = 1;
        const uint64_t cell_limit = std::min<uint64_t>(
            kMaxDenseGridCells,
            std::max<uint64_t>(4ULL * static_cast<uint64_t>(node_count), 4'194'304ULL));
        for (int c = 0; c < 3; ++c) {
            if (bin_summary.min_bin[c] > bin_summary.max_bin[c]) {
                return false;
            }
            const int64_t span = bin_summary.max_bin[c] - bin_summary.min_bin[c] + 1;
            if (span <= 0 || span > INT32_MAX ||
                static_cast<uint64_t>(span) > cell_limit / total_cells) {
                return false;
            }
            grid_lo[c] = bin_summary.min_bin[c];
            grid_dim[c] = static_cast<int32_t>(span);
            total_cells *= static_cast<uint64_t>(span);
        }

        // Build certified FP32 screen thresholds from GPU-reduced max_err and max_mag.
        const double max_err = ordered_to_double(bin_summary.max_err_ord);
        const double max_mag = std::max(options.cutoff, ordered_to_double(bin_summary.max_mag_ord));
        const double err = 4.0 * max_err + 64.0 * 0x1p-23 * (max_mag + options.cutoff) + 0x1p-110;
        if (std::isfinite(err) && err < 0.25 * options.cutoff) {
            const double r_hi = options.cutoff + err;
            const double r_lo = options.cutoff - err;
            const double rej = r_hi * r_hi * (1.0 + 0x1p-18) + 0x1p-110;
            const double acc = std::max(0.0, r_lo * r_lo * (1.0 - 0x1p-18) - 0x1p-110);
            if (std::isfinite(rej) && std::isfinite(acc) && rej <= 1e35) {
                const float f_rej =
                    std::nextafter(static_cast<float>(rej), std::numeric_limits<float>::infinity());
                const float f_acc = std::nextafter(static_cast<float>(acc),
                                                   -std::numeric_limits<float>::infinity());
                if (std::isfinite(f_rej) && std::isfinite(f_acc)) {
                    fast_reject_r2 = f_rej;
                    fast_accept_r2 = f_acc;
                    fast_fp32 = true;
                }
            }
        }

        // Build dense 3D cell grid (count -> ExclusiveSum -> scatter contiguous nodes).
        DeviceBuffer<int32_t> d_cell_start_built(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_cell_counts(storage, total_cells + 1);
        DeviceBuffer<int32_t> d_cell_cursor(storage, total_cells + 1);

        check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t), stream),
              "clear CUDA dense cell counts");
        const unsigned node_blocks =
            static_cast<unsigned>((static_cast<size_t>(node_count) + kBlock - 1) / kBlock);
        count_cells_kernel<<<node_blocks, kBlock, 0, stream>>>(
            d_node_bx.data(), d_node_by.data(), d_node_bz.data(), node_count, grid_lo[0],
            grid_lo[1], grid_lo[2], grid_dim[1], grid_dim[2], d_cell_counts.data());
        check(cudaGetLastError(), "count CUDA dense grid cells");

        size_t cell_scan_bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, cell_scan_bytes, d_cell_counts.data(),
                                            d_cell_start_built.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "size CUDA cell scan workspace");
        DeviceBuffer<std::byte> cell_scan_ws(storage, cell_scan_bytes);
        check(cub::DeviceScan::ExclusiveSum(cell_scan_ws.data(), cell_scan_bytes,
                                            d_cell_counts.data(), d_cell_start_built.data(),
                                            static_cast<int64_t>(total_cells + 1), stream),
              "scan CUDA cell offsets");
        check(cudaMemcpyAsync(d_cell_cursor.data(), d_cell_start_built.data(),
                              (total_cells + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                              stream),
              "copy CUDA cell scatter cursors");
        scatter_nodes_kernel<<<node_blocks, kBlock, 0, stream>>>(
            d_node_bx.data(), d_node_by.data(), d_node_bz.data(), d_node_fmid.data(),
            periodic ? d_node_pub_img.data() : nullptr, node_count, grid_lo[0], grid_lo[1],
            grid_lo[2], grid_dim[1], grid_dim[2], d_cell_cursor.data(), d_sorted_fmid.data(),
            periodic ? d_sorted_pub_img.data() : nullptr);
        check(cudaGetLastError(), "scatter CUDA dense grid nodes");

        if (periodic) {
            const int64_t* sbx = multi_image ? d_src_bx.data() : d_node_bx.data();
            const int64_t* sby = multi_image ? d_src_by.data() : d_node_by.data();
            const int64_t* sbz = multi_image ? d_src_bz.data() : d_node_bz.data();
            check(cudaMemsetAsync(d_cell_counts.data(), 0, (total_cells + 1) * sizeof(int32_t),
                                  stream),
                  "clear CUDA source cell counts");
            count_cells_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                sbx, sby, sbz, static_cast<int64_t>(count), grid_lo[0], grid_lo[1], grid_lo[2],
                grid_dim[1], grid_dim[2], d_cell_counts.data());
            check(cudaGetLastError(), "count CUDA source cells");
            check(cub::DeviceScan::ExclusiveSum(cell_scan_ws.data(), cell_scan_bytes,
                                                d_cell_counts.data(), d_cell_cursor.data(),
                                                static_cast<int64_t>(total_cells + 1), stream),
                  "scan CUDA source cell offsets");
            scatter_sources_kernel<<<atom_blocks, kBlock, 0, stream>>>(
                sbx, sby, sbz, static_cast<int64_t>(count), grid_lo[0], grid_lo[1], grid_lo[2],
                grid_dim[1], grid_dim[2], d_cell_cursor.data(), d_sorted_sources.data());
            check(cudaGetLastError(), "scatter CUDA sorted sources");
        }
        d_cell_start.swap(d_cell_start_built);
    }

    // Commit image/source/target_nodes diagnostics only now that GPU path owns execution.
    sink.diagnostics().images += static_cast<uint64_t>(image_count);
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(node_count));
    sink.diagnostics().cell_list_sources += count;

    DenseSearchParams sp{};
    std::copy(cell.begin(), cell.end(), sp.cell);
    sp.cutoff = options.cutoff;
    for (int c = 0; c < 3; ++c) {
        sp.unc[c] = ordered_to_double(bin_summary.max_unc_ord[c]);
        sp.grid_lo[c] = grid_lo[c];
        sp.grid_dim[c] = grid_dim[c];
    }
    sp.structure_offset = offset;
    sp.fast_reject_r2 = fast_reject_r2;
    sp.fast_accept_r2 = fast_accept_r2;
    sp.fast_fp32 = fast_fp32;
    sp.periodic = periodic;
    sp.half_list = options.half_list;
    sp.include_self = options.include_self;
    sp.need_vectors = options.vectors;
    sp.need_distances = options.distances;

    // Batched direct SoA output with automatic halving on dense-cluster overflow.
    const uint64_t init_budget = static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
    constexpr uint64_t kMaxBatchEdges = 1ULL << 24; // 16M edges (~448 MB scratch)
    const uint64_t desired_cap =
        std::max<uint64_t>(uint64_t{1} << 19, std::min<uint64_t>(count * 4ULL, kMaxBatchEdges));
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
    while (first < count) {
        const size_t n = std::min(batch_size, count - first);
        const uint64_t remaining_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
              "clear CUDA dense search status");
        check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
              "clear CUDA shift error status");
        const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);

        auto launch = [&](auto half_tag, auto per_tag) {
            constexpr bool H = decltype(half_tag)::value;
            constexpr bool P = decltype(per_tag)::value;
            search_dense_grid_kernel<T, H, P><<<blocks, kBlock, 0, stream>>>(
                d_pos_ptr, P ? d_w_val.data() : nullptr, P ? d_w_err.data() : nullptr,
                P ? d_wraps.data() : nullptr, P ? d_source_fmid.data() : nullptr,
                P ? d_sorted_sources.data() : nullptr, d_sorted_fmid.data(),
                P ? d_sorted_pub_img.data() : nullptr, d_cell_start.data(),
                static_cast<int64_t>(first), static_cast<int64_t>(n), sp, d_out_source.data(),
                d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                d_bad_shift.data());
        };
        if (options.half_list) {
            if (periodic) {
                launch(std::true_type{}, std::true_type{});
            } else {
                launch(std::true_type{}, std::false_type{});
            }
        } else {
            if (periodic) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        }
        check(cudaGetLastError(), "launch CUDA GPU dense grid search");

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
                batch_size = std::max<size_t>(1, n / 2);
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
            check(cudaGetLastError(), "launch CUDA GPU exact refinement");
            download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (n > 1) {
                    batch_size = std::max<size_t>(1, n / 2);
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
        if (!reserved_estimate && first + n < count && status_host[2] > 0) {
            const uint64_t projected =
                sink.current_edges() +
                std::min<uint64_t>(
                    remaining_budget,
                    static_cast<uint64_t>(static_cast<double>(status_host[2]) *
                                          (static_cast<double>(count) / static_cast<double>(n)) *
                                          1.1));
            sink.reserve_hint(projected, options.vectors, options.distances);
            reserved_estimate = true;
        }
        sink.receive(static_cast<int64_t>(status_host[2]), d_out_source.data(), d_out_target.data(),
                     d_out_shifts.data(), options.vectors ? d_out_vectors.data() : nullptr,
                     options.distances ? d_out_distances.data() : nullptr, storage, stream);
        first += n;
    }
    return true;
}

} // namespace gpu_native
