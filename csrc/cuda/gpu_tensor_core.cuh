#pragma once

// GPU-native 2x2x4 brick-tiled cell-list Tensor Core search (2-term FP16
// Ozaki/Dekker splitting across 12 K-columns of WMMA m16n16k16 -> FP32
// accumulator, backed by proven bounds, directed-rounding FP64 filter(), and
// exact GPU integer refinement). Supports both FP32 and FP64 modes across 0P
// nonperiodic and 1P/2P/3P general triclinic periodic cells.
// Included inside namespace gpu_native in csrc/cuda/gpu_native.cuh.

constexpr int kTcCellThreads = 128;
constexpr int kTcCellWarps = kTcCellThreads / 32;

struct TcBrickTile {
    int32_t bx;
    int32_t by;
    int32_t bz;
    int32_t src_begin;
    int32_t src_len;
};

__device__ __forceinline__ int32_t tc_source_brick_id(const SortedFmid& sf, const GridGeom& g,
                                                      int32_t bdim_y, int32_t bdim_z) {
    int32_t cx = __float2int_rd(__fmul_rn(sf.x, g.inv_bin_f)) - g.grid_lo[0];
    int32_t cy = __float2int_rd(__fmul_rn(sf.y, g.inv_bin_f)) - g.grid_lo[1];
    int32_t cz = __float2int_rd(__fmul_rn(sf.z, g.inv_bin_f)) - g.grid_lo[2];
    cx = min(g.grid_dim[0] - 1, max(0, cx));
    cy = min(g.grid_dim[1] - 1, max(0, cy));
    cz = min(g.grid_dim[2] - 1, max(0, cz));
    return ((cx >> 1) * bdim_y + (cy >> 1)) * bdim_z + (cz >> 2);
}

template <bool Periodic>
__global__ void count_tc_source_bricks_kernel(const SortedFmid* __restrict__ sorted_fmid,
                                              const int32_t* __restrict__ zero_ords, int64_t count,
                                              GridGeom g, int32_t bdim_y, int32_t bdim_z,
                                              int32_t* __restrict__ brick_counts) {
    for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < count;
         k += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t ord = Periodic ? zero_ords[k] : static_cast<int32_t>(k);
        const int32_t bid = tc_source_brick_id(sorted_fmid[ord], g, bdim_y, bdim_z);
        atomicAdd(&brick_counts[bid], 1);
    }
}

template <bool Periodic>
__global__ void scatter_tc_source_bricks_kernel(const SortedFmid* __restrict__ sorted_fmid,
                                                const int32_t* __restrict__ zero_ords,
                                                int64_t count, GridGeom g, int32_t bdim_y,
                                                int32_t bdim_z, int32_t* __restrict__ brick_cursor,
                                                int32_t* __restrict__ brick_src_ords) {
    for (int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < count;
         k += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t ord = Periodic ? zero_ords[k] : static_cast<int32_t>(k);
        const int32_t bid = tc_source_brick_id(sorted_fmid[ord], g, bdim_y, bdim_z);
        const int32_t pos = atomicAdd(&brick_cursor[bid], 1);
        brick_src_ords[pos] = ord;
    }
}

__global__ void count_tc_brick_tiles_kernel(const int32_t* __restrict__ brick_start,
                                            int64_t total_bricks,
                                            int32_t* __restrict__ tile_counts) {
    for (int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         bid < total_bricks; bid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t n = brick_start[bid + 1] - brick_start[bid];
        tile_counts[bid] = (n + 15) >> 4;
    }
}

__global__ void emit_tc_brick_tiles_kernel(const int32_t* __restrict__ brick_start,
                                           const int32_t* __restrict__ tile_offsets,
                                           int64_t total_bricks, int32_t bdim_y, int32_t bdim_z,
                                           TcBrickTile* __restrict__ tiles_out) {
    const int64_t yz = static_cast<int64_t>(bdim_y) * static_cast<int64_t>(bdim_z);
    for (int64_t bid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         bid < total_bricks; bid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t src_begin = brick_start[bid];
        const int32_t n = brick_start[bid + 1] - src_begin;
        if (n <= 0) {
            continue;
        }
        const int32_t bx = static_cast<int32_t>(bid / yz);
        const int64_t rem = bid % yz;
        const int32_t by = static_cast<int32_t>(rem / bdim_z);
        const int32_t bz = static_cast<int32_t>(rem % bdim_z);
        const int32_t out_base = tile_offsets[bid];
        const int32_t n_tiles = (n + 15) >> 4;
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t off = t << 4;
            tiles_out[out_base + t] = TcBrickTile{bx, by, bz, src_begin + off, min(16, n - off)};
        }
    }
}

inline bool build_tc_brick_screen_params(double max_err, double cutoff, float inv_bin_f,
                                         float& out_bin_w_f, float& out_inv_scale_f,
                                         float& out_tc_rej_r2, float& out_tc_acc_r2) {
    if (!std::isfinite(max_err) || !std::isfinite(cutoff) || cutoff <= 0.0 ||
        !std::isfinite(inv_bin_f) || inv_bin_f <= 0.0f) {
        return false;
    }
    const double bin_w = 1.0 / static_cast<double>(inv_bin_f);
    if (!std::isfinite(bin_w) || bin_w <= 0.0) {
        return false;
    }
    out_bin_w_f = static_cast<float>(bin_w);
    if (!std::isfinite(out_bin_w_f) || out_bin_w_f <= 0.0f) {
        return false;
    }
    const int exponent = std::ilogb(bin_w) + 1;
    if (exponent < -100 || exponent > 100) {
        return false;
    }
    const double inv_scale = std::ldexp(1.0, -exponent);
    const float inv_scale_f = static_cast<float>(inv_scale);
    const double scaled_r = cutoff * inv_scale;
    if (!std::isfinite(inv_scale) || inv_scale <= 0.0 ||
        static_cast<double>(inv_scale_f) != inv_scale || !std::isfinite(scaled_r) ||
        scaled_r < 0x1p-20 || scaled_r > 4.0) {
        return false;
    }
    out_inv_scale_f = inv_scale_f;

    // Proven bounds for 2-term FP16 split u = h0 + h1 when |u_c| <= 4.0f:
    // - pre-split coordinate error: inv_scale * max_err + 4 * 2^-24
    // - 2-term FP16 split residual on |u_c| <= 4.0f: <= 2^-21
    // - 12-term WMMA FP32 inner-product + norm2/d2 evaluation error on |q_c| <= 4.01:
    //   <= 8192 * 2^-23 = 2^-10 (includes >4x safety margin over RZ MMA rounding).
    const double coord_err = inv_scale * max_err + 4.0 * 0x1p-24 + 0x1p-115;
    const double split_err = 0x1p-21;
    const double delta_q = 3.5 * (coord_err + split_err);
    if (!std::isfinite(delta_q) || delta_q >= 0.5 * scaled_r) {
        return false;
    }
    constexpr double kD2Err = 8192.0 * 0x1p-23;
    const double r_hi = scaled_r + delta_q;
    const double rej_d = r_hi * r_hi * (1.0 + 0x1p-20) + kD2Err;
    if (!std::isfinite(rej_d) || rej_d > 1.0e35) {
        return false;
    }
    out_tc_rej_r2 =
        std::nextafter(static_cast<float>(rej_d), std::numeric_limits<float>::infinity());
    if (!std::isfinite(out_tc_rej_r2)) {
        return false;
    }
    out_tc_acc_r2 = -1.0f;
    if (scaled_r > delta_q) {
        const double r_lo = scaled_r - delta_q;
        const double acc_d = r_lo * r_lo * (1.0 - 0x1p-20) - kD2Err;
        if (std::isfinite(acc_d) && acc_d > 0.0) {
            out_tc_acc_r2 =
                std::nextafter(static_cast<float>(acc_d), -std::numeric_limits<float>::infinity());
        }
    }
    return true;
}

template <class T, bool Periodic, bool HalfList>
__global__ void tensor_core_brick_cell_kernel(
    const T* __restrict__ positions, const SortedFmid* __restrict__ sorted_fmid,
    const SortedPubImg* __restrict__ sorted_pub_img, const int32_t* __restrict__ cell_start,
    const int32_t* __restrict__ brick_src_ords, const TcBrickTile* __restrict__ brick_tiles,
    int64_t first_tile, int64_t batch_tiles, float bin_w_f, float inv_scale_f, float tc_rej_r2,
    float tc_acc_r2, DenseSearchParams params, int64_t* __restrict__ out_source,
    int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors,
    T* __restrict__ out_distances, int64_t out_cap, AmbiguousPair* __restrict__ ambig_out,
    int64_t ambig_cap, unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t local_tile = static_cast<int64_t>(blockIdx.x) * kTcCellWarps + warp;

    __shared__ alignas(16) __half a_sh[kTcCellWarps][256];
    __shared__ alignas(16) __half b_sh[kTcCellWarps][256];
    __shared__ alignas(16) float c_sh[kTcCellWarps][256];
    __shared__ float s_n2_sh[kTcCellWarps][16];
    __shared__ float t_n2_sh[kTcCellWarps][16];
    __shared__ int32_t s_atom_sh[kTcCellWarps][16];
    __shared__ int32_t t_atom_sh[kTcCellWarps][16];
    __shared__ int32_t t_ord_sh[kTcCellWarps][16];
    __shared__ int32_t s_wrap_sh[kTcCellWarps][16][3];
    __shared__ int32_t p_begin_sh[kTcCellWarps][32];
    __shared__ int32_t p_cum_sh[kTcCellWarps][32];
    __shared__ uint8_t s_ok_sh[kTcCellWarps][16];
    __shared__ uint8_t t_ok_sh[kTcCellWarps][16];

    int64_t visited = 0;
    if (local_tile < batch_tiles) {
        const TcBrickTile tile = brick_tiles[first_tile + local_tile];
        const float b_orig_f[3] = {
            static_cast<float>(2 * tile.bx + params.grid_lo[0] + 1) * bin_w_f,
            static_cast<float>(2 * tile.by + params.grid_lo[1] + 1) * bin_w_f,
            static_cast<float>(4 * tile.bz + params.grid_lo[2] + 2) * bin_w_f,
        };

        const __half zero_h = __float2half(0.0f);
        for (int idx = lane; idx < 256; idx += 32) {
            a_sh[warp][idx] = zero_h;
        }
        __syncwarp();

        int32_t qlo[3] = {INT32_MAX, INT32_MAX, INT32_MAX};
        int32_t qhi[3] = {INT32_MIN, INT32_MIN, INT32_MIN};

        if (lane < 16) {
            if (lane < tile.src_len) {
                const int32_t ord_s = brick_src_ords[tile.src_begin + lane];
                const SortedFmid sf = sorted_fmid[ord_s];
                s_atom_sh[warp][lane] = sf.atom;
                if constexpr (Periodic) {
                    const SortedPubImg spi = sorted_pub_img[ord_s];
                    s_wrap_sh[warp][lane][0] = -spi.x;
                    s_wrap_sh[warp][lane][1] = -spi.y;
                    s_wrap_sh[warp][lane][2] = -spi.z;
                }

                const float sm[3] = {sf.x, sf.y, sf.z};
                int32_t slo[3];
                int32_t shi[3];
                bool src_has_cells = true;
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float rlo = __fsub_rd(sm[c], params.r_pad_f);
                    const float rhi = __fadd_ru(sm[c], params.r_pad_f);
                    const int32_t raw_lo =
                        __float2int_rd(__fmul_rn(rlo, params.inv_bin_f)) - params.grid_lo[c];
                    const int32_t raw_hi =
                        __float2int_rd(__fmul_rn(rhi, params.inv_bin_f)) - params.grid_lo[c];
                    if (raw_hi < 0 || raw_lo >= params.grid_dim[c]) {
                        src_has_cells = false;
                    }
                    slo[c] = max(0, raw_lo);
                    shi[c] = min(params.grid_dim[c] - 1, raw_hi);
                }
                if (src_has_cells) {
                    qlo[0] = slo[0];
                    qlo[1] = slo[1];
                    qlo[2] = slo[2];
                    qhi[0] = shi[0];
                    qhi[1] = shi[1];
                    qhi[2] = shi[2];
                }

                bool ok = true;
                float norm2 = 0.0f;
                __half h0[3];
                __half h1[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float u = (sm[c] - b_orig_f[c]) * inv_scale_f;
                    if (!isfinite(u) || fabsf(u) > 4.0f) {
                        ok = false;
                        break;
                    }
                    h0[c] = __float2half(u);
                    const float q0 = __half2float(h0[c]);
                    h1[c] = __float2half(u - q0);
                    const float q = q0 + __half2float(h1[c]);
                    norm2 += q * q;
                }
                if (ok && isfinite(norm2)) {
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        a_sh[warp][lane * 16 + c] = h0[c];
                        a_sh[warp][lane * 16 + 3 + c] = h0[c];
                        a_sh[warp][lane * 16 + 6 + c] = h1[c];
                        a_sh[warp][lane * 16 + 9 + c] = h1[c];
                    }
                    s_n2_sh[warp][lane] = norm2;
                    s_ok_sh[warp][lane] = 1U;
                } else {
                    s_n2_sh[warp][lane] = 0.0f;
                    s_ok_sh[warp][lane] = 0U;
                }
            } else {
                s_atom_sh[warp][lane] = -1;
                s_n2_sh[warp][lane] = 0.0f;
                s_ok_sh[warp][lane] = 0U;
            }
        }
        __syncwarp();

#pragma unroll
        for (int c = 0; c < 3; ++c) {
            for (int off = 16; off > 0; off >>= 1) {
                qlo[c] = min(qlo[c], __shfl_xor_sync(0xffffffffu, qlo[c], off));
                qhi[c] = max(qhi[c], __shfl_xor_sync(0xffffffffu, qhi[c], off));
            }
        }

        const bool has_query = (qlo[0] <= qhi[0]) && (qlo[1] <= qhi[1]) && (qlo[2] <= qhi[2]);
        if (has_query) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            using namespace nvcuda;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
            wmma::load_matrix_sync(frag_a, &a_sh[warp][0], 16);
#endif
            const int32_t dy = params.grid_dim[1];
            const int32_t dz = params.grid_dim[2];
            const int nx = qhi[0] - qlo[0] + 1;
            const int ny = qhi[1] - qlo[1] + 1;
            const int n_xy = nx * ny;
            bool warp_aborted = false;

            for (int p_base = 0; p_base < n_xy && !warp_aborted; p_base += 32) {
                const int batch_p = min(32, n_xy - p_base);
                int32_t pb = 0;
                int32_t len = 0;
                if (lane < batch_p) {
                    const int p_idx = p_base + lane;
                    const int32_t x = qlo[0] + p_idx / ny;
                    const int32_t y = qlo[1] + p_idx % ny;
                    const int32_t row = (x * dy + y) * dz;
                    pb = cell_start[row + qlo[2]];
                    len = cell_start[row + qhi[2] + 1] - pb;
                }
                int32_t cum = len;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int32_t n_up = __shfl_up_sync(0xffffffffu, cum, d);
                    if (lane >= d) {
                        cum += n_up;
                    }
                }
                p_begin_sh[warp][lane] = pb;
                p_cum_sh[warp][lane] = cum;
                __syncwarp();

                const int total_targets = p_cum_sh[warp][batch_p - 1];
                for (int t_off = 0; t_off < total_targets && !warp_aborted; t_off += 16) {
                    const int t_len = min(16, total_targets - t_off);
                    for (int idx = lane; idx < 256; idx += 32) {
                        b_sh[warp][idx] = zero_h;
                    }
                    __syncwarp();

                    if (lane < 16) {
                        if (lane < t_len) {
                            const int target_rank = t_off + lane;
                            int lo_p = 0;
                            int hi_p = batch_p - 1;
                            while (lo_p < hi_p) {
                                const int mid_p = (lo_p + hi_p) >> 1;
                                if (p_cum_sh[warp][mid_p] <= target_rank) {
                                    lo_p = mid_p + 1;
                                } else {
                                    hi_p = mid_p;
                                }
                            }
                            const int32_t prev_cum = (lo_p == 0) ? 0 : p_cum_sh[warp][lo_p - 1];
                            const int32_t target_ord =
                                p_begin_sh[warp][lo_p] + (target_rank - prev_cum);
                            const SortedFmid tm = sorted_fmid[target_ord];
                            t_atom_sh[warp][lane] = tm.atom;
                            t_ord_sh[warp][lane] = target_ord;

                            const float tf[3] = {tm.x, tm.y, tm.z};
                            bool ok = true;
                            float norm2 = 0.0f;
                            __half th0[3];
                            __half th1[3];
#pragma unroll
                            for (int c = 0; c < 3; ++c) {
                                const float u = (tf[c] - b_orig_f[c]) * inv_scale_f;
                                if (!isfinite(u) || fabsf(u) > 4.0f) {
                                    ok = false;
                                    break;
                                }
                                th0[c] = __float2half(u);
                                const float q0 = __half2float(th0[c]);
                                th1[c] = __float2half(u - q0);
                                const float q = q0 + __half2float(th1[c]);
                                norm2 += q * q;
                            }
                            if (ok && isfinite(norm2)) {
#pragma unroll
                                for (int c = 0; c < 3; ++c) {
                                    b_sh[warp][lane * 16 + c] = th0[c];
                                    b_sh[warp][lane * 16 + 3 + c] = th1[c];
                                    b_sh[warp][lane * 16 + 6 + c] = th0[c];
                                    b_sh[warp][lane * 16 + 9 + c] = th1[c];
                                }
                                t_n2_sh[warp][lane] = norm2;
                                t_ok_sh[warp][lane] = 1U;
                            } else {
                                t_n2_sh[warp][lane] = 0.0f;
                                t_ok_sh[warp][lane] = 0U;
                            }
                        } else {
                            t_atom_sh[warp][lane] = -1;
                            t_ord_sh[warp][lane] = -1;
                            t_n2_sh[warp][lane] = 0.0f;
                            t_ok_sh[warp][lane] = 0U;
                        }
                    }
                    __syncwarp();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    wmma::fill_fragment(frag_c, 0.0f);
                    wmma::load_matrix_sync(frag_b, &b_sh[warp][0], 16);
                    wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
                    wmma::store_matrix_sync(&c_sh[warp][0], frag_c, 16, wmma::mem_row_major);
                    __syncwarp();
#endif

                    bool lane_aborted = false;
                    for (int idx = lane; idx < 256; idx += 32) {
                        const int i = idx >> 4;
                        const int j = idx & 15;
                        if (i >= tile.src_len || j >= t_len) {
                            continue;
                        }
                        const int32_t s = s_atom_sh[warp][i];
                        const int32_t t = t_atom_sh[warp][j];
                        if (t < s) {
                            continue;
                        }

                        int64_t shift[3] = {0, 0, 0};
                        bool shift_loaded = !Periodic;
                        bool zero_self = false;
                        if (t == s) {
                            if constexpr (Periodic) {
                                const SortedPubImg pi = sorted_pub_img[t_ord_sh[warp][j]];
                                shift[0] = static_cast<int64_t>(pi.x) + s_wrap_sh[warp][i][0];
                                shift[1] = static_cast<int64_t>(pi.y) + s_wrap_sh[warp][i][1];
                                shift[2] = static_cast<int64_t>(pi.z) + s_wrap_sh[warp][i][2];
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
                            } else {
                                if (!params.include_self) {
                                    continue;
                                }
                                zero_self = true;
                            }
                        }

                        if (zero_self) {
                            ++visited;
                            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                const T zd[3] = {T{0}, T{0}, T{0}};
                                write_soa_edge_vals<T>(params, s, s, shift, zd, T{0}, pos,
                                                       out_source, out_target,
                                                       Periodic ? out_shifts : nullptr, out_vectors,
                                                       out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                lane_aborted = true;
                            }
                            continue;
                        }

                        visited += HalfList ? 1 : 2;
                        bool defer_ambig = true;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        if (s_ok_sh[warp][i] && t_ok_sh[warp][j]) {
                            const float d2 =
                                (s_n2_sh[warp][i] + t_n2_sh[warp][j]) - 2.0f * c_sh[warp][idx];
                            if (d2 > tc_rej_r2) {
                                continue;
                            }
                            if (d2 < tc_acc_r2) {
                                defer_ambig = false;
                            }
                        }
#endif
                        if constexpr (Periodic) {
                            if (!shift_loaded) {
                                const SortedPubImg pi = sorted_pub_img[t_ord_sh[warp][j]];
                                shift[0] = static_cast<int64_t>(pi.x) + s_wrap_sh[warp][i][0];
                                shift[1] = static_cast<int64_t>(pi.y) + s_wrap_sh[warp][i][1];
                                shift[2] = static_cast<int64_t>(pi.z) + s_wrap_sh[warp][i][2];
                                shift_loaded = true;
                            }
                        }
                        T d_out[3] = {T{0}, T{0}, T{0}};
                        T dist_out = T{0};
                        if (!defer_ambig && (params.need_vectors || params.need_distances)) {
                            const int64_t s64 = static_cast<int64_t>(s);
                            const int64_t t64 = static_cast<int64_t>(t);
                            const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1],
                                               positions[3 * s64 + 2]};
                            const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                               positions[3 * t64 + 2]};
                            const bool zshift =
                                !Periodic || ((shift[0] | shift[1] | shift[2]) == 0);
                            if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, shift, zshift,
                                                              d_out, dist_out,
                                                              params.need_distances)) {
                                defer_ambig = true;
                            }
                        }
                        if (!defer_ambig) {
                            if constexpr (HalfList) {
                                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                                if (pos < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_edge_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target,
                                                           Periodic ? out_shifts : nullptr,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    lane_aborted = true;
                                }
                            } else {
                                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                    write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out,
                                                           pos, out_source, out_target,
                                                           Periodic ? out_shifts : nullptr,
                                                           out_vectors, out_distances, bad_shift);
                                } else {
                                    atomicExch(&status[3], 1ULL);
                                    lane_aborted = true;
                                }
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                            if (pos < static_cast<unsigned long long>(ambig_cap)) {
                                ambig_out[pos] = AmbiguousPair{
                                    s, t, {shift[0], shift[1], shift[2]}, HalfList ? 0U : 1U};
                            } else {
                                atomicExch(&status[3], 1ULL);
                                lane_aborted = true;
                            }
                        }
                    }
                    warp_aborted = __any_sync(0xffffffffu, lane_aborted) != 0;
                    __syncwarp();
                }
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kTcCellThreads>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

template <Coordinate T, bool Periodic, class Sink>
bool try_run_tc_brick_cell_list(const T* d_pos_ptr, const SortedFmid* d_sorted_fmid,
                                const SortedPubImg* d_sorted_pub_img, const int32_t* d_zero_ords,
                                const int32_t* d_cell_start, size_t count, int64_t node_count,
                                int64_t image_count, int64_t max_shift_est, double max_err,
                                float r_pad_f, const GridGeom& g, const std::array<double, 9>& cell,
                                int64_t offset, const SearchOptions& options, bool single_batch,
                                DeviceStorage& storage, cudaStream_t stream,
                                GpuStep3Timer& step3_timer, Sink& sink, bool& gpu_sorted) {
    float bin_w_f = 0.0f;
    float inv_scale_f = 0.0f;
    float tc_rej_r2 = 0.0f;
    float tc_acc_r2 = -1.0f;
    if (!build_tc_brick_screen_params(max_err, options.cutoff, g.inv_bin_f, bin_w_f, inv_scale_f,
                                      tc_rej_r2, tc_acc_r2)) {
        return false;
    }

    const int32_t bdim_x = (g.grid_dim[0] + 1) >> 1;
    const int32_t bdim_y = (g.grid_dim[1] + 1) >> 1;
    const int32_t bdim_z = (g.grid_dim[2] + 3) >> 2;
    if (bdim_x <= 0 || bdim_y <= 0 || bdim_z <= 0) {
        return false;
    }
    const uint64_t total_bricks = static_cast<uint64_t>(bdim_x) * static_cast<uint64_t>(bdim_y) *
                                  static_cast<uint64_t>(bdim_z);
    if (total_bricks == 0 || total_bricks >= static_cast<uint64_t>(INT32_MAX)) {
        return false;
    }

    const unsigned atom_blocks = static_cast<unsigned>((count + kBlock - 1) / kBlock);
    const unsigned brick_blocks =
        static_cast<unsigned>((total_bricks + kBlock - 1) / static_cast<uint64_t>(kBlock));

    DeviceBuffer<int32_t> d_brick_start(storage, total_bricks + 1);
    DeviceBuffer<int32_t> d_brick_src_ords(storage, count);
    DeviceBuffer<TcBrickTile> d_brick_tiles(storage, 0);
    int32_t num_tiles = 0;
    {
        DeviceBuffer<int32_t> d_brick_counts(storage, total_bricks + 1);
        DeviceBuffer<int32_t> d_brick_cursor(storage, total_bricks + 1);
        check(
            cudaMemsetAsync(d_brick_counts.data(), 0, (total_bricks + 1) * sizeof(int32_t), stream),
            "clear CUDA TC brick counts");
        count_tc_source_bricks_kernel<Periodic><<<atom_blocks, kBlock, 0, stream>>>(
            d_sorted_fmid, d_zero_ords, static_cast<int64_t>(count), g, bdim_y, bdim_z,
            d_brick_counts.data());
        check(cudaGetLastError(), "launch CUDA TC brick count");

        size_t scan_bytes = 0;
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_brick_counts.data(),
                                            d_brick_start.data(),
                                            static_cast<int64_t>(total_bricks + 1), stream),
              "size CUDA TC brick scan workspace");
        DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
        check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_brick_counts.data(),
                                            d_brick_start.data(),
                                            static_cast<int64_t>(total_bricks + 1), stream),
              "scan CUDA TC brick offsets");
        check(cudaMemcpyAsync(d_brick_cursor.data(), d_brick_start.data(),
                              (total_bricks + 1) * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                              stream),
              "copy CUDA TC brick cursors");
        scatter_tc_source_bricks_kernel<Periodic><<<atom_blocks, kBlock, 0, stream>>>(
            d_sorted_fmid, d_zero_ords, static_cast<int64_t>(count), g, bdim_y, bdim_z,
            d_brick_cursor.data(), d_brick_src_ords.data());
        check(cudaGetLastError(), "launch CUDA TC brick scatter");

        // Reuse d_brick_counts and d_brick_cursor for tile_counts and tile_offsets.
        check(cudaMemsetAsync(d_brick_counts.data() + total_bricks, 0, sizeof(int32_t), stream),
              "clear CUDA TC tile sentinel");
        count_tc_brick_tiles_kernel<<<brick_blocks, kBlock, 0, stream>>>(
            d_brick_start.data(), static_cast<int64_t>(total_bricks), d_brick_counts.data());
        check(cudaGetLastError(), "launch CUDA TC tile count");
        check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, d_brick_counts.data(),
                                            d_brick_cursor.data(),
                                            static_cast<int64_t>(total_bricks + 1), stream),
              "scan CUDA TC tile offsets");
        download(std::span<int32_t>(&num_tiles, 1), d_brick_cursor.data() + total_bricks, stream);
        finish(stream);
        if (num_tiles < 0) {
            return false;
        }
        if (num_tiles > 0) {
            DeviceBuffer<TcBrickTile> built_tiles(storage, static_cast<size_t>(num_tiles));
            emit_tc_brick_tiles_kernel<<<brick_blocks, kBlock, 0, stream>>>(
                d_brick_start.data(), d_brick_cursor.data(), static_cast<int64_t>(total_bricks),
                bdim_y, bdim_z, built_tiles.data());
            check(cudaGetLastError(), "launch CUDA TC tile emit");
            d_brick_tiles.swap(built_tiles);
        }
    }

    sink.diagnostics().images += static_cast<uint64_t>(image_count);
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(node_count));
    sink.diagnostics().cell_list_sources += count;
    sink.diagnostics().tensor_core_sources += count;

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
    sp.periodic = Periodic;
    sp.half_list = options.half_list;
    sp.include_self = options.include_self;
    sp.need_vectors = options.vectors;
    sp.need_distances = options.distances;

    const uint64_t init_budget = static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
    constexpr uint64_t kMaxBatchEdges = 1ULL << 24;
    const uint64_t desired_cap = std::max<uint64_t>(
        uint64_t{1} << (Periodic ? 22 : 19),
        std::min<uint64_t>(static_cast<uint64_t>(node_count) * (Periodic ? 4ULL : 6ULL),
                           kMaxBatchEdges));
    const int64_t out_cap = static_cast<int64_t>(std::min<uint64_t>(
        std::max<uint64_t>(init_budget, 1ULL), std::min(desired_cap, kMaxBatchEdges)));
    int64_t ambig_cap = std::min<int64_t>(std::max<int64_t>(out_cap, 1 << 16), 1 << 19);

    DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int32_t> d_out_shifts(storage, Periodic ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_vectors(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_distances(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
    DeviceBuffer<unsigned long long> d_status(storage, 6);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    if (num_tiles == 0) {
        step3_timer.end_before_d2h(stream);
        if constexpr (Sink::kIsDeviceSink) {
            finish(stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns);
        } else {
            step3_timer.commit(sink.diagnostics().gpu_search_ns, true);
        }
        gpu_sorted = true;
        return true;
    }

    size_t tile_batch = std::min<size_t>(static_cast<size_t>(num_tiles), 524'288U);
    size_t first_tile = 0;
    bool reserved_estimate = false;
    while (first_tile < static_cast<size_t>(num_tiles)) {
        step3_timer.begin(stream);
        const size_t n_tiles = std::min(tile_batch, static_cast<size_t>(num_tiles) - first_tile);
        const uint64_t remaining_budget =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
              "clear CUDA TC brick search status");
        check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
              "clear CUDA shift status");
        const unsigned blocks = static_cast<unsigned>((n_tiles + kTcCellWarps - 1) / kTcCellWarps);
        if (options.half_list) {
            tensor_core_brick_cell_kernel<T, Periodic, true><<<blocks, kTcCellThreads, 0, stream>>>(
                d_pos_ptr, d_sorted_fmid, d_sorted_pub_img, d_cell_start, d_brick_src_ords.data(),
                d_brick_tiles.data(), static_cast<int64_t>(first_tile),
                static_cast<int64_t>(n_tiles), bin_w_f, inv_scale_f, tc_rej_r2, tc_acc_r2, sp,
                d_out_source.data(), d_out_target.data(), Periodic ? d_out_shifts.data() : nullptr,
                d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap,
                d_status.data(), d_bad_shift.data());
        } else {
            tensor_core_brick_cell_kernel<T, Periodic, false>
                <<<blocks, kTcCellThreads, 0, stream>>>(
                    d_pos_ptr, d_sorted_fmid, d_sorted_pub_img, d_cell_start,
                    d_brick_src_ords.data(), d_brick_tiles.data(), static_cast<int64_t>(first_tile),
                    static_cast<int64_t>(n_tiles), bin_w_f, inv_scale_f, tc_rej_r2, tc_acc_r2, sp,
                    d_out_source.data(), d_out_target.data(),
                    Periodic ? d_out_shifts.data() : nullptr, d_out_vectors.data(),
                    d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                    d_bad_shift.data());
        }
        check(cudaGetLastError(), "launch CUDA TC brick cell-list search");

        unsigned long long status_host[6]{};
        int shift_err = 0;
        download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
        download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
        finish(stream);

        if (status_host[3] != 0ULL) {
            if (status_host[2] > remaining_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            if (n_tiles > 1) {
                tile_batch = std::max<size_t>(1, n_tiles / 2U);
                continue;
            }
            if (status_host[1] >= static_cast<unsigned long long>(ambig_cap) &&
                status_host[1] < (1ULL << 26)) {
                ambig_cap = static_cast<int64_t>(status_host[1]) + 1024;
                DeviceBuffer<AmbiguousPair> grown_ambig(storage, static_cast<size_t>(ambig_cap));
                d_ambig.swap(grown_ambig);
                continue;
            }
            throw SearchError("resource limit exceeded: output edges");
        }
        if (status_host[1] > 0ULL) {
            const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
            const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
            refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(), d_out_target.data(),
                Periodic ? d_out_shifts.data() : nullptr, d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_status.data(), d_bad_shift.data());
            check(cudaGetLastError(), "launch CUDA TC exact refinement");
            download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
            download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                if (status_host[2] > remaining_budget) {
                    throw SearchError("resource limit exceeded: output edges");
                }
                if (n_tiles > 1) {
                    tile_batch = std::max<size_t>(1, n_tiles / 2U);
                    continue;
                }
                throw SearchError("resource limit exceeded: output edges");
            }
        }
        require_search(shift_err == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");

        sink.diagnostics().candidates += status_host[0];
        sink.diagnostics().exact_resolutions += status_host[4];
        const int64_t edge_count = static_cast<int64_t>(status_host[2]);
        const bool whole_single =
            single_batch && first_tile == 0 && n_tiles == static_cast<size_t>(num_tiles);
        if (whole_single && options.ordering != Ordering::unspecified) {
            gpu_sorted = sort_soa_on_device<T>(
                edge_count, options.ordering, offset + static_cast<int64_t>(count),
                !Periodic || max_shift_est <= 127LL, d_out_source, d_out_target, d_out_shifts,
                d_out_vectors, d_out_distances, options.vectors, options.distances, storage,
                stream);
        }
        if (!reserved_estimate && edge_count > 0 && n_tiles < static_cast<size_t>(num_tiles)) {
            const uint64_t projected =
                sink.current_edges() +
                std::min<uint64_t>(remaining_budget,
                                   static_cast<uint64_t>(static_cast<double>(edge_count) *
                                                         (static_cast<double>(num_tiles) /
                                                          static_cast<double>(n_tiles))));
            sink.reserve_hint(projected, options.vectors, options.distances);
            reserved_estimate = true;
        }
        if constexpr (Sink::kIsDeviceSink) {
            const bool adopted =
                whole_single && sink.try_adopt(edge_count, d_out_source, d_out_target, d_out_shifts,
                                               Periodic, d_out_vectors, d_out_distances,
                                               options.vectors, options.distances, storage, stream);
            if (!adopted) {
                sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                             Periodic ? d_out_shifts.data() : nullptr,
                             options.vectors ? d_out_vectors.data() : nullptr,
                             options.distances ? d_out_distances.data() : nullptr, storage, stream);
            }
            step3_timer.end_before_d2h(stream);
            finish(stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns);
        } else {
            step3_timer.end_before_d2h(stream);
            sink.receive(edge_count, d_out_source.data(), d_out_target.data(),
                         Periodic ? d_out_shifts.data() : nullptr,
                         options.vectors ? d_out_vectors.data() : nullptr,
                         options.distances ? d_out_distances.data() : nullptr, storage, stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns, edge_count == 0);
        }
        first_tile += n_tiles;
    }
    return true;
}

// =============================================================================
// Coarse-Cell Exact-Integer INT8 Tensor Core Engine (sm_80+, m16n8k32.s8)
// =============================================================================
// Uses adaptive coarse cells (~16 atoms/cell, reducing cell count 8x-27x vs
// fine scalar cells), pre-packs target B once in scatter, builds 16-atom source
// tiles asynchronously on GPU with ZERO host sync, probes 14/27 neighbor cells
// in parallel via __ballot_sync, and streams targets directly from L1/global
// into mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with 2-cycle warp skip.

__global__ void count_tc_cell_tiles_kernel(const int32_t* __restrict__ cell_start,
                                           int64_t total_cells, int32_t* __restrict__ tile_counts) {
    for (int64_t cid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         cid < total_cells; cid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t n = cell_start[cid + 1] - cell_start[cid];
        tile_counts[cid] = (n + 31) >> 5;
    }
}

__global__ void emit_tc_cell_tiles_kernel(const int32_t* __restrict__ cell_start,
                                          const int32_t* __restrict__ tile_offsets,
                                          int64_t total_cells, TcCellTile* __restrict__ tiles_out) {
    for (int64_t cid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         cid < total_cells; cid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t begin = cell_start[cid];
        const int32_t end = cell_start[cid + 1];
        const int32_t n = end - begin;
        if (n <= 0) {
            continue;
        }
        const int32_t out_base = tile_offsets[cid];
        const int32_t n_tiles = (n + 31) >> 5;
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t off = t << 5;
            tiles_out[out_base + t] =
                TcCellTile{static_cast<int32_t>(cid), begin + off, end, min(32, n - off)};
        }
    }
}

// Builds 32-atom TcCellTile array asynchronously on GPU with ZERO host sync.
// Writes total tile count into d_tile_offsets[total_cells] and returns the
// safe host-side upper bound max_tiles for grid sizing.
inline size_t build_tc_cell_tiles_async(const int32_t* d_cell_start, uint64_t total_cells,
                                        size_t atom_count, DeviceBuffer<int32_t>& d_tile_offsets,
                                        DeviceBuffer<TcCellTile>& d_tiles, DeviceStorage& storage,
                                        cudaStream_t stream) {
    const size_t max_tiles =
        std::max<size_t>(1U, std::min<size_t>(atom_count, static_cast<size_t>(total_cells) +
                                                              (atom_count >> 5) + 1U));
    DeviceBuffer<int32_t> tile_counts(storage, total_cells + 1);
    DeviceBuffer<int32_t> tile_offsets(storage, total_cells + 1);
    DeviceBuffer<TcCellTile> tiles(storage, max_tiles);
    check(cudaMemsetAsync(tile_counts.data() + total_cells, 0, sizeof(int32_t), stream),
          "clear CUDA TC cell-tile sentinel");
    const unsigned cell_blocks =
        static_cast<unsigned>((total_cells + kBlock - 1) / static_cast<uint64_t>(kBlock));
    count_tc_cell_tiles_kernel<<<cell_blocks, kBlock, 0, stream>>>(
        d_cell_start, static_cast<int64_t>(total_cells), tile_counts.data());
    check(cudaGetLastError(), "launch CUDA TC cell-tile count");

    size_t scan_bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, tile_counts.data(),
                                        tile_offsets.data(), static_cast<int64_t>(total_cells + 1),
                                        stream),
          "size CUDA TC cell-tile scan workspace");
    DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
    check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, tile_counts.data(),
                                        tile_offsets.data(), static_cast<int64_t>(total_cells + 1),
                                        stream),
          "scan CUDA TC cell-tile offsets");

    emit_tc_cell_tiles_kernel<<<cell_blocks, kBlock, 0, stream>>>(
        d_cell_start, tile_offsets.data(), static_cast<int64_t>(total_cells), tiles.data());
    check(cudaGetLastError(), "launch CUDA TC cell-tile emit");
    d_tile_offsets.swap(tile_offsets);
    d_tiles.swap(tiles);
    return max_tiles;
}

__global__ void count_tc_halo_query_tiles_kernel(const int32_t* __restrict__ core_start,
                                                 const int32_t* __restrict__ halo_start,
                                                 int64_t total_cells, int32_t dim0, int32_t dim1,
                                                 int32_t dim2, int32_t* __restrict__ tile_counts) {
    const int32_t yz = dim1 * dim2;
    for (int64_t cid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         cid < total_cells; cid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t n = core_start[cid + 1] - core_start[cid];
        if (n <= 0) {
            tile_counts[cid] = 0;
            continue;
        }
        const int32_t cid32 = static_cast<int32_t>(cid);
        const int32_t cx = cid32 / yz;
        const int32_t rem = cid32 - cx * yz;
        const int32_t cy = rem / dim2;
        const int32_t cz = rem - cy * dim2;
        const int32_t x0 = max(0, cx - 1), x1 = min(dim0 - 1, cx + 1);
        const int32_t y0 = max(0, cy - 1), y1 = min(dim1 - 1, cy + 1);
        const int32_t z0 = max(0, cz - 1), z1 = min(dim2 - 1, cz + 1);
        bool has_halo = false;
        for (int32_t x = x0; x <= x1 && !has_halo; ++x) {
            for (int32_t y = y0; y <= y1; ++y) {
                const int32_t row = (x * dim1 + y) * dim2;
                if (halo_start[row + z1 + 1] > halo_start[row + z0]) {
                    has_halo = true;
                    break;
                }
            }
        }
        tile_counts[cid] = has_halo ? ((n + 31) >> 5) : 0;
    }
}

__global__ void emit_tc_halo_query_tiles_kernel(const int32_t* __restrict__ core_start,
                                                const int32_t* __restrict__ tile_offsets,
                                                int64_t total_cells,
                                                TcCellTile* __restrict__ tiles_out) {
    for (int64_t cid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         cid < total_cells; cid += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t out_base = tile_offsets[cid];
        const int32_t n_tiles = tile_offsets[cid + 1] - out_base;
        if (n_tiles <= 0) {
            continue;
        }
        const int32_t begin = core_start[cid];
        const int32_t end = core_start[cid + 1];
        const int32_t n = end - begin;
        for (int32_t t = 0; t < n_tiles; ++t) {
            const int32_t off = t << 5;
            tiles_out[out_base + t] =
                TcCellTile{static_cast<int32_t>(cid), begin + off, end, min(32, n - off)};
        }
    }
}

inline size_t build_tc_halo_query_tiles_async(const int32_t* d_core_start,
                                              const int32_t* d_halo_start, uint64_t total_cells,
                                              const GridGeom& g, size_t atom_count,
                                              DeviceBuffer<int32_t>& d_tile_offsets,
                                              DeviceBuffer<TcCellTile>& d_tiles,
                                              DeviceStorage& storage, cudaStream_t stream) {
    const size_t max_tiles =
        std::max<size_t>(1U, std::min<size_t>(atom_count, static_cast<size_t>(total_cells) +
                                                              (atom_count >> 5) + 1U));
    DeviceBuffer<int32_t> tile_counts(storage, total_cells + 1);
    DeviceBuffer<int32_t> tile_offsets(storage, total_cells + 1);
    DeviceBuffer<TcCellTile> tiles(storage, max_tiles);
    check(cudaMemsetAsync(tile_counts.data() + total_cells, 0, sizeof(int32_t), stream),
          "clear CUDA TC halo-tile sentinel");
    const unsigned cell_blocks =
        static_cast<unsigned>((total_cells + kBlock - 1) / static_cast<uint64_t>(kBlock));
    count_tc_halo_query_tiles_kernel<<<cell_blocks, kBlock, 0, stream>>>(
        d_core_start, d_halo_start, static_cast<int64_t>(total_cells), g.grid_dim[0], g.grid_dim[1],
        g.grid_dim[2], tile_counts.data());
    check(cudaGetLastError(), "launch CUDA TC halo-tile count");

    size_t scan_bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, tile_counts.data(),
                                        tile_offsets.data(), static_cast<int64_t>(total_cells + 1),
                                        stream),
          "size CUDA TC halo-tile scan workspace");
    DeviceBuffer<std::byte> scan_ws(storage, scan_bytes);
    check(cub::DeviceScan::ExclusiveSum(scan_ws.data(), scan_bytes, tile_counts.data(),
                                        tile_offsets.data(), static_cast<int64_t>(total_cells + 1),
                                        stream),
          "scan CUDA TC halo-tile offsets");

    emit_tc_halo_query_tiles_kernel<<<cell_blocks, kBlock, 0, stream>>>(
        d_core_start, tile_offsets.data(), static_cast<int64_t>(total_cells), tiles.data());
    check(cudaGetLastError(), "launch CUDA TC halo-tile emit");
    d_tile_offsets.swap(tile_offsets);
    d_tiles.swap(tiles);
    return max_tiles;
}

__device__ __forceinline__ char4 quantize_fmid_local_s8(const SortedFmid& sf, float inv_bin_f) {
    const float sx = __fmul_rn(sf.x, inv_bin_f);
    const float sy = __fmul_rn(sf.y, inv_bin_f);
    const float sz = __fmul_rn(sf.z, inv_bin_f);
    const float ux = (sx - floorf(sx)) - 0.5f;
    const float uy = (sy - floorf(sy)) - 0.5f;
    const float uz = (sz - floorf(sz)) - 0.5f;
    return make_char4(static_cast<int8_t>(max(-40, min(40, __float2int_rn(ux * 80.0f)))),
                      static_cast<int8_t>(max(-40, min(40, __float2int_rn(uy * 80.0f)))),
                      static_cast<int8_t>(max(-40, min(40, __float2int_rn(uz * 80.0f)))), 0);
}

template <class T, bool HasWraps, bool HalfList>
__global__ void __launch_bounds__(128, 6) tc_s8_core_halfshell_kernel(
    const T* __restrict__ positions, const int4* __restrict__ wraps4,
    const SortedFmid* __restrict__ sorted_fmid, const SortedPosD* __restrict__ sorted_pos_d,
    const uint4* __restrict__ sorted_tc_b, const int32_t* __restrict__ cell_start,
    const TcCellTile* __restrict__ tiles, const int32_t* __restrict__ tile_offsets,
    int64_t total_cells, int32_t first_tile, int32_t batch_tiles, int32_t r_rej2,
    DenseSearchParams params, int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t total_tiles = tile_offsets[total_cells];
    const int32_t valid_batch = max(0, min(batch_tiles, total_tiles - first_tile));
    const int32_t block_tile_base = static_cast<int32_t>(blockIdx.x) * kTcCellWarps;
    if (block_tile_base >= valid_batch) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2;
    const int col0 = (lane & 3) * 2;
    const uint32_t lane_lt_mask = (1U << lane) - 1U;
    const int32_t local_tile = block_tile_base + warp;

    constexpr int kWarpHitBuf = 128;
    __shared__ alignas(16) uint4 a_sh[kTcCellWarps][32];
    __shared__ alignas(16) SortedFmid s_fmid_sh[kTcCellWarps][32];
    __shared__ int4 s_wrap_sh[kTcCellWarps][HasWraps ? 32 : 1];
    __shared__ uint8_t hit_si_sh[kTcCellWarps][kWarpHitBuf];
    __shared__ int32_t hit_tord_sh[kTcCellWarps][kWarpHitBuf];

    int64_t visited = 0;
    if (local_tile < valid_batch) {
        const TcCellTile tile = tiles[first_tile + local_tile];
        const bool has_hi = tile.s_len > 16;
        const int32_t dim0 = params.grid_dim[0];
        const int32_t dim1 = params.grid_dim[1];
        const int32_t dim2 = params.grid_dim[2];
        const int32_t yz = dim1 * dim2;
        const int32_t cx = tile.cell_id / yz;
        const int32_t rem = tile.cell_id - cx * yz;
        const int32_t cy = rem / dim2;
        const int32_t cz = rem - cy * dim2;

        char4 sq_mine = make_char4(0, 0, 0, 0);
        if (lane < tile.s_len) {
            const int32_t ord_s = tile.s_begin + lane;
            const SortedFmid sf = sorted_fmid[ord_s];
            s_fmid_sh[warp][lane] = sf;
            sq_mine = quantize_fmid_local_s8(sf, params.inv_bin_f);
            if constexpr (HasWraps) {
                s_wrap_sh[warp][lane] = wraps4[static_cast<int64_t>(sf.atom)];
            }
            if (params.include_self) {
                ++visited;
                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                if (pos < static_cast<unsigned long long>(out_cap)) {
                    const int64_t zshift[3] = {0, 0, 0};
                    const T zd[3] = {T{0}, T{0}, T{0}};
                    write_soa_edge_vals<T>(params, sf.atom, sf.atom, zshift, zd, T{0}, pos,
                                           out_source, out_target, out_shifts, out_vectors,
                                           out_distances, bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                }
            }
        }
        __syncwarp();

        static constexpr int8_t kDx[14] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        static constexpr int8_t kDy[14] = {0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1};
        static constexpr int8_t kDz[14] = {0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1};

        int32_t dir_tb = 0;
        int32_t dir_te = 0;
        bool dir_active = false;
        if (lane < 14) {
            const int32_t nx = cx + static_cast<int32_t>(kDx[lane]);
            const int32_t ny = cy + static_cast<int32_t>(kDy[lane]);
            const int32_t nz = cz + static_cast<int32_t>(kDz[lane]);
            if (nx >= 0 && nx < dim0 && ny >= 0 && ny < dim1 && nz >= 0 && nz < dim2) {
                const int32_t ncid = (nx * dim1 + ny) * dim2 + nz;
                dir_tb = (lane == 0) ? tile.s_begin : cell_start[ncid];
                dir_te = (lane == 0) ? tile.cell_end : cell_start[ncid + 1];
                dir_active = (lane == 0) ? (dir_tb + 1 < dir_te) : (dir_tb < dir_te);
            }
        }
        unsigned dir_mask = __ballot_sync(0xffffffffu, dir_active);

        const uint4 dummy_a = pack_tc_s8_dummy_a();
        const uint4 dummy_b = pack_tc_s8_dummy_b();
        const uint32_t dummy_b_word =
            ((lane & 3) == 0)
                ? dummy_b.x
                : (((lane & 3) == 1) ? dummy_b.y : (((lane & 3) == 2) ? dummy_b.z : dummy_b.w));
        const uint32_t* au = reinterpret_cast<const uint32_t*>(&a_sh[warp][0]);
        const float rej_r2 = params.fast_reject_r2;
        const float acc_r2 = params.fast_accept_r2;
        const bool need_geom = params.need_vectors || params.need_distances;
        bool warp_aborted = false;
        int buf_n = 0;

        auto flush_warp_hits = [&](int n_hits) -> bool {
            __syncwarp();
            for (int base_i = 0; base_i < n_hits; base_i += 32) {
                const int idx = base_i + lane;
                bool valid = false;
                bool lane_aborted = false;
                int32_t s = 0, t = 0;
                int64_t shift[3] = {0, 0, 0};
                T d_out[3] = {T{0}, T{0}, T{0}};
                T dist_out = T{0};

                if (idx < n_hits) {
                    const int s_i = static_cast<int>(hit_si_sh[warp][idx]);
                    const int32_t t_ord = hit_tord_sh[warp][idx];
                    const SortedFmid sf = s_fmid_sh[warp][s_i];
                    const SortedFmid tm = sorted_fmid[t_ord];
                    const float dx = tm.x - sf.x;
                    const float dy_f = tm.y - sf.y;
                    const float dz_f = tm.z - sf.z;
                    const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                    if (d2 <= rej_r2) {
                        s = sf.atom;
                        t = tm.atom;
                        bool zshift = true;
                        if constexpr (HasWraps) {
                            const int4 sw = s_wrap_sh[warp][s_i];
                            const int4 tw = wraps4[static_cast<int64_t>(t)];
                            shift[0] = static_cast<int64_t>(sw.x) - static_cast<int64_t>(tw.x);
                            shift[1] = static_cast<int64_t>(sw.y) - static_cast<int64_t>(tw.y);
                            shift[2] = static_cast<int64_t>(sw.z) - static_cast<int64_t>(tw.z);
                            zshift = (shift[0] | shift[1] | shift[2]) == 0;
                        }
                        bool defer_ambig = !(d2 < acc_r2);
                        if (!defer_ambig && need_geom) {
                            if constexpr (std::is_same_v<T, float>) {
                                if (!HasWraps && params.exact_fmid_coords) {
                                    d_out[0] = dx;
                                    d_out[1] = dy_f;
                                    d_out[2] = dz_f;
                                    if (params.need_distances) {
                                        const float max_abs =
                                            fmaxf(fabsf(dx), fmaxf(fabsf(dy_f), fabsf(dz_f)));
                                        if (max_abs == 0.0f) {
                                            dist_out = 0.0f;
                                        } else if (max_abs >= 0x1p-60f && max_abs <= 0x1p60f) {
                                            dist_out = sqrtf(d2);
                                        } else {
                                            defer_ambig = true;
                                        }
                                    }
                                } else {
                                    const int64_t s64 = static_cast<int64_t>(s);
                                    const int64_t t64 = static_cast<int64_t>(t);
                                    const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1],
                                                       positions[3 * s64 + 2]};
                                    const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                                       positions[3 * t64 + 2]};
                                    if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, shift,
                                                                      zshift, d_out, dist_out,
                                                                      params.need_distances)) {
                                        defer_ambig = true;
                                    }
                                }
                            } else {
                                T sp_l[3];
                                T tp_l[3];
                                if (sorted_pos_d != nullptr) {
                                    const SortedPosD sp = sorted_pos_d[tile.s_begin + s_i];
                                    const SortedPosD tp = sorted_pos_d[t_ord];
                                    sp_l[0] = sp.x;
                                    sp_l[1] = sp.y;
                                    sp_l[2] = sp.z;
                                    tp_l[0] = tp.x;
                                    tp_l[1] = tp.y;
                                    tp_l[2] = tp.z;
                                } else {
                                    const int64_t s64 = static_cast<int64_t>(s);
                                    const int64_t t64 = static_cast<int64_t>(t);
                                    sp_l[0] = positions[3 * s64];
                                    sp_l[1] = positions[3 * s64 + 1];
                                    sp_l[2] = positions[3 * s64 + 2];
                                    tp_l[0] = positions[3 * t64];
                                    tp_l[1] = positions[3 * t64 + 1];
                                    tp_l[2] = positions[3 * t64 + 2];
                                }
                                if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, shift, zshift,
                                                                  d_out, dist_out,
                                                                  params.need_distances)) {
                                    defer_ambig = true;
                                }
                            }
                        }
                        if (!defer_ambig) {
                            valid = true;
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
                                lane_aborted = true;
                            }
                        }
                    }
                }
                if (__any_sync(0xffffffffu, lane_aborted)) {
                    return false;
                }
                const unsigned vmask = __ballot_sync(0xffffffffu, valid);
                if (vmask != 0U) {
                    const int n_val = __popc(vmask);
                    const unsigned long long need =
                        static_cast<unsigned long long>(n_val) * (HalfList ? 1ULL : 2ULL);
                    unsigned long long out_base = 0ULL;
                    if (lane == 0) {
                        out_base = atomicAdd(&status[2], need);
                    }
                    out_base = __shfl_sync(0xffffffffu, out_base, 0);
                    if (out_base + need > static_cast<unsigned long long>(out_cap)) {
                        if (lane == 0) {
                            atomicExch(&status[3], 1ULL);
                        }
                        return false;
                    }
                    if (valid) {
                        const uint64_t rank = static_cast<uint64_t>(__popc(vmask & lane_lt_mask));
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
                            write_soa_edge_vals<T>(
                                params, a, b, hshift, hd, dist_out, out_base + rank, out_source,
                                out_target, out_shifts, out_vectors, out_distances, bad_shift);
                        } else {
                            write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out,
                                                   out_base + 2ULL * rank, out_source, out_target,
                                                   out_shifts, out_vectors, out_distances,
                                                   bad_shift);
                        }
                    }
                }
            }
            __syncwarp();
            return true;
        };

        auto append_16x8 = [&](int r_base, int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                               int32_t t_off, int32_t t_len) {
            const int r0 = r_base + row0;
            const int r1 = r0 + 8;
            const bool h0 = (c0 <= 0) && (r0 < tile.s_len) && (col0 < t_len);
            const bool h1 = (c1 <= 0) && (r0 < tile.s_len) && (col0 + 1 < t_len);
            const bool h2 = (c2 <= 0) && (r1 < tile.s_len) && (col0 < t_len);
            const bool h3 = (c3 <= 0) && (r1 < tile.s_len) && (col0 + 1 < t_len);
            const int n_my = static_cast<int>(h0) + static_cast<int>(h1) + static_cast<int>(h2) +
                             static_cast<int>(h3);
            int scan = n_my;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) {
                    scan += up;
                }
            }
            const int warp_n = __shfl_sync(0xffffffffu, scan, 31);
            if (warp_n == 0) {
                return;
            }
            if (buf_n + warp_n > kWarpHitBuf) {
                if (!flush_warp_hits(buf_n)) {
                    warp_aborted = true;
                    return;
                }
                buf_n = 0;
            }
            int p = buf_n + (scan - n_my);
            if (h0) {
                hit_si_sh[warp][p] = static_cast<uint8_t>(r0);
                hit_tord_sh[warp][p] = t_off + col0;
                ++p;
            }
            if (h1) {
                hit_si_sh[warp][p] = static_cast<uint8_t>(r0);
                hit_tord_sh[warp][p] = t_off + col0 + 1;
                ++p;
            }
            if (h2) {
                hit_si_sh[warp][p] = static_cast<uint8_t>(r1);
                hit_tord_sh[warp][p] = t_off + col0;
                ++p;
            }
            if (h3) {
                hit_si_sh[warp][p] = static_cast<uint8_t>(r1);
                hit_tord_sh[warp][p] = t_off + col0 + 1;
            }
            buf_n += warp_n;
        };

        while (dir_mask != 0U && !warp_aborted) {
            const int dir = __ffs(static_cast<int>(dir_mask)) - 1;
            dir_mask &= dir_mask - 1U;
            const int32_t t_begin = __shfl_sync(0xffffffffu, dir_tb, dir);
            const int32_t t_end = __shfl_sync(0xffffffffu, dir_te, dir);
            const int ddx = static_cast<int>(kDx[dir]);
            const int ddy = static_cast<int>(kDy[dir]);
            const int ddz = static_cast<int>(kDz[dir]);

            // All 32 lanes pack their source row in parallel!
            if (lane < tile.s_len) {
                const int8_t qx = static_cast<int8_t>(static_cast<int>(sq_mine.x) - 80 * ddx);
                const int8_t qy = static_cast<int8_t>(static_cast<int>(sq_mine.y) - 80 * ddy);
                const int8_t qz = static_cast<int8_t>(static_cast<int>(sq_mine.z) - 80 * ddz);
                a_sh[warp][lane] = pack_tc_s8_a_row(qx, qy, qz, r_rej2);
            } else {
                a_sh[warp][lane] = dummy_a;
            }
            __syncwarp();

            const uint32_t a0_0 = au[lane];
            const uint32_t a1_0 = au[lane + 32];
            const uint32_t a0_1 = has_hi ? au[lane + 64] : 0U;
            const uint32_t a1_1 = has_hi ? au[lane + 96] : 0U;

            if (lane == 0) {
                const int64_t sl = static_cast<int64_t>(tile.s_len);
                const int64_t tl = static_cast<int64_t>(t_end - t_begin);
                const int64_t pairs = (dir == 0) ? (sl * tl - (sl * (sl + 1)) / 2) : (sl * tl);
                visited += pairs * (HalfList ? 1 : 2);
            }

            for (int32_t t_off = t_begin; t_off < t_end && !warp_aborted; t_off += 8) {
                const int32_t t_len = min(8, t_end - t_off);
                const uint32_t b0 =
                    ((lane >> 2) < t_len)
                        ? reinterpret_cast<const uint32_t*>(sorted_tc_b + t_off)[lane]
                        : dummy_b_word;
                int32_t c0, c1, c2, c3;
                mma_m16n8k32_s8(a0_0, a1_0, b0, c0, c1, c2, c3);
                if (dir == 0 && t_off < tile.s_begin + 16) {
                    const int32_t s0 = tile.s_begin + row0;
                    const int32_t s1 = s0 + 8;
                    const int32_t t0 = t_off + col0;
                    const int32_t t1 = t0 + 1;
                    if (s0 >= t0) {
                        c0 = 1;
                    }
                    if (s0 >= t1) {
                        c1 = 1;
                    }
                    if (s1 >= t0) {
                        c2 = 1;
                    }
                    if (s1 >= t1) {
                        c3 = 1;
                    }
                }
                const int32_t m4 = min(min(c0, c1), min(c2, c3));
                if (__any_sync(0xffffffffu, m4 <= 0)) {
                    append_16x8(0, c0, c1, c2, c3, t_off, t_len);
                    if (warp_aborted) {
                        break;
                    }
                }
                if (has_hi && (dir != 0 || t_off + 8 > tile.s_begin + 16)) {
                    int32_t d0, d1, d2, d3;
                    mma_m16n8k32_s8(a0_1, a1_1, b0, d0, d1, d2, d3);
                    if (dir == 0 && t_off < tile.s_begin + 32) {
                        const int32_t s0 = tile.s_begin + 16 + row0;
                        const int32_t s1 = s0 + 8;
                        const int32_t t0 = t_off + col0;
                        const int32_t t1 = t0 + 1;
                        if (s0 >= t0) {
                            d0 = 1;
                        }
                        if (s0 >= t1) {
                            d1 = 1;
                        }
                        if (s1 >= t0) {
                            d2 = 1;
                        }
                        if (s1 >= t1) {
                            d3 = 1;
                        }
                    }
                    const int32_t m4_hi = min(min(d0, d1), min(d2, d3));
                    if (__any_sync(0xffffffffu, m4_hi <= 0)) {
                        append_16x8(16, d0, d1, d2, d3, t_off, t_len);
                    }
                }
            }
        }
        if (!warp_aborted && buf_n > 0) {
            flush_warp_hits(buf_n);
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kTcCellThreads>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
#else
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        atomicExch(bad_shift, -2);
    }
    (void)positions;
    (void)wraps4;
    (void)sorted_fmid;
    (void)sorted_pos_d;
    (void)sorted_tc_b;
    (void)cell_start;
    (void)tiles;
    (void)tile_offsets;
    (void)total_cells;
    (void)first_tile;
    (void)batch_tiles;
    (void)r_rej2;
    (void)params;
    (void)out_source;
    (void)out_target;
    (void)out_shifts;
    (void)out_vectors;
    (void)out_distances;
    (void)out_cap;
    (void)ambig_out;
    (void)ambig_cap;
    (void)status;
#endif
}

// 27-neighbor bipartite 32-source INT8 Tensor Core periodic search kernel:
// - IncludeZeroSelf == false: Split Core-Halo Halo pass (launched ONLY on
//   boundary cells with non-empty halo neighbors via build_tc_halo_query_tiles_async).
// - IncludeZeroSelf == true:  Unified Periodic pass (multi-image r_c > L, 1P/2P).
template <class T, bool IncludeZeroSelf, bool HalfList>
__global__ void __launch_bounds__(128, 6) tc_s8_periodic_27_kernel(
    const T* __restrict__ positions, const int4* __restrict__ wraps4,
    const SortedFmid* __restrict__ src_fmid, const TcCellTile* __restrict__ src_tiles,
    const int32_t* __restrict__ src_tile_offsets, int64_t total_cells, int32_t first_tile,
    int32_t batch_tiles, const SortedFmid* __restrict__ target_fmid,
    const SortedPubImg* __restrict__ target_pub_img, const uint4* __restrict__ target_tc_b,
    const int32_t* __restrict__ target_cell_start, int32_t r_rej2, DenseSearchParams params,
    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t total_tiles = src_tile_offsets[total_cells];
    const int32_t valid_batch = max(0, min(batch_tiles, total_tiles - first_tile));
    const int32_t block_tile_base = static_cast<int32_t>(blockIdx.x) * kTcCellWarps;
    if (block_tile_base >= valid_batch) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2;
    const int col0 = (lane & 3) * 2;
    const uint32_t lane_lt_mask = (1U << lane) - 1U;
    const int32_t local_tile = block_tile_base + warp;

    constexpr int kWarpHitBuf = 128;
    __shared__ alignas(16) uint4 a_sh[kTcCellWarps][32];
    __shared__ alignas(16) SortedFmid s_fmid_sh[kTcCellWarps][32];
    __shared__ int4 s_wrap_sh[kTcCellWarps][32];
    __shared__ uint8_t hit_si_sh[kTcCellWarps][kWarpHitBuf];
    __shared__ int32_t hit_tord_sh[kTcCellWarps][kWarpHitBuf];

    int64_t visited = 0;
    if (local_tile < valid_batch) {
        const TcCellTile tile = src_tiles[first_tile + local_tile];
        const bool has_hi = tile.s_len > 16;
        const int32_t dim0 = params.grid_dim[0];
        const int32_t dim1 = params.grid_dim[1];
        const int32_t dim2 = params.grid_dim[2];
        const int32_t yz = dim1 * dim2;
        const int32_t cx = tile.cell_id / yz;
        const int32_t rem = tile.cell_id - cx * yz;
        const int32_t cy = rem / dim2;
        const int32_t cz = rem - cy * dim2;

        int32_t dir_tb = 0;
        int32_t dir_te = 0;
        bool dir_active = false;
        if (lane < 27) {
            const int ddx = (lane / 9) - 1;
            const int ddy = ((lane / 3) % 3) - 1;
            const int ddz = (lane % 3) - 1;
            const int32_t nx = cx + ddx;
            const int32_t ny = cy + ddy;
            const int32_t nz = cz + ddz;
            if (nx >= 0 && nx < dim0 && ny >= 0 && ny < dim1 && nz >= 0 && nz < dim2) {
                const int32_t ncid = (nx * dim1 + ny) * dim2 + nz;
                dir_tb = target_cell_start[ncid];
                dir_te = target_cell_start[ncid + 1];
                dir_active = dir_tb < dir_te;
            }
        }
        unsigned dir_mask = __ballot_sync(0xffffffffu, dir_active);

        if (dir_mask != 0U || (IncludeZeroSelf && params.include_self)) {
            char4 sq_mine = make_char4(0, 0, 0, 0);
            if (lane < tile.s_len) {
                const int32_t ord_s = tile.s_begin + lane;
                const SortedFmid sf = src_fmid[ord_s];
                s_fmid_sh[warp][lane] = sf;
                sq_mine = quantize_fmid_local_s8(sf, params.inv_bin_f);
                s_wrap_sh[warp][lane] = wraps4[static_cast<int64_t>(sf.atom)];
                if constexpr (IncludeZeroSelf) {
                    if (params.include_self) {
                        ++visited;
                        const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                        if (pos < static_cast<unsigned long long>(out_cap)) {
                            const int64_t zshift[3] = {0, 0, 0};
                            const T zd[3] = {T{0}, T{0}, T{0}};
                            write_soa_edge_vals<T>(params, sf.atom, sf.atom, zshift, zd, T{0}, pos,
                                                   out_source, out_target, out_shifts, out_vectors,
                                                   out_distances, bad_shift);
                        } else {
                            atomicExch(&status[3], 1ULL);
                        }
                    }
                }
            }
            __syncwarp();

            const uint4 dummy_a = pack_tc_s8_dummy_a();
            const uint4 dummy_b = pack_tc_s8_dummy_b();
            const uint32_t dummy_b_word =
                ((lane & 3) == 0)
                    ? dummy_b.x
                    : (((lane & 3) == 1) ? dummy_b.y : (((lane & 3) == 2) ? dummy_b.z : dummy_b.w));
            const uint32_t* au = reinterpret_cast<const uint32_t*>(&a_sh[warp][0]);
            const float rej_r2 = params.fast_reject_r2;
            const float acc_r2 = params.fast_accept_r2;
            const bool need_geom = params.need_vectors || params.need_distances;
            bool warp_aborted = false;
            int buf_n = 0;

            auto flush_warp_hits = [&](int n_hits) -> bool {
                __syncwarp();
                for (int base_i = 0; base_i < n_hits; base_i += 32) {
                    const int idx = base_i + lane;
                    bool valid = false;
                    bool lane_aborted = false;
                    int32_t s = 0, t = 0;
                    int64_t shift[3] = {0, 0, 0};
                    T d_out[3] = {T{0}, T{0}, T{0}};
                    T dist_out = T{0};

                    if (idx < n_hits) {
                        const int s_i = static_cast<int>(hit_si_sh[warp][idx]);
                        const int32_t t_ord = hit_tord_sh[warp][idx];
                        const SortedFmid sf = s_fmid_sh[warp][s_i];
                        const SortedFmid tm = target_fmid[t_ord];
                        s = sf.atom;
                        t = tm.atom;
                        bool keep = (t >= s);
                        bool shift_loaded = false;
                        if (keep && t == s) {
                            const SortedPubImg pi = target_pub_img[t_ord];
                            const int4 sw = s_wrap_sh[warp][s_i];
                            shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                            shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                            shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                            shift_loaded = true;
                            const int64_t first_nz =
                                shift[0] != 0 ? shift[0] : (shift[1] != 0 ? shift[1] : shift[2]);
                            if (first_nz >= 0) {
                                keep = false;
                            }
                        }
                        if (keep) {
                            const float dx = tm.x - sf.x;
                            const float dy_f = tm.y - sf.y;
                            const float dz_f = tm.z - sf.z;
                            const float d2 = dx * dx + dy_f * dy_f + dz_f * dz_f;
                            if (d2 <= rej_r2) {
                                if (!shift_loaded) {
                                    const SortedPubImg pi = target_pub_img[t_ord];
                                    const int4 sw = s_wrap_sh[warp][s_i];
                                    shift[0] = static_cast<int64_t>(pi.x) + sw.x;
                                    shift[1] = static_cast<int64_t>(pi.y) + sw.y;
                                    shift[2] = static_cast<int64_t>(pi.z) + sw.z;
                                }
                                bool defer_ambig = !(d2 < acc_r2);
                                if (!defer_ambig && need_geom) {
                                    const int64_t s64 = static_cast<int64_t>(s);
                                    const int64_t t64 = static_cast<int64_t>(t);
                                    const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1],
                                                       positions[3 * s64 + 2]};
                                    const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                                       positions[3 * t64 + 2]};
                                    const bool zshift = (shift[0] | shift[1] | shift[2]) == 0;
                                    if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, shift,
                                                                      zshift, d_out, dist_out,
                                                                      params.need_distances)) {
                                        defer_ambig = true;
                                    }
                                }
                                if (!defer_ambig) {
                                    valid = true;
                                } else {
                                    const unsigned long long pos =
                                        warp_atomic_add(&status[1], 1ULL);
                                    if (pos < static_cast<unsigned long long>(ambig_cap)) {
                                        ambig_out[pos] =
                                            AmbiguousPair{s,
                                                          t,
                                                          {shift[0], shift[1], shift[2]},
                                                          HalfList ? 0U : 1U};
                                    } else {
                                        atomicExch(&status[3], 1ULL);
                                        lane_aborted = true;
                                    }
                                }
                            }
                        }
                    }
                    if (__any_sync(0xffffffffu, lane_aborted)) {
                        return false;
                    }
                    const unsigned vmask = __ballot_sync(0xffffffffu, valid);
                    if (vmask != 0U) {
                        const int n_val = __popc(vmask);
                        const unsigned long long need =
                            static_cast<unsigned long long>(n_val) * (HalfList ? 1ULL : 2ULL);
                        unsigned long long out_base = 0ULL;
                        if (lane == 0) {
                            out_base = atomicAdd(&status[2], need);
                        }
                        out_base = __shfl_sync(0xffffffffu, out_base, 0);
                        if (out_base + need > static_cast<unsigned long long>(out_cap)) {
                            if (lane == 0) {
                                atomicExch(&status[3], 1ULL);
                            }
                            return false;
                        }
                        if (valid) {
                            const uint64_t rank =
                                static_cast<uint64_t>(__popc(vmask & lane_lt_mask));
                            if constexpr (HalfList) {
                                write_soa_edge_vals<T>(params, s, t, shift, d_out, dist_out,
                                                       out_base + rank, out_source, out_target,
                                                       out_shifts, out_vectors, out_distances,
                                                       bad_shift);
                            } else {
                                write_soa_pair_vals<T>(params, s, t, shift, d_out, dist_out,
                                                       out_base + 2ULL * rank, out_source,
                                                       out_target, out_shifts, out_vectors,
                                                       out_distances, bad_shift);
                            }
                        }
                    }
                }
                __syncwarp();
                return true;
            };

            auto append_16x8 = [&](int r_base, int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                                   int32_t t_off, int32_t t_len) {
                const int r0 = r_base + row0;
                const int r1 = r0 + 8;
                const bool h0 = (c0 <= 0) && (r0 < tile.s_len) && (col0 < t_len);
                const bool h1 = (c1 <= 0) && (r0 < tile.s_len) && (col0 + 1 < t_len);
                const bool h2 = (c2 <= 0) && (r1 < tile.s_len) && (col0 < t_len);
                const bool h3 = (c3 <= 0) && (r1 < tile.s_len) && (col0 + 1 < t_len);
                const int n_my = static_cast<int>(h0) + static_cast<int>(h1) +
                                 static_cast<int>(h2) + static_cast<int>(h3);
                int scan = n_my;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, scan, off);
                    if (lane >= off) {
                        scan += up;
                    }
                }
                const int warp_n = __shfl_sync(0xffffffffu, scan, 31);
                if (warp_n == 0) {
                    return;
                }
                if (buf_n + warp_n > kWarpHitBuf) {
                    if (!flush_warp_hits(buf_n)) {
                        warp_aborted = true;
                        return;
                    }
                    buf_n = 0;
                }
                int p = buf_n + (scan - n_my);
                if (h0) {
                    hit_si_sh[warp][p] = static_cast<uint8_t>(r0);
                    hit_tord_sh[warp][p] = t_off + col0;
                    ++p;
                }
                if (h1) {
                    hit_si_sh[warp][p] = static_cast<uint8_t>(r0);
                    hit_tord_sh[warp][p] = t_off + col0 + 1;
                    ++p;
                }
                if (h2) {
                    hit_si_sh[warp][p] = static_cast<uint8_t>(r1);
                    hit_tord_sh[warp][p] = t_off + col0;
                    ++p;
                }
                if (h3) {
                    hit_si_sh[warp][p] = static_cast<uint8_t>(r1);
                    hit_tord_sh[warp][p] = t_off + col0 + 1;
                }
                buf_n += warp_n;
            };

            while (dir_mask != 0U && !warp_aborted) {
                const int dir = __ffs(static_cast<int>(dir_mask)) - 1;
                dir_mask &= dir_mask - 1U;
                const int32_t t_begin = __shfl_sync(0xffffffffu, dir_tb, dir);
                const int32_t t_end = __shfl_sync(0xffffffffu, dir_te, dir);
                const int ddx = (dir / 9) - 1;
                const int ddy = ((dir / 3) % 3) - 1;
                const int ddz = (dir % 3) - 1;

                if (lane < tile.s_len) {
                    const int8_t qx = static_cast<int8_t>(static_cast<int>(sq_mine.x) - 80 * ddx);
                    const int8_t qy = static_cast<int8_t>(static_cast<int>(sq_mine.y) - 80 * ddy);
                    const int8_t qz = static_cast<int8_t>(static_cast<int>(sq_mine.z) - 80 * ddz);
                    a_sh[warp][lane] = pack_tc_s8_a_row(qx, qy, qz, r_rej2);
                } else {
                    a_sh[warp][lane] = dummy_a;
                }
                __syncwarp();

                const uint32_t a0_0 = au[lane];
                const uint32_t a1_0 = au[lane + 32];
                const uint32_t a0_1 = has_hi ? au[lane + 64] : 0U;
                const uint32_t a1_1 = has_hi ? au[lane + 96] : 0U;

                if (lane == 0) {
                    const int64_t sl = static_cast<int64_t>(tile.s_len);
                    const int64_t tl = static_cast<int64_t>(t_end - t_begin);
                    visited += HalfList ? (sl * tl + 1) / 2 : (sl * tl);
                }

                for (int32_t t_off = t_begin; t_off < t_end && !warp_aborted; t_off += 8) {
                    const int32_t t_len = min(8, t_end - t_off);
                    const uint32_t b0 =
                        ((lane >> 2) < t_len)
                            ? reinterpret_cast<const uint32_t*>(target_tc_b + t_off)[lane]
                            : dummy_b_word;
                    int32_t c0, c1, c2, c3;
                    mma_m16n8k32_s8(a0_0, a1_0, b0, c0, c1, c2, c3);
                    const int32_t m4 = min(min(c0, c1), min(c2, c3));
                    if (__any_sync(0xffffffffu, m4 <= 0)) {
                        append_16x8(0, c0, c1, c2, c3, t_off, t_len);
                        if (warp_aborted) {
                            break;
                        }
                    }
                    if (has_hi) {
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(a0_1, a1_1, b0, d0, d1, d2, d3);
                        const int32_t m4_hi = min(min(d0, d1), min(d2, d3));
                        if (__any_sync(0xffffffffu, m4_hi <= 0)) {
                            append_16x8(16, d0, d1, d2, d3, t_off, t_len);
                        }
                    }
                }
            }
            if (!warp_aborted && buf_n > 0) {
                flush_warp_hits(buf_n);
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int64_t, kTcCellThreads>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int64_t total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
#else
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        atomicExch(bad_shift, -2);
    }
    (void)positions;
    (void)wraps4;
    (void)src_fmid;
    (void)src_tiles;
    (void)src_tile_offsets;
    (void)total_cells;
    (void)first_tile;
    (void)batch_tiles;
    (void)target_fmid;
    (void)target_pub_img;
    (void)target_tc_b;
    (void)target_cell_start;
    (void)r_rej2;
    (void)params;
    (void)out_source;
    (void)out_target;
    (void)out_shifts;
    (void)out_vectors;
    (void)out_distances;
    (void)out_cap;
    (void)ambig_out;
    (void)ambig_cap;
    (void)status;
#endif
}
