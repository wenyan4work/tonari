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
