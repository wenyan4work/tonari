#pragma once

// GPU-native shared-memory tiled brute-force and FP16 WMMA Tensor Core search
// kernels for nonperiodic inputs (exact `<` guarantee via proven bounds +
// directed FP64 filter + exact GPU integer refinement).
// Included inside namespace gpu_native in csrc/cuda/gpu_native.cuh.

constexpr int kBfThreads = 128;
constexpr int kBfSPerThread = 4;
constexpr int kBfTile = kBfThreads * kBfSPerThread; // 512 atoms per tile
constexpr int kBfTGroup = 4;
constexpr int kTcS = 64;
constexpr int kTcTGroup = 16;
constexpr int kTcS8Tile = 256;
constexpr int kTcS8TGroup = 8;

struct TcPrepSummary {
    unsigned long long max_delta_ord;
    unsigned long long max_norm2_ord;
    int fallback;
};

struct TcPrepAcc {
    double max_delta;
    double max_norm2;
    int fallback;
};

struct TcPrepOp {
    __device__ __forceinline__ TcPrepAcc operator()(const TcPrepAcc& a, const TcPrepAcc& b) const {
        return {fmax(a.max_delta, b.max_delta), fmax(a.max_norm2, b.max_norm2),
                a.fallback | b.fallback};
    }
};

template <class T>
__global__ void prepare_fmid_0p_kernel(const T* __restrict__ positions, int64_t count,
                                       double origin0, double origin1, double origin2,
                                       float origin_f0, float origin_f1, float origin_f2,
                                       float4* __restrict__ fmid_out) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if constexpr (std::is_same_v<T, float>) {
            fmid_out[i] =
                make_float4(positions[3 * i] - origin_f0, positions[3 * i + 1] - origin_f1,
                            positions[3 * i + 2] - origin_f2, 0.0f);
        } else {
            fmid_out[i] = make_float4(static_cast<float>(positions[3 * i] - origin0),
                                      static_cast<float>(positions[3 * i + 1] - origin1),
                                      static_cast<float>(positions[3 * i + 2] - origin2), 0.0f);
        }
    }
}

template <class T>
__global__ void
emit_self_0p_kernel(const T* __restrict__ positions, int64_t count, DenseSearchParams params,
                    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
                    T* __restrict__ out_vectors, T* __restrict__ out_distances, int64_t out_cap,
                    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    (void)positions;
    const int64_t zshift[3] = {0, 0, 0};
    const T zd[3] = {T{0}, T{0}, T{0}};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
        if (pos < static_cast<unsigned long long>(out_cap)) {
            write_soa_edge_vals<T>(params, static_cast<int32_t>(i), static_cast<int32_t>(i), zshift,
                                   zd, T{0}, pos, out_source, out_target, nullptr, out_vectors,
                                   out_distances, bad_shift);
        } else {
            atomicExch(&status[3], 1ULL);
        }
    }
}

// 2D upper-triangle register-tiled shared-memory brute-force kernel
// (4 sources per thread -> 4x SMEM reuse, visits every pair 0 <= s < t < count
// exactly once, stack-free with 0 B local stack).
template <class T, bool HalfList>
__global__ void brute_force_0p_tiled_kernel(
    const T* __restrict__ positions, const float4* __restrict__ fmid, int64_t count,
    int32_t num_tiles, int32_t s_tile_base, DenseSearchParams params,
    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target, T* __restrict__ out_vectors,
    T* __restrict__ out_distances, int64_t out_cap, AmbiguousPair* __restrict__ ambig_out,
    int64_t ambig_cap, unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    const int32_t s_tile = s_tile_base + static_cast<int32_t>(blockIdx.y);
    const int32_t t_tile_end = min(static_cast<int32_t>(blockIdx.x + 1) * kBfTGroup, num_tiles);
    if (t_tile_end <= s_tile) {
        return;
    }
    const int32_t t_tile_start = max(static_cast<int32_t>(blockIdx.x) * kBfTGroup, s_tile);

    const int tx = static_cast<int>(threadIdx.x);
    const int32_t s_base = s_tile * kBfTile;
    int32_t s_idx[kBfSPerThread];
    float sx[kBfSPerThread];
    float sy[kBfSPerThread];
    float sz[kBfSPerThread];
    bool any_valid = false;
#pragma unroll
    for (int u = 0; u < kBfSPerThread; ++u) {
        const int32_t s = s_base + u * kBfThreads + tx;
        s_idx[u] = s;
        if (s < count) {
            const float4 sf = fmid[s];
            sx[u] = sf.x;
            sy[u] = sf.y;
            sz[u] = sf.z;
            any_valid = true;
        } else {
            sx[u] = 0.0f;
            sy[u] = 0.0f;
            sz[u] = 0.0f;
        }
    }

    __shared__ float tx_sh[kBfTile];
    __shared__ float ty_sh[kBfTile];
    __shared__ float tz_sh[kBfTile];

    const float rej_r2 = params.fast_reject_r2;
    const float acc_r2 = params.fast_accept_r2;
    const bool need_geom = params.need_vectors || params.need_distances;
    const int64_t zshift[3] = {0, 0, 0};

    auto handle_hit = [&](int32_t s, int32_t t, float d2) -> bool {
        bool defer_ambig = !(d2 < acc_r2);
        T d_out[3] = {T{0}, T{0}, T{0}};
        T dist_out = T{0};
        if (!defer_ambig && need_geom) {
            const int64_t s64 = static_cast<int64_t>(s);
            const int64_t t64 = static_cast<int64_t>(t);
            const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1], positions[3 * s64 + 2]};
            const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1], positions[3 * t64 + 2]};
            if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, zshift, true, d_out, dist_out,
                                              params.need_distances)) {
                defer_ambig = true;
            }
        }
        if (!defer_ambig) {
            if constexpr (HalfList) {
                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                if (pos < static_cast<unsigned long long>(out_cap)) {
                    write_soa_edge_vals<T>(params, s, t, zshift, d_out, dist_out, pos, out_source,
                                           out_target, nullptr, out_vectors, out_distances,
                                           bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                    return false;
                }
            } else {
                const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                    write_soa_pair_vals<T>(params, s, t, zshift, d_out, dist_out, pos, out_source,
                                           out_target, nullptr, out_vectors, out_distances,
                                           bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                    return false;
                }
            }
        } else {
            const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
            if (pos < static_cast<unsigned long long>(ambig_cap)) {
                ambig_out[pos] = AmbiguousPair{s, t, {0, 0, 0}, HalfList ? 0U : 1U};
            } else {
                atomicExch(&status[3], 1ULL);
                return false;
            }
        }
        return true;
    };

    for (int32_t t_tile = t_tile_start; t_tile < t_tile_end; ++t_tile) {
        const int32_t t_base = t_tile * kBfTile;
        const int32_t t_len = static_cast<int32_t>(
            min(static_cast<int64_t>(kBfTile), count - static_cast<int64_t>(t_base)));
#pragma unroll
        for (int u = 0; u < kBfSPerThread; ++u) {
            const int j = u * kBfThreads + tx;
            if (j < t_len) {
                const float4 tf = fmid[t_base + j];
                tx_sh[j] = tf.x;
                ty_sh[j] = tf.y;
                tz_sh[j] = tf.z;
            }
        }
        __syncthreads();

        if (any_valid) {
            const bool diag = (t_tile == s_tile);
            const bool full4 = (s_idx[kBfSPerThread - 1] < count);
            if (!diag && full4) {
#pragma unroll 4
                for (int j = 0; j < t_len; ++j) {
                    const float txv = tx_sh[j];
                    const float tyv = ty_sh[j];
                    const float tzv = tz_sh[j];
                    const float dx0 = txv - sx[0], dy0 = tyv - sy[0], dz0 = tzv - sz[0];
                    const float d0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                    const float dx1 = txv - sx[1], dy1 = tyv - sy[1], dz1 = tzv - sz[1];
                    const float d1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
                    const float dx2 = txv - sx[2], dy2 = tyv - sy[2], dz2 = tzv - sz[2];
                    const float d2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
                    const float dx3 = txv - sx[3], dy3 = tyv - sy[3], dz3 = tzv - sz[3];
                    const float d3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3;
                    if (fminf(fminf(d0, d1), fminf(d2, d3)) > rej_r2) {
                        continue;
                    }
                    const int32_t t = t_base + j;
                    if (d0 <= rej_r2 && !handle_hit(s_idx[0], t, d0)) {
                        break;
                    }
                    if (d1 <= rej_r2 && !handle_hit(s_idx[1], t, d1)) {
                        break;
                    }
                    if (d2 <= rej_r2 && !handle_hit(s_idx[2], t, d2)) {
                        break;
                    }
                    if (d3 <= rej_r2 && !handle_hit(s_idx[3], t, d3)) {
                        break;
                    }
                }
            } else {
                for (int u = 0; u < kBfSPerThread; ++u) {
                    const int32_t s = s_idx[u];
                    if (s >= count) {
                        continue;
                    }
                    const int j_start = diag ? (u * kBfThreads + tx + 1) : 0;
                    for (int j = j_start; j < t_len; ++j) {
                        const float dx = tx_sh[j] - sx[u];
                        const float dy = ty_sh[j] - sy[u];
                        const float dz = tz_sh[j] - sz[u];
                        const float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= rej_r2 && !handle_hit(s, t_base + j, d2)) {
                            break;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <class T>
__global__ void prepare_tc_0p_kernel(const T* __restrict__ positions, int64_t count, double origin0,
                                     double origin1, double origin2, double inv_scale,
                                     __half* __restrict__ h6_out, float* __restrict__ norm2_out,
                                     TcPrepSummary* __restrict__ summary) {
    TcPrepAcc acc{0.0, 0.0, 0};
    const double orig[3] = {origin0, origin1, origin2};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        double err2 = 0.0;
        double norm2 = 0.0;
        double abs_norm2 = 0.0;
        bool ok = true;
        __half h0[3];
        __half h1[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double p = static_cast<double>(positions[3 * i + c]);
            const double ulo = __dmul_rd(__dsub_rd(p, orig[c]), inv_scale);
            const double uhi = __dmul_ru(__dsub_ru(p, orig[c]), inv_scale);
            if (!isfinite(ulo) || !isfinite(uhi) || fabs(ulo) > 64.0 || fabs(uhi) > 64.0) {
                ok = false;
                break;
            }
            const double mid = 0.5 * ulo + 0.5 * uhi;
            const __half hc0 = __float2half(static_cast<float>(mid));
            const double q0 = static_cast<double>(__half2float(hc0));
            const __half hc1 = __float2half(static_cast<float>(mid - q0));
            const double q1 = static_cast<double>(__half2float(hc1));
            const double q = q0 + q1;
            const double aq = fabs(q0) + fabs(q1);
            h0[c] = hc0;
            h1[c] = hc1;
            const double e = fmax(0.0, fmax(__dsub_ru(q, ulo), __dsub_ru(uhi, q)));
            err2 = __fma_ru(e, e, err2);
            norm2 = __fma_rn(q, q, norm2);
            abs_norm2 = __fma_ru(aq, aq, abs_norm2);
        }
        if (!ok || !isfinite(err2) || !isfinite(norm2) || !isfinite(abs_norm2)) {
            acc.fallback = 1;
            continue;
        }
        const double delta = __dsqrt_ru(err2);
        h6_out[6 * i + 0] = h0[0];
        h6_out[6 * i + 1] = h0[1];
        h6_out[6 * i + 2] = h0[2];
        h6_out[6 * i + 3] = h1[0];
        h6_out[6 * i + 4] = h1[1];
        h6_out[6 * i + 5] = h1[2];
        norm2_out[i] = static_cast<float>(norm2);
        acc.max_delta = fmax(acc.max_delta, delta);
        acc.max_norm2 = fmax(acc.max_norm2, fmax(norm2, abs_norm2));
    }
    using BlockReduce = cub::BlockReduce<TcPrepAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const TcPrepAcc reduced = BlockReduce(smem).Reduce(acc, TcPrepOp{});
    if (threadIdx.x == 0) {
        if (reduced.fallback) {
            atomicExch(&summary->fallback, 1);
        }
        if (isfinite(reduced.max_delta)) {
            atomicMax(&summary->max_delta_ord, double_to_ordered(reduced.max_delta));
        }
        if (isfinite(reduced.max_norm2)) {
            atomicMax(&summary->max_norm2_ord, double_to_ordered(reduced.max_norm2));
        }
    }
}

// 4-warp shared-memory 2-term FP16 Ozaki/Dekker WMMA Tensor Core upper-triangle
// direct-emit kernel. Global power-of-two scaling pre-splits coordinates once in
// O(N); each warp holds its 16x16 source fragment in Tensor Core registers
// across 1024 targets and screens 256 pairs per wmma::mma_sync (~22-bit inner
// product accuracy) with proven conservative bounds.
template <class T, bool HalfList>
__global__ void tensor_core_0p_wmma_kernel(
    const T* __restrict__ positions, const __half* __restrict__ tc_h6,
    const float* __restrict__ tc_norm2, int64_t count, int32_t num_tiles, int32_t s_tile_base,
    float tc_rej_r2, float tc_acc_r2, DenseSearchParams params, int64_t* __restrict__ out_source,
    int64_t* __restrict__ out_target, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int32_t s_tile = s_tile_base + static_cast<int32_t>(blockIdx.y);
    const int32_t t_tile_end = min(static_cast<int32_t>(blockIdx.x + 1) * kTcTGroup, num_tiles);
    if (t_tile_end <= s_tile) {
        return;
    }
    const int32_t t_tile_start = max(static_cast<int32_t>(blockIdx.x) * kTcTGroup, s_tile);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int32_t s_block_base = s_tile * kTcS;
    const int32_t s_warp_base = s_block_base + warp_id * 16;

    __shared__ alignas(16) __half a_sh[4][256];
    __shared__ alignas(16) __half b_sh[kTcS][16];
    __shared__ alignas(16) float c_sh[4][256];
    __shared__ float s_n2_sh[4][16];
    __shared__ float t_n2_sh[kTcS];

    const __half zero_h = __float2half(0.0f);
    for (int idx = lane; idx < 256; idx += 32) {
        a_sh[warp_id][idx] = zero_h;
    }
    __syncwarp();
    if (lane < 16) {
        const int32_t s = s_warp_base + lane;
        if (s < count) {
            const int64_t base = 6 * static_cast<int64_t>(s);
            const __half sh0_0 = tc_h6[base + 0];
            const __half sh0_1 = tc_h6[base + 1];
            const __half sh0_2 = tc_h6[base + 2];
            const __half sh1_0 = tc_h6[base + 3];
            const __half sh1_1 = tc_h6[base + 4];
            const __half sh1_2 = tc_h6[base + 5];
            a_sh[warp_id][lane * 16 + 0] = sh0_0;
            a_sh[warp_id][lane * 16 + 1] = sh0_1;
            a_sh[warp_id][lane * 16 + 2] = sh0_2;
            a_sh[warp_id][lane * 16 + 3] = sh0_0;
            a_sh[warp_id][lane * 16 + 4] = sh0_1;
            a_sh[warp_id][lane * 16 + 5] = sh0_2;
            a_sh[warp_id][lane * 16 + 6] = sh1_0;
            a_sh[warp_id][lane * 16 + 7] = sh1_1;
            a_sh[warp_id][lane * 16 + 8] = sh1_2;
            a_sh[warp_id][lane * 16 + 9] = sh1_0;
            a_sh[warp_id][lane * 16 + 10] = sh1_1;
            a_sh[warp_id][lane * 16 + 11] = sh1_2;
            s_n2_sh[warp_id][lane] = tc_norm2[s];
        } else {
            s_n2_sh[warp_id][lane] = 0.0f;
        }
    }
    __syncwarp();

    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::load_matrix_sync(frag_a, &a_sh[warp_id][0], 16);

    const int64_t zshift[3] = {0, 0, 0};

    for (int32_t t_tile = t_tile_start; t_tile < t_tile_end; ++t_tile) {
        const int32_t t_block_base = t_tile * kTcS;
        __half* b_flat = &b_sh[0][0];
        for (int idx = tid; idx < kTcS * 16; idx += 128) {
            b_flat[idx] = zero_h;
        }
        __syncthreads();
        if (tid < kTcS) {
            const int32_t t = t_block_base + tid;
            if (t < count) {
                const int64_t base = 6 * static_cast<int64_t>(t);
                const __half th0_0 = tc_h6[base + 0];
                const __half th0_1 = tc_h6[base + 1];
                const __half th0_2 = tc_h6[base + 2];
                const __half th1_0 = tc_h6[base + 3];
                const __half th1_1 = tc_h6[base + 4];
                const __half th1_2 = tc_h6[base + 5];
                b_sh[tid][0] = th0_0;
                b_sh[tid][1] = th0_1;
                b_sh[tid][2] = th0_2;
                b_sh[tid][3] = th1_0;
                b_sh[tid][4] = th1_1;
                b_sh[tid][5] = th1_2;
                b_sh[tid][6] = th0_0;
                b_sh[tid][7] = th0_1;
                b_sh[tid][8] = th0_2;
                b_sh[tid][9] = th1_0;
                b_sh[tid][10] = th1_1;
                b_sh[tid][11] = th1_2;
                t_n2_sh[tid] = tc_norm2[t];
            } else {
                t_n2_sh[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (s_warp_base < count) {
            for (int sub = 0; sub < 4; ++sub) {
                const int32_t t_sub_base = t_block_base + sub * 16;
                if (t_sub_base >= count || t_sub_base + 15 <= s_warp_base) {
                    continue;
                }
                wmma::fill_fragment(frag_c, 0.0f);
                wmma::load_matrix_sync(frag_b, &b_sh[sub * 16][0], 16);
                wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
                wmma::store_matrix_sync(&c_sh[warp_id][0], frag_c, 16, wmma::mem_row_major);
                __syncwarp();

                for (int idx = lane; idx < 256; idx += 32) {
                    const int i = idx >> 4;
                    const int j = idx & 15;
                    const int32_t s = s_warp_base + i;
                    const int32_t t = t_sub_base + j;
                    if (s >= t || t >= count) {
                        continue;
                    }
                    const float d2 =
                        (s_n2_sh[warp_id][i] + t_n2_sh[sub * 16 + j]) - 2.0f * c_sh[warp_id][idx];
                    if (d2 > tc_rej_r2) {
                        continue;
                    }
                    bool defer_ambig = !(d2 < tc_acc_r2);
                    T d_out[3] = {T{0}, T{0}, T{0}};
                    T dist_out = T{0};
                    if (!defer_ambig && (params.need_vectors || params.need_distances)) {
                        const int64_t s64 = static_cast<int64_t>(s);
                        const int64_t t64 = static_cast<int64_t>(t);
                        const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1],
                                           positions[3 * s64 + 2]};
                        const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                           positions[3 * t64 + 2]};
                        if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, zshift, true, d_out,
                                                          dist_out, params.need_distances)) {
                            defer_ambig = true;
                        }
                    }
                    if (!defer_ambig) {
                        if constexpr (HalfList) {
                            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                write_soa_edge_vals<T>(params, s, t, zshift, d_out, dist_out, pos,
                                                       out_source, out_target, nullptr, out_vectors,
                                                       out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                break;
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                            if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                write_soa_pair_vals<T>(params, s, t, zshift, d_out, dist_out, pos,
                                                       out_source, out_target, nullptr, out_vectors,
                                                       out_distances, bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                break;
                            }
                        }
                    } else {
                        const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                        if (pos < static_cast<unsigned long long>(ambig_cap)) {
                            ambig_out[pos] = AmbiguousPair{s, t, {0, 0, 0}, HalfList ? 0U : 1U};
                        } else {
                            atomicExch(&status[3], 1ULL);
                            break;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)positions;
    (void)tc_h6;
    (void)tc_norm2;
    (void)count;
    (void)num_tiles;
    (void)tc_rej_r2;
    (void)tc_acc_r2;
    (void)params;
    (void)out_source;
    (void)out_target;
    (void)out_vectors;
    (void)out_distances;
    (void)out_cap;
    (void)ambig_out;
    (void)ambig_cap;
    (void)status;
    (void)bad_shift;
#endif
}

template <class T>
__global__ void prepare_tc_s8_0p_kernel(const T* __restrict__ positions, int64_t count,
                                        int64_t pad_count, double origin0, double origin1,
                                        double origin2, float origin_f0, float origin_f1,
                                        float origin_f2, float scale_q_f, int32_t r_rej2,
                                        float4* __restrict__ fmid_out, uint4* __restrict__ tc_a_out,
                                        uint4* __restrict__ tc_b_out) {
    const uint4 dummy_a = pack_tc_s8_dummy_a();
    const uint4 dummy_b = pack_tc_s8_dummy_b();
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pad_count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (i < count) {
            float fx, fy, fz;
            if constexpr (std::is_same_v<T, float>) {
                fx = positions[3 * i] - origin_f0;
                fy = positions[3 * i + 1] - origin_f1;
                fz = positions[3 * i + 2] - origin_f2;
            } else {
                fx = static_cast<float>(positions[3 * i] - origin0);
                fy = static_cast<float>(positions[3 * i + 1] - origin1);
                fz = static_cast<float>(positions[3 * i + 2] - origin2);
            }
            fmid_out[i] = make_float4(fx, fy, fz, 0.0f);
            const int8_t qx =
                static_cast<int8_t>(max(-127, min(127, __float2int_rn(fx * scale_q_f))));
            const int8_t qy =
                static_cast<int8_t>(max(-127, min(127, __float2int_rn(fy * scale_q_f))));
            const int8_t qz =
                static_cast<int8_t>(max(-127, min(127, __float2int_rn(fz * scale_q_f))));
            tc_a_out[i] = pack_tc_s8_a_row(qx, qy, qz, r_rej2);
            tc_b_out[i] = pack_tc_s8_b_col(qx, qy, qz);
        } else {
            tc_a_out[i] = dummy_a;
            tc_b_out[i] = dummy_b;
        }
    }
}

template <class T, bool HalfList>
__device__ __noinline__ bool
tc_s8_0p_handle_hit(int32_t s, int32_t t, const T* __restrict__ positions,
                    const float4* __restrict__ fmid, const DenseSearchParams& params,
                    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
                    T* __restrict__ out_vectors, T* __restrict__ out_distances, int64_t out_cap,
                    AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
                    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    const float4 sf = fmid[s];
    const float4 tf = fmid[t];
    const float dx = tf.x - sf.x;
    const float dy = tf.y - sf.y;
    const float dz = tf.z - sf.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > params.fast_reject_r2) {
        return true;
    }
    const int64_t zshift[3] = {0, 0, 0};
    bool defer_ambig = !(d2 < params.fast_accept_r2);
    T d_out[3] = {T{0}, T{0}, T{0}};
    T dist_out = T{0};
    if (!defer_ambig && (params.need_vectors || params.need_distances)) {
        const int64_t s64 = static_cast<int64_t>(s);
        const int64_t t64 = static_cast<int64_t>(t);
        const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1], positions[3 * s64 + 2]};
        const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1], positions[3 * t64 + 2]};
        if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, zshift, true, d_out, dist_out,
                                          params.need_distances)) {
            defer_ambig = true;
        }
    }
    if (!defer_ambig) {
        if constexpr (HalfList) {
            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
            if (pos < static_cast<unsigned long long>(out_cap)) {
                write_soa_edge_vals<T>(params, s, t, zshift, d_out, dist_out, pos, out_source,
                                       out_target, nullptr, out_vectors, out_distances, bad_shift);
            } else {
                atomicExch(&status[3], 1ULL);
                return false;
            }
        } else {
            const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
            if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                write_soa_pair_vals<T>(params, s, t, zshift, d_out, dist_out, pos, out_source,
                                       out_target, nullptr, out_vectors, out_distances, bad_shift);
            } else {
                atomicExch(&status[3], 1ULL);
                return false;
            }
        }
    } else {
        const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
        if (pos < static_cast<unsigned long long>(ambig_cap)) {
            ambig_out[pos] = AmbiguousPair{s, t, {0, 0, 0}, HalfList ? 0U : 1U};
        } else {
            atomicExch(&status[3], 1ULL);
            return false;
        }
    }
    return true;
}

// 4-warp exact-integer INT8 Tensor Core (m16n8k32.row.col.s32.s8.s8.s32)
// upper-triangle brute-force kernel:
// - Each warp holds 64 sources (4 x m16) directly in registers (8 uint32_t).
// - Streams 256 targets/tile (4 KiB SMEM), 4 MMAs (512 pairs) per single
//   __any_sync(min <= 0) warp skip with zero SMEM accumulator round-trip.
// - Cold hit path is __noinline__ to keep the hot MMA loop at low register
//   pressure and high SM occupancy.
template <class T, bool HalfList>
__global__ void __launch_bounds__(128, 6)
    tensor_core_0p_s8_kernel(const T* __restrict__ positions, const float4* __restrict__ fmid,
                             const uint4* __restrict__ tc_a, const uint4* __restrict__ tc_b,
                             int64_t count, int32_t num_tiles, int32_t s_tile_base,
                             DenseSearchParams params, int64_t* __restrict__ out_source,
                             int64_t* __restrict__ out_target, T* __restrict__ out_vectors,
                             T* __restrict__ out_distances, int64_t out_cap,
                             AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
                             unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t s_tile = s_tile_base + static_cast<int32_t>(blockIdx.y);
    const int32_t t_tile_end = min(static_cast<int32_t>(blockIdx.x + 1) * kTcS8TGroup, num_tiles);
    if (t_tile_end <= s_tile) {
        return;
    }
    const int32_t t_tile_start = max(static_cast<int32_t>(blockIdx.x) * kTcS8TGroup, s_tile);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = lane >> 2;
    const int col0 = (lane & 3) * 2;
    const int32_t s_warp_base = s_tile * kTcS8Tile + warp * 64;

    uint32_t a0[4];
    uint32_t a1[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t* au = reinterpret_cast<const uint32_t*>(tc_a + s_warp_base + m * 16);
        a0[m] = au[lane];
        a1[m] = au[lane + 32];
    }

    __shared__ alignas(16) uint4 b_sh[kTcS8Tile];

    bool warp_aborted = false;
    for (int32_t t_tile = t_tile_start; t_tile < t_tile_end; ++t_tile) {
        const int32_t t_block_base = t_tile * kTcS8Tile;
        b_sh[tid] = tc_b[t_block_base + tid];
        b_sh[tid + 128] = tc_b[t_block_base + tid + 128];
        __syncthreads();

        if (!warp_aborted && s_warp_base < count) {
            const uint32_t* b_u32 = reinterpret_cast<const uint32_t*>(b_sh);
            const int nb_start = (t_tile == s_tile) ? (warp * 8) : 0;
            const int nb_end =
                min(32, static_cast<int>((count - static_cast<int64_t>(t_block_base) + 7) >> 3));
            for (int nb = nb_start; nb < nb_end && !warp_aborted; ++nb) {
                const uint32_t b0 = b_u32[nb * 32 + lane];
                int32_t c0[4], c1[4], c2[4], c3[4];
                mma_m16n8k32_s8(a0[0], a1[0], b0, c0[0], c0[1], c0[2], c0[3]);
                mma_m16n8k32_s8(a0[1], a1[1], b0, c1[0], c1[1], c1[2], c1[3]);
                mma_m16n8k32_s8(a0[2], a1[2], b0, c2[0], c2[1], c2[2], c2[3]);
                mma_m16n8k32_s8(a0[3], a1[3], b0, c3[0], c3[1], c3[2], c3[3]);

                const int32_t m0 = min(min(c0[0], c0[1]), min(c0[2], c0[3]));
                const int32_t m1 = min(min(c1[0], c1[1]), min(c1[2], c1[3]));
                const int32_t m2 = min(min(c2[0], c2[1]), min(c2[2], c2[3]));
                const int32_t m3 = min(min(c3[0], c3[1]), min(c3[2], c3[3]));
                const int32_t m_all = min(min(m0, m1), min(m2, m3));
                if (!__any_sync(0xffffffffu, m_all <= 0)) {
                    continue;
                }
                const int32_t t_sub_base = t_block_base + nb * 8;
                const int32_t t0 = t_sub_base + col0;
                const int32_t t1 = t0 + 1;
                bool lane_aborted = false;
#pragma unroll 1
                for (int m = 0; m < 4 && !lane_aborted; ++m) {
                    const int32_t mv = (m == 0) ? m0 : ((m == 1) ? m1 : ((m == 2) ? m2 : m3));
                    if (mv > 0) {
                        continue;
                    }
                    const int32_t v0 =
                        (m == 0) ? c0[0] : ((m == 1) ? c1[0] : ((m == 2) ? c2[0] : c3[0]));
                    const int32_t v1 =
                        (m == 0) ? c0[1] : ((m == 1) ? c1[1] : ((m == 2) ? c2[1] : c3[1]));
                    const int32_t v2 =
                        (m == 0) ? c0[2] : ((m == 1) ? c1[2] : ((m == 2) ? c2[2] : c3[2]));
                    const int32_t v3 =
                        (m == 0) ? c0[3] : ((m == 1) ? c1[3] : ((m == 2) ? c2[3] : c3[3]));
                    const int32_t s0 = s_warp_base + m * 16 + row0;
                    const int32_t s1 = s0 + 8;
                    if (v0 <= 0 && s0 < t0 && t0 < count &&
                        !tc_s8_0p_handle_hit<T, HalfList>(
                            s0, t0, positions, fmid, params, out_source, out_target, out_vectors,
                            out_distances, out_cap, ambig_out, ambig_cap, status, bad_shift)) {
                        lane_aborted = true;
                    }
                    if (!lane_aborted && v1 <= 0 && s0 < t1 && t1 < count &&
                        !tc_s8_0p_handle_hit<T, HalfList>(
                            s0, t1, positions, fmid, params, out_source, out_target, out_vectors,
                            out_distances, out_cap, ambig_out, ambig_cap, status, bad_shift)) {
                        lane_aborted = true;
                    }
                    if (!lane_aborted && v2 <= 0 && s1 < t0 && t0 < count &&
                        !tc_s8_0p_handle_hit<T, HalfList>(
                            s1, t0, positions, fmid, params, out_source, out_target, out_vectors,
                            out_distances, out_cap, ambig_out, ambig_cap, status, bad_shift)) {
                        lane_aborted = true;
                    }
                    if (!lane_aborted && v3 <= 0 && s1 < t1 && t1 < count &&
                        !tc_s8_0p_handle_hit<T, HalfList>(
                            s1, t1, positions, fmid, params, out_source, out_target, out_vectors,
                            out_distances, out_cap, ambig_out, ambig_cap, status, bad_shift)) {
                        lane_aborted = true;
                    }
                }
                if (__any_sync(0xffffffffu, lane_aborted)) {
                    warp_aborted = true;
                }
            }
        }
        __syncthreads();
    }
#else
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        atomicExch(bad_shift, -2);
    }
    (void)positions;
    (void)fmid;
    (void)tc_a;
    (void)tc_b;
    (void)count;
    (void)num_tiles;
    (void)s_tile_base;
    (void)params;
    (void)out_source;
    (void)out_target;
    (void)out_vectors;
    (void)out_distances;
    (void)out_cap;
    (void)ambig_out;
    (void)ambig_cap;
    (void)status;
#endif
}

template <Coordinate T, class Sink>
bool try_run_gpu_quadratic_0p(const T* d_pos_ptr, size_t count, const std::array<double, 9>& cell,
                              const double src_min[3], const double src_max[3], int64_t offset,
                              const SearchOptions& options, bool single_batch,
                              DeviceStorage& storage, cudaStream_t stream,
                              GpuStep3Timer& step3_timer, Sink& sink, bool& gpu_sorted) {
    const bool use_tc = options.tensor_core;
    require_search(static_cast<uint64_t>(count) <= options.budget.nodes,
                   "resource limit exceeded: target-image nodes");

    double origin[3];
    float origin_f[3];
    double max_abs = options.cutoff;
    for (int c = 0; c < 3; ++c) {
        const double mid = 0.5 * (src_min[c] + src_max[c]);
        origin_f[c] = static_cast<float>(mid);
        origin[c] = static_cast<double>(origin_f[c]);
        max_abs = std::max(
            max_abs, std::max(std::abs(src_min[c] - origin[c]), std::abs(src_max[c] - origin[c])));
    }
    if (!std::isfinite(max_abs) || max_abs <= 0.0 || max_abs > 0x1p21) {
        return false;
    }

    const uint64_t remaining_budget =
        static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
    constexpr uint64_t kMaxBatchEdges = 1ULL << 24;
    const uint64_t desired_cap =
        std::max<uint64_t>(uint64_t{1} << 20, std::min<uint64_t>(count * 16ULL, kMaxBatchEdges));
    const int64_t out_cap = static_cast<int64_t>(std::min<uint64_t>(
        std::max<uint64_t>(remaining_budget, 1ULL), std::min(desired_cap, kMaxBatchEdges)));
    const int64_t ambig_cap = std::min<int64_t>(out_cap, 1 << 18);

    DenseSearchParams sp{};
    std::copy(cell.begin(), cell.end(), sp.cell);
    for (int i = 0; i < 9; ++i) {
        sp.cell_f[i] = static_cast<float>(cell[i]);
    }
    sp.cutoff = options.cutoff;
    sp.structure_offset = offset;
    sp.periodic = false;
    sp.half_list = options.half_list;
    sp.include_self = options.include_self;
    sp.need_vectors = options.vectors;
    sp.need_distances = options.distances;

    const unsigned atom_blocks = static_cast<unsigned>((count + kBlock - 1) / kBlock);

    bool use_tc_s8 = false;
    float s8_scale_q_f = 0.0f;
    int32_t s8_r_rej2 = 0;
    const double max_err_0p = 0x1p-24 * max_abs + 0x1p-140;
    {
        float r_pad_f = 0.0f;
        build_fp32_screen_params(max_err_0p, max_abs, options.cutoff, r_pad_f, sp.fast_fp32,
                                 sp.fast_reject_r2, sp.fast_accept_r2);
    }
    if (use_tc && sp.fast_fp32 && device_supports_tc_s8()) {
        const float sq_f = static_cast<float>(126.0 / max_abs);
        const double sq_d = static_cast<double>(sq_f);
        if (std::isfinite(sq_f) && sq_f > 0.0f && sq_d * max_abs <= 126.5) {
            const double eps_q = 0.5 + max_err_0p * sq_d + 0x1p-24 * 127.0 + 0x1p-16;
            const double r_rej_q = options.cutoff * sq_d + 3.4642 * eps_q;
            const double r_rej2_d = std::ceil(r_rej_q * r_rej_q * (1.0 + 0x1p-36));
            if (std::isfinite(r_rej2_d) && r_rej2_d >= 0.0 && r_rej2_d <= 64514.0) {
                use_tc_s8 = true;
                s8_scale_q_f = sq_f;
                s8_r_rej2 = static_cast<int32_t>(r_rej2_d);
            }
        }
    }

    const size_t s8_pad_count =
        use_tc_s8 ? (((count + kTcS8Tile - 1) / kTcS8Tile) * kTcS8Tile) : 0U;
    DeviceBuffer<float4> d_fmid(storage, (!use_tc || use_tc_s8) ? count : 0);
    DeviceBuffer<uint4> d_tc_a(storage, s8_pad_count);
    DeviceBuffer<uint4> d_tc_b(storage, s8_pad_count);
    DeviceBuffer<__half> d_tc_h6(storage, (use_tc && !use_tc_s8) ? 6 * count : 0);
    DeviceBuffer<float> d_tc_norm2(storage, (use_tc && !use_tc_s8) ? count : 0);
    float tc_rej_r2 = 0.0f;
    float tc_acc_r2 = -1.0f;

    if (!use_tc) {
        if (!sp.fast_fp32) {
            return false;
        }
        prepare_fmid_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), origin[0], origin[1], origin[2], origin_f[0],
            origin_f[1], origin_f[2], d_fmid.data());
        check(cudaGetLastError(), "launch CUDA brute-force FP32 prep");
    } else if (use_tc_s8) {
        const unsigned pad_blocks = static_cast<unsigned>((s8_pad_count + kBlock - 1) / kBlock);
        prepare_tc_s8_0p_kernel<T><<<pad_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), static_cast<int64_t>(s8_pad_count), origin[0],
            origin[1], origin[2], origin_f[0], origin_f[1], origin_f[2], s8_scale_q_f, s8_r_rej2,
            d_fmid.data(), d_tc_a.data(), d_tc_b.data());
        check(cudaGetLastError(), "launch CUDA Tensor Core INT8 prep");
    } else {
        const int exponent = std::ilogb(max_abs) - 4;
        if (exponent < -100 || exponent > 100) {
            return false;
        }
        const double inv_scale = std::ldexp(1.0, -exponent);
        const double scaled_r = options.cutoff * inv_scale;
        if (!std::isfinite(inv_scale) || inv_scale <= 0.0 || !std::isfinite(scaled_r) ||
            scaled_r < 0x1p-20 || scaled_r > 0x1p12) {
            return false;
        }
        DeviceBuffer<TcPrepSummary> d_tc_sum(storage, 1);
        TcPrepSummary init_sum{double_to_ordered(0.0), double_to_ordered(0.0), 0};
        upload(d_tc_sum.data(), std::span<const TcPrepSummary>(&init_sum, 1), stream);
        prepare_tc_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), origin[0], origin[1], origin[2], inv_scale,
            d_tc_h6.data(), d_tc_norm2.data(), d_tc_sum.data());
        check(cudaGetLastError(), "launch CUDA Tensor Core FP16 prep");
        TcPrepSummary tc_sum{};
        download(std::span<TcPrepSummary>(&tc_sum, 1), d_tc_sum.data(), stream);
        finish(stream);
        if (tc_sum.fallback != 0) {
            return false;
        }
        const double max_delta = ordered_to_double(tc_sum.max_delta_ord);
        const double max_norm2 = ordered_to_double(tc_sum.max_norm2_ord);
        if (!std::isfinite(max_delta) || !std::isfinite(max_norm2) || max_norm2 > 2.0e4) {
            return false;
        }
        const double delta2 = 2.0 * max_delta * (1.0 + 0x1p-40) + 0x1p-40;
        const double mma_err = 64.0 * 0x1p-23 * std::max(max_norm2, 1.0) + 1.0e-12;
        const double d2_err = 2.0 * mma_err + 32.0 * 0x1p-23 * std::max(max_norm2, 1.0) + 1.0e-6;
        const double r_hi = scaled_r + delta2;
        const double rej_d = r_hi * r_hi * (1.0 + 0x1p-20) + d2_err;
        if (!std::isfinite(rej_d) || rej_d > 1.0e35) {
            return false;
        }
        tc_rej_r2 =
            std::nextafter(static_cast<float>(rej_d), std::numeric_limits<float>::infinity());
        if (!std::isfinite(tc_rej_r2)) {
            return false;
        }
        if (scaled_r > delta2) {
            const double r_lo = scaled_r - delta2;
            const double acc_d = r_lo * r_lo * (1.0 - 0x1p-20) - d2_err;
            if (std::isfinite(acc_d) && acc_d > 0.0) {
                tc_acc_r2 = std::nextafter(static_cast<float>(acc_d),
                                           -std::numeric_limits<float>::infinity());
            }
        }
    }

    DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int32_t> d_out_shifts(storage, 0);
    DeviceBuffer<T> d_out_vectors(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_distances(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
    DeviceBuffer<unsigned long long> d_status(storage, 6);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
          "clear CUDA quadratic search status");
    check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream), "clear CUDA shift status");

    if (options.include_self) {
        emit_self_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), sp, d_out_source.data(), d_out_target.data(),
            d_out_vectors.data(), d_out_distances.data(), out_cap, d_status.data(),
            d_bad_shift.data());
        check(cudaGetLastError(), "launch CUDA self-edge emit");
    }

    constexpr int32_t kMaxGridY = 65535;
    if (!use_tc) {
        const int32_t num_tiles = static_cast<int32_t>((count + kBfTile - 1) / kBfTile);
        const int32_t num_t_groups = (num_tiles + kBfTGroup - 1) / kBfTGroup;
        for (int32_t s_base = 0; s_base < num_tiles; s_base += kMaxGridY) {
            const int32_t chunk_y = std::min(kMaxGridY, num_tiles - s_base);
            const dim3 grid(static_cast<unsigned>(num_t_groups), static_cast<unsigned>(chunk_y));
            if (options.half_list) {
                brute_force_0p_tiled_kernel<T, true><<<grid, kBfThreads, 0, stream>>>(
                    d_pos_ptr, d_fmid.data(), static_cast<int64_t>(count), num_tiles, s_base, sp,
                    d_out_source.data(), d_out_target.data(), d_out_vectors.data(),
                    d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                    d_bad_shift.data());
            } else {
                brute_force_0p_tiled_kernel<T, false><<<grid, kBfThreads, 0, stream>>>(
                    d_pos_ptr, d_fmid.data(), static_cast<int64_t>(count), num_tiles, s_base, sp,
                    d_out_source.data(), d_out_target.data(), d_out_vectors.data(),
                    d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                    d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA shared-memory tiled brute-force search");
        }
    } else if (use_tc_s8) {
        const int32_t num_tiles = static_cast<int32_t>((count + kTcS8Tile - 1) / kTcS8Tile);
        const int32_t num_t_groups = (num_tiles + kTcS8TGroup - 1) / kTcS8TGroup;
        for (int32_t s_base = 0; s_base < num_tiles; s_base += kMaxGridY) {
            const int32_t chunk_y = std::min(kMaxGridY, num_tiles - s_base);
            const dim3 grid(static_cast<unsigned>(num_t_groups), static_cast<unsigned>(chunk_y));
            if (options.half_list) {
                tensor_core_0p_s8_kernel<T, true><<<grid, 128, 0, stream>>>(
                    d_pos_ptr, d_fmid.data(), d_tc_a.data(), d_tc_b.data(),
                    static_cast<int64_t>(count), num_tiles, s_base, sp, d_out_source.data(),
                    d_out_target.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                    d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            } else {
                tensor_core_0p_s8_kernel<T, false><<<grid, 128, 0, stream>>>(
                    d_pos_ptr, d_fmid.data(), d_tc_a.data(), d_tc_b.data(),
                    static_cast<int64_t>(count), num_tiles, s_base, sp, d_out_source.data(),
                    d_out_target.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                    d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA INT8 Tensor Core quadratic search");
        }
    } else {
        const int32_t num_tiles = static_cast<int32_t>((count + kTcS - 1) / kTcS);
        const int32_t num_t_groups = (num_tiles + kTcTGroup - 1) / kTcTGroup;
        for (int32_t s_base = 0; s_base < num_tiles; s_base += kMaxGridY) {
            const int32_t chunk_y = std::min(kMaxGridY, num_tiles - s_base);
            const dim3 grid(static_cast<unsigned>(num_t_groups), static_cast<unsigned>(chunk_y));
            if (options.half_list) {
                tensor_core_0p_wmma_kernel<T, true><<<grid, 128, 0, stream>>>(
                    d_pos_ptr, d_tc_h6.data(), d_tc_norm2.data(), static_cast<int64_t>(count),
                    num_tiles, s_base, tc_rej_r2, tc_acc_r2, sp, d_out_source.data(),
                    d_out_target.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                    d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            } else {
                tensor_core_0p_wmma_kernel<T, false><<<grid, 128, 0, stream>>>(
                    d_pos_ptr, d_tc_h6.data(), d_tc_norm2.data(), static_cast<int64_t>(count),
                    num_tiles, s_base, tc_rej_r2, tc_acc_r2, sp, d_out_source.data(),
                    d_out_target.data(), d_out_vectors.data(), d_out_distances.data(), out_cap,
                    d_ambig.data(), ambig_cap, d_status.data(), d_bad_shift.data());
            }
            check(cudaGetLastError(), "launch CUDA shared-memory WMMA Tensor Core search");
        }
    }

    PinnedCtrlPage ctrl_page(stream);
    auto& ctrl = ctrl_page.get();
    unsigned long long* status_host = ctrl.status;
    int& shift_err = ctrl.shift_err;
    download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
    download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
    finish(stream);

    if (status_host[3] != 0ULL) {
        if (status_host[2] > remaining_budget) {
            throw SearchError("resource limit exceeded: output edges");
        }
        return false;
    }
    if (status_host[1] > 0ULL) {
        const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
        const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
        refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
            d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(), d_out_target.data(),
            nullptr, d_out_vectors.data(), d_out_distances.data(), out_cap, d_status.data(),
            d_bad_shift.data());
        check(cudaGetLastError(), "launch CUDA quadratic exact refinement");
        download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
        download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
        finish(stream);
        if (status_host[3] != 0ULL) {
            if (status_host[2] > remaining_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            return false;
        }
    }
    require_search(shift_err != -2, "INT8 Tensor Core kernel was not compiled for sm_80+");
    require_search(shift_err == 0,
                   "a cell shift required by the neighbor list exceeds the int32 output range");
    require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");

    const uint64_t n64 = static_cast<uint64_t>(count);
    const uint64_t pair_cands =
        options.half_list ? (n64 * (n64 - 1ULL)) / 2ULL : n64 * (n64 - 1ULL);
    sink.diagnostics().images += 1ULL;
    sink.diagnostics().target_nodes = std::max<uint64_t>(sink.diagnostics().target_nodes, n64);
    sink.diagnostics().brute_force_sources += n64;
    if (use_tc) {
        sink.diagnostics().tensor_core_sources += n64;
    }
    sink.diagnostics().candidates += pair_cands + (options.include_self ? n64 : 0ULL);
    sink.diagnostics().exact_resolutions += status_host[4];

    const int64_t edge_count = static_cast<int64_t>(status_host[2]);
    if (single_batch && options.ordering != Ordering::unspecified) {
        gpu_sorted = sort_soa_on_device<T>(
            edge_count, options.ordering, offset + static_cast<int64_t>(count), true, d_out_source,
            d_out_target, d_out_shifts, d_out_vectors, d_out_distances, options.vectors,
            options.distances, storage, stream);
    }
    if constexpr (Sink::kIsDeviceSink) {
        const bool adopted =
            single_batch && sink.try_adopt(edge_count, d_out_source, d_out_target, d_out_shifts,
                                           false, d_out_vectors, d_out_distances, options.vectors,
                                           options.distances, storage, stream);
        if (!adopted) {
            sink.receive(edge_count, d_out_source.data(), d_out_target.data(), nullptr,
                         options.vectors ? d_out_vectors.data() : nullptr,
                         options.distances ? d_out_distances.data() : nullptr, storage, stream);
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
    return true;
}

template <class T, bool HalfList>
__global__ void brute_force_periodic_kernel(
    const T* __restrict__ positions, const float4* __restrict__ w_f4,
    const int4* __restrict__ wraps4, int64_t count, int64_t first_s, int64_t batch_s,
    const GpuImage* __restrict__ images, int num_images, DenseSearchParams params,
    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    int64_t visited = 0;
    const int64_t total_work = batch_s * static_cast<int64_t>(num_images);
    const float rej_r2 = params.fast_reject_r2;
    const float acc_r2 = params.fast_accept_r2;
    const bool use_fp32 = params.fast_fp32;

    for (int64_t work = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         work < total_work; work += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int32_t s = static_cast<int32_t>(first_s + work / num_images);
        const int img_idx = static_cast<int>(work % num_images);
        const GpuImage im = images[img_idx];
        const int64_t s64 = static_cast<int64_t>(s);
        const float4 sf = w_f4[s64];
        const int4 sw = wraps4[s64];

        for (int32_t t = 0; t < static_cast<int32_t>(count); ++t) {
            const int64_t t64 = static_cast<int64_t>(t);
            const int4 tw = wraps4[t64];
            const int64_t shift[3] = {
                static_cast<int64_t>(im.img[0]) + static_cast<int64_t>(sw.x) -
                    static_cast<int64_t>(tw.x),
                static_cast<int64_t>(im.img[1]) + static_cast<int64_t>(sw.y) -
                    static_cast<int64_t>(tw.y),
                static_cast<int64_t>(im.img[2]) + static_cast<int64_t>(sw.z) -
                    static_cast<int64_t>(tw.z),
            };
            const bool zero_shift = shift[0] == 0 && shift[1] == 0 && shift[2] == 0;
            if (s == t && zero_shift) {
                if (!params.include_self) {
                    continue;
                }
            } else if constexpr (HalfList) {
                if (s > t) {
                    continue;
                }
                if (s == t) {
                    const bool keep =
                        shift[0] < 0 ||
                        (shift[0] == 0 && (shift[1] < 0 || (shift[1] == 0 && shift[2] < 0)));
                    if (!keep) {
                        continue;
                    }
                }
            }
            ++visited;
            const bool need_geom = params.need_vectors || params.need_distances;
            bool defer_ambig = false;
            T d_out[3] = {T{0}, T{0}, T{0}};
            T dist_out = T{0};
            if (!(s == t && zero_shift)) {
                if (use_fp32) {
                    const float4 tf = w_f4[t64];
                    const float dx = (tf.x + im.sh_mid_f[0]) - sf.x;
                    const float dy = (tf.y + im.sh_mid_f[1]) - sf.y;
                    const float dz = (tf.z + im.sh_mid_f[2]) - sf.z;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > rej_r2) {
                        continue;
                    }
                    defer_ambig = !(d2 < acc_r2);
                } else {
                    defer_ambig = true;
                }
                if (!defer_ambig && need_geom) {
                    const T sp_l[3] = {positions[3 * s64], positions[3 * s64 + 1],
                                       positions[3 * s64 + 2]};
                    const T tp_l[3] = {positions[3 * t64], positions[3 * t64 + 1],
                                       positions[3 * t64 + 2]};
                    if (!try_compute_fast_geometry<T>(sp_l, tp_l, params, shift, zero_shift, d_out,
                                                      dist_out, params.need_distances)) {
                        defer_ambig = true;
                    }
                }
            }
            if (!defer_ambig) {
                const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                if (pos < static_cast<unsigned long long>(out_cap)) {
                    write_soa_edge_vals<T>(params, s, t, shift, d_out, dist_out, pos, out_source,
                                           out_target, out_shifts, out_vectors, out_distances,
                                           bad_shift);
                } else {
                    atomicExch(&status[3], 1ULL);
                    break;
                }
            } else {
                const unsigned long long pos = warp_atomic_add(&status[1], 1ULL);
                if (pos < static_cast<unsigned long long>(ambig_cap)) {
                    ambig_out[pos] = AmbiguousPair{s, t, {shift[0], shift[1], shift[2]}, 0U};
                } else {
                    atomicExch(&status[3], 1ULL);
                    break;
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

template <Coordinate T, class Sink>
bool try_run_gpu_brute_force_periodic(
    const T* d_pos_ptr, const float4* d_w_f4, const int4* d_wraps4, size_t count,
    const std::array<double, 9>& cell, const std::vector<GpuImage>& active_images,
    int64_t image_count, int64_t max_shift_est, const WrapSummary& wrap_summary, int64_t offset,
    const SearchOptions& options, bool single_batch, DeviceStorage& storage, cudaStream_t stream,
    GpuStep3Timer& step3_timer, Sink& sink, bool& gpu_sorted) {
    if (active_images.empty()) {
        return true;
    }
    const uint64_t est_nodes = static_cast<uint64_t>(count) * active_images.size();
    if (est_nodes > static_cast<uint64_t>(options.budget.nodes)) {
        return false;
    }

    double max_err = ordered_to_double(wrap_summary.max_err_ord);
    double max_mag = std::max(options.cutoff, ordered_to_double(wrap_summary.max_mag_ord));
    double max_sh_err = 0.0;
    double max_sh_mag = 0.0;
    for (const auto& im : active_images) {
        for (int c = 0; c < 3; ++c) {
            max_sh_err = std::max(max_sh_err, static_cast<double>(im.sh_err_f[c]));
            max_sh_mag = std::max(max_sh_mag, std::abs(static_cast<double>(im.sh_mid_f[c])));
        }
    }
    max_err = max_err + max_sh_err + 0x1p-22 * (max_mag + max_sh_mag) + 0x1p-115;
    max_mag = max_mag + max_sh_mag;

    float r_pad_f = 0.0f;
    bool fast_fp32 = false;
    float fast_reject_r2 = 0.0f;
    float fast_accept_r2 = -1.0f;
    if (!build_fp32_screen_params(max_err, max_mag, options.cutoff, r_pad_f, fast_fp32,
                                  fast_reject_r2, fast_accept_r2) ||
        !fast_fp32) {
        return false;
    }

    DeviceBuffer<GpuImage> d_images(storage, active_images.size());
    upload(d_images.data(), std::span<const GpuImage>(active_images), stream);

    sink.diagnostics().images += static_cast<uint64_t>(image_count);
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, est_nodes);
    sink.diagnostics().brute_force_sources += count;

    DenseSearchParams sp{};
    std::copy(cell.begin(), cell.end(), sp.cell);
    for (int i = 0; i < 9; ++i) {
        sp.cell_f[i] = static_cast<float>(cell[i]);
    }
    sp.cutoff = options.cutoff;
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
    constexpr uint64_t kMaxBatchEdges = 1ULL << 23;
    const uint64_t desired_cap =
        std::max<uint64_t>(uint64_t{1} << 16, std::min<uint64_t>(est_nodes * 4ULL, kMaxBatchEdges));
    uint64_t out_cap = std::min<uint64_t>(std::max<uint64_t>(init_budget, 1ULL),
                                          std::min(desired_cap, kMaxBatchEdges));
    uint64_t ambig_cap = std::min<uint64_t>(out_cap, 1ULL << 18);

    DeviceBuffer<int64_t> d_out_source(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int64_t> d_out_target(storage, static_cast<size_t>(out_cap));
    DeviceBuffer<int32_t> d_out_shifts(storage, 3 * static_cast<size_t>(out_cap));
    DeviceBuffer<T> d_out_vectors(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<T> d_out_distances(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
    DeviceBuffer<AmbiguousPair> d_ambig(storage, static_cast<size_t>(ambig_cap));
    DeviceBuffer<unsigned long long> d_status(storage, 6);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    auto try_grow_periodic_bf = [&](uint64_t status_ambig, uint64_t status_edges,
                                    uint64_t rem_budget) {
        constexpr uint64_t kPerPointLimit = uint64_t{UINT32_MAX};
        if (status_edges > rem_budget) {
            throw SearchError("resource limit exceeded: output edges");
        }
        if (status_edges > kPerPointLimit) {
            throw SearchError(
                "resource limit exceeded: per-point neighbor count exceeds UINT32_MAX");
        }
        bool grew = false;
        const uint64_t max_out = std::min(rem_budget, kPerPointLimit);
        if ((status_edges > out_cap || status_ambig < ambig_cap) && out_cap < max_out) {
            out_cap = std::min<uint64_t>(max_out, std::max<uint64_t>(out_cap * 2ULL, status_edges));
            DeviceBuffer<int64_t> ns(storage, static_cast<size_t>(out_cap));
            DeviceBuffer<int64_t> nt(storage, static_cast<size_t>(out_cap));
            DeviceBuffer<int32_t> nsh(storage, 3 * static_cast<size_t>(out_cap));
            DeviceBuffer<T> nv(storage, options.vectors ? 3 * static_cast<size_t>(out_cap) : 0);
            DeviceBuffer<T> ndist(storage, options.distances ? static_cast<size_t>(out_cap) : 0);
            d_out_source.swap(ns);
            d_out_target.swap(nt);
            d_out_shifts.swap(nsh);
            d_out_vectors.swap(nv);
            d_out_distances.swap(ndist);
            grew = true;
        }
        if (status_ambig >= ambig_cap && ambig_cap < kPerPointLimit) {
            ambig_cap = std::min<uint64_t>(
                kPerPointLimit, std::max<uint64_t>(ambig_cap * 2ULL, status_ambig + 1024ULL));
            DeviceBuffer<AmbiguousPair> na(storage, static_cast<size_t>(ambig_cap));
            d_ambig.swap(na);
            grew = true;
        }
        if (!grew) {
            throw SearchError("resource limit exceeded: output edges");
        }
    };

    PinnedCtrlPage ctrl_page(stream);
    auto& ctrl = ctrl_page.get();
    size_t batch_size = count;
    size_t first = 0;
    while (first < count) {
        step3_timer.begin(stream);
        const size_t n = std::min(batch_size, count - first);
        const uint64_t remaining_budget = options.budget.edges - sink.current_edges();
        check(cudaMemsetAsync(d_status.data(), 0, 6 * sizeof(unsigned long long), stream),
              "clear CUDA periodic brute-force status");
        check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream),
              "clear CUDA shift status");
        const uint64_t total_work = static_cast<uint64_t>(n) * active_images.size();
        const unsigned blocks =
            static_cast<unsigned>(std::min<uint64_t>((total_work + kBlock - 1) / kBlock, 65535ULL));
        if (options.half_list) {
            brute_force_periodic_kernel<T, true><<<blocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_w_f4, d_wraps4, static_cast<int64_t>(count),
                static_cast<int64_t>(first), static_cast<int64_t>(n), d_images.data(),
                static_cast<int>(active_images.size()), sp, d_out_source.data(),
                d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                d_out_distances.data(), static_cast<int64_t>(out_cap), d_ambig.data(),
                static_cast<int64_t>(ambig_cap), d_status.data(), d_bad_shift.data());
        } else {
            brute_force_periodic_kernel<T, false><<<blocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_w_f4, d_wraps4, static_cast<int64_t>(count),
                static_cast<int64_t>(first), static_cast<int64_t>(n), d_images.data(),
                static_cast<int>(active_images.size()), sp, d_out_source.data(),
                d_out_target.data(), d_out_shifts.data(), d_out_vectors.data(),
                d_out_distances.data(), static_cast<int64_t>(out_cap), d_ambig.data(),
                static_cast<int64_t>(ambig_cap), d_status.data(), d_bad_shift.data());
        }
        check(cudaGetLastError(), "launch CUDA periodic brute-force search");

        unsigned long long* status_host = ctrl.status;
        int& shift_err = ctrl.shift_err;
        download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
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
            try_grow_periodic_bf(status_host[1], status_host[2], remaining_budget);
            continue;
        }
        if (status_host[1] > 0ULL) {
            const int64_t ambig_n = static_cast<int64_t>(status_host[1]);
            const unsigned rblocks = static_cast<unsigned>((ambig_n + kBlock - 1) / kBlock);
            refine_dense_kernel<T><<<rblocks, kBlock, 0, stream>>>(
                d_pos_ptr, d_ambig.data(), ambig_n, sp, d_out_source.data(), d_out_target.data(),
                d_out_shifts.data(), d_out_vectors.data(), d_out_distances.data(),
                static_cast<int64_t>(out_cap), d_status.data(), d_bad_shift.data());
            check(cudaGetLastError(), "launch CUDA periodic brute-force refinement");
            download(std::span<unsigned long long>(status_host, 6), d_status.data(), stream);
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
                try_grow_periodic_bf(status_host[1], status_host[2], remaining_budget);
                continue;
            }
        }
        require_search(shift_err == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");
        sink.diagnostics().candidates += status_host[0];
        sink.diagnostics().exact_resolutions += status_host[4];

        const int64_t edge_count = static_cast<int64_t>(status_host[2]);
        const bool is_whole_single_batch = single_batch && first == 0 && first + n == count;
        if (is_whole_single_batch && options.ordering != Ordering::unspecified) {
            gpu_sorted = sort_soa_on_device<T>(
                edge_count, options.ordering, offset + static_cast<int64_t>(count),
                max_shift_est <= 127LL, d_out_source, d_out_target, d_out_shifts, d_out_vectors,
                d_out_distances, options.vectors, options.distances, storage, stream);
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
