#pragma once

// GPU-native shared-memory tiled brute-force and FP16 WMMA Tensor Core search
// kernels for nonperiodic inputs (exact `<` guarantee via proven bounds +
// directed FP64 filter + exact GPU integer refinement).
// Included inside namespace gpu_native in csrc/cuda/gpu_native.cuh.

constexpr int kBfTile = 256;
constexpr int kBfTGroup = 4;
constexpr int kTcS = 64;
constexpr int kTcTGroup = 16;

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
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
        if (pos < static_cast<unsigned long long>(out_cap)) {
            const int64_t zshift[3] = {0, 0, 0};
            emit_soa_edge<T>(positions, params, static_cast<int32_t>(i), static_cast<int32_t>(i),
                             zshift, pos, out_source, out_target, nullptr, out_vectors,
                             out_distances, bad_shift);
        } else {
            atomicExch(&status[3], 1ULL);
        }
    }
}

// 2D upper-triangle shared-memory tiled brute-force kernel (visits every pair
// 0 <= s < t < count exactly once, emits 1 or 2 edges directly to SoA output).
template <class T, bool HalfList>
__global__ void brute_force_0p_tiled_kernel(
    const T* __restrict__ positions, const float4* __restrict__ fmid, int64_t count,
    int32_t num_tiles, DenseSearchParams params, int64_t* __restrict__ out_source,
    int64_t* __restrict__ out_target, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
    const int32_t s_tile = static_cast<int32_t>(blockIdx.y);
    const int32_t t_tile_end = min(static_cast<int32_t>(blockIdx.x + 1) * kBfTGroup, num_tiles);
    if (t_tile_end <= s_tile) {
        return;
    }
    const int32_t t_tile_start = max(static_cast<int32_t>(blockIdx.x) * kBfTGroup, s_tile);

    const int tx = static_cast<int>(threadIdx.x);
    const int32_t s = s_tile * kBfTile + tx;
    const bool s_valid = s < count;
    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    if (s_valid) {
        const float4 sf = fmid[s];
        sx = sf.x;
        sy = sf.y;
        sz = sf.z;
    }

    __shared__ float tx_sh[kBfTile];
    __shared__ float ty_sh[kBfTile];
    __shared__ float tz_sh[kBfTile];

    const float rej_r2 = params.fast_reject_r2;
    const float acc_r2 = params.fast_accept_r2;
    const bool use_fp32 = params.fast_fp32;
    const int64_t zshift[3] = {0, 0, 0};

    for (int32_t t_tile = t_tile_start; t_tile < t_tile_end; ++t_tile) {
        const int32_t t_base = t_tile * kBfTile;
        const int32_t t_len = static_cast<int32_t>(
            min(static_cast<int64_t>(kBfTile), count - static_cast<int64_t>(t_base)));
        if (tx < t_len) {
            const float4 tf = fmid[t_base + tx];
            tx_sh[tx] = tf.x;
            ty_sh[tx] = tf.y;
            tz_sh[tx] = tf.z;
        }
        __syncthreads();

        if (s_valid) {
            const int j_start = (t_tile == s_tile) ? (tx + 1) : 0;
            for (int j = j_start; j < t_len; ++j) {
                Decision dec = Decision::reject;
                if (use_fp32) {
                    const float dx = tx_sh[j] - sx;
                    const float dy = ty_sh[j] - sy;
                    const float dz = tz_sh[j] - sz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > rej_r2) {
                        continue;
                    }
                    if (d2 < acc_r2) {
                        dec = Decision::accept;
                    }
                }
                const int32_t t = t_base + j;
                if (dec == Decision::reject) {
                    const int64_t s64 = static_cast<int64_t>(s);
                    const int64_t t64 = static_cast<int64_t>(t);
                    const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                          static_cast<double>(positions[3 * s64 + 1]),
                                          static_cast<double>(positions[3 * s64 + 2])};
                    const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                          static_cast<double>(positions[3 * t64 + 1]),
                                          static_cast<double>(positions[3 * t64 + 2])};
                    dec = filter(sp, tp, params.cell, zshift, params.cutoff);
                }
                if (dec == Decision::accept) {
                    if constexpr (HalfList) {
                        const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                        if (pos < static_cast<unsigned long long>(out_cap)) {
                            emit_soa_edge<T>(positions, params, s, t, zshift, pos, out_source,
                                             out_target, nullptr, out_vectors, out_distances,
                                             bad_shift);
                        } else {
                            atomicExch(&status[3], 1ULL);
                            break;
                        }
                    } else {
                        const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                        if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                            emit_soa_pair<T>(positions, params, s, t, zshift, pos, out_source,
                                             out_target, nullptr, out_vectors, out_distances,
                                             bad_shift);
                        } else {
                            atomicExch(&status[3], 1ULL);
                            break;
                        }
                    }
                } else if (dec == Decision::ambiguous) {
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
        __syncthreads();
    }
}

template <class T>
__global__ void prepare_tc_0p_kernel(const T* __restrict__ positions, int64_t count, double origin0,
                                     double origin1, double origin2, double inv_scale,
                                     __half* __restrict__ h4_out, float* __restrict__ norm2_out,
                                     TcPrepSummary* __restrict__ summary) {
    TcPrepAcc acc{0.0, 0.0, 0};
    const double orig[3] = {origin0, origin1, origin2};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        double err2 = 0.0;
        double norm2 = 0.0;
        bool ok = true;
        __half h[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f),
                       __float2half(0.0f)};
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const double p = static_cast<double>(positions[3 * i + c]);
            const double ulo = __dmul_rd(__dsub_rd(p, orig[c]), inv_scale);
            const double uhi = __dmul_ru(__dsub_ru(p, orig[c]), inv_scale);
            if (!isfinite(ulo) || !isfinite(uhi) || fabs(ulo) > 256.0 || fabs(uhi) > 256.0) {
                ok = false;
                break;
            }
            const __half hc = __float2half(static_cast<float>(0.5 * (ulo + uhi)));
            const double q = static_cast<double>(__half2float(hc));
            h[c] = hc;
            const double e = fmax(0.0, fmax(__dsub_ru(q, ulo), __dsub_ru(uhi, q)));
            err2 = __fma_ru(e, e, err2);
            norm2 = __fma_rn(q, q, norm2);
        }
        if (!ok || !isfinite(err2) || !isfinite(norm2)) {
            acc.fallback = 1;
            continue;
        }
        const double delta = __dsqrt_ru(err2);
        h4_out[4 * i] = h[0];
        h4_out[4 * i + 1] = h[1];
        h4_out[4 * i + 2] = h[2];
        h4_out[4 * i + 3] = h[3];
        norm2_out[i] = static_cast<float>(norm2);
        acc.max_delta = fmax(acc.max_delta, delta);
        acc.max_norm2 = fmax(acc.max_norm2, norm2);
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

// 4-warp shared-memory FP16 WMMA Tensor Core upper-triangle direct-emit kernel.
// Global power-of-two scaling pre-quantizes coordinates once in O(N); each warp
// holds its 16x16 source fragment in Tensor Core registers across 1024 targets
// and screens 256 pairs per wmma::mma_sync with proven conservative bounds.
template <class T, bool HalfList>
__global__ void tensor_core_0p_wmma_kernel(
    const T* __restrict__ positions, const __half* __restrict__ tc_h4,
    const float* __restrict__ tc_norm2, int64_t count, int32_t num_tiles, float tc_rej_r2,
    float tc_acc_r2, DenseSearchParams params, int64_t* __restrict__ out_source,
    int64_t* __restrict__ out_target, T* __restrict__ out_vectors, T* __restrict__ out_distances,
    int64_t out_cap, AmbiguousPair* __restrict__ ambig_out, int64_t ambig_cap,
    unsigned long long* __restrict__ status, int* __restrict__ bad_shift) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int32_t s_tile = static_cast<int32_t>(blockIdx.y);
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
            a_sh[warp_id][lane * 16 + 0] = tc_h4[4 * static_cast<int64_t>(s) + 0];
            a_sh[warp_id][lane * 16 + 1] = tc_h4[4 * static_cast<int64_t>(s) + 1];
            a_sh[warp_id][lane * 16 + 2] = tc_h4[4 * static_cast<int64_t>(s) + 2];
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
        // Zero b_sh (64 * 16 = 1024 halves across 128 threads = 8 halves/thread).
        __half* b_flat = &b_sh[0][0];
        for (int idx = tid; idx < kTcS * 16; idx += 128) {
            b_flat[idx] = zero_h;
        }
        __syncthreads();
        if (tid < kTcS) {
            const int32_t t = t_block_base + tid;
            if (t < count) {
                b_sh[tid][0] = tc_h4[4 * static_cast<int64_t>(t) + 0];
                b_sh[tid][1] = tc_h4[4 * static_cast<int64_t>(t) + 1];
                b_sh[tid][2] = tc_h4[4 * static_cast<int64_t>(t) + 2];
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
                    Decision dec = Decision::reject;
                    if (d2 < tc_acc_r2) {
                        dec = Decision::accept;
                    } else {
                        const int64_t s64 = static_cast<int64_t>(s);
                        const int64_t t64 = static_cast<int64_t>(t);
                        const double sp[3] = {static_cast<double>(positions[3 * s64]),
                                              static_cast<double>(positions[3 * s64 + 1]),
                                              static_cast<double>(positions[3 * s64 + 2])};
                        const double tp[3] = {static_cast<double>(positions[3 * t64]),
                                              static_cast<double>(positions[3 * t64 + 1]),
                                              static_cast<double>(positions[3 * t64 + 2])};
                        dec = filter(sp, tp, params.cell, zshift, params.cutoff);
                    }
                    if (dec == Decision::accept) {
                        if constexpr (HalfList) {
                            const unsigned long long pos = warp_atomic_add(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(out_cap)) {
                                emit_soa_edge<T>(positions, params, s, t, zshift, pos, out_source,
                                                 out_target, nullptr, out_vectors, out_distances,
                                                 bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                break;
                            }
                        } else {
                            const unsigned long long pos = warp_atomic_add(&status[2], 2ULL);
                            if (pos + 1ULL < static_cast<unsigned long long>(out_cap)) {
                                emit_soa_pair<T>(positions, params, s, t, zshift, pos, out_source,
                                                 out_target, nullptr, out_vectors, out_distances,
                                                 bad_shift);
                            } else {
                                atomicExch(&status[3], 1ULL);
                                break;
                            }
                        }
                    } else if (dec == Decision::ambiguous) {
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
    (void)tc_h4;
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

template <Coordinate T, class Sink>
bool try_run_gpu_quadratic_0p(const T* d_pos_ptr, size_t count, const std::array<double, 9>& cell,
                              const double src_min[3], const double src_max[3], int64_t offset,
                              const SearchOptions& options, bool single_batch,
                              DeviceStorage& storage, cudaStream_t stream,
                              GpuStep3Timer& step3_timer, Sink& sink, bool& gpu_sorted) {
    const bool use_tc = options.algorithm == Algorithm::experimental_tensor_core;
    require_search(static_cast<int64_t>(count) <= options.budget.nodes,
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

    DeviceBuffer<float4> d_fmid(storage, use_tc ? 0 : count);
    DeviceBuffer<__half> d_tc_h4(storage, use_tc ? 4 * count : 0);
    DeviceBuffer<float> d_tc_norm2(storage, use_tc ? count : 0);
    float tc_rej_r2 = 0.0f;
    float tc_acc_r2 = -1.0f;

    if (!use_tc) {
        const double max_err = 0x1p-22 * max_abs + 0x1p-115;
        float r_pad_f = 0.0f;
        if (!build_fp32_screen_params(max_err, max_abs, options.cutoff, r_pad_f, sp.fast_fp32,
                                      sp.fast_reject_r2, sp.fast_accept_r2)) {
            return false;
        }
        prepare_fmid_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), origin[0], origin[1], origin[2], origin_f[0],
            origin_f[1], origin_f[2], d_fmid.data());
        check(cudaGetLastError(), "launch CUDA brute-force FP32 prep");
    } else {
        const int exponent = std::ilogb(max_abs) - 6;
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
            d_tc_h4.data(), d_tc_norm2.data(), d_tc_sum.data());
        check(cudaGetLastError(), "launch CUDA Tensor Core FP16 prep");
        TcPrepSummary tc_sum{};
        download(std::span<TcPrepSummary>(&tc_sum, 1), d_tc_sum.data(), stream);
        finish(stream);
        if (tc_sum.fallback != 0) {
            return false;
        }
        const double max_delta = ordered_to_double(tc_sum.max_delta_ord);
        const double max_norm2 = ordered_to_double(tc_sum.max_norm2_ord);
        if (!std::isfinite(max_delta) || !std::isfinite(max_norm2) || max_norm2 > 2.0e5) {
            return false;
        }
        const double delta2 = 2.0 * max_delta * (1.0 + 0x1p-40) + 0x1p-40;
        const double mma_err = 8.0 * 0x1p-24 * std::max(max_norm2, 1.0) + 1.0e-12;
        const double d2_err = 2.0 * mma_err + 16.0 * 0x1p-23 * std::max(max_norm2, 1.0) + 1.0e-6;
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
    DeviceBuffer<unsigned long long> d_status(storage, 4);
    DeviceBuffer<int> d_bad_shift(storage, 1);

    check(cudaMemsetAsync(d_status.data(), 0, 4 * sizeof(unsigned long long), stream),
          "clear CUDA quadratic search status");
    check(cudaMemsetAsync(d_bad_shift.data(), 0, sizeof(int), stream), "clear CUDA shift status");

    if (options.include_self) {
        emit_self_0p_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
            d_pos_ptr, static_cast<int64_t>(count), sp, d_out_source.data(), d_out_target.data(),
            d_out_vectors.data(), d_out_distances.data(), out_cap, d_status.data(),
            d_bad_shift.data());
        check(cudaGetLastError(), "launch CUDA self-edge emit");
    }

    if (!use_tc) {
        const int32_t num_tiles = static_cast<int32_t>((count + kBfTile - 1) / kBfTile);
        const int32_t num_t_groups = (num_tiles + kBfTGroup - 1) / kBfTGroup;
        const dim3 grid(static_cast<unsigned>(num_t_groups), static_cast<unsigned>(num_tiles));
        if (options.half_list) {
            brute_force_0p_tiled_kernel<T, true><<<grid, kBfTile, 0, stream>>>(
                d_pos_ptr, d_fmid.data(), static_cast<int64_t>(count), num_tiles, sp,
                d_out_source.data(), d_out_target.data(), d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                d_bad_shift.data());
        } else {
            brute_force_0p_tiled_kernel<T, false><<<grid, kBfTile, 0, stream>>>(
                d_pos_ptr, d_fmid.data(), static_cast<int64_t>(count), num_tiles, sp,
                d_out_source.data(), d_out_target.data(), d_out_vectors.data(),
                d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap, d_status.data(),
                d_bad_shift.data());
        }
        check(cudaGetLastError(), "launch CUDA shared-memory tiled brute-force search");
    } else {
        const int32_t num_tiles = static_cast<int32_t>((count + kTcS - 1) / kTcS);
        const int32_t num_t_groups = (num_tiles + kTcTGroup - 1) / kTcTGroup;
        const dim3 grid(static_cast<unsigned>(num_t_groups), static_cast<unsigned>(num_tiles));
        if (options.half_list) {
            tensor_core_0p_wmma_kernel<T, true><<<grid, 128, 0, stream>>>(
                d_pos_ptr, d_tc_h4.data(), d_tc_norm2.data(), static_cast<int64_t>(count),
                num_tiles, tc_rej_r2, tc_acc_r2, sp, d_out_source.data(), d_out_target.data(),
                d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap,
                d_status.data(), d_bad_shift.data());
        } else {
            tensor_core_0p_wmma_kernel<T, false><<<grid, 128, 0, stream>>>(
                d_pos_ptr, d_tc_h4.data(), d_tc_norm2.data(), static_cast<int64_t>(count),
                num_tiles, tc_rej_r2, tc_acc_r2, sp, d_out_source.data(), d_out_target.data(),
                d_out_vectors.data(), d_out_distances.data(), out_cap, d_ambig.data(), ambig_cap,
                d_status.data(), d_bad_shift.data());
        }
        check(cudaGetLastError(), "launch CUDA shared-memory WMMA Tensor Core search");
    }

    unsigned long long status_host[4]{};
    int shift_err = 0;
    download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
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
        download(std::span<unsigned long long>(status_host, 4), d_status.data(), stream);
        download(std::span<int>(&shift_err, 1), d_bad_shift.data(), stream);
        finish(stream);
        if (status_host[3] != 0ULL) {
            if (status_host[2] > remaining_budget) {
                throw SearchError("resource limit exceeded: output edges");
            }
            return false;
        }
    }
    require_search(shift_err == 0,
                   "a cell shift required by the neighbor list exceeds the int32 output range");
    require_search(status_host[2] <= remaining_budget, "resource limit exceeded: output edges");

    const uint64_t n64 = static_cast<uint64_t>(count);
    const uint64_t pair_cands =
        options.half_list ? (n64 * (n64 - 1ULL)) / 2ULL : n64 * (n64 - 1ULL);
    sink.diagnostics().images += 1ULL;
    sink.diagnostics().target_nodes = std::max<uint64_t>(sink.diagnostics().target_nodes, n64);
    if (use_tc) {
        sink.diagnostics().tensor_core_sources += n64;
    } else {
        sink.diagnostics().brute_force_sources += n64;
    }
    sink.diagnostics().candidates += pair_cands + (options.include_self ? n64 : 0ULL);
    sink.diagnostics().exact_resolutions += status_host[1];

    const int64_t edge_count = static_cast<int64_t>(status_host[2]);
    if (single_batch && options.ordering != Ordering::unspecified) {
        gpu_sorted = sort_soa_on_device<T>(
            edge_count, options.ordering, offset + static_cast<int64_t>(count), true, d_out_source,
            d_out_target, d_out_shifts, d_out_vectors, d_out_distances, options.vectors,
            options.distances, storage, stream);
    }
    step3_timer.end_before_d2h(stream);
    sink.receive(edge_count, d_out_source.data(), d_out_target.data(), nullptr,
                 options.vectors ? d_out_vectors.data() : nullptr,
                 options.distances ? d_out_distances.data() : nullptr, storage, stream);
    step3_timer.commit(sink.diagnostics().gpu_search_ns, edge_count == 0);
    return true;
}
