#pragma once

#include "exact.cuh"
#include "pair_policy.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

namespace tonari::cuda_detail {

__device__ __forceinline__ std::uint64_t hash_bin_u64(std::int64_t x, std::int64_t y,
                                                      std::int64_t z) {
    std::uint64_t h = static_cast<std::uint64_t>(x) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<std::uint64_t>(y) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<std::uint64_t>(z) * 0x94d049bb133111ebULL;
    h ^= h >> 30U;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27U;
    return h;
}

__device__ __forceinline__ std::uint32_t hash_bin_u32(std::int64_t x, std::int64_t y,
                                                      std::int64_t z) {
    return static_cast<std::uint32_t>(hash_bin_u64(x, y, z));
}

// 2-term FP16 Ozaki/Dekker split of a scaled outward-rounded FP64 interval
// [ulo, uhi] into 12 K-columns of an m16n16k16 WMMA matrix operand, returning
// exact outward-rounded residual and squared-norm bounds in binary64.
__device__ __forceinline__ bool
tc_encode_interval_2term(const double lo[3], const double hi[3], const double origin[3],
                         double inv_scale, __half* row16, bool is_matrix_b, double& out_delta,
                         double& out_norm2_lo, double& out_norm2_hi, double& out_abs_norm2) {
    double err2 = 0.0;
    double n2_lo = 0.0;
    double n2_hi = 0.0;
    double abs_n2 = 0.0;
    for (int c = 0; c < 3; ++c) {
        const double ulo = __dmul_rd(__dsub_rd(lo[c], origin[c]), inv_scale);
        const double uhi = __dmul_ru(__dsub_ru(hi[c], origin[c]), inv_scale);
        if (!isfinite(ulo) || !isfinite(uhi) || fabs(ulo) > 64.0 || fabs(uhi) > 64.0) {
            return false;
        }
        const double mid = 0.5 * ulo + 0.5 * uhi;
        const __half h0 = __float2half(static_cast<float>(mid));
        const double q0 = static_cast<double>(__half2float(h0));
        const __half h1 = __float2half(static_cast<float>(mid - q0));
        const double q1 = static_cast<double>(__half2float(h1));
        // Any sum of two finite FP16 values (exponent span [-24, 15] = 40 bits)
        // is exact in IEEE binary64 (53-bit significand).
        const double q = q0 + q1;
        const double aq = fabs(q0) + fabs(q1);
        if (!is_matrix_b) {
            row16[c] = h0;
            row16[3 + c] = h0;
            row16[6 + c] = h1;
            row16[9 + c] = h1;
        } else {
            row16[c] = h0;
            row16[3 + c] = h1;
            row16[6 + c] = h0;
            row16[9 + c] = h1;
        }
        const double e = fmax(0.0, fmax(__dsub_ru(q, ulo), __dsub_ru(uhi, q)));
        err2 = __fma_ru(e, e, err2);
        n2_lo = __fma_rd(q, q, n2_lo);
        n2_hi = __fma_ru(q, q, n2_hi);
        abs_n2 = __fma_ru(aq, aq, abs_n2);
    }
    if (!isfinite(err2) || !isfinite(n2_hi) || !isfinite(abs_n2)) {
        return false;
    }
    out_delta = __dsqrt_ru(err2);
    out_norm2_lo = n2_lo;
    out_norm2_hi = n2_hi;
    out_abs_norm2 = abs_n2;
    return true;
}

__device__ __forceinline__ Decision tc_decide_pair_2term(double dot, double s_n2_lo, double s_n2_hi,
                                                         double s_abs_n2, double s_delta,
                                                         double t_n2_lo, double t_n2_hi,
                                                         double t_abs_n2, double t_delta,
                                                         double radius_lo, double radius_hi) {
    if (!isfinite(dot)) {
        return Decision::ambiguous;
    }
    // Conservative 4x margin over 12-term round-toward-zero FP32 MMA inner product.
    const double mma_err = __fma_ru(64.0 * 0x1p-23, fmax(fmax(s_abs_n2, t_abs_n2), 1.0), 1e-30);
    const double sum_lo = __dadd_rd(s_n2_lo, t_n2_lo);
    const double sum_hi = __dadd_ru(s_n2_hi, t_n2_hi);
    const double d2_lo = fmax(0.0, __dsub_rd(sum_lo, __dadd_ru(2.0 * dot, 2.0 * mma_err)));
    const double d2_hi = fmax(0.0, __dsub_ru(sum_hi, __dsub_rd(2.0 * dot, 2.0 * mma_err)));
    const double delta = __dadd_ru(s_delta, t_delta);
    const double dist_hi = __dadd_ru(__dsqrt_ru(d2_hi), delta);
    const double dist_lo = __dsub_rd(__dsqrt_rd(d2_lo), delta);
    if (dist_hi < radius_lo) {
        return Decision::accept;
    }
    if (dist_lo > radius_hi) {
        return Decision::reject;
    }
    return Decision::ambiguous;
}

// Certified 2-term FP16 Ozaki/Dekker Tensor Core screen for 16x16
// (source, target_image) tiles in the general engine (brute_force / small-N
// auto / explicit images). Undecided or out-of-range pairs fall back to
// directed-rounding FP64 filter() and exact GPU integer refinement.
template <class View, class CandidateOut>
__global__ void classify_tensor_core(View search, std::int64_t first_source,
                                     std::int64_t source_rows, std::int64_t first_node,
                                     std::int64_t node_cols, CandidateOut* slots,
                                     Decision* decisions, int* candidate_count) {
    const int lane = static_cast<int>(threadIdx.x);
    const std::int64_t s_base = first_source + static_cast<std::int64_t>(blockIdx.y) * 16;
    const std::int64_t n_base = first_node + static_cast<std::int64_t>(blockIdx.x) * 16;
    const int s_len = static_cast<int>(min(std::int64_t{16}, first_source + source_rows - s_base));
    const int n_len = static_cast<int>(min(std::int64_t{16}, first_node + node_cols - n_base));
    if (s_len <= 0 || n_len <= 0) {
        return;
    }

    __shared__ double s_lo[16][3];
    __shared__ double s_hi[16][3];
    __shared__ double t_lo[16][3];
    __shared__ double t_hi[16][3];
    __shared__ double origin[3];
    __shared__ double s_delta[16];
    __shared__ double t_delta[16];
    __shared__ double s_n2_lo[16];
    __shared__ double s_n2_hi[16];
    __shared__ double s_abs_n2[16];
    __shared__ double t_n2_lo[16];
    __shared__ double t_n2_hi[16];
    __shared__ double t_abs_n2[16];
    __shared__ std::uint8_t s_ok[16];
    __shared__ std::uint8_t t_ok[16];
    __shared__ alignas(16) __half a_mat[256];
    __shared__ alignas(16) __half b_mat[256];
    __shared__ alignas(16) float c_mat[256];
    __shared__ double tile_inv_scale;
    __shared__ double tile_radius_lo;
    __shared__ double tile_radius_hi;
    __shared__ int tile_valid;

    if (lane < 16) {
        if (lane < s_len) {
            const auto& src = search.sources[s_base + lane];
            bool ok = true;
            for (int c = 0; c < 3; ++c) {
                double lo = src.position[c];
                double hi = src.position[c];
                for (int a = 0; a < 3; ++a) {
                    if (src.wrap[a] != 0) {
                        const double w = -static_cast<double>(src.wrap[a]);
                        lo = __fma_rd(w, search.cell[3 * a + c], lo);
                        hi = __fma_ru(w, search.cell[3 * a + c], hi);
                    }
                }
                s_lo[lane][c] = lo;
                s_hi[lane][c] = hi;
                ok &= isfinite(lo) && isfinite(hi);
            }
            s_ok[lane] = ok ? 1 : 0;
        } else {
            s_ok[lane] = 0;
        }
    } else {
        const int j = lane - 16;
        if (j < n_len) {
            const auto& node = search.nodes[n_base + j];
            const auto& tgt = search.targets[node.atom];
            bool ok = true;
            for (int c = 0; c < 3; ++c) {
                double lo = tgt.position[c];
                double hi = tgt.position[c];
                for (int a = 0; a < 3; ++a) {
                    const std::int64_t sh = node.image[a] - tgt.wrap[a];
                    if (sh != 0) {
                        const double f = static_cast<double>(sh);
                        lo = __fma_rd(f, search.cell[3 * a + c], lo);
                        hi = __fma_ru(f, search.cell[3 * a + c], hi);
                    }
                }
                t_lo[j][c] = lo;
                t_hi[j][c] = hi;
                ok &= isfinite(lo) && isfinite(hi);
            }
            t_ok[j] = ok ? 1 : 0;
        } else {
            t_ok[j] = 0;
        }
    }
    __syncwarp();

    if (lane == 0) {
        tile_valid = 0;
        for (int c = 0; c < 3; ++c) {
            origin[c] = s_ok[0] ? (0.5 * s_lo[0][c] + 0.5 * s_hi[0][c]) : 0.0;
        }
        double max_abs = search.cutoff;
        bool finite_span =
            isfinite(max_abs) && isfinite(origin[0]) && isfinite(origin[1]) && isfinite(origin[2]);
        for (int i = 0; i < s_len && finite_span; ++i) {
            if (!s_ok[i]) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                const double lo = __dsub_rd(s_lo[i][c], origin[c]);
                const double hi = __dsub_ru(s_hi[i][c], origin[c]);
                finite_span &= isfinite(lo) && isfinite(hi);
                max_abs = fmax(max_abs, fmax(fabs(lo), fabs(hi)));
            }
        }
        for (int j = 0; j < n_len && finite_span; ++j) {
            if (!t_ok[j]) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                const double lo = __dsub_rd(t_lo[j][c], origin[c]);
                const double hi = __dsub_ru(t_hi[j][c], origin[c]);
                finite_span &= isfinite(lo) && isfinite(hi);
                max_abs = fmax(max_abs, fmax(fabs(lo), fabs(hi)));
            }
        }
        if (finite_span && max_abs > 0.0) {
            const int exponent = ilogb(max_abs) - 4;
            if (exponent >= -900 && exponent <= 900) {
                const double inv = ldexp(1.0, -exponent);
                const double r_lo = __dmul_rd(search.cutoff, inv);
                const double r_hi = __dmul_ru(search.cutoff, inv);
                if (isfinite(inv) && inv > 0.0 && isfinite(r_hi) && r_lo >= 0x1p-900 &&
                    r_hi <= 0x1p900) {
                    tile_inv_scale = inv;
                    tile_radius_lo = r_lo;
                    tile_radius_hi = r_hi;
                    tile_valid = 1;
                }
            }
        }
    }
    __syncwarp();

    if (tile_valid) {
        const __half zero_h = __float2half(0.0f);
        for (int idx = lane; idx < 256; idx += 32) {
            a_mat[idx] = zero_h;
            b_mat[idx] = zero_h;
        }
        __syncwarp();

        if (lane < 16) {
            if (lane < s_len && s_ok[lane]) {
                s_ok[lane] = tc_encode_interval_2term(
                                 s_lo[lane], s_hi[lane], origin, tile_inv_scale, &a_mat[lane * 16],
                                 false, s_delta[lane], s_n2_lo[lane], s_n2_hi[lane], s_abs_n2[lane])
                                 ? 1
                                 : 0;
            }
        } else {
            const int j = lane - 16;
            if (j < n_len && t_ok[j]) {
                t_ok[j] = tc_encode_interval_2term(t_lo[j], t_hi[j], origin, tile_inv_scale,
                                                   &b_mat[j * 16], true, t_delta[j], t_n2_lo[j],
                                                   t_n2_hi[j], t_abs_n2[j])
                              ? 1
                              : 0;
            }
        }
        __syncwarp();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);
        wmma::load_matrix_sync(frag_a, a_mat, 16);
        wmma::load_matrix_sync(frag_b, b_mat, 16);
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        wmma::store_matrix_sync(c_mat, frag_c, 16, wmma::mem_row_major);
#endif
        __syncwarp();
    }

    int visited = 0;
    for (int idx = lane; idx < 256; idx += 32) {
        const int i = idx >> 4;
        const int j = idx & 15;
        if (i >= s_len || j >= n_len) {
            continue;
        }
        const std::int64_t source_index = s_base + i;
        const std::int64_t node_index = n_base + j;
        const int slot =
            static_cast<int>((source_index - first_source) * node_cols + (node_index - first_node));
        decisions[slot] = Decision::reject;

        const auto& source = search.sources[source_index];
        const auto& node = search.nodes[node_index];
        const auto& target = search.targets[node.atom];
        std::int64_t shift[3];
        for (int axis = 0; axis < 3; ++axis) {
            shift[axis] = node.image[axis] + source.wrap[axis] - target.wrap[axis];
        }
        if (detail::is_zero_shift_self_pair(source.id, target.id, shift)) {
            if (!search.self) {
                continue;
            }
        } else if (search.half && !detail::is_canonical_half_pair(source.id, target.id, shift)) {
            continue;
        }

        ++visited;
        slots[slot] = {source_index, node_index};
        Decision decision = Decision::ambiguous;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (tile_valid && s_ok[i] && t_ok[j]) {
            decision = tc_decide_pair_2term(
                static_cast<double>(c_mat[idx]), s_n2_lo[i], s_n2_hi[i], s_abs_n2[i], s_delta[i],
                t_n2_lo[j], t_n2_hi[j], t_abs_n2[j], t_delta[j], tile_radius_lo, tile_radius_hi);
        }
#endif
        if (decision == Decision::ambiguous) {
            decision = filter(source.position, target.position, search.cell, shift, search.cutoff);
        }
        decisions[slot] = decision;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        visited += __shfl_down_sync(0xffffffffu, visited, offset);
    }
    if (lane == 0 && visited > 0) {
        atomicAdd(candidate_count, visited);
    }
}

// O(N) sparse hash-table cell-list Tensor Core direct kernel for gpu_general
// (1 warp = 32 threads per source, streaming up to 16 candidate target nodes per
// 2-term FP16 WMMA m16n16k16 tile). Preserves O(N) cell-list scaling on general
// explicit-image and extreme-coordinate workloads when tensor_core=true.
template <int BlockThreads, class View, class CandidateOut>
__global__ void classify_cell_tensor_core_direct_kernel(
    View search, std::int64_t first_source, std::int64_t batch_sources, CandidateOut* accepted_out,
    int accepted_cap, CandidateOut* ambiguous_out, int ambiguous_cap, unsigned long long* status) {
    static_assert(BlockThreads % 32 == 0 && BlockThreads <= 256);
    constexpr int kWarps = BlockThreads / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::int64_t local_src =
        static_cast<std::int64_t>(blockIdx.x) * kWarps + static_cast<std::int64_t>(warp);

    __shared__ alignas(16) __half a_sh[kWarps][256];
    __shared__ alignas(16) __half b_sh[kWarps][256];
    __shared__ alignas(16) float c_sh[kWarps][256];
    __shared__ double s_lo_sh[kWarps][3];
    __shared__ double s_hi_sh[kWarps][3];
    __shared__ double origin_sh[kWarps][3];
    __shared__ double s_meta_sh[kWarps][4]; // delta, n2_lo, n2_hi, abs_n2
    __shared__ double scale_sh[kWarps][3];  // inv_scale, r_lo, r_hi
    __shared__ int s_valid_sh[kWarps];
    __shared__ std::int64_t t_nodes_sh[kWarps][16];
    __shared__ double t_delta_sh[kWarps][16];
    __shared__ double t_n2_lo_sh[kWarps][16];
    __shared__ double t_n2_hi_sh[kWarps][16];
    __shared__ double t_abs_n2_sh[kWarps][16];
    __shared__ std::uint8_t t_ok_sh[kWarps][16];
    __shared__ int buf_count_sh[kWarps];
    __shared__ int aborted_sh[kWarps];

    int visited = 0;
    if (local_src < batch_sources) {
        const std::int64_t source_index = first_source + local_src;
        const auto query = search.queries[source_index];
        double volume = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
        }
        if (volume > 128.0 || volume > static_cast<double>(search.node_count)) {
            if (lane == 0) {
                atomicExch(&status[3], 1ULL);
            }
        } else {
            const __half zero_h = __float2half(0.0f);
            for (int idx = lane; idx < 256; idx += 32) {
                a_sh[warp][idx] = zero_h;
            }
            if (lane == 0) {
                buf_count_sh[warp] = 0;
                aborted_sh[warp] = 0;
                s_valid_sh[warp] = 0;
                const auto& src = search.sources[source_index];
                bool ok = isfinite(search.cutoff) && search.cutoff > 0.0;
                for (int c = 0; c < 3; ++c) {
                    double lo = src.position[c];
                    double hi = src.position[c];
                    for (int a = 0; a < 3; ++a) {
                        if (src.wrap[a] != 0) {
                            const double w = -static_cast<double>(src.wrap[a]);
                            lo = __fma_rd(w, search.cell[3 * a + c], lo);
                            hi = __fma_ru(w, search.cell[3 * a + c], hi);
                        }
                    }
                    s_lo_sh[warp][c] = lo;
                    s_hi_sh[warp][c] = hi;
                    origin_sh[warp][c] = 0.5 * lo + 0.5 * hi;
                    ok &= isfinite(lo) && isfinite(hi) && isfinite(origin_sh[warp][c]);
                }
                if (ok) {
                    const int exponent = ilogb(search.cutoff) - 2;
                    if (exponent >= -900 && exponent <= 900) {
                        const double inv = ldexp(1.0, -exponent);
                        const double r_lo = __dmul_rd(search.cutoff, inv);
                        const double r_hi = __dmul_ru(search.cutoff, inv);
                        if (isfinite(inv) && inv > 0.0 && isfinite(r_hi) && r_lo >= 0x1p-900 &&
                            r_hi <= 16.0 &&
                            tc_encode_interval_2term(s_lo_sh[warp], s_hi_sh[warp], origin_sh[warp],
                                                     inv, &a_sh[warp][0], false, s_meta_sh[warp][0],
                                                     s_meta_sh[warp][1], s_meta_sh[warp][2],
                                                     s_meta_sh[warp][3])) {
                            scale_sh[warp][0] = inv;
                            scale_sh[warp][1] = r_lo;
                            scale_sh[warp][2] = r_hi;
                            s_valid_sh[warp] = 1;
                        }
                    }
                }
            }
            __syncwarp();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            using namespace nvcuda;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
            if (s_valid_sh[warp]) {
                wmma::load_matrix_sync(frag_a, &a_sh[warp][0], 16);
            }
#endif

            auto flush_targets = [&]() {
                const int n_t = buf_count_sh[warp];
                if (n_t <= 0) {
                    return;
                }
                for (int idx = lane; idx < 256; idx += 32) {
                    b_sh[warp][idx] = zero_h;
                }
                __syncwarp();

                if (s_valid_sh[warp] && lane < n_t) {
                    const auto& node = search.nodes[t_nodes_sh[warp][lane]];
                    const auto& tgt = search.targets[node.atom];
                    double t_lo[3];
                    double t_hi[3];
                    bool ok = true;
                    for (int c = 0; c < 3; ++c) {
                        double lo = tgt.position[c];
                        double hi = tgt.position[c];
                        for (int a = 0; a < 3; ++a) {
                            const std::int64_t sh = node.image[a] - tgt.wrap[a];
                            if (sh != 0) {
                                const double f = static_cast<double>(sh);
                                lo = __fma_rd(f, search.cell[3 * a + c], lo);
                                hi = __fma_ru(f, search.cell[3 * a + c], hi);
                            }
                        }
                        t_lo[c] = lo;
                        t_hi[c] = hi;
                        ok &= isfinite(lo) && isfinite(hi);
                    }
                    t_ok_sh[warp][lane] =
                        (ok &&
                         tc_encode_interval_2term(t_lo, t_hi, origin_sh[warp], scale_sh[warp][0],
                                                  &b_sh[warp][lane * 16], true,
                                                  t_delta_sh[warp][lane], t_n2_lo_sh[warp][lane],
                                                  t_n2_hi_sh[warp][lane], t_abs_n2_sh[warp][lane]))
                            ? 1
                            : 0;
                } else if (lane < 16) {
                    t_ok_sh[warp][lane] = 0;
                }
                __syncwarp();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (s_valid_sh[warp]) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
                    wmma::fill_fragment(frag_c, 0.0f);
                    wmma::load_matrix_sync(frag_b, &b_sh[warp][0], 16);
                    wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
                    wmma::store_matrix_sync(&c_sh[warp][0], frag_c, 16, wmma::mem_row_major);
                    __syncwarp();
                }
#endif

                if (lane < n_t) {
                    const std::int64_t node_index = t_nodes_sh[warp][lane];
                    const auto& source = search.sources[source_index];
                    const auto& node = search.nodes[node_index];
                    const auto& target = search.targets[node.atom];
                    std::int64_t shift[3];
                    for (int axis = 0; axis < 3; ++axis) {
                        shift[axis] = node.image[axis] + source.wrap[axis] - target.wrap[axis];
                    }
                    bool keep = true;
                    if (detail::is_zero_shift_self_pair(source.id, target.id, shift)) {
                        keep = search.self;
                    } else if (search.half &&
                               !detail::is_canonical_half_pair(source.id, target.id, shift)) {
                        keep = false;
                    }
                    if (keep) {
                        ++visited;
                        Decision dec = Decision::ambiguous;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        if (s_valid_sh[warp] && t_ok_sh[warp][lane]) {
                            dec = tc_decide_pair_2term(
                                static_cast<double>(c_sh[warp][lane]), s_meta_sh[warp][1],
                                s_meta_sh[warp][2], s_meta_sh[warp][3], s_meta_sh[warp][0],
                                t_n2_lo_sh[warp][lane], t_n2_hi_sh[warp][lane],
                                t_abs_n2_sh[warp][lane], t_delta_sh[warp][lane], scale_sh[warp][1],
                                scale_sh[warp][2]);
                        }
#endif
                        if (dec == Decision::ambiguous) {
                            dec = filter(source.position, target.position, search.cell, shift,
                                         search.cutoff);
                        }
                        if (dec == Decision::accept) {
                            const unsigned long long pos = atomicAdd(&status[2], 1ULL);
                            if (pos < static_cast<unsigned long long>(accepted_cap)) {
                                accepted_out[pos] = {source_index, node_index};
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted_sh[warp] = 1;
                            }
                        } else if (dec == Decision::ambiguous) {
                            const unsigned long long pos = atomicAdd(&status[1], 1ULL);
                            if (pos < static_cast<unsigned long long>(ambiguous_cap)) {
                                ambiguous_out[pos] = {source_index, node_index};
                            } else {
                                atomicExch(&status[3], 1ULL);
                                aborted_sh[warp] = 1;
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    buf_count_sh[warp] = 0;
                }
                __syncwarp();
            };

            for (std::int64_t x = query.lo.cell[0]; x <= query.hi.cell[0] && !aborted_sh[warp];
                 ++x) {
                for (std::int64_t y = query.lo.cell[1]; y <= query.hi.cell[1] && !aborted_sh[warp];
                     ++y) {
                    for (std::int64_t z = query.lo.cell[2];
                         z <= query.hi.cell[2] && !aborted_sh[warp]; ++z) {
                        std::int64_t run_found = -1;
                        if (lane == 0) {
                            std::uint64_t slot = hash_bin_u64(x, y, z) & search.hash_mask;
                            while (true) {
                                const std::int64_t run = search.hash_table[slot];
                                if (run < 0) {
                                    break;
                                }
                                const auto b = search.unique_bins[run];
                                if (b.cell[0] == x && b.cell[1] == y && b.cell[2] == z) {
                                    run_found = run;
                                    break;
                                }
                                slot = (slot + 1ULL) & search.hash_mask;
                            }
                        }
                        run_found = __shfl_sync(0xffffffffu, run_found, 0);
                        if (run_found < 0) {
                            continue;
                        }
                        const std::int64_t begin = search.run_offsets[run_found];
                        const std::int64_t end = begin + search.run_lengths[run_found];
                        std::int64_t cur = begin;
                        while (cur < end && !aborted_sh[warp]) {
                            const int cur_buf = __shfl_sync(0xffffffffu, buf_count_sh[warp], 0);
                            const int take =
                                static_cast<int>(min(std::int64_t{16 - cur_buf}, end - cur));
                            if (lane < take) {
                                t_nodes_sh[warp][cur_buf + lane] = search.sorted_nodes[cur + lane];
                            }
                            if (lane == 0) {
                                buf_count_sh[warp] = cur_buf + take;
                            }
                            __syncwarp();
                            cur += take;
                            if (buf_count_sh[warp] == 16) {
                                flush_targets();
                            }
                        }
                    }
                }
            }
            if (!aborted_sh[warp] && buf_count_sh[warp] > 0) {
                flush_targets();
            }
        }
    }

    using BlockReduce = cub::BlockReduce<int, BlockThreads>;
    __shared__ typename BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

} // namespace tonari::cuda_detail
