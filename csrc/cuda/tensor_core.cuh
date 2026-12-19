#pragma once

#include "exact.cuh"
#include "pair_policy.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

namespace tonari::cuda_detail {

// Certified experimental Tensor Core screen for 16x16 (source, target_image)
// tiles. Coordinates are enclosed by directed-rounding double intervals around
// a shared tile origin, scaled by an exact power of two, and rounded to FP16
// for WMMA m16n16k16 FP32-accumulated inner products. Triangle-inequality and
// WMMA rounding bounds certify strict accept/reject decisions; every undecided
// or out-of-range pair falls back to directed-rounding FP64 filter() and then
// exact GPU integer refinement.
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
    __shared__ double s_norm2[16];
    __shared__ double t_norm2[16];
    __shared__ std::uint8_t s_ok[16];
    __shared__ std::uint8_t t_ok[16];
    __shared__ alignas(16) __half a_mat[256];
    __shared__ alignas(16) __half b_mat[256];
    __shared__ alignas(16) float c_mat[256];
    __shared__ double tile_inv_scale;
    __shared__ double tile_radius;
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
            origin[c] = s_ok[0] ? 0.5 * (s_lo[0][c] + s_hi[0][c]) : 0.0;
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
            const int exponent = ilogb(max_abs) - 6;
            if (exponent >= -900 && exponent <= 900) {
                const double inv = ldexp(1.0, -exponent);
                const double scaled_r = search.cutoff * inv;
                if (isfinite(inv) && inv > 0.0 && isfinite(scaled_r) && scaled_r >= 0x1p-900 &&
                    scaled_r <= 0x1p900) {
                    tile_inv_scale = inv;
                    tile_radius = scaled_r;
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
                double err2 = 0.0;
                double norm2 = 0.0;
                bool ok = true;
                for (int c = 0; c < 3; ++c) {
                    const double slo =
                        __dmul_rd(__dsub_rd(s_lo[lane][c], origin[c]), tile_inv_scale);
                    const double shi =
                        __dmul_ru(__dsub_ru(s_hi[lane][c], origin[c]), tile_inv_scale);
                    ok &=
                        isfinite(slo) && isfinite(shi) && fabs(slo) <= 256.0 && fabs(shi) <= 256.0;
                    if (!ok) {
                        break;
                    }
                    const __half h = __float2half(static_cast<float>(0.5 * (slo + shi)));
                    const double q = static_cast<double>(__half2float(h));
                    a_mat[lane * 16 + c] = h;
                    const double e = fmax(0.0, fmax(__dsub_ru(q, slo), __dsub_ru(shi, q)));
                    err2 = __fma_ru(e, e, err2);
                    norm2 = __fma_rn(q, q, norm2);
                }
                s_ok[lane] = ok ? 1 : 0;
                s_delta[lane] = __dsqrt_ru(err2);
                s_norm2[lane] = norm2;
            }
        } else {
            const int j = lane - 16;
            if (j < n_len && t_ok[j]) {
                double err2 = 0.0;
                double norm2 = 0.0;
                bool ok = true;
                for (int c = 0; c < 3; ++c) {
                    const double tlo = __dmul_rd(__dsub_rd(t_lo[j][c], origin[c]), tile_inv_scale);
                    const double thi = __dmul_ru(__dsub_ru(t_hi[j][c], origin[c]), tile_inv_scale);
                    ok &=
                        isfinite(tlo) && isfinite(thi) && fabs(tlo) <= 256.0 && fabs(thi) <= 256.0;
                    if (!ok) {
                        break;
                    }
                    const __half h = __float2half(static_cast<float>(0.5 * (tlo + thi)));
                    const double q = static_cast<double>(__half2float(h));
                    b_mat[j * 16 + c] = h;
                    const double e = fmax(0.0, fmax(__dsub_ru(q, tlo), __dsub_ru(thi, q)));
                    err2 = __fma_ru(e, e, err2);
                    norm2 = __fma_rn(q, q, norm2);
                }
                t_ok[j] = ok ? 1 : 0;
                t_delta[j] = __dsqrt_ru(err2);
                t_norm2[j] = norm2;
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
            const double dot = static_cast<double>(c_mat[idx]);
            if (isfinite(dot)) {
                // Covers FP32 WMMA inner-product rounding (3 FP16*FP16 terms).
                const double mma_err =
                    __fma_ru(8.0 * 0x1p-24, fmax(fmax(s_norm2[i], t_norm2[j]), 1.0), 1e-30);
                const double sum_lo = __dadd_rd(s_norm2[i], t_norm2[j]);
                const double sum_hi = __dadd_ru(s_norm2[i], t_norm2[j]);
                const double d2_lo =
                    fmax(0.0, __dsub_rd(sum_lo, __dadd_ru(2.0 * dot, 2.0 * mma_err)));
                const double d2_hi =
                    fmax(0.0, __dsub_ru(sum_hi, __dsub_rd(2.0 * dot, 2.0 * mma_err)));
                const double delta = __dadd_ru(s_delta[i], t_delta[j]);
                const double dist_hi = __dadd_ru(__dsqrt_ru(d2_hi), delta);
                const double dist_lo = __dsub_rd(__dsqrt_rd(d2_lo), delta);
                if (dist_hi < tile_radius) {
                    decision = Decision::accept;
                } else if (dist_lo > tile_radius) {
                    decision = Decision::reject;
                }
            }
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

} // namespace tonari::cuda_detail
