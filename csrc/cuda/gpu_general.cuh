#pragma once

// 100% GPU-only general exact neighbor search engine (handles arbitrary finite
// binary64/binary32 coordinates, extreme exponents from denorm_min to DBL_MAX,
// catastrophic cancellation, sparse unbounded boxes, large image counts,
// periodic experimental Tensor Core tiles, and explicit-image search).
// Zero host coordinate preparation or fallback; feeds AoS, SoA, and Device sinks.
// Included inside tonari::cuda_detail anonymous namespace in csrc/cuda/search.cu.

namespace gpu_general {

using gpu_native::double_to_ordered;
using gpu_native::kBlock;
using gpu_native::ordered_to_double;
using gpu_native::sort_soa_on_device;
using gpu_native::warp_atomic_add;

constexpr int kThreads = 128;
constexpr int kTileCapacity = 1 << 18;

struct Atom {
    double position[3];
    int64_t id;
    int64_t wrap[3];
};

struct TargetImage {
    int64_t atom;
    int64_t image[3];
};

struct Float3 {
    float x, y, z;
};

struct Bin {
    int64_t cell[3];
    __host__ __device__ bool operator==(const Bin& other) const {
        return cell[0] == other.cell[0] && cell[1] == other.cell[1] && cell[2] == other.cell[2];
    }
};

struct BinDecomposer {
    __host__ __device__ auto operator()(Bin& bin) const {
        return cuda::std::tie(bin.cell[0], bin.cell[1], bin.cell[2]);
    }
};

struct Query {
    Bin lo, hi;
};

struct Candidate {
    int64_t source, target;
};

struct DevBounds {
    double lo[3];
    double hi[3];
};

struct DevScaledDual {
    double lo[3][3];
    double hi[3][3];
    double mid[3][3];
    int exp[3];
    uint8_t active[3];
};

struct DevCellMeta {
    double cell[9];
    DevScaledDual dual;
};

struct DevShiftImage {
    int64_t img[3];
    DevBounds shift_pos;
};

struct ExplicitKey {
    int64_t id;
    int64_t sx;
    int64_t sy;
    int64_t sz;
    __host__ __device__ bool operator==(const ExplicitKey& o) const {
        return id == o.id && sx == o.sx && sy == o.sy && sz == o.sz;
    }
};

struct ExplicitKeyDecomposer {
    __host__ __device__ auto operator()(ExplicitKey& k) const {
        return cuda::std::tie(k.id, k.sx, k.sy, k.sz);
    }
};

struct SearchView {
    const Atom* sources;
    const Atom* targets;
    const TargetImage* nodes;
    const Float3* source_fmid;
    const Float3* node_fmid;
    const Bin* sorted_bins;
    const int64_t* sorted_nodes;
    const Bin* unique_bins;
    const int64_t* run_offsets;
    const int64_t* run_lengths;
    const int64_t* hash_table;
    uint64_t hash_mask;
    const Query* queries;
    int64_t node_count;
    double cell[9];
    double cutoff;
    float fast_reject_r2;
    float fast_accept_r2;
    bool fast_fp32;
    bool half, self;
};

struct GeneralPrepSummary {
    unsigned long long src_min_ord[3];
    unsigned long long src_max_ord[3];
    unsigned long long frac_min_ord[3];
    unsigned long long frac_max_ord[3];
    unsigned long long max_abs_coord_ord;
    int bad_input;
    int bad_wrap;
    int bad_frac;
    int box_invalid;
};

struct ExplicitStatus {
    int bad_source_id;
    int bad_target_id;
    int bad_pos;
    int bad_wrap;
    int bad_image;
    int dup_source_id;
    int dup_target_key;
};

struct FastFp32Summary {
    unsigned long long max_err_ord;
    unsigned long long max_mag_ord;
    int failed;
};

inline DevScaledDual make_scaled_dual(const std::array<std::array<Interval, 3>, 3>& dual,
                                      const std::array<bool, 3>& active) {
    DevScaledDual out{};
    for (int a = 0; a < 3; ++a) {
        out.active[a] = active[a] ? 1U : 0U;
        if (!active[a]) {
            continue;
        }
        long double max_abs = 0.0L;
        for (int c = 0; c < 3; ++c) {
            require_search(detail::finite(dual[c][a]),
                           "geometry-certification failed: dual enclosure overflow");
            max_abs = std::max(max_abs, std::max(std::abs(dual[c][a].lo), std::abs(dual[c][a].hi)));
        }
        require_search(std::isfinite(max_abs),
                       "geometry-certification failed: dual enclosure overflow");
        const int exp_a = max_abs == 0.0L ? 0 : std::ilogb(max_abs);
        out.exp[a] = exp_a;
        for (int c = 0; c < 3; ++c) {
            const long double sl = std::ldexp(dual[c][a].lo, -exp_a);
            const long double sh = std::ldexp(dual[c][a].hi, -exp_a);
            double dl = static_cast<double>(sl);
            if (static_cast<long double>(dl) > sl) {
                dl = std::nextafter(dl, -std::numeric_limits<double>::infinity());
            }
            double dh = static_cast<double>(sh);
            if (static_cast<long double>(dh) < sh) {
                dh = std::nextafter(dh, std::numeric_limits<double>::infinity());
            }
            const double mid = std::clamp(static_cast<double>(0.5L * (sl + sh)), dl, dh);
            out.lo[c][a] = dl;
            out.hi[c][a] = dh;
            out.mid[c][a] = mid;
        }
    }
    return out;
}

__device__ __forceinline__ double ldexp_rd(double v, int e) {
    if (v == 0.0 || !isfinite(v)) {
        return v;
    }
    const double r = ldexp(v, e);
    if (r == 0.0) {
        return v < 0.0 ? -0x1p-1074 : 0.0;
    }
    if (!isfinite(r)) {
        return v < 0.0 ? -INFINITY : 1.7976931348623157e+308;
    }
    if (fabs(r) <= 0x1p-1022) {
        return __dsub_rd(r, 0x1p-1074);
    }
    return r;
}

__device__ __forceinline__ double ldexp_ru(double v, int e) {
    if (v == 0.0 || !isfinite(v)) {
        return v;
    }
    const double r = ldexp(v, e);
    if (r == 0.0) {
        return v > 0.0 ? 0x1p-1074 : 0.0;
    }
    if (!isfinite(r)) {
        return v > 0.0 ? INFINITY : -1.7976931348623157e+308;
    }
    if (fabs(r) <= 0x1p-1022) {
        return __dadd_ru(r, 0x1p-1074);
    }
    return r;
}

__device__ __forceinline__ double dev_mul_scaled_mid(double x, double d_mid, int exp_a) {
    if (x == 0.0 || d_mid == 0.0) {
        return 0.0;
    }
    int ex = 0;
    const double mx = frexp(x, &ex);
    return ldexp(mx * d_mid, ex + exp_a);
}

__device__ __forceinline__ void dev_mul_scaled_interval(double x_lo, double x_hi, double d_lo,
                                                        double d_hi, int exp_a, double& out_lo,
                                                        double& out_hi) {
    if (!isfinite(x_lo) || !isfinite(x_hi)) {
        out_lo = -INFINITY;
        out_hi = INFINITY;
        return;
    }
    const double xs[2] = {x_lo, x_hi};
    const double ds[2] = {d_lo, d_hi};
    double lo = INFINITY;
    double hi = -INFINITY;
#pragma unroll
    for (int ix = 0; ix < 2; ++ix) {
        const double x = xs[ix];
        if (x == 0.0) {
            lo = fmin(lo, 0.0);
            hi = fmax(hi, 0.0);
            continue;
        }
        int ex = 0;
        const double mx = frexp(x, &ex);
        const int te = ex + exp_a;
#pragma unroll
        for (int id = 0; id < 2; ++id) {
            const double d = ds[id];
            if (d == 0.0) {
                lo = fmin(lo, 0.0);
                hi = fmax(hi, 0.0);
            } else {
                const double p_lo = ldexp_rd(__dmul_rd(mx, d), te);
                const double p_hi = ldexp_ru(__dmul_ru(mx, d), te);
                lo = fmin(lo, p_lo);
                hi = fmax(hi, p_hi);
            }
        }
    }
    out_lo = lo;
    out_hi = hi;
}

__device__ __forceinline__ void dev_add_interval(double a_lo, double a_hi, double b_lo, double b_hi,
                                                 double& out_lo, double& out_hi) {
    if (!isfinite(a_lo) || !isfinite(b_lo) || !isfinite(a_hi) || !isfinite(b_hi)) {
        out_lo = -INFINITY;
        out_hi = INFINITY;
        return;
    }
    out_lo = __dadd_rd(a_lo, b_lo);
    out_hi = __dadd_ru(a_hi, b_hi);
    if (isnan(out_lo)) {
        out_lo = -INFINITY;
    }
    if (isnan(out_hi)) {
        out_hi = INFINITY;
    }
}

__device__ __forceinline__ void dev_fma_wrap(double& lo, double& hi, int64_t factor,
                                             double cell_entry) {
    if (factor == 0) {
        return;
    }
    if (!isfinite(lo) || !isfinite(hi)) {
        lo = -INFINITY;
        hi = INFINITY;
        return;
    }
    const double f = static_cast<double>(factor);
    const double nlo = __fma_rd(f, cell_entry, lo);
    const double nhi = __fma_ru(f, cell_entry, hi);
    if (!isfinite(nlo) || !isfinite(nhi)) {
        lo = -INFINITY;
        hi = INFINITY;
    } else {
        lo = nlo;
        hi = nhi;
    }
}

__device__ __forceinline__ int64_t gpu_clamped_bin_floor(double coordinate, double cutoff,
                                                         int* bad_bin) {
    const double scaled = coordinate / cutoff;
    if (isnan(scaled)) {
        atomicExch(bad_bin, 1);
        return 0;
    }
    constexpr double kLim = static_cast<double>(kCoordinateLimit);
    if (scaled >= kLim) {
        return kCoordinateLimit;
    }
    if (scaled <= -kLim) {
        return -kCoordinateLimit;
    }
    return static_cast<int64_t>(floor(scaled));
}

struct GeneralPrepAcc {
    double smin[3];
    double smax[3];
    double fmin_v[3];
    double fmax_v[3];
    double max_abs;
    int bad_input;
    int bad_wrap;
    int bad_frac;
    int box_invalid;
};

struct GeneralPrepOp {
    __device__ __forceinline__ GeneralPrepAcc operator()(const GeneralPrepAcc& a,
                                                         const GeneralPrepAcc& b) const {
        GeneralPrepAcc out;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            out.smin[c] = fmin(a.smin[c], b.smin[c]);
            out.smax[c] = fmax(a.smax[c], b.smax[c]);
            out.fmin_v[c] = fmin(a.fmin_v[c], b.fmin_v[c]);
            out.fmax_v[c] = fmax(a.fmax_v[c], b.fmax_v[c]);
        }
        out.max_abs = fmax(a.max_abs, b.max_abs);
        out.bad_input = a.bad_input | b.bad_input;
        out.bad_wrap = a.bad_wrap | b.bad_wrap;
        out.bad_frac = a.bad_frac | b.bad_frac;
        out.box_invalid = a.box_invalid | b.box_invalid;
        return out;
    }
};

template <class T>
__global__ void wrap_atoms_general_kernel(const T* __restrict__ positions, int64_t count,
                                          int64_t offset, DevCellMeta meta,
                                          Atom* __restrict__ sources,
                                          DevBounds* __restrict__ src_bounds,
                                          GeneralPrepSummary* __restrict__ summary) {
    GeneralPrepAcc acc;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        acc.smin[c] = INFINITY;
        acc.smax[c] = -INFINITY;
        acc.fmin_v[c] = INFINITY;
        acc.fmax_v[c] = -INFINITY;
    }
    acc.max_abs = 0.0;
    acc.bad_input = 0;
    acc.bad_wrap = 0;
    acc.bad_frac = 0;
    acc.box_invalid = 0;

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const double p[3] = {static_cast<double>(positions[3 * i]),
                             static_cast<double>(positions[3 * i + 1]),
                             static_cast<double>(positions[3 * i + 2])};
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) {
            acc.bad_input = 1;
            continue;
        }
        acc.max_abs = fmax(acc.max_abs, fmax(fabs(p[0]), fmax(fabs(p[1]), fabs(p[2]))));

        int64_t wrap[3] = {0, 0, 0};
        bool wrap_ok = true;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (!meta.dual.active[a]) {
                continue;
            }
            double frac = 0.0;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                frac += dev_mul_scaled_mid(p[c], meta.dual.mid[c][a], meta.dual.exp[a]);
            }
            if (!isfinite(frac) || fabs(frac) >= static_cast<double>(kCoordinateLimit)) {
                wrap_ok = false;
                break;
            }
            wrap[a] = static_cast<int64_t>(floor(frac));
        }
        if (!wrap_ok) {
            acc.bad_wrap = 1;
            continue;
        }

        Atom atom{};
        atom.id = offset + i;
        DevBounds wb{};
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            atom.position[c] = p[c];
            atom.wrap[c] = wrap[c];
            double lo = p[c];
            double hi = p[c];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                if (meta.dual.active[a] && wrap[a] != 0) {
                    dev_fma_wrap(lo, hi, -wrap[a], meta.cell[3 * a + c]);
                }
            }
            wb.lo[c] = lo;
            wb.hi[c] = hi;
            if (!isfinite(lo) || !isfinite(hi)) {
                acc.box_invalid = 1;
            } else {
                acc.smin[c] = fmin(acc.smin[c], lo);
                acc.smax[c] = fmax(acc.smax[c], hi);
            }
        }
        sources[i] = atom;
        src_bounds[i] = wb;

#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (!meta.dual.active[a]) {
                continue;
            }
            double f_lo = 0.0;
            double f_hi = 0.0;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                double p_lo = 0.0;
                double p_hi = 0.0;
                dev_mul_scaled_interval(wb.lo[c], wb.hi[c], meta.dual.lo[c][a], meta.dual.hi[c][a],
                                        meta.dual.exp[a], p_lo, p_hi);
                dev_add_interval(f_lo, f_hi, p_lo, p_hi, f_lo, f_hi);
            }
            if (!isfinite(f_lo) || !isfinite(f_hi)) {
                acc.bad_frac = 1;
            } else {
                acc.fmin_v[a] = fmin(acc.fmin_v[a], f_lo);
                acc.fmax_v[a] = fmax(acc.fmax_v[a], f_hi);
            }
        }
    }

    using BlockReduce = cub::BlockReduce<GeneralPrepAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const GeneralPrepAcc r = BlockReduce(smem).Reduce(acc, GeneralPrepOp{});
    if (threadIdx.x == 0) {
        if (r.bad_input) {
            atomicExch(&summary->bad_input, 1);
        }
        if (r.bad_wrap) {
            atomicExch(&summary->bad_wrap, 1);
        }
        if (r.bad_frac) {
            atomicExch(&summary->bad_frac, 1);
        }
        if (r.box_invalid) {
            atomicExch(&summary->box_invalid, 1);
        }
        if (isfinite(r.max_abs)) {
            atomicMax(&summary->max_abs_coord_ord, double_to_ordered(r.max_abs));
        }
        for (int c = 0; c < 3; ++c) {
            if (isfinite(r.smin[c])) {
                atomicMin(&summary->src_min_ord[c], double_to_ordered(r.smin[c]));
            }
            if (isfinite(r.smax[c])) {
                atomicMax(&summary->src_max_ord[c], double_to_ordered(r.smax[c]));
            }
            if (meta.dual.active[c]) {
                if (isfinite(r.fmin_v[c])) {
                    atomicMin(&summary->frac_min_ord[c], double_to_ordered(r.fmin_v[c]));
                }
                if (isfinite(r.fmax_v[c])) {
                    atomicMax(&summary->frac_max_ord[c], double_to_ordered(r.fmax_v[c]));
                }
            }
        }
    }
}

__global__ void init_0p_nodes_kernel(int64_t count, TargetImage* __restrict__ nodes) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        nodes[i] = TargetImage{i, {0, 0, 0}};
    }
}

struct ImageFilterParams {
    double cell[9];
    double src_min[3];
    double src_max[3];
    double box_lo[3];
    double box_hi[3];
    int64_t lower[3];
    int64_t span[3];
    uint8_t active[3];
    bool box_valid;
};

__device__ __forceinline__ bool eval_image_shift(int64_t idx, const ImageFilterParams& p,
                                                 DevShiftImage& out) {
    const int64_t ny_nz = p.span[1] * p.span[2];
    const int64_t ix = idx / ny_nz;
    const int64_t rem = idx - ix * ny_nz;
    const int64_t iy = rem / p.span[2];
    const int64_t iz = rem - iy * p.span[2];
    const int64_t img[3] = {p.lower[0] + ix, p.lower[1] + iy, p.lower[2] + iz};
    out.img[0] = img[0];
    out.img[1] = img[1];
    out.img[2] = img[2];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        double lo = 0.0;
        double hi = 0.0;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (p.active[a] && img[a] != 0) {
                dev_fma_wrap(lo, hi, img[a], p.cell[3 * a + c]);
            }
        }
        out.shift_pos.lo[c] = lo;
        out.shift_pos.hi[c] = hi;
        if (p.box_valid && isfinite(lo) && isfinite(hi)) {
            double r_lo = 0.0;
            double r_hi = 0.0;
            dev_add_interval(p.src_min[c], p.src_max[c], lo, hi, r_lo, r_hi);
            if (isfinite(r_lo) && isfinite(r_hi) && (r_hi < p.box_lo[c] || r_lo > p.box_hi[c])) {
                return false;
            }
        }
    }
    return true;
}

__global__ void filter_images_general_kernel(int64_t image_count, ImageFilterParams p,
                                             DevShiftImage* __restrict__ out_images,
                                             unsigned long long* __restrict__ counter) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < image_count; idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        DevShiftImage im{};
        if (eval_image_shift(idx, p, im)) {
            const unsigned long long pos = warp_atomic_add(counter, 1ULL);
            if (out_images != nullptr) {
                out_images[pos] = im;
            }
        }
    }
}

__device__ __forceinline__ bool eval_target_node_box(const DevBounds& sb, const DevShiftImage& im,
                                                     bool box_valid, const double box_lo[3],
                                                     const double box_hi[3], DevBounds& out_b) {
    const bool is_zero = im.img[0] == 0 && im.img[1] == 0 && im.img[2] == 0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        double lo = sb.lo[c];
        double hi = sb.hi[c];
        if (!is_zero) {
            dev_add_interval(lo, hi, im.shift_pos.lo[c], im.shift_pos.hi[c], lo, hi);
        }
        out_b.lo[c] = lo;
        out_b.hi[c] = hi;
        if (box_valid && !is_zero && isfinite(lo) && isfinite(hi) &&
            (hi < box_lo[c] || lo > box_hi[c])) {
            return false;
        }
    }
    return true;
}

__global__ void count_target_nodes_general_kernel(
    const DevBounds* __restrict__ src_bounds, int64_t atom_count,
    const DevShiftImage* __restrict__ active_images, int64_t num_images, bool box_valid,
    double box_lo0, double box_lo1, double box_lo2, double box_hi0, double box_hi1, double box_hi2,
    uint64_t node_budget, unsigned long long* __restrict__ total_nodes) {
    const double box_lo[3] = {box_lo0, box_lo1, box_lo2};
    const double box_hi[3] = {box_hi0, box_hi1, box_hi2};
    const int64_t total_work = atom_count * num_images;
    int64_t local_count = 0;
    for (int64_t work = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         work < total_work; work += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (*total_nodes > node_budget) {
            break;
        }
        const int64_t img_idx = work / atom_count;
        const int64_t atom = work - img_idx * atom_count;
        DevBounds nb{};
        if (eval_target_node_box(src_bounds[atom], active_images[img_idx], box_valid, box_lo,
                                 box_hi, nb)) {
            ++local_count;
        }
    }
    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const int64_t block_sum = BlockReduce(smem).Sum(local_count);
    if (threadIdx.x == 0 && block_sum > 0) {
        atomicAdd(total_nodes, static_cast<unsigned long long>(block_sum));
    }
}

__global__ void emit_target_nodes_general_kernel(
    const DevBounds* __restrict__ src_bounds, int64_t atom_count,
    const DevShiftImage* __restrict__ active_images, int64_t num_images, bool box_valid,
    double box_lo0, double box_lo1, double box_lo2, double box_hi0, double box_hi1, double box_hi2,
    TargetImage* __restrict__ out_nodes, DevBounds* __restrict__ out_bounds,
    unsigned long long* __restrict__ cursor) {
    const double box_lo[3] = {box_lo0, box_lo1, box_lo2};
    const double box_hi[3] = {box_hi0, box_hi1, box_hi2};
    const int64_t total_work = atom_count * num_images;
    for (int64_t work = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         work < total_work; work += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t img_idx = work / atom_count;
        const int64_t atom = work - img_idx * atom_count;
        const DevShiftImage im = active_images[img_idx];
        DevBounds nb{};
        if (eval_target_node_box(src_bounds[atom], im, box_valid, box_lo, box_hi, nb)) {
            const unsigned long long pos = warp_atomic_add(cursor, 1ULL);
            out_nodes[pos] = TargetImage{atom, {im.img[0], im.img[1], im.img[2]}};
            out_bounds[pos] = nb;
        }
    }
}

struct UncertaintyAcc {
    double u[3];
};

struct UncertaintyOp {
    __device__ __forceinline__ UncertaintyAcc operator()(const UncertaintyAcc& a,
                                                         const UncertaintyAcc& b) const {
        return {{fmax(a.u[0], b.u[0]), fmax(a.u[1], b.u[1]), fmax(a.u[2], b.u[2])}};
    }
};

__global__ void compute_node_bins_general_kernel(const DevBounds* __restrict__ node_bounds,
                                                 int64_t node_count, double cutoff,
                                                 Bin* __restrict__ bins,
                                                 unsigned long long* __restrict__ uncertainty_ord,
                                                 int* __restrict__ bad_bin) {
    UncertaintyAcc acc{{0.0, 0.0, 0.0}};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < node_count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const DevBounds b = node_bounds[i];
        Bin bin{};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            double span = INFINITY;
            if (isfinite(b.lo[a]) && isfinite(b.hi[a])) {
                span = __dsub_ru(b.hi[a], b.lo[a]);
                if (isnan(span)) {
                    span = INFINITY;
                }
            }
            acc.u[a] = fmax(acc.u[a], span);
            bin.cell[a] = gpu_clamped_bin_floor(b.lo[a], cutoff, bad_bin);
        }
        bins[i] = bin;
    }
    using BlockReduce = cub::BlockReduce<UncertaintyAcc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const UncertaintyAcc r = BlockReduce(smem).Reduce(acc, UncertaintyOp{});
    if (threadIdx.x == 0) {
        for (int a = 0; a < 3; ++a) {
            atomicMax(&uncertainty_ord[a], double_to_ordered(r.u[a]));
        }
    }
}

__global__ void
compute_source_queries_general_kernel(const DevBounds* __restrict__ src_bounds,
                                      int64_t source_count, double cutoff,
                                      const unsigned long long* __restrict__ uncertainty_ord,
                                      Query* __restrict__ queries, int* __restrict__ bad_bin) {
    const double u[3] = {ordered_to_double(uncertainty_ord[0]),
                         ordered_to_double(uncertainty_ord[1]),
                         ordered_to_double(uncertainty_ord[2])};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < source_count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const DevBounds b = src_bounds[i];
        Query q{};
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            double r_lo = -INFINITY;
            if (isfinite(b.lo[a]) && isfinite(u[a])) {
                r_lo = __dsub_rd(__dsub_rd(b.lo[a], cutoff), u[a]);
                if (isnan(r_lo)) {
                    r_lo = -INFINITY;
                }
            }
            double r_hi = INFINITY;
            if (isfinite(b.hi[a])) {
                r_hi = __dadd_ru(b.hi[a], cutoff);
                if (isnan(r_hi)) {
                    r_hi = INFINITY;
                }
            }
            q.lo.cell[a] = gpu_clamped_bin_floor(r_lo, cutoff, bad_bin);
            q.hi.cell[a] = gpu_clamped_bin_floor(r_hi, cutoff, bad_bin);
        }
        queries[i] = q;
    }
}

struct FastFp32Acc {
    double max_err;
    double max_mag;
    int failed;
};

struct FastFp32Op {
    __device__ __forceinline__ FastFp32Acc operator()(const FastFp32Acc& a,
                                                      const FastFp32Acc& b) const {
        return {fmax(a.max_err, b.max_err), fmax(a.max_mag, b.max_mag), a.failed | b.failed};
    }
};

__global__ void encode_fmid_general_kernel(const DevBounds* __restrict__ bounds, int64_t count,
                                           const DevBounds* __restrict__ origin_ref,
                                           Float3* __restrict__ out,
                                           FastFp32Summary* __restrict__ summary) {
    constexpr double kSafe = 0x1p38;
    const DevBounds oref = origin_ref[0];
    double origin[3];
    bool origin_ok = true;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (!isfinite(oref.lo[c]) || !isfinite(oref.hi[c]) || fabs(oref.lo[c]) > kSafe ||
            fabs(oref.hi[c]) > kSafe) {
            origin_ok = false;
            origin[c] = 0.0;
        } else {
            origin[c] = 0.5 * (oref.lo[c] + oref.hi[c]);
        }
    }
    FastFp32Acc acc{0.0, 0.0, origin_ok ? 0 : 1};
    if (origin_ok) {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
            const DevBounds b = bounds[i];
            float coords[3];
            bool ok = true;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                if (!isfinite(b.lo[c]) || !isfinite(b.hi[c])) {
                    ok = false;
                    break;
                }
                const double slo = __dsub_rd(b.lo[c], origin[c]);
                const double shi = __dsub_ru(b.hi[c], origin[c]);
                if (!isfinite(slo) || !isfinite(shi) || fabs(slo) > kSafe || fabs(shi) > kSafe) {
                    ok = false;
                    break;
                }
                const float f = static_cast<float>(0.5 * (slo + shi));
                if (!isfinite(f)) {
                    ok = false;
                    break;
                }
                coords[c] = f;
                const double fd = static_cast<double>(f);
                const double span = fmax(fabs(__dsub_ru(shi, fd)), fabs(__dsub_ru(fd, slo)));
                const double scale = fabs(slo) + fabs(shi);
                const double err = span * (1.0 + 0x1p-48) + 0x1p-48 * scale + 0x1p-120;
                acc.max_err = fmax(acc.max_err, err);
                acc.max_mag = fmax(acc.max_mag, fabs(fd));
            }
            if (!ok) {
                acc.failed = 1;
            } else {
                out[i] = Float3{coords[0], coords[1], coords[2]};
            }
        }
    }
    using BlockReduce = cub::BlockReduce<FastFp32Acc, kBlock>;
    __shared__ typename BlockReduce::TempStorage smem;
    const FastFp32Acc r = BlockReduce(smem).Reduce(acc, FastFp32Op{});
    if (threadIdx.x == 0) {
        if (r.failed) {
            atomicExch(&summary->failed, 1);
        }
        if (isfinite(r.max_err)) {
            atomicMax(&summary->max_err_ord, double_to_ordered(r.max_err));
        }
        if (isfinite(r.max_mag)) {
            atomicMax(&summary->max_mag_ord, double_to_ordered(r.max_mag));
        }
    }
}

__global__ void iota_nodes_kernel(int64_t* out, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        out[i] = i;
    }
}

__global__ void insert_hash_table_kernel(const Bin* unique_bins, const int64_t* num_runs_ptr,
                                         int64_t* table, uint64_t mask) {
    const int64_t num_runs = *num_runs_ptr;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_runs;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const Bin b = unique_bins[idx];
        uint64_t slot = hash_bin_u64(b.cell[0], b.cell[1], b.cell[2]) & mask;
        while (atomicCAS(reinterpret_cast<unsigned long long*>(&table[slot]), ~0ULL,
                         static_cast<unsigned long long>(idx)) != ~0ULL) {
            slot = (slot + 1ULL) & mask;
        }
    }
}

struct GeneralTilePlan {
    int tile_rows;
    int tile_slots;
    int64_t single_row_count;
};

__global__ void plan_general_tile_kernel(const int64_t* __restrict__ counts,
                                         const int64_t* __restrict__ prefix, int row, int rows,
                                         int capacity, int* __restrict__ device_offsets,
                                         GeneralTilePlan* __restrict__ plan_out) {
    __shared__ int sh_tile_rows;
    if (threadIdx.x == 0) {
        const int64_t first_count = counts[row];
        if (first_count > static_cast<int64_t>(capacity)) {
            sh_tile_rows = 0;
            plan_out->tile_rows = 1;
            plan_out->tile_slots = 0;
            plan_out->single_row_count = first_count;
        } else {
            const int64_t base = prefix[row];
            int lo = row + 1;
            int hi = rows;
            while (lo < hi) {
                const int mid = lo + (hi - lo + 1) / 2;
                if (prefix[mid] - base <= static_cast<int64_t>(capacity)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const int tile_rows = lo - row;
            sh_tile_rows = tile_rows;
            plan_out->tile_rows = tile_rows;
            plan_out->tile_slots = static_cast<int>(prefix[lo] - base);
            plan_out->single_row_count = 0;
        }
    }
    __syncthreads();
    const int tile_rows = sh_tile_rows;
    if (tile_rows > 0) {
        const int64_t base = prefix[row];
        for (int k = static_cast<int>(threadIdx.x); k <= tile_rows;
             k += static_cast<int>(blockDim.x)) {
            device_offsets[k] = static_cast<int>(prefix[row + k] - base);
        }
    }
}

__global__ void set_single_tile_offset_kernel(int* __restrict__ device_offsets, int count) {
    device_offsets[0] = 0;
    device_offsets[1] = count;
}

__device__ bool less_bin(Bin a, Bin b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.cell[axis] != b.cell[axis]) {
            return a.cell[axis] < b.cell[axis];
        }
    }
    return false;
}

__device__ int64_t lower_bound_bin(SearchView search, Bin key) {
    int64_t low = 0;
    int64_t high = search.node_count;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (less_bin(search.sorted_bins[middle], key)) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

__device__ bool contains_bin(Query query, Bin key) {
    for (int axis = 0; axis < 3; ++axis) {
        if (key.cell[axis] < query.lo.cell[axis] || key.cell[axis] > query.hi.cell[axis]) {
            return false;
        }
    }
    return true;
}

template <class Visit>
__device__ void visit_ranges(SearchView search, int64_t source, Visit visit) {
    if (search.sorted_bins == nullptr) {
        visit(0, search.node_count, false);
        return;
    }
    const Query query = search.queries[source];
    double volume = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
        volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
    }
    if (volume > 128.0 || volume > static_cast<double>(search.node_count)) {
        constexpr int64_t first = INT64_MIN;
        const int64_t begin = lower_bound_bin(search, {{query.lo.cell[0], first, first}});
        const int64_t end = lower_bound_bin(search, {{query.hi.cell[0] + 1, first, first}});
        visit(begin, end, true);
        return;
    }
    for (int64_t x = query.lo.cell[0]; x <= query.hi.cell[0]; ++x) {
        for (int64_t y = query.lo.cell[1]; y <= query.hi.cell[1]; ++y) {
            for (int64_t z = query.lo.cell[2]; z <= query.hi.cell[2]; ++z) {
                uint64_t slot = hash_bin_u64(x, y, z) & search.hash_mask;
                while (true) {
                    const int64_t run = search.hash_table[slot];
                    if (run < 0) {
                        break;
                    }
                    const Bin b = search.unique_bins[run];
                    if (b.cell[0] == x && b.cell[1] == y && b.cell[2] == z) {
                        const int64_t begin = search.run_offsets[run];
                        visit(begin, begin + search.run_lengths[run], false);
                        break;
                    }
                    slot = (slot + 1ULL) & search.hash_mask;
                }
            }
        }
    }
}

__global__ void count_slots_kernel(SearchView search, int64_t first, int64_t rows,
                                   int64_t* counts) {
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int64_t total = 0;
        visit_ranges(search, first + row,
                     [&] __device__(int64_t begin, int64_t end, bool) { total += end - begin; });
        counts[row] = total;
    }
}

__device__ __forceinline__ void public_shift(const Atom& source, const Atom& target,
                                             const TargetImage& image, int64_t (&shift)[3]) {
    for (int axis = 0; axis < 3; ++axis) {
        shift[axis] = image.image[axis] + source.wrap[axis] - target.wrap[axis];
    }
}

__global__ void classify_kernel(SearchView search, int64_t first_source, const int* offsets,
                                int64_t row_slice, Candidate* slots, Decision* decisions,
                                int* candidate_count) {
    const int64_t source_index = first_source + blockIdx.x;
    const Atom& source = search.sources[source_index];
    const Float3 sm =
        search.fast_fp32 ? search.source_fmid[source_index] : Float3{0.0f, 0.0f, 0.0f};
    const int output_start = offsets[blockIdx.x];
    const int output_end = offsets[blockIdx.x + 1];
    int64_t ordinal = 0;
    int visited = 0;
    visit_ranges(search, source_index, [&] __device__(int64_t begin, int64_t end, bool check_bin) {
        const int64_t start = max(int64_t{0}, row_slice - ordinal);
        const int64_t stop = min(end - begin, row_slice + output_end - output_start - ordinal);
        for (int64_t index = start + threadIdx.x; index < stop; index += blockDim.x) {
            const int slot = output_start + static_cast<int>(ordinal + index - row_slice);
            decisions[slot] = Decision::reject;
            if (check_bin &&
                !contains_bin(search.queries[source_index], search.sorted_bins[begin + index])) {
                continue;
            }
            const int64_t node_index =
                search.sorted_nodes == nullptr ? begin + index : search.sorted_nodes[begin + index];
            const TargetImage& node = search.nodes[node_index];
            const Atom& target = search.targets[node.atom];
            int64_t shift[3];
            public_shift(source, target, node, shift);
            using namespace tonari::detail;
            if (is_zero_shift_self_pair(source.id, target.id, shift)) {
                if (!search.self) {
                    continue;
                }
            } else if (search.half && !is_canonical_half_pair(source.id, target.id, shift)) {
                continue;
            }
            ++visited;
            slots[slot] = {source_index, node_index};
            if (search.fast_fp32) {
                const Float3 tm = search.node_fmid[node_index];
                const float dx = tm.x - sm.x;
                const float dy = tm.y - sm.y;
                const float dz = tm.z - sm.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > search.fast_reject_r2) {
                    continue;
                }
                if (d2 < search.fast_accept_r2) {
                    decisions[slot] = Decision::accept;
                    continue;
                }
            }
            decisions[slot] =
                filter(source.position, target.position, search.cell, shift, search.cutoff);
        }
        ordinal += end - begin;
    });
    using BlockReduce = cub::BlockReduce<int, kThreads>;
    __shared__ BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0) {
        atomicAdd(candidate_count, total);
    }
}

struct MatchDecision {
    const Decision* decisions;
    Decision value;
    __device__ bool operator()(int slot) const { return decisions[slot] == value; }
};

__global__ void refine_kernel(SearchView search, const Candidate* slots, Decision* decisions,
                              const int* ambiguous, const int* ambiguous_count) {
    for (int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         index < *ambiguous_count; index += static_cast<int>(blockDim.x * gridDim.x)) {
        const int slot = ambiguous[index];
        const Candidate work = slots[slot];
        const TargetImage& image = search.nodes[work.target];
        const Atom& source = search.sources[work.source];
        const Atom& target = search.targets[image.atom];
        int64_t shift[3];
        public_shift(source, target, image, shift);
        decisions[slot] =
            exact_inside(source.position, target.position, search.cell, shift, search.cutoff)
                ? Decision::accept
                : Decision::reject;
    }
}

template <class T>
__device__ __forceinline__ void emit_general_soa_edge(SearchView search, Candidate work, int index,
                                                      int64_t* out_source, int64_t* out_target,
                                                      int32_t* out_shifts, T* out_vectors,
                                                      T* out_distances, int* bad_shift) {
    const TargetImage& image = search.nodes[work.target];
    const Atom& source = search.sources[work.source];
    const Atom& target = search.targets[image.atom];
    int64_t shift[3];
    public_shift(source, target, image, shift);
    out_source[index] = source.id;
    out_target[index] = target.id;
    bool valid = true;
    for (int axis = 0; axis < 3; ++axis) {
        if (shift[axis] < INT32_MIN || shift[axis] > INT32_MAX) {
            valid = false;
            out_shifts[3 * index + axis] = 0;
        } else {
            out_shifts[3 * index + axis] = static_cast<int32_t>(shift[axis]);
        }
    }
    if (!valid) {
        atomicExch(bad_shift, 1);
    }
    if (out_vectors != nullptr || out_distances != nullptr) {
        double d[3];
        for (int axis = 0; axis < 3; ++axis) {
            d[axis] = fast_or_exact_displacement(source.position, target.position, search.cell,
                                                 shift, axis);
            if (out_vectors != nullptr) {
                out_vectors[3 * index + axis] = static_cast<T>(d[axis]);
            }
        }
        if (out_distances != nullptr) {
            const double max_abs = fmax(fabs(d[0]), fmax(fabs(d[1]), fabs(d[2])));
            double dist = 0.0;
            if (max_abs == 0.0) {
                dist = 0.0;
            } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            } else {
                dist = hypot(hypot(d[0], d[1]), d[2]);
            }
            out_distances[index] = static_cast<T>(dist);
        }
    }
}

template <class T>
__global__ void fill_general_soa_kernel(SearchView search, const Candidate* slots,
                                        const int* accepted, int count, int64_t* out_source,
                                        int64_t* out_target, int32_t* out_shifts, T* out_vectors,
                                        T* out_distances, int* bad_shift) {
    for (int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); index < count;
         index += static_cast<int>(blockDim.x * gridDim.x)) {
        emit_general_soa_edge<T>(search, slots[accepted[index]], index, out_source, out_target,
                                 out_shifts, out_vectors, out_distances, bad_shift);
    }
}

template <class T>
__global__ void fill_direct_general_soa_kernel(SearchView search, const Candidate* accepted,
                                               int count, int64_t* out_source, int64_t* out_target,
                                               int32_t* out_shifts, T* out_vectors,
                                               T* out_distances, int* bad_shift) {
    for (int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); index < count;
         index += static_cast<int>(blockDim.x * gridDim.x)) {
        emit_general_soa_edge<T>(search, accepted[index], index, out_source, out_target, out_shifts,
                                 out_vectors, out_distances, bad_shift);
    }
}

__global__ void classify_cell_direct_kernel(SearchView search, int64_t first_source,
                                            int64_t batch_sources, Candidate* accepted_out,
                                            int accepted_cap, Candidate* ambiguous_out,
                                            int ambiguous_cap, unsigned long long* status) {
    int visited = 0;
    const int64_t local_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_idx < batch_sources) {
        const int64_t source_index = first_source + local_idx;
        const Query query = search.queries[source_index];
        double volume = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
        }
        if (volume > 128.0 || volume > static_cast<double>(search.node_count)) {
            atomicExch(&status[3], 1ULL);
        } else {
            const Atom source = search.sources[source_index];
            const Float3 sm =
                search.fast_fp32 ? search.source_fmid[source_index] : Float3{0.0f, 0.0f, 0.0f};
            bool aborted = false;
            for (int64_t x = query.lo.cell[0]; x <= query.hi.cell[0] && !aborted; ++x) {
                for (int64_t y = query.lo.cell[1]; y <= query.hi.cell[1] && !aborted; ++y) {
                    for (int64_t z = query.lo.cell[2]; z <= query.hi.cell[2] && !aborted; ++z) {
                        uint64_t slot = hash_bin_u64(x, y, z) & search.hash_mask;
                        while (true) {
                            const int64_t run = search.hash_table[slot];
                            if (run < 0) {
                                break;
                            }
                            const Bin b = search.unique_bins[run];
                            if (b.cell[0] == x && b.cell[1] == y && b.cell[2] == z) {
                                const int64_t begin = search.run_offsets[run];
                                const int64_t end = begin + search.run_lengths[run];
                                for (int64_t idx = begin; idx < end; ++idx) {
                                    const int64_t node_index = search.sorted_nodes[idx];
                                    const TargetImage node = search.nodes[node_index];
                                    const Atom target = search.targets[node.atom];
                                    int64_t shift[3];
                                    public_shift(source, target, node, shift);
                                    using namespace tonari::detail;
                                    if (is_zero_shift_self_pair(source.id, target.id, shift)) {
                                        if (!search.self) {
                                            continue;
                                        }
                                    } else if (search.half && !is_canonical_half_pair(
                                                                  source.id, target.id, shift)) {
                                        continue;
                                    }
                                    ++visited;
                                    Decision dec = Decision::reject;
                                    if (search.fast_fp32) {
                                        const Float3 tm = search.node_fmid[node_index];
                                        const float dx = tm.x - sm.x;
                                        const float dy = tm.y - sm.y;
                                        const float dz = tm.z - sm.z;
                                        const float d2 = dx * dx + dy * dy + dz * dz;
                                        if (d2 > search.fast_reject_r2) {
                                            continue;
                                        }
                                        if (d2 < search.fast_accept_r2) {
                                            dec = Decision::accept;
                                        } else {
                                            dec = filter(source.position, target.position,
                                                         search.cell, shift, search.cutoff);
                                        }
                                    } else {
                                        dec = filter(source.position, target.position, search.cell,
                                                     shift, search.cutoff);
                                    }
                                    if (dec == Decision::accept) {
                                        const unsigned long long pos = atomicAdd(&status[2], 1ULL);
                                        if (pos < static_cast<unsigned long long>(accepted_cap)) {
                                            accepted_out[pos] = {source_index, node_index};
                                        } else {
                                            atomicExch(&status[3], 1ULL);
                                            aborted = true;
                                            break;
                                        }
                                    } else if (dec == Decision::ambiguous) {
                                        const unsigned long long pos = atomicAdd(&status[1], 1ULL);
                                        if (pos < static_cast<unsigned long long>(ambiguous_cap)) {
                                            ambiguous_out[pos] = {source_index, node_index};
                                        } else {
                                            atomicExch(&status[3], 1ULL);
                                            aborted = true;
                                            break;
                                        }
                                    }
                                }
                                break;
                            }
                            slot = (slot + 1U) & search.hash_mask;
                        }
                    }
                }
            }
        }
    }
    using BlockReduce = cub::BlockReduce<int, kThreads>;
    __shared__ BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

__global__ void refine_direct_kernel(SearchView search, const Candidate* ambiguous, int count,
                                     Candidate* accepted_out, int accepted_cap,
                                     unsigned long long* status) {
    for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < count;
         idx += static_cast<int>(blockDim.x * gridDim.x)) {
        const Candidate work = ambiguous[idx];
        const TargetImage& image = search.nodes[work.target];
        const Atom& source = search.sources[work.source];
        const Atom& target = search.targets[image.atom];
        int64_t shift[3];
        public_shift(source, target, image, shift);
        if (exact_inside(source.position, target.position, search.cell, shift, search.cutoff)) {
            const unsigned long long pos = atomicAdd(&status[2], 1ULL);
            if (pos < static_cast<unsigned long long>(accepted_cap)) {
                accepted_out[pos] = work;
            } else {
                atomicExch(&status[3], 1ULL);
            }
        }
    }
}

template <class T>
__global__ void prepare_explicit_sources_kernel(
    const T* __restrict__ pos, const int64_t* __restrict__ ids, const int64_t* __restrict__ wraps,
    int64_t count, double c0, double c1, double c2, double c3, double c4, double c5, double c6,
    double c7, double c8, Atom* __restrict__ out_atoms, DevBounds* __restrict__ out_bounds,
    ExplicitStatus* __restrict__ status) {
    const double cell[9] = {c0, c1, c2, c3, c4, c5, c6, c7, c8};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t id = ids[i];
        if (id < 0) {
            atomicExch(&status->bad_source_id, 1);
            continue;
        }
        Atom atom{};
        atom.id = id;
        DevBounds b{};
        bool ok = true;
        for (int axis = 0; axis < 3; ++axis) {
            const double p = static_cast<double>(pos[3 * i + axis]);
            if (!isfinite(p)) {
                atomicExch(&status->bad_pos, 1);
                ok = false;
                break;
            }
            const int64_t w = wraps[3 * i + axis];
            if (w <= -kCoordinateLimit || w >= kCoordinateLimit) {
                atomicExch(&status->bad_wrap, 1);
                ok = false;
                break;
            }
            atom.position[axis] = p;
            atom.wrap[axis] = w;
        }
        if (!ok) {
            continue;
        }
        for (int axis = 0; axis < 3; ++axis) {
            double lo = atom.position[axis];
            double hi = atom.position[axis];
            for (int row = 0; row < 3; ++row) {
                if (atom.wrap[row] != 0) {
                    dev_fma_wrap(lo, hi, -atom.wrap[row], cell[3 * row + axis]);
                }
            }
            b.lo[axis] = lo;
            b.hi[axis] = hi;
        }
        out_atoms[i] = atom;
        out_bounds[i] = b;
    }
}

template <class T>
__global__ void prepare_explicit_targets_kernel(
    const T* __restrict__ pos, const int64_t* __restrict__ ids, const int64_t* __restrict__ wraps,
    const int64_t* __restrict__ images, int64_t count, double c0, double c1, double c2, double c3,
    double c4, double c5, double c6, double c7, double c8, Atom* __restrict__ out_atoms,
    TargetImage* __restrict__ out_nodes, DevBounds* __restrict__ out_bounds,
    ExplicitKey* __restrict__ out_keys, ExplicitStatus* __restrict__ status) {
    const double cell[9] = {c0, c1, c2, c3, c4, c5, c6, c7, c8};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int64_t id = ids[i];
        out_keys[i] = ExplicitKey{INT64_MIN, i, 0, 0};
        if (id < 0) {
            atomicExch(&status->bad_target_id, 1);
            continue;
        }
        Atom atom{};
        atom.id = id;
        TargetImage node{i, {}};
        bool ok = true;
        for (int axis = 0; axis < 3; ++axis) {
            const double p = static_cast<double>(pos[3 * i + axis]);
            if (!isfinite(p)) {
                atomicExch(&status->bad_pos, 1);
                ok = false;
                break;
            }
            const int64_t w = wraps[3 * i + axis];
            if (w <= -kCoordinateLimit || w >= kCoordinateLimit) {
                atomicExch(&status->bad_wrap, 1);
                ok = false;
                break;
            }
            const int64_t im = images[3 * i + axis];
            if (im <= -kCoordinateLimit || im >= kCoordinateLimit) {
                atomicExch(&status->bad_image, 1);
                ok = false;
                break;
            }
            atom.position[axis] = p;
            atom.wrap[axis] = w;
            node.image[axis] = im;
        }
        if (!ok) {
            continue;
        }
        DevBounds b{};
        for (int axis = 0; axis < 3; ++axis) {
            double lo = atom.position[axis];
            double hi = atom.position[axis];
            for (int row = 0; row < 3; ++row) {
                if (atom.wrap[row] != 0) {
                    dev_fma_wrap(lo, hi, -atom.wrap[row], cell[3 * row + axis]);
                }
            }
            for (int row = 0; row < 3; ++row) {
                if (node.image[row] != 0) {
                    dev_fma_wrap(lo, hi, node.image[row], cell[3 * row + axis]);
                }
            }
            b.lo[axis] = lo;
            b.hi[axis] = hi;
        }
        out_atoms[i] = atom;
        out_nodes[i] = node;
        out_bounds[i] = b;
        out_keys[i] = ExplicitKey{id, node.image[0] - atom.wrap[0], node.image[1] - atom.wrap[1],
                                  node.image[2] - atom.wrap[2]};
    }
}

__global__ void check_adj_dup_i64_kernel(const int64_t* __restrict__ sorted, int64_t count,
                                         int* __restrict__ dup_flag) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i + 1 < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (sorted[i] == sorted[i + 1]) {
            atomicExch(dup_flag, 1);
        }
    }
}

__global__ void check_adj_dup_explicit_key_kernel(const ExplicitKey* __restrict__ sorted,
                                                  int64_t count, int* __restrict__ dup_flag) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i + 1 < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (sorted[i] == sorted[i + 1]) {
            atomicExch(dup_flag, 1);
        }
    }
}

inline void build_device_spatial_index_from_device(const Bin* d_input_bins, size_t count,
                                                   Bin* sorted_bins, int64_t* sorted_nodes,
                                                   Bin* unique_bins, int64_t* run_offsets,
                                                   int64_t* run_lengths, int64_t* hash_table,
                                                   uint64_t hash_mask, cudaStream_t stream,
                                                   DeviceStorage& storage) {
    DeviceBuffer<int64_t> input_nodes(storage, count);
    DeviceBuffer<int64_t> num_runs(storage, 1);
    const unsigned grid_blocks =
        static_cast<unsigned>(std::min<uint64_t>((count + kThreads - 1) / kThreads, 1'048'576ULL));
    iota_nodes_kernel<<<grid_blocks, kThreads, 0, stream>>>(input_nodes.data(),
                                                            static_cast<int64_t>(count));
    check(cudaGetLastError(), "initialize CUDA target indices");

    size_t sort_bytes = 0;
    auto sort_pairs = [&](void* workspace) {
        return cub::DeviceRadixSort::SortPairs(
            workspace, sort_bytes, d_input_bins, sorted_bins, input_nodes.data(), sorted_nodes,
            static_cast<int64_t>(count), BinDecomposer{}, stream);
    };
    check(sort_pairs(nullptr), "size CUDA radix-sort workspace");
    size_t rle_bytes = 0;
    auto rle_encode = [&](void* workspace) {
        return cub::DeviceRunLengthEncode::Encode(workspace, rle_bytes, sorted_bins, unique_bins,
                                                  run_lengths, num_runs.data(),
                                                  static_cast<int64_t>(count), stream);
    };
    check(rle_encode(nullptr), "size CUDA bin run-length encode workspace");
    size_t scan_bytes = 0;
    auto scan_offsets = [&](void* workspace) {
        return cub::DeviceScan::ExclusiveSum(workspace, scan_bytes, run_lengths, run_offsets,
                                             static_cast<int64_t>(count), stream);
    };
    check(scan_offsets(nullptr), "size CUDA bin offset scan workspace");

    DeviceBuffer<std::byte> workspace(storage, std::max({sort_bytes, rle_bytes, scan_bytes}));
    check(sort_pairs(workspace.data()), "sort CUDA target bins");
    check(rle_encode(workspace.data()), "encode CUDA unique bins");
    check(scan_offsets(workspace.data()), "scan CUDA bin offsets");
    check(cudaMemsetAsync(hash_table, 0xff, (static_cast<size_t>(hash_mask) + 1U) * sizeof(int64_t),
                          stream),
          "clear CUDA spatial hash table");
    insert_hash_table_kernel<<<grid_blocks, kThreads, 0, stream>>>(unique_bins, num_runs.data(),
                                                                   hash_table, hash_mask);
    check(cudaGetLastError(), "build CUDA spatial hash table");
}

template <Coordinate T, class Sink>
void run_gpu_general_core(const Atom* d_sources, size_t source_count, const Atom* d_targets,
                          const TargetImage* d_nodes, size_t node_count,
                          const DevBounds* d_src_bounds, const DevBounds* d_node_bounds,
                          const std::array<double, 9>& cell, bool allow_fast_fp32,
                          const SearchOptions& options, bool single_batch, DeviceStorage& storage,
                          cudaStream_t stream, GpuStep3Timer& step3_timer, Sink& sink,
                          bool& gpu_sorted) {
    gpu_sorted = false;
    sink.diagnostics().target_nodes =
        std::max<uint64_t>(sink.diagnostics().target_nodes, static_cast<uint64_t>(node_count));
    const bool tensor_core = options.tensor_core;
    const bool cell_list = choose_cells(options, source_count, node_count);
    if (cell_list) {
        sink.diagnostics().cell_list_sources += source_count;
    } else {
        sink.diagnostics().brute_force_sources += source_count;
    }
    if (tensor_core) {
        sink.diagnostics().tensor_core_sources += source_count;
    }
    if (node_count == 0 || source_count == 0) {
        step3_timer.end_before_d2h(stream);
        step3_timer.commit(sink.diagnostics().gpu_search_ns, true);
        return;
    }

    const size_t sorted_count = cell_list ? node_count : 0;
    const size_t hash_size = cell_list ? std::max<size_t>(16U, std::bit_ceil(2U * node_count)) : 0;
    const uint64_t hash_mask = cell_list ? static_cast<uint64_t>(hash_size - 1U) : 0ULL;

    DeviceBuffer<Bin> sorted_bins(storage, sorted_count);
    DeviceBuffer<int64_t> sorted_nodes(storage, sorted_count);
    DeviceBuffer<Bin> unique_bins(storage, sorted_count);
    DeviceBuffer<int64_t> run_offsets(storage, sorted_count);
    DeviceBuffer<int64_t> run_lengths(storage, sorted_count);
    DeviceBuffer<int64_t> hash_table(storage, hash_size);
    DeviceBuffer<Query> queries(storage, cell_list ? source_count : 0);

    if (cell_list) {
        DeviceBuffer<Bin> input_bins(storage, node_count);
        DeviceBuffer<unsigned long long> d_unc_ord(storage, 3);
        DeviceBuffer<int> d_bad_bin(storage, 1);
        const unsigned long long zero_ord[3] = {double_to_ordered(0.0), double_to_ordered(0.0),
                                                double_to_ordered(0.0)};
        upload(d_unc_ord.data(), std::span<const unsigned long long>(zero_ord, 3), stream);
        check(cudaMemsetAsync(d_bad_bin.data(), 0, sizeof(int), stream), "clear CUDA bin status");

        const unsigned nblocks = static_cast<unsigned>((node_count + kBlock - 1) / kBlock);
        compute_node_bins_general_kernel<<<nblocks, kBlock, 0, stream>>>(
            d_node_bounds, static_cast<int64_t>(node_count), options.cutoff, input_bins.data(),
            d_unc_ord.data(), d_bad_bin.data());
        check(cudaGetLastError(), "compute CUDA target bins");

        const unsigned sblocks = static_cast<unsigned>((source_count + kBlock - 1) / kBlock);
        compute_source_queries_general_kernel<<<sblocks, kBlock, 0, stream>>>(
            d_src_bounds, static_cast<int64_t>(source_count), options.cutoff, d_unc_ord.data(),
            queries.data(), d_bad_bin.data());
        check(cudaGetLastError(), "compute CUDA source bin queries");

        int bad_bin = 0;
        download(std::span<int>(&bad_bin, 1), d_bad_bin.data(), stream);
        finish(stream);
        require_search(bad_bin == 0, "cell_list bin bounds are indeterminate");

        build_device_spatial_index_from_device(input_bins.data(), node_count, sorted_bins.data(),
                                               sorted_nodes.data(), unique_bins.data(),
                                               run_offsets.data(), run_lengths.data(),
                                               hash_table.data(), hash_mask, stream, storage);
    }

    // Optional GPU-computed FP32 screen for large non-extreme explicit/general workloads.
    bool fast_fp32 = false;
    float fast_reject_r2 = 0.0f;
    float fast_accept_r2 = -1.0f;
    const bool try_fp32 = allow_fast_fp32 && !tensor_core && source_count >= 256U &&
                          std::isfinite(options.cutoff) && options.cutoff >= 0x1p-38 &&
                          options.cutoff <= 0x1p38;
    DeviceBuffer<Float3> source_fmid(storage, try_fp32 ? source_count : 0);
    DeviceBuffer<Float3> node_fmid(storage, try_fp32 ? node_count : 0);
    if (try_fp32) {
        DeviceBuffer<FastFp32Summary> d_fsum(storage, 1);
        FastFp32Summary init_f{double_to_ordered(0.0), double_to_ordered(options.cutoff), 0};
        upload(d_fsum.data(), std::span<const FastFp32Summary>(&init_f, 1), stream);
        const unsigned sblocks = static_cast<unsigned>((source_count + kBlock - 1) / kBlock);
        const unsigned nblocks = static_cast<unsigned>((node_count + kBlock - 1) / kBlock);
        encode_fmid_general_kernel<<<sblocks, kBlock, 0, stream>>>(
            d_src_bounds, static_cast<int64_t>(source_count), d_src_bounds, source_fmid.data(),
            d_fsum.data());
        encode_fmid_general_kernel<<<nblocks, kBlock, 0, stream>>>(
            d_node_bounds, static_cast<int64_t>(node_count), d_src_bounds, node_fmid.data(),
            d_fsum.data());
        check(cudaGetLastError(), "encode CUDA general FP32 screen");
        FastFp32Summary fsum{};
        download(std::span<FastFp32Summary>(&fsum, 1), d_fsum.data(), stream);
        finish(stream);
        if (fsum.failed == 0) {
            const double max_err = ordered_to_double(fsum.max_err_ord);
            const double max_mag = ordered_to_double(fsum.max_mag_ord);
            const double err =
                4.0 * max_err + 64.0 * 0x1p-23 * (max_mag + options.cutoff) + 0x1p-110;
            if (std::isfinite(err) && err < 0.25 * options.cutoff) {
                const double r_hi = options.cutoff + err;
                const double r_lo = options.cutoff - err;
                const double rej = r_hi * r_hi * (1.0 + 0x1p-18) + 0x1p-110;
                const double acc = std::max(0.0, r_lo * r_lo * (1.0 - 0x1p-18) - 0x1p-110);
                if (std::isfinite(rej) && std::isfinite(acc) && rej <= 1e35) {
                    const float f_rej = std::nextafter(static_cast<float>(rej),
                                                       std::numeric_limits<float>::infinity());
                    const float f_acc = std::nextafter(static_cast<float>(acc),
                                                       -std::numeric_limits<float>::infinity());
                    if (std::isfinite(f_rej) && std::isfinite(f_acc)) {
                        fast_reject_r2 = f_rej;
                        fast_accept_r2 = f_acc;
                        fast_fp32 = true;
                    }
                }
            }
        }
    }

    SearchView search{d_sources,
                      d_targets,
                      d_nodes,
                      fast_fp32 ? source_fmid.data() : nullptr,
                      fast_fp32 ? node_fmid.data() : nullptr,
                      sorted_bins.data(),
                      sorted_nodes.data(),
                      unique_bins.data(),
                      run_offsets.data(),
                      run_lengths.data(),
                      hash_table.data(),
                      hash_mask,
                      queries.data(),
                      static_cast<int64_t>(node_count),
                      {},
                      options.cutoff,
                      fast_reject_r2,
                      fast_accept_r2,
                      fast_fp32,
                      options.half_list,
                      options.include_self};
    std::copy(cell.begin(), cell.end(), search.cell);

    // Direct cell-list pass (scalar or Tensor Core); any batch that overflows
    // falls through cleanly to the exact bounded tiled path below.
    size_t first_unprocessed = 0;
    if (cell_list) {
        constexpr size_t kDirectSourceBatch = 262144U;
        const uint64_t initial_remaining =
            static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
        const int direct_cap = static_cast<int>(std::min<uint64_t>(
            std::max<uint64_t>(initial_remaining, 1ULL),
            std::max<uint64_t>(uint64_t{1} << 19,
                               std::min(source_count, kDirectSourceBatch) * 16ULL)));
        const int capped_direct = std::min(direct_cap, 1 << 21);
        const int ambig_cap = std::min(capped_direct, 1 << 16);
        DeviceBuffer<Candidate> accepted_buf(storage, capped_direct);
        DeviceBuffer<Candidate> ambiguous_buf(storage, ambig_cap);
        DeviceBuffer<unsigned long long> status_dev(storage, 4);
        DeviceBuffer<int> bad_shift(storage, 1);

        for (; first_unprocessed < source_count;) {
            step3_timer.begin(stream);
            const size_t batch_n = std::min(kDirectSourceBatch, source_count - first_unprocessed);
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - sink.current_edges();
            check(cudaMemsetAsync(status_dev.data(), 0, 4 * sizeof(unsigned long long), stream),
                  "initialize CUDA direct-search status");
            if (tensor_core) {
                constexpr int kTcDirectBlock = 128;
                constexpr int kWarpsPerBlock = kTcDirectBlock / 32;
                const unsigned tc_blocks =
                    static_cast<unsigned>((batch_n + kWarpsPerBlock - 1) / kWarpsPerBlock);
                classify_cell_tensor_core_direct_kernel<kTcDirectBlock>
                    <<<tc_blocks, kTcDirectBlock, 0, stream>>>(
                        search, static_cast<int64_t>(first_unprocessed),
                        static_cast<int64_t>(batch_n), accepted_buf.data(), capped_direct,
                        ambiguous_buf.data(), ambig_cap, status_dev.data());
                check(cudaGetLastError(), "launch CUDA direct Tensor Core cell-list search");
            } else {
                const unsigned blocks = static_cast<unsigned>((batch_n + kThreads - 1) / kThreads);
                classify_cell_direct_kernel<<<blocks, kThreads, 0, stream>>>(
                    search, static_cast<int64_t>(first_unprocessed), static_cast<int64_t>(batch_n),
                    accepted_buf.data(), capped_direct, ambiguous_buf.data(), ambig_cap,
                    status_dev.data());
                check(cudaGetLastError(), "launch CUDA direct cell-list search");
            }
            unsigned long long status_host[4]{};
            download(std::span<unsigned long long>(status_host, 4), status_dev.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                break;
            }
            if (status_host[1] > 0ULL) {
                const int ambig_n = static_cast<int>(status_host[1]);
                refine_direct_kernel<<<static_cast<unsigned>((ambig_n + kThreads - 1) / kThreads),
                                       kThreads, 0, stream>>>(search, ambiguous_buf.data(), ambig_n,
                                                              accepted_buf.data(), capped_direct,
                                                              status_dev.data());
                check(cudaGetLastError(), "launch CUDA direct exact refinement");
                download(std::span<unsigned long long>(status_host, 4), status_dev.data(), stream);
                finish(stream);
                if (status_host[3] != 0ULL) {
                    break;
                }
            }
            sink.diagnostics().candidates += status_host[0];
            sink.diagnostics().exact_resolutions += status_host[1];
            const uint64_t count = status_host[2];
            require_search(count <= remaining_budget, "resource limit exceeded: output edges");
            const bool whole_single = single_batch && first_unprocessed == 0 &&
                                      first_unprocessed + batch_n == source_count;
            if (count > 0) {
                const int count_i = static_cast<int>(count);
                DeviceBuffer<int64_t> out_src(storage, count);
                DeviceBuffer<int64_t> out_dst(storage, count);
                DeviceBuffer<int32_t> out_sh(storage, 3 * count);
                DeviceBuffer<T> out_vec(storage, options.vectors ? 3 * count : 0);
                DeviceBuffer<T> out_dist(storage, options.distances ? count : 0);
                check(cudaMemsetAsync(bad_shift.data(), 0, sizeof(int), stream),
                      "initialize CUDA shift status");
                fill_direct_general_soa_kernel<T>
                    <<<static_cast<unsigned>((count_i + kThreads - 1) / kThreads), kThreads, 0,
                       stream>>>(search, accepted_buf.data(), count_i, out_src.data(),
                                 out_dst.data(), out_sh.data(), out_vec.data(), out_dist.data(),
                                 bad_shift.data());
                check(cudaGetLastError(), "launch CUDA direct neighbor output");
                int shift_error = 0;
                download(std::span<int>(&shift_error, 1), bad_shift.data(), stream);
                finish(stream);
                require_search(shift_error == 0,
                               "a cell shift required by the neighbor list exceeds the int32 "
                               "output range");
                if (whole_single && options.ordering != Ordering::unspecified) {
                    gpu_sorted = sort_soa_on_device<T>(
                        static_cast<int64_t>(count), options.ordering, INT64_MAX, false, out_src,
                        out_dst, out_sh, out_vec, out_dist, options.vectors, options.distances,
                        storage, stream);
                }
                if constexpr (Sink::kIsDeviceSink) {
                    sink.receive(static_cast<int64_t>(count), out_src.data(), out_dst.data(),
                                 out_sh.data(), options.vectors ? out_vec.data() : nullptr,
                                 options.distances ? out_dist.data() : nullptr, storage, stream);
                    step3_timer.end_before_d2h(stream);
                    finish(stream);
                    step3_timer.commit(sink.diagnostics().gpu_search_ns);
                } else {
                    step3_timer.end_before_d2h(stream);
                    sink.receive(static_cast<int64_t>(count), out_src.data(), out_dst.data(),
                                 out_sh.data(), options.vectors ? out_vec.data() : nullptr,
                                 options.distances ? out_dist.data() : nullptr, storage, stream);
                    step3_timer.commit(sink.diagnostics().gpu_search_ns, false);
                }
            } else {
                if (whole_single) {
                    gpu_sorted = true;
                }
                step3_timer.end_before_d2h(stream);
                step3_timer.commit(sink.diagnostics().gpu_search_ns, true);
            }
            first_unprocessed += batch_n;
        }
        if (first_unprocessed == source_count) {
            return;
        }
    }

    // Exact bounded tiled path (handles wide uncertainty, brute_force,
    // periodic/extreme Tensor Core tiles, and arbitrarily high neighbor degrees).
    constexpr int kRowBatch = 32768;
    const int capacity = static_cast<int>(std::min<uint64_t>(
        kTileCapacity,
        source_count > kTileCapacity / node_count ? kTileCapacity : source_count * node_count));
    const size_t row_batch_cap = std::min<size_t>(source_count, kRowBatch);
    DeviceBuffer<int64_t> device_counts(storage, row_batch_cap + 1);
    DeviceBuffer<int64_t> device_prefix(storage, row_batch_cap + 1);
    DeviceBuffer<int> device_offsets(storage, row_batch_cap + 1);
    DeviceBuffer<GeneralTilePlan> d_tile_plan(storage, 1);
    DeviceBuffer<Candidate> slots(storage, capacity);
    DeviceBuffer<Decision> decisions(storage, capacity);
    DeviceBuffer<int> compacted(storage, capacity);
    DeviceBuffer<int> candidate_count(storage, 1), ambiguous_count(storage, 1),
        accepted_count(storage, 1), bad_shift(storage, 1);
    DeviceBuffer<int64_t> out_src(storage, capacity);
    DeviceBuffer<int64_t> out_dst(storage, capacity);
    DeviceBuffer<int32_t> out_sh(storage, 3 * capacity);
    DeviceBuffer<T> out_vec(storage, options.vectors ? 3 * capacity : 0);
    DeviceBuffer<T> out_dist(storage, options.distances ? capacity : 0);

    size_t select_bytes = 0;
    auto select = [&](void* workspace, int n, int* count_ptr, Decision value) {
        return cub::DeviceSelect::If(workspace, select_bytes, cuda::counting_iterator<int>(0),
                                     compacted.data(), count_ptr, n,
                                     MatchDecision{decisions.data(), value}, stream);
    };
    check(select(nullptr, capacity, ambiguous_count.data(), Decision::ambiguous),
          "size CUDA candidate compaction workspace");
    DeviceBuffer<std::byte> select_workspace(storage, select_bytes);

    auto finish_tile = [&](int n) {
        int counts_host[3]{};
        int shift_error = 0;
        const StreamOnError tile_guard(stream);
        check(select(select_workspace.data(), n, ambiguous_count.data(), Decision::ambiguous),
              "compact ambiguous CUDA candidates");
        const int blocks = (n + kThreads - 1) / kThreads;
        refine_kernel<<<blocks, kThreads, 0, stream>>>(search, slots.data(), decisions.data(),
                                                       compacted.data(), ambiguous_count.data());
        check(cudaGetLastError(), "launch CUDA exact refinement");
        check(select(select_workspace.data(), n, accepted_count.data(), Decision::accept),
              "compact accepted CUDA candidates");

        download(std::span<int>(counts_host, 1), candidate_count.data(), stream);
        download(std::span<int>(counts_host + 1, 1), ambiguous_count.data(), stream);
        download(std::span<int>(counts_host + 2, 1), accepted_count.data(), stream);
        finish(stream);
        sink.diagnostics().candidates += static_cast<uint64_t>(counts_host[0]);
        sink.diagnostics().exact_resolutions += static_cast<uint64_t>(counts_host[1]);
        const int count = counts_host[2];
        if (count == 0) {
            step3_timer.end_before_d2h(stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns, true);
            return;
        }
        require_search(static_cast<uint64_t>(count) <=
                           static_cast<uint64_t>(options.budget.edges) - sink.current_edges(),
                       "resource limit exceeded: output edges");
        check(cudaMemsetAsync(bad_shift.data(), 0, sizeof(int), stream),
              "initialize CUDA shift status");
        fill_general_soa_kernel<T><<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            search, slots.data(), compacted.data(), count, out_src.data(), out_dst.data(),
            out_sh.data(), options.vectors ? out_vec.data() : nullptr,
            options.distances ? out_dist.data() : nullptr, bad_shift.data());
        check(cudaGetLastError(), "launch CUDA neighbor output");
        download(std::span<int>(&shift_error, 1), bad_shift.data(), stream);
        finish(stream);
        require_search(shift_error == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        if constexpr (Sink::kIsDeviceSink) {
            sink.receive(count, out_src.data(), out_dst.data(), out_sh.data(),
                         options.vectors ? out_vec.data() : nullptr,
                         options.distances ? out_dist.data() : nullptr, storage, stream);
            step3_timer.end_before_d2h(stream);
            finish(stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns);
        } else {
            step3_timer.end_before_d2h(stream);
            sink.receive(count, out_src.data(), out_dst.data(), out_sh.data(),
                         options.vectors ? out_vec.data() : nullptr,
                         options.distances ? out_dist.data() : nullptr, storage, stream);
            step3_timer.commit(sink.diagnostics().gpu_search_ns, false);
        }
    };

    if (tensor_core && !cell_list) {
        const size_t node_step = std::min<size_t>(node_count, static_cast<size_t>(capacity));
        const size_t source_step = std::max<size_t>(
            1, std::min<size_t>(source_count, static_cast<size_t>(capacity) / node_step));
        for (size_t s0 = 0; s0 < source_count; s0 += source_step) {
            const size_t s_rows = std::min(source_step, source_count - s0);
            for (size_t n0 = 0; n0 < node_count; n0 += node_step) {
                step3_timer.begin(stream);
                const size_t n_cols = std::min(node_step, node_count - n0);
                const int n = static_cast<int>(s_rows * n_cols);
                check(cudaMemsetAsync(candidate_count.data(), 0, sizeof(int), stream),
                      "initialize CUDA candidate count");
                const dim3 grid(static_cast<unsigned>((n_cols + 15) / 16),
                                static_cast<unsigned>((s_rows + 15) / 16));
                classify_tensor_core<<<grid, 32, 0, stream>>>(
                    search, static_cast<int64_t>(s0), static_cast<int64_t>(s_rows),
                    static_cast<int64_t>(n0), static_cast<int64_t>(n_cols), slots.data(),
                    decisions.data(), candidate_count.data());
                check(cudaGetLastError(), "launch CUDA Tensor Core screen");
                finish_tile(n);
            }
        }
        return;
    }

    size_t prefix_scan_bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, prefix_scan_bytes, device_counts.data(),
                                        device_prefix.data(),
                                        static_cast<int64_t>(row_batch_cap + 1), stream),
          "size CUDA general tile prefix scan");
    DeviceBuffer<std::byte> prefix_scan_ws(storage, prefix_scan_bytes);

    auto run_tile = [&](int64_t first, int num_rows, int n_slots, int64_t slice) {
        if (n_slots == 0) {
            return;
        }
        step3_timer.begin(stream);
        const StreamOnError tile_guard(stream);
        check(cudaMemsetAsync(candidate_count.data(), 0, sizeof(int), stream),
              "initialize CUDA candidate count");
        classify_kernel<<<static_cast<unsigned>(num_rows), kThreads, 0, stream>>>(
            search, first, device_offsets.data(), slice, slots.data(), decisions.data(),
            candidate_count.data());
        check(cudaGetLastError(), "launch CUDA cutoff filter");
        finish_tile(n_slots);
    };

    for (size_t first = first_unprocessed; first < source_count; first += kRowBatch) {
        const int rows = static_cast<int>(std::min<size_t>(kRowBatch, source_count - first));
        step3_timer.begin(stream);
        if (cell_list) {
            count_slots_kernel<<<(rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                search, static_cast<int64_t>(first), rows, device_counts.data());
            check(cudaGetLastError(), "launch CUDA cell-list counts");
        } else {
            gpu_native::fill_i64_kernel<<<(rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                device_counts.data(), rows, static_cast<int64_t>(node_count));
            check(cudaGetLastError(), "fill CUDA brute-force counts");
        }
        check(cudaMemsetAsync(device_counts.data() + rows, 0, sizeof(int64_t), stream),
              "zero CUDA general count sentinel");
        check(cub::DeviceScan::ExclusiveSum(prefix_scan_ws.data(), prefix_scan_bytes,
                                            device_counts.data(), device_prefix.data(),
                                            static_cast<int64_t>(rows + 1), stream),
              "scan CUDA general tile offsets");
        int row = 0;
        while (row < rows) {
            plan_general_tile_kernel<<<1, 256, 0, stream>>>(
                device_counts.data(), device_prefix.data(), row, rows, capacity,
                device_offsets.data(), d_tile_plan.data());
            check(cudaGetLastError(), "plan CUDA general tile");
            GeneralTilePlan plan{};
            download(std::span<GeneralTilePlan>(&plan, 1), d_tile_plan.data(), stream);
            finish(stream);
            if (plan.single_row_count > static_cast<int64_t>(capacity)) {
                for (int64_t slice = 0; slice < plan.single_row_count;) {
                    const int len = static_cast<int>(
                        std::min<int64_t>(capacity, plan.single_row_count - slice));
                    set_single_tile_offset_kernel<<<1, 1, 0, stream>>>(device_offsets.data(), len);
                    check(cudaGetLastError(), "set CUDA single-row tile offset");
                    run_tile(static_cast<int64_t>(first + row), 1, len, slice);
                    slice += len;
                }
                ++row;
                continue;
            }
            run_tile(static_cast<int64_t>(first + row), plan.tile_rows, plan.tile_slots, 0);
            row += plan.tile_rows;
        }
    }
}

template <Coordinate T, class Sink>
void run_gpu_general(const T* d_pos_ptr, size_t count, const std::array<double, 9>& cell,
                     const uint8_t* pbc, const std::array<std::array<Interval, 3>, 3>& dual,
                     int64_t offset, uint64_t remaining_image_budget, const SearchOptions& options,
                     CudaExecution execution, bool single_batch, DeviceStorage& storage, Sink& sink,
                     bool& gpu_sorted) {
    gpu_sorted = false;
    if (count == 0) {
        gpu_sorted = true;
        return;
    }

    std::array<bool, 3> active{};
    bool periodic = false;
    for (int a = 0; a < 3; ++a) {
        active[a] = pbc[a] != 0;
        periodic = periodic || active[a];
    }

    DevCellMeta meta{};
    std::copy(cell.begin(), cell.end(), meta.cell);
    meta.dual = make_scaled_dual(dual, active);

    cudaStream_t stream = execution.stream;
    const StreamOnError guard(stream);
    GpuStep3Timer step3_timer;
    step3_timer.begin(stream);

    DeviceBuffer<Atom> d_sources(storage, count);
    DeviceBuffer<DevBounds> d_src_bounds(storage, count);
    DeviceBuffer<GeneralPrepSummary> d_summary(storage, 1);
    GeneralPrepSummary init_sum{};
    const uint64_t pos_inf_ord = double_to_ordered(std::numeric_limits<double>::infinity());
    const uint64_t neg_inf_ord = double_to_ordered(-std::numeric_limits<double>::infinity());
    for (int c = 0; c < 3; ++c) {
        init_sum.src_min_ord[c] = pos_inf_ord;
        init_sum.src_max_ord[c] = neg_inf_ord;
        init_sum.frac_min_ord[c] = pos_inf_ord;
        init_sum.frac_max_ord[c] = neg_inf_ord;
    }
    init_sum.max_abs_coord_ord = double_to_ordered(0.0);
    upload(d_summary.data(), std::span<const GeneralPrepSummary>(&init_sum, 1), stream);

    const unsigned atom_blocks = static_cast<unsigned>((count + kBlock - 1) / kBlock);
    wrap_atoms_general_kernel<T><<<atom_blocks, kBlock, 0, stream>>>(
        d_pos_ptr, static_cast<int64_t>(count), offset, meta, d_sources.data(), d_src_bounds.data(),
        d_summary.data());
    check(cudaGetLastError(), "launch CUDA general wrap and bounds");
    GeneralPrepSummary summary{};
    download(std::span<GeneralPrepSummary>(&summary, 1), d_summary.data(), stream);
    finish(stream);

    require_input(summary.bad_input == 0, "positions must contain only finite values");
    require_search(summary.bad_wrap == 0,
                   "geometry-certification failed: representative wrap exceeds checked range");
    require_search(summary.bad_frac == 0,
                   "geometry-certification failed: image range exceeds checked integer range");

    std::array<int64_t, 3> lower{};
    std::array<int64_t, 3> upper{};
    int64_t image_count = 1;
    for (int a = 0; a < 3; ++a) {
        if (!active[a]) {
            continue;
        }
        const double fmin = ordered_to_double(summary.frac_min_ord[a]);
        const double fmax = ordered_to_double(summary.frac_max_ord[a]);
        Interval norm;
        for (int c = 0; c < 3; ++c) {
            norm = norm + Interval(detail::magnitude(dual[c][a]));
        }
        const Interval extent = Interval(fmax) - Interval(fmin) + Interval(options.cutoff) * norm;
        const long double bound = std::floor(extent.hi);
        require_search(std::isfinite(bound) && bound >= 0.0L &&
                           bound < static_cast<long double>(kCoordinateLimit),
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
    sink.diagnostics().images += static_cast<uint64_t>(image_count);

    double max_cell_abs = 0.0;
    for (double v : cell) {
        max_cell_abs = std::max(max_cell_abs, std::abs(v));
    }
    const bool allow_fast_fp32 =
        max_cell_abs <= 0x1p38 && ordered_to_double(summary.max_abs_coord_ord) <= 0x1p38;

    if (!periodic) {
        require_search(static_cast<uint64_t>(count) <= options.budget.nodes,
                       "resource limit exceeded: target-image nodes");
        DeviceBuffer<TargetImage> d_nodes(storage, count);
        init_0p_nodes_kernel<<<atom_blocks, kBlock, 0, stream>>>(static_cast<int64_t>(count),
                                                                 d_nodes.data());
        check(cudaGetLastError(), "initialize CUDA 0P general nodes");
        run_gpu_general_core<T>(d_sources.data(), count, d_sources.data(), d_nodes.data(), count,
                                d_src_bounds.data(), d_src_bounds.data(), cell, allow_fast_fp32,
                                options, single_batch, storage, stream, step3_timer, sink,
                                gpu_sorted);
        return;
    }

    // Periodic: filter candidate images and emit target nodes completely on GPU.
    bool box_valid = summary.box_invalid == 0;
    ImageFilterParams ip{};
    std::copy(cell.begin(), cell.end(), ip.cell);
    for (int c = 0; c < 3; ++c) {
        ip.src_min[c] = ordered_to_double(summary.src_min_ord[c]);
        ip.src_max[c] = ordered_to_double(summary.src_max_ord[c]);
        ip.lower[c] = lower[c];
        ip.span[c] = upper[c] - lower[c] + 1;
        ip.active[c] = active[c] ? 1U : 0U;
        if (box_valid) {
            const Interval blo = Interval(ip.src_min[c]) - Interval(options.cutoff);
            const Interval bhi = Interval(ip.src_max[c]) + Interval(options.cutoff);
            if (!detail::finite(blo) || !detail::finite(bhi) ||
                std::abs(blo.lo) > std::numeric_limits<double>::max() ||
                std::abs(bhi.hi) > std::numeric_limits<double>::max()) {
                box_valid = false;
            } else {
                double dlo = static_cast<double>(blo.lo);
                if (static_cast<long double>(dlo) > blo.lo) {
                    dlo = std::nextafter(dlo, -std::numeric_limits<double>::infinity());
                }
                double dhi = static_cast<double>(bhi.hi);
                if (static_cast<long double>(dhi) < bhi.hi) {
                    dhi = std::nextafter(dhi, std::numeric_limits<double>::infinity());
                }
                ip.box_lo[c] = dlo;
                ip.box_hi[c] = dhi;
            }
        }
    }
    ip.box_valid = box_valid;

    DeviceBuffer<unsigned long long> d_counter(storage, 1);
    check(cudaMemsetAsync(d_counter.data(), 0, sizeof(unsigned long long), stream),
          "clear CUDA active image count");
    const unsigned img_blocks =
        static_cast<unsigned>(std::min<int64_t>((image_count + kBlock - 1) / kBlock, 65535));
    filter_images_general_kernel<<<img_blocks, kBlock, 0, stream>>>(image_count, ip, nullptr,
                                                                    d_counter.data());
    check(cudaGetLastError(), "count CUDA active periodic images");
    unsigned long long active_image_count = 0;
    download(std::span<unsigned long long>(&active_image_count, 1), d_counter.data(), stream);
    finish(stream);

    if (active_image_count == 0ULL) {
        run_gpu_general_core<T>(d_sources.data(), count, d_sources.data(), nullptr, 0,
                                d_src_bounds.data(), nullptr, cell, allow_fast_fp32, options,
                                single_batch, storage, stream, step3_timer, sink, gpu_sorted);
        return;
    }

    DeviceBuffer<DevShiftImage> d_active_images(storage, static_cast<size_t>(active_image_count));
    check(cudaMemsetAsync(d_counter.data(), 0, sizeof(unsigned long long), stream),
          "clear CUDA active image cursor");
    filter_images_general_kernel<<<img_blocks, kBlock, 0, stream>>>(
        image_count, ip, d_active_images.data(), d_counter.data());
    check(cudaGetLastError(), "emit CUDA active periodic images");

    check(cudaMemsetAsync(d_counter.data(), 0, sizeof(unsigned long long), stream),
          "clear CUDA target node count");
    require_search(active_image_count <=
                       static_cast<unsigned long long>(INT64_MAX) / std::max<size_t>(count, 1U),
                   "resource limit exceeded: target-image nodes");
    const int64_t total_work =
        static_cast<int64_t>(count) * static_cast<int64_t>(active_image_count);
    const unsigned work_blocks =
        static_cast<unsigned>(std::min<int64_t>((total_work + kBlock - 1) / kBlock, 65535));
    count_target_nodes_general_kernel<<<work_blocks, kBlock, 0, stream>>>(
        d_src_bounds.data(), static_cast<int64_t>(count), d_active_images.data(),
        static_cast<int64_t>(active_image_count), ip.box_valid, ip.box_lo[0], ip.box_lo[1],
        ip.box_lo[2], ip.box_hi[0], ip.box_hi[1], ip.box_hi[2],
        static_cast<uint64_t>(options.budget.nodes), d_counter.data());
    check(cudaGetLastError(), "count CUDA general target nodes");
    unsigned long long node_count_ull = 0;
    download(std::span<unsigned long long>(&node_count_ull, 1), d_counter.data(), stream);
    finish(stream);
    require_search(node_count_ull <= static_cast<uint64_t>(options.budget.nodes),
                   "resource limit exceeded: target-image nodes");

    const size_t node_count = static_cast<size_t>(node_count_ull);
    DeviceBuffer<TargetImage> d_nodes(storage, node_count);
    DeviceBuffer<DevBounds> d_node_bounds(storage, node_count);
    if (node_count > 0) {
        check(cudaMemsetAsync(d_counter.data(), 0, sizeof(unsigned long long), stream),
              "clear CUDA target node cursor");
        emit_target_nodes_general_kernel<<<work_blocks, kBlock, 0, stream>>>(
            d_src_bounds.data(), static_cast<int64_t>(count), d_active_images.data(),
            static_cast<int64_t>(active_image_count), ip.box_valid, ip.box_lo[0], ip.box_lo[1],
            ip.box_lo[2], ip.box_hi[0], ip.box_hi[1], ip.box_hi[2], d_nodes.data(),
            d_node_bounds.data(), d_counter.data());
        check(cudaGetLastError(), "emit CUDA general target nodes");
    }

    run_gpu_general_core<T>(d_sources.data(), count, d_sources.data(), d_nodes.data(), node_count,
                            d_src_bounds.data(), d_node_bounds.data(), cell, allow_fast_fp32,
                            options, single_batch, storage, stream, step3_timer, sink, gpu_sorted);
}

template <Coordinate T, class Sink>
void run_gpu_explicit(const T* d_src_pos, const int64_t* d_src_ids, const int64_t* d_src_wraps,
                      size_t n_sources, const T* d_tgt_pos, const int64_t* d_tgt_ids,
                      const int64_t* d_tgt_wraps, const int64_t* d_tgt_images, size_t n_targets,
                      const std::array<double, 9>& cell, const SearchOptions& options,
                      DeviceStorage& storage, cudaStream_t stream, Sink& sink, bool& gpu_sorted) {
    gpu_sorted = false;
    const StreamOnError guard(stream);
    GpuStep3Timer step3_timer;
    step3_timer.begin(stream);

    DeviceBuffer<Atom> d_sources(storage, n_sources);
    DeviceBuffer<DevBounds> d_src_bounds(storage, n_sources);
    DeviceBuffer<Atom> d_targets(storage, n_targets);
    DeviceBuffer<TargetImage> d_nodes(storage, n_targets);
    DeviceBuffer<DevBounds> d_node_bounds(storage, n_targets);
    DeviceBuffer<ExplicitKey> d_target_keys(storage, n_targets);
    DeviceBuffer<ExplicitStatus> d_status(storage, 1);
    check(cudaMemsetAsync(d_status.data(), 0, sizeof(ExplicitStatus), stream),
          "clear CUDA explicit status");

    if (n_sources > 0) {
        const unsigned sblocks = static_cast<unsigned>((n_sources + kBlock - 1) / kBlock);
        prepare_explicit_sources_kernel<T><<<sblocks, kBlock, 0, stream>>>(
            d_src_pos, d_src_ids, d_src_wraps, static_cast<int64_t>(n_sources), cell[0], cell[1],
            cell[2], cell[3], cell[4], cell[5], cell[6], cell[7], cell[8], d_sources.data(),
            d_src_bounds.data(), d_status.data());
        check(cudaGetLastError(), "prepare CUDA explicit sources");
    }
    if (n_targets > 0) {
        const unsigned tblocks = static_cast<unsigned>((n_targets + kBlock - 1) / kBlock);
        prepare_explicit_targets_kernel<T><<<tblocks, kBlock, 0, stream>>>(
            d_tgt_pos, d_tgt_ids, d_tgt_wraps, d_tgt_images, static_cast<int64_t>(n_targets),
            cell[0], cell[1], cell[2], cell[3], cell[4], cell[5], cell[6], cell[7], cell[8],
            d_targets.data(), d_nodes.data(), d_node_bounds.data(), d_target_keys.data(),
            d_status.data());
        check(cudaGetLastError(), "prepare CUDA explicit targets");
    }

    if (n_sources > 1) {
        DeviceBuffer<int64_t> d_sorted_ids(storage, n_sources);
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, d_src_ids, d_sorted_ids.data(),
                                             static_cast<int64_t>(n_sources), 0, 64, stream),
              "size CUDA explicit source ID sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortKeys(ws.data(), sort_bytes, d_src_ids, d_sorted_ids.data(),
                                             static_cast<int64_t>(n_sources), 0, 64, stream),
              "sort CUDA explicit source IDs");
        const unsigned sblocks = static_cast<unsigned>((n_sources + kBlock - 1) / kBlock);
        check_adj_dup_i64_kernel<<<sblocks, kBlock, 0, stream>>>(
            d_sorted_ids.data(), static_cast<int64_t>(n_sources), &d_status.data()->dup_source_id);
        check(cudaGetLastError(), "check CUDA explicit source ID uniqueness");
    }

    if (n_targets > 1) {
        DeviceBuffer<ExplicitKey> d_sorted_keys(storage, n_targets);
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, d_target_keys.data(),
                                             d_sorted_keys.data(), static_cast<int64_t>(n_targets),
                                             ExplicitKeyDecomposer{}, stream),
              "size CUDA explicit target key sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortKeys(ws.data(), sort_bytes, d_target_keys.data(),
                                             d_sorted_keys.data(), static_cast<int64_t>(n_targets),
                                             ExplicitKeyDecomposer{}, stream),
              "sort CUDA explicit target keys");
        const unsigned tblocks = static_cast<unsigned>((n_targets + kBlock - 1) / kBlock);
        check_adj_dup_explicit_key_kernel<<<tblocks, kBlock, 0, stream>>>(
            d_sorted_keys.data(), static_cast<int64_t>(n_targets),
            &d_status.data()->dup_target_key);
        check(cudaGetLastError(), "check CUDA explicit target key uniqueness");
    }

    ExplicitStatus status{};
    download(std::span<ExplicitStatus>(&status, 1), d_status.data(), stream);
    finish(stream);

    require_input(status.bad_source_id == 0 && status.dup_source_id == 0,
                  "source global IDs must be unique and nonnegative");
    require_input(status.bad_target_id == 0, "target global IDs must be nonnegative");
    require_input(status.bad_pos == 0, "positions must contain only finite values");
    require_search(status.bad_wrap == 0,
                   "geometry-certification failed: explicit wrap exceeds checked range");
    require_search(status.bad_image == 0,
                   "geometry-certification failed: explicit image exceeds checked range");
    require_input(status.dup_target_key == 0, "duplicate explicit target atom-image key");

    double max_cell_abs = 0.0;
    for (double v : cell) {
        max_cell_abs = std::max(max_cell_abs, std::abs(v));
    }
    const bool allow_fast_fp32 = max_cell_abs <= 0x1p38;
    run_gpu_general_core<T>(d_sources.data(), n_sources, d_targets.data(), d_nodes.data(),
                            n_targets, d_src_bounds.data(), d_node_bounds.data(), cell,
                            allow_fast_fp32, options, true, storage, stream, step3_timer, sink,
                            gpu_sorted);
}

} // namespace gpu_general
