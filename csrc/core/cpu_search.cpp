#include <tonari/neighbor_list.hpp>

#include "binning.hpp"
#include "exact_arithmetic.hpp"
#include "geometry.hpp"
#include "pair_policy.hpp"
#include "parallel.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace tonari {
namespace {

using detail::Bin;
using detail::bin_coordinate;
using detail::ExplicitTargetKey;
using detail::FloatingEnvironment;
using detail::Geometry;
using detail::inside;
using detail::Integer;
using detail::Interval;
using detail::is_canonical_half_pair;
using detail::is_zero_shift_self_pair;
using detail::kCoordinateLimit;
using detail::pair_mode;
using detail::PairMode;
using detail::parallel_for;
using detail::prepare_geometry;
using detail::require_input;
using detail::require_search;
using detail::require_unique_source_ids;
using detail::require_unique_target_keys;
using detail::validate_batch_view;
using detail::validate_explicit_extents;
using detail::validate_options;

struct PairBuffer {
    std::vector<std::int64_t> indices;
    std::vector<std::int32_t> shifts;
};

struct PairBuffers : Diagnostics {
    std::vector<PairBuffer> chunks;
    std::size_t pair_count = 0;
};

struct TargetImage {
    std::int64_t target;
    std::array<std::int64_t, 3> image;
    std::array<double, 3> mid;
    std::array<Interval, 3> position;
};

struct Counters {
    std::uint64_t candidates = 0;
    std::uint64_t exact = 0;
};

struct HashSlot {
    Bin key{};
    std::uint32_t offset{};
    std::uint32_t count{};
};

std::size_t hash_bin(std::int64_t x, std::int64_t y, std::int64_t z) noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(x) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<std::uint64_t>(y) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<std::uint64_t>(z) * 0x94d049bb133111ebULL;
    h ^= h >> 30U;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27U;
    return static_cast<std::size_t>(h);
}

// Fast outward sum of two intervals using binary64 error bounds when inputs are
// in ordinary range, falling back to nextafterl exact Interval addition otherwise.
Interval fast_add_interval(Interval a, Interval b) noexcept {
    constexpr long double kSafe = 0x1p400L;
    if (std::isfinite(a.lo) && std::isfinite(a.hi) && std::isfinite(b.lo) && std::isfinite(b.hi) &&
        std::abs(a.lo) <= kSafe && std::abs(a.hi) <= kSafe && std::abs(b.lo) <= kSafe &&
        std::abs(b.hi) <= kSafe) {
        const long double lo = a.lo + b.lo;
        const long double hi = a.hi + b.hi;
        constexpr long double kEps = 0x1p-51L;
        constexpr long double kSub = 0x1p-1000L;
        const long double lo_err = kEps * std::abs(lo) + kSub;
        const long double hi_err = kEps * std::abs(hi) + kSub;
        return {lo - lo_err, hi + hi_err};
    }
    return a + b;
}

bool keep_identity(std::int64_t source, std::int64_t target,
                   const std::array<std::int64_t, 3>& shift, PairMode mode) {
    const std::int64_t values[3] = {shift[0], shift[1], shift[2]};
    if (is_zero_shift_self_pair(source, target, values)) {
        return (static_cast<std::uint8_t>(mode) & 1U) != 0U;
    }
    return (static_cast<std::uint8_t>(mode) & 2U) == 0U ||
           is_canonical_half_pair(source, target, values);
}

struct Search {
    const std::vector<double>& positions;
    const Geometry& geometry;
    double cutoff;
    PairMode mode;
    Algorithm algorithm;
    std::int64_t edge_budget;
    std::atomic<std::int64_t>& reserved_edges;
    std::span<const std::int64_t> ids;
    std::vector<TargetImage> targets;
    std::vector<std::array<double, 3>> source_mid;
    std::vector<HashSlot> hash_table;
    std::vector<std::size_t> occupied_slots;
    std::size_t hash_mask = 0;
    std::array<long double, 3> uncertainty{};
    bool fast_filter_valid = false;
    double fast_reject_r2 = 0.0;
    double fast_accept_r2 = -1.0;

    Search(const std::vector<double>& positions_in, const Geometry& geometry_in, double cutoff_in,
           PairMode mode_in, Algorithm algorithm_in, std::int64_t edge_budget_in,
           std::atomic<std::int64_t>& reserved_edges_in, std::span<const std::int64_t> ids_in = {})
        : positions(positions_in), geometry(geometry_in), cutoff(cutoff_in), mode(mode_in),
          algorithm(algorithm_in), edge_budget(edge_budget_in), reserved_edges(reserved_edges_in),
          ids(ids_in) {}

    void prepare_fast_filter(std::int64_t source_count) {
        source_mid.resize(static_cast<std::size_t>(source_count));
        constexpr long double kSafeCoord = 0x1p200L;
        constexpr double kMinCutoff = 0x1p-200;
        constexpr double kMaxCutoff = 0x1p200;
        bool ok = std::isfinite(cutoff) && cutoff >= kMinCutoff && cutoff <= kMaxCutoff;
        double max_coord = cutoff;
        double max_half_width = 0.0;

        for (std::int64_t s = 0; s < source_count; ++s) {
            for (int c = 0; c < 3; ++c) {
                const Interval iv = geometry.wrapped[s][c];
                if (!detail::finite(iv) || std::abs(iv.lo) > kSafeCoord ||
                    std::abs(iv.hi) > kSafeCoord) {
                    ok = false;
                    source_mid[s][c] = 0.0;
                } else {
                    const long double mid_ld = 0.5L * (iv.lo + iv.hi);
                    const auto mid_d = static_cast<double>(mid_ld);
                    source_mid[s][c] = mid_d;
                    const double hw = static_cast<double>(
                        std::max(std::abs(iv.hi - mid_d), std::abs(mid_d - iv.lo)));
                    max_coord = std::max(max_coord, std::abs(mid_d));
                    max_half_width = std::max(max_half_width, hw);
                }
            }
        }
        for (TargetImage& node : targets) {
            for (int c = 0; c < 3; ++c) {
                const Interval iv = node.position[c];
                if (!detail::finite(iv) || std::abs(iv.lo) > kSafeCoord ||
                    std::abs(iv.hi) > kSafeCoord) {
                    ok = false;
                    node.mid[c] = 0.0;
                } else {
                    const long double mid_ld = 0.5L * (iv.lo + iv.hi);
                    const auto mid_d = static_cast<double>(mid_ld);
                    node.mid[c] = mid_d;
                    const double hw = static_cast<double>(
                        std::max(std::abs(iv.hi - mid_d), std::abs(mid_d - iv.lo)));
                    max_coord = std::max(max_coord, std::abs(mid_d));
                    max_half_width = std::max(max_half_width, hw);
                }
            }
        }
        if (!ok || !std::isfinite(max_coord) || !std::isfinite(max_half_width)) {
            fast_filter_valid = false;
            return;
        }
        // Triangle-inequality bound: true Euclidean distance differs from
        // binary64 sqrt((tx-sx)^2+(ty-sy)^2+(tz-sz)^2) by at most err.
        const double err = 4.0 * max_half_width + 64.0 * 0x1p-53 * (max_coord + cutoff) + 0x1p-500;
        if (!std::isfinite(err) || err >= 0.25 * cutoff) {
            fast_filter_valid = false;
            return;
        }
        const double r_hi = cutoff + err;
        const double r_lo = cutoff - err;
        fast_reject_r2 = r_hi * r_hi * (1.0 + 0x1p-44);
        fast_accept_r2 = r_lo * r_lo * (1.0 - 0x1p-44);
        fast_filter_valid = std::isfinite(fast_reject_r2) && std::isfinite(fast_accept_r2);
    }

    void prepare(std::int64_t node_budget) {
        const auto count = static_cast<std::int64_t>(geometry.wrapped.size());
        if (count == 0) {
            prepare_index(0);
            return;
        }

        // Compute certified global source bounding box expanded by cutoff so
        // periodic images provably outside every source's cutoff sphere are
        // never materialized or binned.
        std::array<long double, 3> src_min{};
        std::array<long double, 3> src_max{};
        src_min.fill(std::numeric_limits<long double>::infinity());
        src_max.fill(-std::numeric_limits<long double>::infinity());
        bool box_valid = true;
        for (std::int64_t atom = 0; atom < count; ++atom) {
            for (int c = 0; c < 3; ++c) {
                const Interval iv = geometry.wrapped[atom][c];
                if (!detail::finite(iv)) {
                    box_valid = false;
                } else {
                    src_min[c] = std::min(src_min[c], iv.lo);
                    src_max[c] = std::max(src_max[c], iv.hi);
                }
            }
        }
        std::array<long double, 3> box_lo{};
        std::array<long double, 3> box_hi{};
        if (box_valid) {
            for (int c = 0; c < 3; ++c) {
                box_lo[c] = (Interval(src_min[c]) - Interval(cutoff)).lo;
                box_hi[c] = (Interval(src_max[c]) + Interval(cutoff)).hi;
                if (!std::isfinite(box_lo[c]) || !std::isfinite(box_hi[c])) {
                    box_valid = false;
                }
            }
        }

        std::array<double, 3> d_box_lo{};
        std::array<double, 3> d_box_hi{};
        bool fast_box = box_valid;
        constexpr long double kSafeBox = 0x1p400L;
        if (fast_box) {
            for (int c = 0; c < 3; ++c) {
                if (std::abs(box_lo[c]) > kSafeBox || std::abs(box_hi[c]) > kSafeBox ||
                    std::abs(src_min[c]) > kSafeBox || std::abs(src_max[c]) > kSafeBox) {
                    fast_box = false;
                } else {
                    const auto lo_d = static_cast<double>(box_lo[c]);
                    const auto hi_d = static_cast<double>(box_hi[c]);
                    d_box_lo[c] = lo_d - (0x1p-48 * std::abs(lo_d) + 0x1p-900);
                    d_box_hi[c] = hi_d + (0x1p-48 * std::abs(hi_d) + 0x1p-900);
                }
            }
        }
        std::vector<std::array<double, 6>> atom_dbox;
        if (fast_box) {
            atom_dbox.resize(static_cast<std::size_t>(count));
            for (std::int64_t atom = 0; atom < count; ++atom) {
                for (int c = 0; c < 3; ++c) {
                    const auto lo_d = static_cast<double>(geometry.wrapped[atom][c].lo);
                    const auto hi_d = static_cast<double>(geometry.wrapped[atom][c].hi);
                    atom_dbox[atom][2 * c] = lo_d - (0x1p-50 * std::abs(lo_d) + 0x1p-950);
                    atom_dbox[atom][2 * c + 1] = hi_d + (0x1p-50 * std::abs(hi_d) + 0x1p-950);
                }
            }
        }

        const std::size_t reserve_hint = static_cast<std::size_t>(
            std::min<std::int64_t>({node_budget, count * geometry.image_count, count * 2 + 64}));
        targets.reserve(reserve_hint);

        for (std::int64_t x = geometry.lower[0]; x <= geometry.upper[0]; ++x) {
            for (std::int64_t y = geometry.lower[1]; y <= geometry.upper[1]; ++y) {
                for (std::int64_t z = geometry.lower[2]; z <= geometry.upper[2]; ++z) {
                    const std::array<std::int64_t, 3> img{x, y, z};
                    std::array<Interval, 3> shift_pos{};
                    for (int c = 0; c < 3; ++c) {
                        for (int a = 0; a < 3; ++a) {
                            if (geometry.active[a] && img[a] != 0) {
                                shift_pos[c] =
                                    shift_pos[c] + Interval(static_cast<long double>(img[a])) *
                                                       Interval(geometry.cell[3 * a + c]);
                            }
                        }
                    }
                    // Coarse per-image rejection against source bounding box.
                    if (box_valid) {
                        bool image_possible = true;
                        for (int c = 0; c < 3; ++c) {
                            if (!detail::finite(shift_pos[c])) {
                                continue;
                            }
                            const Interval img_range =
                                fast_add_interval(Interval(src_min[c], src_max[c]), shift_pos[c]);
                            if (detail::finite(img_range) &&
                                (img_range.hi < box_lo[c] || img_range.lo > box_hi[c])) {
                                image_possible = false;
                                break;
                            }
                        }
                        if (!image_possible) {
                            continue;
                        }
                    }

                    const bool is_zero_img = x == 0 && y == 0 && z == 0;
                    // Fast binary64 outward shift bounds for inner halo filter.
                    bool use_fast_shift = fast_box && !is_zero_img;
                    std::array<double, 3> sh_lo{};
                    std::array<double, 3> sh_hi{};
                    if (use_fast_shift) {
                        for (int c = 0; c < 3; ++c) {
                            if (!detail::finite(shift_pos[c]) ||
                                std::abs(shift_pos[c].lo) > kSafeBox ||
                                std::abs(shift_pos[c].hi) > kSafeBox) {
                                use_fast_shift = false;
                                break;
                            }
                            const auto lo_d = static_cast<double>(shift_pos[c].lo);
                            const auto hi_d = static_cast<double>(shift_pos[c].hi);
                            sh_lo[c] = lo_d - (0x1p-50 * std::abs(lo_d) + 0x1p-950);
                            sh_hi[c] = hi_d + (0x1p-50 * std::abs(hi_d) + 0x1p-950);
                        }
                    }

                    if (use_fast_shift) {
                        const auto widen_lo = [](double a, double b) {
                            const double diff = a - b;
                            return diff - (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
                        };
                        const auto widen_hi = [](double a, double b) {
                            const double diff = a - b;
                            return diff + (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
                        };
                        const double cut_lo0 = widen_lo(d_box_lo[0], sh_hi[0]);
                        const double cut_hi0 = widen_hi(d_box_hi[0], sh_lo[0]);
                        const double cut_lo1 = widen_lo(d_box_lo[1], sh_hi[1]);
                        const double cut_hi1 = widen_hi(d_box_hi[1], sh_lo[1]);
                        const double cut_lo2 = widen_lo(d_box_lo[2], sh_hi[2]);
                        const double cut_hi2 = widen_hi(d_box_hi[2], sh_lo[2]);
                        for (std::int64_t atom = 0; atom < count; ++atom) {
                            const auto& ab = atom_dbox[atom];
                            if (ab[1] < cut_lo0 || ab[0] > cut_hi0 || ab[3] < cut_lo1 ||
                                ab[2] > cut_hi1 || ab[5] < cut_lo2 || ab[4] > cut_hi2) {
                                continue;
                            }
                            std::array<Interval, 3> pos{};
                            for (int c = 0; c < 3; ++c) {
                                pos[c] = fast_add_interval(geometry.wrapped[atom][c], shift_pos[c]);
                            }
                            require_search(std::cmp_less(targets.size(), node_budget),
                                           "resource limit exceeded: target-image nodes");
                            targets.push_back(TargetImage{
                                .target = atom, .image = img, .mid = {}, .position = pos});
                        }
                        continue;
                    }

                    for (std::int64_t atom = 0; atom < count; ++atom) {
                        std::array<Interval, 3> pos{};
                        bool inside_box = true;
                        for (int c = 0; c < 3; ++c) {
                            pos[c] = is_zero_img ? geometry.wrapped[atom][c]
                                                 : fast_add_interval(geometry.wrapped[atom][c],
                                                                     shift_pos[c]);
                            if (box_valid && !is_zero_img && detail::finite(pos[c]) &&
                                (pos[c].hi < box_lo[c] || pos[c].lo > box_hi[c])) {
                                inside_box = false;
                                break;
                            }
                        }
                        if (!inside_box) {
                            continue;
                        }
                        require_search(std::cmp_less(targets.size(), node_budget),
                                       "resource limit exceeded: target-image nodes");
                        targets.push_back(
                            TargetImage{.target = atom, .image = img, .mid = {}, .position = pos});
                    }
                }
            }
        }
        prepare_index(count);
    }

    bool query_bounds(const std::array<Interval, 3>& source, Bin& low, Bin& high) const {
        for (int c = 0; c < 3; ++c) {
            const auto reach =
                fast_add_interval(fast_add_interval(source[c], Interval(-cutoff, cutoff)),
                                  Interval(-uncertainty[c], 0.0L));
            if (!bin_coordinate(reach.lo, cutoff, low[c]) ||
                !bin_coordinate(reach.hi, cutoff, high[c])) {
                return false;
            }
        }
        return true;
    }

    bool prepare_bins(std::int64_t source_count, bool automatic) {
        if (targets.empty()) {
            return true;
        }
        const std::size_t n = targets.size();
        std::vector<Bin> node_bins(n);
        for (std::size_t index = 0; index < n; ++index) {
            Bin bin{};
            for (int c = 0; c < 3; ++c) {
                const Interval position = targets[index].position[c];
                if (!detail::finite(position) || !bin_coordinate(position.lo, cutoff, bin[c])) {
                    return false;
                }
                uncertainty[c] = std::max(uncertainty[c], detail::up(position.hi - position.lo));
            }
            node_bins[index] = bin;
        }
        if (automatic && source_count > 0) {
            // An enclosure of all sources certifies the automatic dispatch once.
            // Workers can then construct their individual query boxes concurrently.
            auto bounds = geometry.wrapped.front();
            for (std::int64_t source = 1; source < source_count; ++source) {
                for (int c = 0; c < 3; ++c) {
                    const auto p = geometry.wrapped[source][c];
                    if (!detail::finite(p)) {
                        return false;
                    }
                    bounds[c].lo = std::min(bounds[c].lo, p.lo);
                    bounds[c].hi = std::max(bounds[c].hi, p.hi);
                }
            }
            Bin low{};
            Bin high{};
            if (!query_bounds(bounds, low, high)) {
                return false;
            }
        }

        // Build flat open-addressed spatial hash table (load factor <= 0.5)
        // and reorder targets contiguously by bin for cache-local scanning.
        const std::size_t table_size = std::max<std::size_t>(16U, std::bit_ceil(2U * n));
        hash_mask = table_size - 1U;
        hash_table.assign(table_size, HashSlot{});
        std::vector<std::size_t> node_slot(n);
        occupied_slots.clear();
        occupied_slots.reserve(n);

        for (std::size_t i = 0; i < n; ++i) {
            const Bin& b = node_bins[i];
            std::size_t slot = hash_bin(b[0], b[1], b[2]) & hash_mask;
            while (hash_table[slot].count != 0U && hash_table[slot].key != b) {
                slot = (slot + 1U) & hash_mask;
            }
            if (hash_table[slot].count == 0U) {
                hash_table[slot].key = b;
                occupied_slots.push_back(slot);
            }
            ++hash_table[slot].count;
            node_slot[i] = slot;
        }

        std::uint32_t running = 0;
        for (const std::size_t slot : occupied_slots) {
            hash_table[slot].offset = running;
            running += hash_table[slot].count;
        }

        std::vector<TargetImage> ordered(n);
        // Reuse hash_table[slot].count temporarily as write cursor offset.
        for (const std::size_t slot : occupied_slots) {
            hash_table[slot].count = 0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            HashSlot& entry = hash_table[node_slot[i]];
            ordered[entry.offset + entry.count] = targets[i];
            ++entry.count;
        }
        targets = std::move(ordered);
        return true;
    }

    void prepare_index(std::int64_t source_count) {
        const bool automatic = algorithm == Algorithm::automatic;
        if (automatic) {
            algorithm =
                source_count && targets.size() > 16384U / static_cast<std::size_t>(source_count)
                    ? Algorithm::cell_list
                    : Algorithm::brute_force;
        }
        if (algorithm == Algorithm::cell_list && !prepare_bins(source_count, automatic)) {
            require_search(automatic,
                           "geometry-certification failed: cell_list bin coordinate range");
            algorithm = Algorithm::brute_force;
            hash_table.clear();
            occupied_slots.clear();
            hash_mask = 0;
        }
        prepare_fast_filter(source_count);
    }

    void reserve_edge(std::int64_t& local_credit) const {
        if (local_credit > 0) {
            --local_credit;
            return;
        }
        std::int64_t reserved = reserved_edges.load(std::memory_order_relaxed);
        std::int64_t grant = 0;
        do {
            require_search(reserved < edge_budget, "resource limit exceeded: output edges");
            grant = std::min<std::int64_t>(256, edge_budget - reserved);
        } while (!reserved_edges.compare_exchange_weak(reserved, reserved + grant,
                                                       std::memory_order_relaxed));
        local_credit = grant - 1;
    }

    void candidate(std::int64_t source, std::size_t node_index, PairBuffer& output,
                   Counters& counters, std::int64_t& local_credit) const {
        const TargetImage& target = targets[node_index];
        const std::array<std::int64_t, 3> shift{
            target.image[0] + geometry.wraps[source][0] - geometry.wraps[target.target][0],
            target.image[1] + geometry.wraps[source][1] - geometry.wraps[target.target][1],
            target.image[2] + geometry.wraps[source][2] - geometry.wraps[target.target][2]};
        const std::int64_t source_id = ids.empty() ? source : ids[source];
        const std::int64_t target_id = ids.empty() ? target.target : ids[target.target];
        if (!keep_identity(source_id, target_id, shift, mode)) {
            return;
        }
        ++counters.candidates;

        bool decided = false;
        if (fast_filter_valid) {
            const auto& sm = source_mid[source];
            const double dx = target.mid[0] - sm[0];
            const double dy = target.mid[1] - sm[1];
            const double dz = target.mid[2] - sm[2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > fast_reject_r2) {
                return;
            }
            if (d2 < fast_accept_r2) {
                decided = true;
            }
        }
        if (!decided) {
            bool exact = false;
            const bool accepted =
                inside(positions.data() + 3 * source, positions.data() + 3 * target.target,
                       geometry.cell.data(), shift, cutoff, &exact);
            counters.exact += exact ? 1U : 0U;
            if (!accepted) {
                return;
            }
        }
        for (int a = 0; a < 3; ++a) {
            require_search(
                shift[a] >= std::numeric_limits<std::int32_t>::min() &&
                    shift[a] <= std::numeric_limits<std::int32_t>::max(),
                "a cell shift required by the neighbor list exceeds the int32 output range");
        }
        reserve_edge(local_credit);
        output.indices.push_back(source);
        output.indices.push_back(target.target);
        output.shifts.push_back(static_cast<std::int32_t>(shift[0]));
        output.shifts.push_back(static_cast<std::int32_t>(shift[1]));
        output.shifts.push_back(static_cast<std::int32_t>(shift[2]));
    }

    void query(std::int64_t source, PairBuffer& output, Counters& counters,
               std::int64_t& local_credit) const {
        if (algorithm == Algorithm::brute_force) {
            for (std::size_t node = 0; node < targets.size(); ++node) {
                candidate(source, node, output, counters, local_credit);
            }
            return;
        }
        if (targets.empty()) {
            return;
        }
        Bin low{};
        Bin high{};
        require_search(query_bounds(geometry.wrapped[source], low, high),
                       "geometry-certification failed: cell_list bin coordinate range");
        // Sparse occupied bins avoid allocating storage proportional to vacuum.
        // Large uncertainty queries scan occupied bins instead of an enormous
        // empty Cartesian range; both branches still prune by bin coordinates.
        long double query_count = 1.0L;
        for (int c = 0; c < 3; ++c) {
            query_count *= static_cast<long double>(high[c] - low[c] + 1);
        }
        if (query_count > static_cast<long double>(occupied_slots.size())) {
            for (const std::size_t slot : occupied_slots) {
                const HashSlot& entry = hash_table[slot];
                if (entry.key[0] >= low[0] && entry.key[0] <= high[0] && entry.key[1] >= low[1] &&
                    entry.key[1] <= high[1] && entry.key[2] >= low[2] && entry.key[2] <= high[2]) {
                    const std::size_t end = static_cast<std::size_t>(entry.offset) + entry.count;
                    for (std::size_t node = entry.offset; node < end; ++node) {
                        candidate(source, node, output, counters, local_credit);
                    }
                }
            }
        } else {
            for (std::int64_t x = low[0]; x <= high[0]; ++x) {
                for (std::int64_t y = low[1]; y <= high[1]; ++y) {
                    for (std::int64_t z = low[2]; z <= high[2]; ++z) {
                        std::size_t slot = hash_bin(x, y, z) & hash_mask;
                        while (hash_table[slot].count != 0U) {
                            const HashSlot& entry = hash_table[slot];
                            if (entry.key[0] == x && entry.key[1] == y && entry.key[2] == z) {
                                const std::size_t end =
                                    static_cast<std::size_t>(entry.offset) + entry.count;
                                for (std::size_t node = entry.offset; node < end; ++node) {
                                    candidate(source, node, output, counters, local_credit);
                                }
                                break;
                            }
                            slot = (slot + 1U) & hash_mask;
                        }
                    }
                }
            }
        }
    }
};

void execute_search(Search& search, std::int64_t source_count, std::int64_t offset,
                    std::int64_t num_threads, PairBuffers& result) {
    result.target_nodes =
        std::max(result.target_nodes, static_cast<std::uint64_t>(search.targets.size()));
    if (search.algorithm == Algorithm::cell_list) {
        result.cell_list_sources += static_cast<std::uint64_t>(source_count);
    } else {
        result.brute_force_sources += static_cast<std::uint64_t>(source_count);
    }
    if (!source_count) {
        return;
    }
    constexpr std::int64_t chunk_size = 64;
    const std::int64_t task_count = (source_count - 1) / chunk_size + 1;
    std::vector<PairBuffer> local_chunks(static_cast<std::size_t>(task_count));
    std::vector<Counters> counters(static_cast<std::size_t>(task_count));
    parallel_for(task_count, num_threads, [&](std::int64_t task) {
        const FloatingEnvironment worker_environment;
        PairBuffer& output = local_chunks[task];
        std::int64_t local_credit = 0;
        for (std::int64_t source = task * chunk_size;
             source < std::min(source_count, (task + 1) * chunk_size); ++source) {
            search.query(source, output, counters[task], local_credit);
        }
        if (local_credit > 0) {
            search.reserved_edges.fetch_sub(local_credit, std::memory_order_relaxed);
        }
        if (offset != 0) {
            for (std::int64_t& index : output.indices) {
                index += offset;
            }
        }
    });
    for (const Counters& counter : counters) {
        result.candidates += counter.candidates;
        result.exact_resolutions += counter.exact;
    }
    for (PairBuffer& chunk : local_chunks) {
        const std::size_t count = chunk.indices.size() / 2;
        require_search(count <= static_cast<std::size_t>(search.edge_budget) - result.pair_count,
                       "resource limit exceeded: output edges");
        result.pair_count += count;
        result.chunks.push_back(std::move(chunk));
    }
}

template <Coordinate T>
void append_geometry(NeighborList<T>& result, const T* source, const T* target, const T* cell,
                     const Edge& edge, const SearchOptions& options) {
    std::array<long double, 3> d{};
    const bool zero_shift = edge.shift[0] == 0 && edge.shift[1] == 0 && edge.shift[2] == 0;
    for (int c = 0; c < 3; ++c) {
        if (zero_shift) {
            const double val = static_cast<double>(target[c]) - static_cast<double>(source[c]);
            if (std::isfinite(val)) {
                d[c] = val;
                continue;
            }
        } else {
            const auto t = static_cast<long double>(target[c]);
            const auto s = static_cast<long double>(source[c]);
            long double val = t - s;
            long double scale = std::abs(t) + std::abs(s);
            for (int a = 0; a < 3; ++a) {
                if (edge.shift[a] != 0) {
                    const long double term = static_cast<long double>(edge.shift[a]) *
                                             static_cast<long double>(cell[3 * a + c]);
                    val += term;
                    scale += std::abs(term);
                }
            }
            if constexpr (std::numeric_limits<long double>::digits >= 64) {
                if (std::isfinite(val) && std::isfinite(scale) && scale <= 0x1p400L &&
                    (scale == 0.0L || std::abs(val) >= 0x1p-6L * scale)) {
                    d[c] = val;
                    continue;
                }
            }
        }
        auto component = Integer::from_double(target[c]) - Integer::from_double(source[c]);
        for (int a = 0; a < 3; ++a) {
            if (edge.shift[a] != 0) {
                component =
                    component + Integer::from_double(cell[3 * a + c]).times_shift(edge.shift[a]);
            }
        }
        d[c] = component.coordinate_value();
    }
    if (options.vectors) {
        result.vectors.push_back(
            {static_cast<T>(d[0]), static_cast<T>(d[1]), static_cast<T>(d[2])});
    }
    if (options.distances) {
        const auto d0 = static_cast<double>(d[0]);
        const auto d1 = static_cast<double>(d[1]);
        const auto d2 = static_cast<double>(d[2]);
        const double max_abs = std::max({std::abs(d0), std::abs(d1), std::abs(d2)});
        if (max_abs == 0.0) {
            result.distances.push_back(T{0});
        } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
            result.distances.push_back(static_cast<T>(std::sqrt(d0 * d0 + d1 * d1 + d2 * d2)));
        } else {
            result.distances.push_back(static_cast<T>(std::hypot(d[0], d[1], d[2])));
        }
    }
}

template <Coordinate T>
NeighborList<T> assemble(const PairBuffers& pairs, const SearchOptions& options,
                         std::span<const T> sources, std::span<const T> targets,
                         std::span<const T> cells, std::span<const std::int64_t> offsets,
                         std::span<const std::int64_t> source_ids = {},
                         std::span<const std::int64_t> target_ids = {}) {
    NeighborList<T> result;
    result.diagnostics = pairs;
    result.edges.reserve(pairs.pair_count);
    if (options.vectors) {
        result.vectors.reserve(pairs.pair_count);
    }
    if (options.distances) {
        result.distances.reserve(pairs.pair_count);
    }

    // Keep local slots until ordering and geometry reconstruction are complete.
    // Distinct explicit images may refer to different slots for the same target.
    for (const auto& chunk : pairs.chunks) {
        if (chunk.indices.empty()) {
            continue;
        }
        const std::int64_t structure =
            offsets.size() <= 2 ? 0
                                : static_cast<std::int64_t>(
                                      std::ranges::upper_bound(offsets, chunk.indices.front()) -
                                      offsets.begin() - 1);
        for (std::size_t i = 0; i < chunk.indices.size() / 2; ++i) {
            result.edges.push_back(
                {structure,
                 chunk.indices[2 * i],
                 chunk.indices[2 * i + 1],
                 {chunk.shifts[3 * i], chunk.shifts[3 * i + 1], chunk.shifts[3 * i + 2]}});
        }
    }
    const auto public_key = [&](Edge edge) {
        if (!source_ids.empty()) {
            edge.source = source_ids[edge.source];
        }
        if (!target_ids.empty()) {
            edge.target = target_ids[edge.target];
        }
        return edge;
    };
    if (source_ids.empty()) {
        if (options.ordering == Ordering::lexicographic) {
            std::ranges::sort(result.edges);
        }
    } else if (options.ordering == Ordering::lexicographic) {
        std::ranges::sort(result.edges, {}, public_key);
    } else if (options.ordering == Ordering::source) {
        std::ranges::sort(result.edges, {},
                          [&](const Edge& edge) { return source_ids[edge.source]; });
    }
    if (options.vectors || options.distances) {
        for (const auto& edge : result.edges) {
            append_geometry(result, &sources[3 * edge.source], &targets[3 * edge.target],
                            &cells[9 * edge.structure], edge, options);
        }
    }
    if (!source_ids.empty()) {
        for (auto& edge : result.edges) {
            edge = public_key(edge);
        }
    }
    return result;
}

} // namespace

template <Coordinate T>
NeighborList<T> neighbor_list(BatchView<T> batch, const SearchOptions& options, CpuExecution cpu) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        require_input(options.algorithm != Algorithm::experimental_tensor_core,
                      "experimental_tensor_core requires the CUDA backend");
        require_input(cpu.threads > 0, "cpu_threads must be positive");
        const std::size_t batches = validate_batch_view(batch);
        const PairMode mode = pair_mode(options.half_list, options.include_self);
        PairBuffers pairs;
        std::int64_t image_total = 0;
        for (std::size_t index = 0; index < batches; ++index) {
            const std::int64_t begin = batch.offsets[index];
            const std::int64_t end = batch.offsets[index + 1];
            const auto start_pos = static_cast<std::ptrdiff_t>(3 * begin);
            const auto end_pos = static_cast<std::ptrdiff_t>(3 * end);
            const std::vector<double> local_positions(batch.positions.begin() + start_pos,
                                                      batch.positions.begin() + end_pos);
            std::array<double, 9> cell{};
            std::copy_n(batch.cells.begin() + static_cast<std::ptrdiff_t>(9 * index), 9,
                        cell.begin());
            const Geometry geometry =
                prepare_geometry(local_positions, cell.data(), batch.pbc.data() + 3 * index,
                                 options.cutoff, options.budget.images - image_total);
            if (end == begin) {
                continue;
            }
            image_total += geometry.image_count;
            std::atomic<std::int64_t> reserved_edges(static_cast<std::int64_t>(pairs.pair_count));
            Search search(local_positions, geometry, options.cutoff, mode, options.algorithm,
                          options.budget.edges, reserved_edges);
            search.prepare(options.budget.nodes);
            pairs.images += static_cast<std::uint64_t>(geometry.image_count);
            // Source-owned chunks share immutable metadata and resolved topology is
            // stored once. No second fill predicate can disagree at a boundary.
            execute_search(search, end - begin, begin, cpu.threads, pairs);
        }
        return assemble(pairs, options, batch.positions, batch.positions, batch.cells,
                        batch.offsets);
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CPU host allocation");
    }
}

template <Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> view, const SearchOptions& options,
                                       CpuExecution cpu) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        require_input(options.algorithm != Algorithm::experimental_tensor_core,
                      "experimental_tensor_core requires the CUDA backend");
        require_input(cpu.threads > 0, "cpu_threads must be positive");
        validate_explicit_extents(view, options);
        require_unique_source_ids(view.source_ids);
        for (const std::int64_t id : view.target_ids) {
            require_input(id >= 0, "target global IDs must be nonnegative");
        }

        const std::size_t n_sources = view.source_ids.size();
        const std::size_t n_targets = view.target_ids.size();
        const std::size_t total = n_sources + n_targets;
        std::array<double, 9> cell{};
        std::ranges::copy(view.cell, cell.begin());

        Geometry geometry;
        geometry.cell = cell;
        geometry.active.fill(true);
        std::vector<double> positions;
        positions.reserve(3 * total);
        positions.insert(positions.end(), view.sources.begin(), view.sources.end());
        positions.insert(positions.end(), view.targets.begin(), view.targets.end());
        std::vector<std::int64_t> ids(view.source_ids.begin(), view.source_ids.end());
        ids.insert(ids.end(), view.target_ids.begin(), view.target_ids.end());
        geometry.wraps.resize(total);
        geometry.wrapped.resize(total);
        for (std::size_t atom = 0; atom < total; ++atom) {
            const auto wraps = atom < n_sources ? view.source_wraps : view.target_wraps;
            const std::size_t row = atom < n_sources ? atom : atom - n_sources;
            for (int a = 0; a < 3; ++a) {
                const std::int64_t wrap = wraps[3 * row + a];
                require_search(wrap > -kCoordinateLimit && wrap < kCoordinateLimit,
                               "geometry-certification failed: explicit wrap exceeds checked "
                               "range");
                geometry.wraps[atom][a] = wrap;
            }
            for (int c = 0; c < 3; ++c) {
                require_input(std::isfinite(positions[3 * atom + c]),
                              "positions must contain only finite values");
                Interval wrapped(positions[3 * atom + c]);
                for (int a = 0; a < 3; ++a) {
                    wrapped =
                        wrapped - Interval(static_cast<long double>(geometry.wraps[atom][a])) *
                                      Interval(cell[3 * a + c]);
                }
                geometry.wrapped[atom][c] = wrapped;
            }
        }

        std::atomic<std::int64_t> reserved_edges(0);
        Search search(positions, geometry, options.cutoff,
                      pair_mode(options.half_list, options.include_self), options.algorithm,
                      options.budget.edges, reserved_edges, ids);
        search.targets.reserve(n_targets);
        std::vector<ExplicitTargetKey> target_keys;
        target_keys.reserve(n_targets);
        for (std::size_t target = 0; target < n_targets; ++target) {
            TargetImage node{.target = static_cast<std::int64_t>(n_sources + target),
                             .image = {},
                             .mid = {},
                             .position = geometry.wrapped[n_sources + target]};
            std::array<std::int64_t, 3> public_image{};
            for (int a = 0; a < 3; ++a) {
                const std::int64_t image = view.target_images[3 * target + a];
                require_search(image > -kCoordinateLimit && image < kCoordinateLimit,
                               "geometry-certification failed: explicit image exceeds checked "
                               "range");
                node.image[a] = image;
                public_image[a] = image - geometry.wraps[n_sources + target][a];
            }
            target_keys.emplace_back(view.target_ids[target], public_image[0], public_image[1],
                                     public_image[2]);
            for (int c = 0; c < 3; ++c) {
                for (int a = 0; a < 3; ++a) {
                    node.position[c] =
                        node.position[c] + Interval(static_cast<long double>(node.image[a])) *
                                               Interval(cell[3 * a + c]);
                }
            }
            search.targets.push_back(node);
        }
        require_unique_target_keys(target_keys);
        search.prepare_index(static_cast<std::int64_t>(n_sources));
        PairBuffers pairs;
        execute_search(search, static_cast<std::int64_t>(n_sources), 0, cpu.threads, pairs);
        for (PairBuffer& chunk : pairs.chunks) {
            for (std::size_t i = 1; i < chunk.indices.size(); i += 2) {
                chunk.indices[i] -= static_cast<std::int64_t>(n_sources);
            }
        }
        return assemble<T>(pairs, options, view.sources, view.targets, view.cell, {},
                           view.source_ids, view.target_ids);
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CPU host allocation");
    }
}

template NeighborList<float> neighbor_list(BatchView<float>, const SearchOptions&, CpuExecution);
template NeighborList<double> neighbor_list(BatchView<double>, const SearchOptions&, CpuExecution);
template NeighborList<float> search_explicit_images(ExplicitImages<float>, const SearchOptions&,
                                                    CpuExecution);
template NeighborList<double> search_explicit_images(ExplicitImages<double>, const SearchOptions&,
                                                     CpuExecution);

} // namespace tonari
