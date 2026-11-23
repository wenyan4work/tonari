#include "robust_neighbors_cpu.h"
#include "robust_geometry.h"
#include "thread_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <vector>

namespace neighbor_search {
namespace {

using robust::Geometry;
using robust::Interval;
using Bin = std::array<int64_t, 3>;

struct TargetImage {
    int64_t target;
    std::array<int64_t, 3> image;
    std::array<Interval, 3> position;
};

struct Counters {
    uint64_t candidates = 0;
    uint64_t exact = 0;
};

bool bin_coordinate(long double position, double cutoff, int64_t& index) {
    const long double scaled = position / static_cast<long double>(cutoff);
    // Below 2^50 a correctly-rounded binary64 (or wider) division can move
    // floor by at most one. Queries include an extra bin on both sides.
    if (!std::isfinite(scaled) || std::abs(scaled) >= 0x1p50L) return false;
    index = static_cast<int64_t>(std::floor(scaled));
    return true;
}

bool keep_identity(int64_t source, int64_t target,
                   const std::array<int64_t, 3>& shift, PairMode mode) {
    const int64_t values[3] = {shift[0], shift[1], shift[2]};
    if (is_zero_shift_self_pair(source, target, values))
        return (static_cast<uint8_t>(mode) & 1) != 0;
    return (static_cast<uint8_t>(mode) & 2) == 0 ||
        is_canonical_half_pair(source, target, values);
}

struct Search {
    const std::vector<double>& positions;
    const Geometry& geometry;
    double cutoff;
    PairMode mode;
    Algorithm algorithm;
    int64_t edge_budget;
    std::atomic<int64_t>& reserved_edges;
    std::span<const int64_t> ids{};
    std::vector<TargetImage> targets;
    std::map<Bin, std::vector<size_t>> bins;
    std::array<long double, 3> uncertainty{};

    void prepare(int64_t node_budget) {
        const int64_t count = static_cast<int64_t>(geometry.wrapped.size());
        require_search(count <= node_budget / geometry.image_count,
                       "resource limit exceeded: target-image nodes");
        targets.reserve(static_cast<size_t>(count * geometry.image_count));
        for (int64_t x = geometry.lower[0]; x <= geometry.upper[0]; ++x)
            for (int64_t y = geometry.lower[1]; y <= geometry.upper[1]; ++y)
                for (int64_t z = geometry.lower[2]; z <= geometry.upper[2]; ++z)
                    for (int64_t atom = 0; atom < count; ++atom) {
                        TargetImage node{atom, {x, y, z}, geometry.wrapped[atom]};
                        for (int c = 0; c < 3; ++c)
                            for (int a = 0; a < 3; ++a)
                                if (geometry.active[a])
                                    node.position[c] = node.position[c] +
                                        Interval(static_cast<long double>(node.image[a])) *
                                        Interval(geometry.cell[3 * a + c]);
                        targets.push_back(node);
                    }
        prepare_index(count);
    }

    bool query_bounds(const std::array<Interval, 3>& source, Bin& low, Bin& high) const {
        for (int c = 0; c < 3; ++c) {
            const auto reach = source[c] + Interval(-cutoff, cutoff) +
                Interval(-uncertainty[c], uncertainty[c]);
            if (!bin_coordinate(reach.lo, cutoff, low[c]) ||
                !bin_coordinate(reach.hi, cutoff, high[c])) return false;
            --low[c];
            ++high[c];
        }
        return true;
    }

    bool prepare_bins(int64_t source_count, bool automatic) {
        if (targets.empty()) return true;
        for (size_t index = 0; index < targets.size(); ++index) {
            Bin bin;
            for (int c = 0; c < 3; ++c) {
                const Interval position = targets[index].position[c];
                if (!robust::finite(position) || !bin_coordinate(position.lo, cutoff, bin[c]))
                    return false;
                uncertainty[c] = std::max(uncertainty[c], robust::up(position.hi - position.lo));
            }
            bins[bin].push_back(index);
        }
        if (!automatic || !source_count) return true;
        // An enclosure of all sources certifies the automatic dispatch once.
        // Workers can then construct their individual query boxes concurrently.
        auto bounds = geometry.wrapped.front();
        for (int64_t source = 1; source < source_count; ++source)
            for (int c = 0; c < 3; ++c) {
                const auto p = geometry.wrapped[source][c];
                if (!robust::finite(p)) return false;
                bounds[c].lo = std::min(bounds[c].lo, p.lo);
                bounds[c].hi = std::max(bounds[c].hi, p.hi);
            }
        Bin low, high;
        return query_bounds(bounds, low, high);
    }

    void prepare_index(int64_t source_count) {
        const bool automatic = algorithm == Algorithm::automatic;
        if (automatic)
            algorithm = source_count && targets.size() > 16384 / static_cast<size_t>(source_count)
                ? Algorithm::cell_list : Algorithm::brute_force;
        if (algorithm != Algorithm::cell_list || prepare_bins(source_count, automatic)) return;
        require_search(automatic, "geometry-certification failed: cell_list bin coordinate range");
        algorithm = Algorithm::brute_force;
        bins.clear();
    }

    void candidate(int64_t source, size_t node_index, PairBuffer& output, Counters& counters) const {
        const TargetImage& target = targets[node_index];
        std::array<int64_t, 3> shift;
        for (int a = 0; a < 3; ++a)
            shift[a] = target.image[a] + geometry.wraps[source][a] - geometry.wraps[target.target][a];
        const int64_t source_id = ids.empty() ? source : ids[source];
        const int64_t target_id = ids.empty() ? target.target : ids[target.target];
        if (!keep_identity(source_id, target_id, shift, mode)) return;
        ++counters.candidates;
        bool exact = false;
        if (!robust::inside(positions.data() + 3 * source,
                            positions.data() + 3 * target.target,
                            geometry.cell.data(), shift, cutoff, &exact)) {
            counters.exact += exact;
            return;
        }
        counters.exact += exact;
        for (int a = 0; a < 3; ++a)
            require_search(shift[a] >= std::numeric_limits<int32_t>::min() &&
                               shift[a] <= std::numeric_limits<int32_t>::max(),
                           "a cell shift required by the neighbor list exceeds the int32 output range");
        int64_t reserved = reserved_edges.load(std::memory_order_relaxed);
        do {
            require_search(reserved < edge_budget, "resource limit exceeded: output edges");
        } while (!reserved_edges.compare_exchange_weak(reserved, reserved + 1,
                     std::memory_order_relaxed));
        output.indices.insert(output.indices.end(), {source, target.target});
        for (int a = 0; a < 3; ++a) output.shifts.push_back(static_cast<int32_t>(shift[a]));
    }

    void query(int64_t source, PairBuffer& output, Counters& counters) const {
        if (algorithm == Algorithm::brute_force) {
            for (size_t node = 0; node < targets.size(); ++node) candidate(source, node, output, counters);
            return;
        }
        if (targets.empty()) return;
        Bin low, high;
        require_search(query_bounds(geometry.wrapped[source], low, high),
                       "geometry-certification failed: cell_list bin coordinate range");
        // Sparse occupied bins avoid allocating storage proportional to vacuum.
        // Large uncertainty queries scan occupied bins instead of an enormous
        // empty Cartesian range; both branches still prune by bin coordinates.
        long double query_count = 1;
        for (int c = 0; c < 3; ++c) query_count *= high[c] - low[c] + 1;
        if (query_count > static_cast<long double>(bins.size())) {
            for (const auto& [bin, entries] : bins) {
                bool in_range = true;
                for (int c = 0; c < 3; ++c) in_range &= bin[c] >= low[c] && bin[c] <= high[c];
                if (in_range) for (size_t node : entries) candidate(source, node, output, counters);
            }
        } else {
            for (int64_t x = low[0]; x <= high[0]; ++x)
                for (int64_t y = low[1]; y <= high[1]; ++y)
                    for (int64_t z = low[2]; z <= high[2]; ++z) {
                        const auto found = bins.find({x, y, z});
                        if (found != bins.end())
                            for (size_t node : found->second) candidate(source, node, output, counters);
                    }
        }
    }
};

void execute_search(Search& search, int64_t source_count, int64_t offset,
                    int64_t num_threads, PairBuffers& result,
                    std::vector<PairBuffer>& chunks) {
    result.target_nodes = std::max(result.target_nodes, static_cast<uint64_t>(search.targets.size()));
    if (search.algorithm == Algorithm::cell_list) result.cell_list_sources += source_count;
    else result.brute_force_sources += source_count;
    if (!source_count) return;
    constexpr int64_t chunk_size = 64;
    const int64_t task_count = (source_count - 1) / chunk_size + 1;
    std::vector<PairBuffer> local_chunks(static_cast<size_t>(task_count));
    std::vector<Counters> counters(static_cast<size_t>(task_count));
    parallel_for(task_count, num_threads, [&](int64_t task) {
        const robust::FloatingEnvironment worker_environment;
        PairBuffer& output = local_chunks[task];
        for (int64_t source = task * chunk_size;
             source < std::min(source_count, (task + 1) * chunk_size); ++source)
            search.query(source, output, counters[task]);
        for (int64_t& index : output.indices) index += offset;
    });
    for (const Counters& counter : counters) {
        result.candidates += counter.candidates;
        result.exact_resolutions += counter.exact;
    }
    for (PairBuffer& chunk : local_chunks) {
        const size_t count = chunk.indices.size() / 2;
        require_search(count <= static_cast<size_t>(search.edge_budget) - result.pair_count,
                       "resource limit exceeded: output edges");
        result.pair_count += count;
        chunks.push_back(std::move(chunk));
    }
}

}  // namespace

template <typename scalar_t>
PairBuffers robust_neighbor_list_cpu(
    std::span<const scalar_t> positions, std::span<const int64_t> batch_ptr,
    std::span<const scalar_t> cells, std::span<const uint8_t> pbc,
    double cutoff, PairMode mode, Algorithm algorithm, int64_t num_threads,
    SearchBudget budget) {
    const robust::FloatingEnvironment environment;
    require_input(positions.size() % 3 == 0, "positions must have shape (N_total, 3)");
    require_input(!batch_ptr.empty(), "batch_ptr must have shape (B + 1,)");
    require_input(batch_ptr.front() == 0, "batch_ptr must start at zero");
    require_input(batch_ptr.back() == static_cast<int64_t>(positions.size() / 3),
                  "batch_ptr must end at N_total");
    for (size_t i = 1; i < batch_ptr.size(); ++i)
        require_input(batch_ptr[i] >= batch_ptr[i - 1], "batch_ptr must be nondecreasing");
    const size_t batches = batch_ptr.size() - 1;
    require_input(cells.size() % 9 == 0 && cells.size() / 9 == batches, "cell must have shape (B, 3, 3)");
    require_input(pbc.size() % 3 == 0 && pbc.size() / 3 == batches, "pbc must have shape (B, 3)");
    require_input(std::isfinite(cutoff) && cutoff > 0, "cutoff must be finite and positive");
    require_input(num_threads > 0, "cpu_threads must be positive");
    require_input(budget.images >= 0 && budget.nodes >= 0 && budget.edges >= 0,
                  "resource budgets must be nonnegative");
    PairBuffers result;
    auto& chunks = result.chunks;
    int64_t image_total = 0;
    for (size_t batch = 0; batch < batches; ++batch) {
        const int64_t begin = batch_ptr[batch], end = batch_ptr[batch + 1];
        std::vector<double> local_positions(positions.begin() + 3 * begin, positions.begin() + 3 * end);
        std::array<double, 9> cell;
        std::copy_n(cells.begin() + 9 * batch, 9, cell.begin());
        const Geometry geometry = robust::prepare_geometry(local_positions, cell.data(),
            pbc.data() + 3 * batch, cutoff, budget.images - image_total);
        if (end == begin) continue;
        image_total += geometry.image_count;
        std::atomic<int64_t> reserved_edges(static_cast<int64_t>(result.pair_count));
        Search search{local_positions, geometry, cutoff, mode, algorithm, budget.edges, reserved_edges};
        search.prepare(budget.nodes);
        result.images += geometry.image_count;
        // Source-owned chunks share immutable metadata and resolved topology is
        // stored once. No second fill predicate can disagree at a boundary.
        execute_search(search, end - begin, begin, num_threads, result, chunks);
    }
    return result;
}

PairBuffers search_explicit_images_cpu(
    std::span<const double> sources, std::span<const int64_t> source_ids,
    std::span<const int64_t> source_wraps,
    std::span<const double> targets, std::span<const int64_t> target_ids,
    std::span<const int64_t> target_wraps, std::span<const int64_t> target_images,
    const std::array<double, 9>& cell, double cutoff, PairMode mode,
    Algorithm algorithm, int64_t num_threads, SearchBudget budget) {
    const robust::FloatingEnvironment environment;
    const size_t n_sources = source_ids.size(), n_targets = target_ids.size();
    require_input(sources.size() == 3 * n_sources && source_wraps.size() == sources.size(),
                  "explicit source positions, IDs and wraps have inconsistent sizes");
    require_input(targets.size() == 3 * n_targets && target_wraps.size() == targets.size() &&
                      target_images.size() == targets.size(),
                  "explicit target positions, IDs, wraps and images have inconsistent sizes");
    require_input(budget.nodes >= 0 && budget.edges >= 0,
                  "resource budgets must be nonnegative");
    require_search(n_targets <= static_cast<size_t>(budget.nodes),
                   "resource limit exceeded: target-image nodes");
    require_input(std::isfinite(cutoff) && cutoff > 0, "cutoff must be finite and positive");
    require_input(num_threads > 0, "cpu_threads must be positive");
    for (double value : cell) require_input(std::isfinite(value), "cell must contain only finite values");
    std::set<int64_t> unique_sources;
    for (int64_t id : source_ids)
        require_input(id >= 0 && unique_sources.insert(id).second,
                      "source global IDs must be unique and nonnegative");
    for (int64_t id : target_ids) require_input(id >= 0, "target global IDs must be nonnegative");
    Geometry geometry;
    geometry.cell = cell;
    geometry.active.fill(true);
    const size_t total = n_sources + n_targets;
    std::vector<double> positions;
    positions.reserve(3 * total);
    positions.insert(positions.end(), sources.begin(), sources.end());
    positions.insert(positions.end(), targets.begin(), targets.end());
    std::vector<int64_t> ids(source_ids.begin(), source_ids.end());
    ids.insert(ids.end(), target_ids.begin(), target_ids.end());
    geometry.wraps.resize(total);
    geometry.wrapped.resize(total);
    for (size_t atom = 0; atom < total; ++atom) {
        const auto wraps = atom < n_sources ? source_wraps : target_wraps;
        const size_t row = atom < n_sources ? atom : atom - n_sources;
        for (int a = 0; a < 3; ++a) {
            const int64_t wrap = wraps[3 * row + a];
            require_search(wrap > -(int64_t{1} << 50) && wrap < (int64_t{1} << 50),
                           "geometry-certification failed: explicit wrap exceeds checked range");
            geometry.wraps[atom][a] = wrap;
        }
        for (int c = 0; c < 3; ++c) {
            require_input(std::isfinite(positions[3 * atom + c]), "positions must contain only finite values");
            Interval wrapped(positions[3 * atom + c]);
            for (int a = 0; a < 3; ++a)
                wrapped = wrapped - Interval(static_cast<long double>(geometry.wraps[atom][a])) * Interval(cell[3 * a + c]);
            geometry.wrapped[atom][c] = wrapped;
        }
    }
    std::atomic<int64_t> reserved_edges(0);
    Search search{positions, geometry, cutoff, mode, algorithm, budget.edges, reserved_edges, ids};
    std::set<std::tuple<int64_t, int64_t, int64_t, int64_t>> unique_images;
    for (size_t target = 0; target < n_targets; ++target) {
        TargetImage node{static_cast<int64_t>(n_sources + target), {}, geometry.wrapped[n_sources + target]};
        std::array<int64_t, 3> public_image;
        for (int a = 0; a < 3; ++a) {
            const int64_t image = target_images[3 * target + a];
            require_search(image > -(int64_t{1} << 50) && image < (int64_t{1} << 50),
                           "geometry-certification failed: explicit image exceeds checked range");
            node.image[a] = image;
            public_image[a] = image - geometry.wraps[n_sources + target][a];
        }
        require_input(unique_images.emplace(target_ids[target], public_image[0], public_image[1], public_image[2]).second,
                      "duplicate explicit target atom-image key");
        for (int c = 0; c < 3; ++c)
            for (int a = 0; a < 3; ++a)
                node.position[c] = node.position[c] + Interval(static_cast<long double>(node.image[a])) * Interval(cell[3 * a + c]);
        search.targets.push_back(node);
    }
    search.prepare_index(static_cast<int64_t>(n_sources));
    PairBuffers result;
    auto& chunks = result.chunks;
    execute_search(search, static_cast<int64_t>(n_sources), 0, num_threads, result, chunks);
    for (PairBuffer& chunk : chunks)
        for (size_t i = 1; i < chunk.indices.size(); i += 2)
            chunk.indices[i] -= static_cast<int64_t>(n_sources);
    return result;
}

template PairBuffers robust_neighbor_list_cpu<float>(
    std::span<const float>, std::span<const int64_t>, std::span<const float>,
    std::span<const uint8_t>, double, PairMode, Algorithm, int64_t, SearchBudget);
template PairBuffers robust_neighbor_list_cpu<double>(
    std::span<const double>, std::span<const int64_t>, std::span<const double>,
    std::span<const uint8_t>, double, PairMode, Algorithm, int64_t, SearchBudget);

}  // namespace neighbor_search
