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
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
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
    std::array<Interval, 3> position;
};

struct Counters {
    std::uint64_t candidates = 0;
    std::uint64_t exact = 0;
};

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
    std::map<Bin, std::vector<std::size_t>> bins;
    std::array<long double, 3> uncertainty{};

    Search(const std::vector<double>& positions_in, const Geometry& geometry_in, double cutoff_in,
           PairMode mode_in, Algorithm algorithm_in, std::int64_t edge_budget_in,
           std::atomic<std::int64_t>& reserved_edges_in, std::span<const std::int64_t> ids_in = {})
        : positions(positions_in), geometry(geometry_in), cutoff(cutoff_in), mode(mode_in),
          algorithm(algorithm_in), edge_budget(edge_budget_in), reserved_edges(reserved_edges_in),
          ids(ids_in) {}

    void prepare(std::int64_t node_budget) {
        const auto count = static_cast<std::int64_t>(geometry.wrapped.size());
        require_search(count <= node_budget / geometry.image_count,
                       "resource limit exceeded: target-image nodes");
        targets.reserve(static_cast<std::size_t>(count * geometry.image_count));
        for (std::int64_t x = geometry.lower[0]; x <= geometry.upper[0]; ++x) {
            for (std::int64_t y = geometry.lower[1]; y <= geometry.upper[1]; ++y) {
                for (std::int64_t z = geometry.lower[2]; z <= geometry.upper[2]; ++z) {
                    for (std::int64_t atom = 0; atom < count; ++atom) {
                        TargetImage node{
                            .target = atom, .image = {x, y, z}, .position = geometry.wrapped[atom]};
                        for (int c = 0; c < 3; ++c) {
                            for (int a = 0; a < 3; ++a) {
                                if (geometry.active[a]) {
                                    node.position[c] =
                                        node.position[c] +
                                        Interval(static_cast<long double>(node.image[a])) *
                                            Interval(geometry.cell[3 * a + c]);
                                }
                            }
                        }
                        targets.push_back(node);
                    }
                }
            }
        }
        prepare_index(count);
    }

    bool query_bounds(const std::array<Interval, 3>& source, Bin& low, Bin& high) const {
        for (int c = 0; c < 3; ++c) {
            const auto reach =
                source[c] + Interval(-cutoff, cutoff) + Interval(-uncertainty[c], uncertainty[c]);
            if (!bin_coordinate(reach.lo, cutoff, low[c]) ||
                !bin_coordinate(reach.hi, cutoff, high[c])) {
                return false;
            }
            --low[c];
            ++high[c];
        }
        return true;
    }

    bool prepare_bins(std::int64_t source_count, bool automatic) {
        if (targets.empty()) {
            return true;
        }
        for (std::size_t index = 0; index < targets.size(); ++index) {
            Bin bin{};
            for (int c = 0; c < 3; ++c) {
                const Interval position = targets[index].position[c];
                if (!detail::finite(position) || !bin_coordinate(position.lo, cutoff, bin[c])) {
                    return false;
                }
                uncertainty[c] = std::max(uncertainty[c], detail::up(position.hi - position.lo));
            }
            bins[bin].push_back(index);
        }
        if (!automatic || !source_count) {
            return true;
        }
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
        return query_bounds(bounds, low, high);
    }

    void prepare_index(std::int64_t source_count) {
        const bool automatic = algorithm == Algorithm::automatic;
        if (automatic) {
            algorithm =
                source_count && targets.size() > 16384U / static_cast<std::size_t>(source_count)
                    ? Algorithm::cell_list
                    : Algorithm::brute_force;
        }
        if (algorithm != Algorithm::cell_list || prepare_bins(source_count, automatic)) {
            return;
        }
        require_search(automatic, "geometry-certification failed: cell_list bin coordinate range");
        algorithm = Algorithm::brute_force;
        bins.clear();
    }

    void candidate(std::int64_t source, std::size_t node_index, PairBuffer& output,
                   Counters& counters) const {
        const TargetImage& target = targets[node_index];
        std::array<std::int64_t, 3> shift{};
        for (int a = 0; a < 3; ++a) {
            shift[a] =
                target.image[a] + geometry.wraps[source][a] - geometry.wraps[target.target][a];
        }
        const std::int64_t source_id = ids.empty() ? source : ids[source];
        const std::int64_t target_id = ids.empty() ? target.target : ids[target.target];
        if (!keep_identity(source_id, target_id, shift, mode)) {
            return;
        }
        ++counters.candidates;
        bool exact = false;
        if (!inside(positions.data() + 3 * source, positions.data() + 3 * target.target,
                    geometry.cell.data(), shift, cutoff, &exact)) {
            counters.exact += exact ? 1U : 0U;
            return;
        }
        counters.exact += exact ? 1U : 0U;
        for (int a = 0; a < 3; ++a) {
            require_search(
                shift[a] >= std::numeric_limits<std::int32_t>::min() &&
                    shift[a] <= std::numeric_limits<std::int32_t>::max(),
                "a cell shift required by the neighbor list exceeds the int32 output range");
        }
        std::int64_t reserved = reserved_edges.load(std::memory_order_relaxed);
        do {
            require_search(reserved < edge_budget, "resource limit exceeded: output edges");
        } while (!reserved_edges.compare_exchange_weak(reserved, reserved + 1,
                                                       std::memory_order_relaxed));
        output.indices.insert(output.indices.end(), {source, target.target});
        for (int a = 0; a < 3; ++a) {
            output.shifts.push_back(static_cast<std::int32_t>(shift[a]));
        }
    }

    void query(std::int64_t source, PairBuffer& output, Counters& counters) const {
        if (algorithm == Algorithm::brute_force) {
            for (std::size_t node = 0; node < targets.size(); ++node) {
                candidate(source, node, output, counters);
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
        if (query_count > static_cast<long double>(bins.size())) {
            for (const auto& [bin, entries] : bins) {
                bool in_range = true;
                for (int c = 0; c < 3; ++c) {
                    in_range &= bin[c] >= low[c] && bin[c] <= high[c];
                }
                if (in_range) {
                    for (const std::size_t node : entries) {
                        candidate(source, node, output, counters);
                    }
                }
            }
        } else {
            for (std::int64_t x = low[0]; x <= high[0]; ++x) {
                for (std::int64_t y = low[1]; y <= high[1]; ++y) {
                    for (std::int64_t z = low[2]; z <= high[2]; ++z) {
                        const auto found = bins.find({x, y, z});
                        if (found != bins.end()) {
                            for (const std::size_t node : found->second) {
                                candidate(source, node, output, counters);
                            }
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
        for (std::int64_t source = task * chunk_size;
             source < std::min(source_count, (task + 1) * chunk_size); ++source) {
            search.query(source, output, counters[task]);
        }
        for (std::int64_t& index : output.indices) {
            index += offset;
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
    for (int c = 0; c < 3; ++c) {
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
        result.distances.push_back(static_cast<T>(std::hypot(d[0], d[1], d[2])));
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
        std::copy_n(batch.cells.begin() + static_cast<std::ptrdiff_t>(9 * index), 9, cell.begin());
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
    return assemble(pairs, options, batch.positions, batch.positions, batch.cells, batch.offsets);
}

template <Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> view, const SearchOptions& options,
                                       CpuExecution cpu) {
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
                           "geometry-certification failed: explicit wrap exceeds checked range");
            geometry.wraps[atom][a] = wrap;
        }
        for (int c = 0; c < 3; ++c) {
            require_input(std::isfinite(positions[3 * atom + c]),
                          "positions must contain only finite values");
            Interval wrapped(positions[3 * atom + c]);
            for (int a = 0; a < 3; ++a) {
                wrapped = wrapped - Interval(static_cast<long double>(geometry.wraps[atom][a])) *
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
                         .position = geometry.wrapped[n_sources + target]};
        std::array<std::int64_t, 3> public_image{};
        for (int a = 0; a < 3; ++a) {
            const std::int64_t image = view.target_images[3 * target + a];
            require_search(image > -kCoordinateLimit && image < kCoordinateLimit,
                           "geometry-certification failed: explicit image exceeds checked range");
            node.image[a] = image;
            public_image[a] = image - geometry.wraps[n_sources + target][a];
        }
        target_keys.emplace_back(view.target_ids[target], public_image[0], public_image[1],
                                 public_image[2]);
        for (int c = 0; c < 3; ++c) {
            for (int a = 0; a < 3; ++a) {
                node.position[c] =
                    node.position[c] +
                    Interval(static_cast<long double>(node.image[a])) * Interval(cell[3 * a + c]);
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
    return assemble<T>(pairs, options, view.sources, view.targets, view.cell, {}, view.source_ids,
                       view.target_ids);
}

template NeighborList<float> neighbor_list(BatchView<float>, const SearchOptions&, CpuExecution);
template NeighborList<double> neighbor_list(BatchView<double>, const SearchOptions&, CpuExecution);
template NeighborList<float> search_explicit_images(ExplicitImages<float>, const SearchOptions&,
                                                    CpuExecution);
template NeighborList<double> search_explicit_images(ExplicitImages<double>, const SearchOptions&,
                                                     CpuExecution);

} // namespace tonari
