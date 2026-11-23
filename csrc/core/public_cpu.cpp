#include <tonari/neighbor_list.hpp>

#include "robust_neighbors_cpu.h"
#include "robust_arithmetic.h"

#include <algorithm>
#include <cmath>

namespace tonari {
namespace {
using neighbor_search::robust::Integer;

void validate_options(const SearchOptions& options) {
    if (options.budget.images < 0 || options.budget.edges < 0 || options.budget.nodes < 0)
        throw InputError("resource budgets must be nonnegative");
    switch (options.ordering) {
        case Ordering::source: case Ordering::lexicographic: case Ordering::unspecified: break;
        default: throw InputError("invalid edge ordering");
    }
    switch (options.algorithm) {
        case Algorithm::automatic: case Algorithm::brute_force: case Algorithm::cell_list: return;
    }
    throw InputError("invalid search algorithm");
}

template<Coordinate T>
void append_geometry(NeighborList<T>& result, const T* source, const T* target,
                     const T* cell, const Edge& edge, const SearchOptions& options) {
    std::array<long double, 3> d;
    for (int c = 0; c < 3; ++c) {
        auto component = Integer::from_double(target[c]) - Integer::from_double(source[c]);
        for (int a = 0; a < 3; ++a)
            if (edge.shift[a] != 0)
                component = component + Integer::from_double(cell[3*a+c]).times_shift(edge.shift[a]);
        d[c] = component.coordinate_value();
    }
    if (options.vectors)
        result.vectors.push_back({static_cast<T>(d[0]), static_cast<T>(d[1]), static_cast<T>(d[2])});
    if (options.distances)
        result.distances.push_back(static_cast<T>(std::hypot(d[0], d[1], d[2])));
}

template<Coordinate T>
NeighborList<T> assemble(const neighbor_search::PairBuffers& pairs, const SearchOptions& options,
                         std::span<const T> sources, std::span<const T> targets,
                         std::span<const T> cells, std::span<const std::int64_t> offsets,
                         std::span<const std::int64_t> source_ids = {},
                         std::span<const std::int64_t> target_ids = {}) {
    NeighborList<T> result;
    result.diagnostics = pairs;
    result.edges.reserve(pairs.pair_count);
    if (options.vectors) result.vectors.reserve(pairs.pair_count);
    if (options.distances) result.distances.reserve(pairs.pair_count);

    // Keep local slots until ordering and geometry reconstruction are complete.
    // Distinct explicit images may refer to different slots for the same target.
    for (const auto& chunk : pairs.chunks) {
        // The core emits one structure per chunk in original source order.
        if (chunk.indices.empty()) continue;
        const auto structure = offsets.size() <= 2 ? 0 :
            std::upper_bound(offsets.begin(), offsets.end(), chunk.indices.front()) - offsets.begin() - 1;
        for (std::size_t i = 0; i < chunk.indices.size()/2; ++i) {
            const auto source = chunk.indices[2*i];
            result.edges.push_back({structure, source, chunk.indices[2*i+1],
                {chunk.shifts[3*i], chunk.shifts[3*i+1], chunk.shifts[3*i+2]}});
        }
    }
    const auto public_key = [&](Edge edge) {
        if (!source_ids.empty()) edge.source = source_ids[edge.source];
        if (!target_ids.empty()) edge.target = target_ids[edge.target];
        return edge;
    };
    if (source_ids.empty()) {
        if (options.ordering == Ordering::lexicographic)
            std::sort(result.edges.begin(), result.edges.end());
    } else if (options.ordering == Ordering::lexicographic) {
        std::ranges::sort(result.edges, {}, public_key);
    } else if (options.ordering == Ordering::source) {
        std::ranges::sort(result.edges, {}, [&](const Edge& edge) { return source_ids[edge.source]; });
    }
    if (options.vectors || options.distances)
        for (const auto& edge : result.edges)
            append_geometry(result, &sources[3*edge.source], &targets[3*edge.target],
                            &cells[9*edge.structure], edge, options);
    if (!source_ids.empty())
        for (auto& edge : result.edges) edge = public_key(edge);
    return result;
}
}

template<Coordinate T>
NeighborList<T> neighbor_list(BatchView<T> batch, const SearchOptions& options, CpuExecution cpu) {
    const neighbor_search::robust::FloatingEnvironment environment;
    validate_options(options);
    if (std::ranges::any_of(batch.pbc, [](auto flag) { return flag > 1; }))
        throw InputError("pbc flags must be zero or one");
    const auto pairs = neighbor_search::robust_neighbor_list_cpu(
        batch.positions, batch.offsets, batch.cells, batch.pbc, options.cutoff,
        neighbor_search::pair_mode(options.half_list, options.include_self),
        options.algorithm, cpu.threads, options.budget);
    return assemble(pairs, options, batch.positions, batch.positions, batch.cells, batch.offsets);
}

template<Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> view, const SearchOptions& options,
                                       CpuExecution cpu) {
    const neighbor_search::robust::FloatingEnvironment environment;
    validate_options(options);
    std::array<double,9> cell;
    std::ranges::copy(view.cell, cell.begin());
    // Binary32 inputs promote exactly. Keep binary64 spans borrowed.
    std::vector<double> promoted_sources, promoted_targets;
    std::span<const double> sources, targets;
    if constexpr (std::same_as<T,double>) {
        sources = view.sources;
        targets = view.targets;
    } else {
        promoted_sources.assign(view.sources.begin(), view.sources.end());
        promoted_targets.assign(view.targets.begin(), view.targets.end());
        sources = promoted_sources;
        targets = promoted_targets;
    }
    const auto pairs = neighbor_search::search_explicit_images_cpu(
        sources, view.source_ids, view.source_wraps, targets, view.target_ids,
        view.target_wraps, view.target_images, cell, options.cutoff,
        neighbor_search::pair_mode(options.half_list, options.include_self),
        options.algorithm, cpu.threads, options.budget);
    return assemble<T>(pairs, options, view.sources, view.targets, view.cell, {},
                       view.source_ids, view.target_ids);
}

template NeighborList<float> neighbor_list(BatchView<float>, const SearchOptions&, CpuExecution);
template NeighborList<double> neighbor_list(BatchView<double>, const SearchOptions&, CpuExecution);
template NeighborList<float> search_explicit_images(ExplicitImages<float>, const SearchOptions&, CpuExecution);
template NeighborList<double> search_explicit_images(ExplicitImages<double>, const SearchOptions&, CpuExecution);
}
