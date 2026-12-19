#pragma once

#include "errors.hpp"
#include <tonari/neighbor_list.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace tonari::detail {

inline void validate_options(const SearchOptions& options) {
    require_input(std::isfinite(options.cutoff) && options.cutoff > 0.0,
                  "cutoff must be finite and positive");
    require_input(options.budget.images >= 0 && options.budget.nodes >= 0 &&
                      options.budget.edges >= 0,
                  "resource budgets must be nonnegative");
    switch (options.ordering) {
    case Ordering::unspecified:
    case Ordering::source:
    case Ordering::lexicographic:
        break;
    default:
        throw InputError("invalid edge ordering");
    }
    switch (options.algorithm) {
    case Algorithm::automatic:
    case Algorithm::brute_force:
    case Algorithm::cell_list:
    case Algorithm::experimental_tensor_core:
        return;
    }
    throw InputError("invalid search algorithm");
}

template <Coordinate T> inline std::size_t validate_batch_view(BatchView<T> batch) {
    require_input(batch.positions.size() % 3 == 0, "positions must have shape (N_total, 3)");
    require_input(!batch.offsets.empty(), "batch_ptr must have shape (B + 1,)");
    require_input(batch.offsets.front() == 0, "batch_ptr must start at zero");
    require_input(batch.offsets.back() == static_cast<std::int64_t>(batch.positions.size() / 3),
                  "batch_ptr must end at N_total");
    require_input(std::ranges::is_sorted(batch.offsets), "batch_ptr must be nondecreasing");
    const std::size_t batches = batch.offsets.size() - 1;
    require_input(batch.cells.size() % 9 == 0 && batch.cells.size() / 9 == batches,
                  "cell must have shape (B, 3, 3)");
    require_input(batch.pbc.size() % 3 == 0 && batch.pbc.size() / 3 == batches,
                  "pbc must have shape (B, 3)");
    require_input(std::ranges::all_of(batch.pbc, [](std::uint8_t flag) { return flag <= 1; }),
                  "pbc flags must be zero or one");
    return batches;
}

template <Coordinate T>
inline void validate_explicit_extents(ExplicitImages<T> input, const SearchOptions& options) {
    const std::size_t n_sources = input.source_ids.size();
    const std::size_t n_targets = input.target_ids.size();
    require_input(input.sources.size() == 3 * n_sources &&
                      input.source_wraps.size() == input.sources.size(),
                  "explicit source positions, IDs and wraps have inconsistent sizes");
    require_input(input.targets.size() == 3 * n_targets &&
                      input.target_wraps.size() == input.targets.size() &&
                      input.target_images.size() == input.targets.size(),
                  "explicit target positions, IDs, wraps and images have inconsistent sizes");
    require_search(std::cmp_less_equal(n_targets, options.budget.nodes),
                   "resource limit exceeded: target-image nodes");
    for (const T value : input.cell) {
        require_input(std::isfinite(value), "cell must contain only finite values");
    }
}

inline void require_unique_source_ids(std::span<const std::int64_t> source_ids) {
    std::vector<std::int64_t> sorted;
    sorted.reserve(source_ids.size());
    for (const std::int64_t id : source_ids) {
        require_input(id >= 0, "source global IDs must be unique and nonnegative");
        sorted.push_back(id);
    }
    std::ranges::sort(sorted);
    require_input(std::ranges::adjacent_find(sorted) == sorted.end(),
                  "source global IDs must be unique and nonnegative");
}

using ExplicitTargetKey = std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t>;

inline void require_unique_target_keys(std::vector<ExplicitTargetKey>& keys) {
    std::ranges::sort(keys);
    require_input(std::ranges::adjacent_find(keys) == keys.end(),
                  "duplicate explicit target atom-image key");
}

} // namespace tonari::detail
