#pragma once

#include "neighbors_cpu.h"

#include <array>

namespace neighbor_search {

struct SearchBudget {
    int64_t images = int64_t{1} << 24;
    int64_t nodes = int64_t{1} << 22;
    int64_t edges = int64_t{1} << 26;
};

template <typename scalar_t>
PairBuffers robust_neighbor_list_cpu(
    std::span<const scalar_t> positions, std::span<const int64_t> batch_ptr,
    std::span<const scalar_t> cells, std::span<const uint8_t> pbc,
    double cutoff, PairMode mode, Algorithm algorithm, int64_t num_threads,
    SearchBudget budget = {});

extern template PairBuffers robust_neighbor_list_cpu<float>(
    std::span<const float>, std::span<const int64_t>, std::span<const float>,
    std::span<const uint8_t>, double, PairMode, Algorithm, int64_t, SearchBudget);
extern template PairBuffers robust_neighbor_list_cpu<double>(
    std::span<const double>, std::span<const int64_t>, std::span<const double>,
    std::span<const uint8_t>, double, PairMode, Algorithm, int64_t, SearchBudget);

// Search explicit images exactly once. Unlike robust_neighbor_list_cpu, this
// operation performs no PBC expansion. Indices refer to separate source and
// target buffers; identity policy uses the supplied stable global IDs.
PairBuffers search_explicit_images_cpu(
    std::span<const double> sources, std::span<const int64_t> source_ids,
    std::span<const int64_t> source_wraps,
    std::span<const double> targets, std::span<const int64_t> target_ids,
    std::span<const int64_t> target_wraps, std::span<const int64_t> target_images,
    const std::array<double, 9>& cell, double cutoff, PairMode mode,
    Algorithm algorithm, int64_t num_threads, SearchBudget budget = {});

}  // namespace neighbor_search
