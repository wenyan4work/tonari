#pragma once

#include "robust_arithmetic.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace neighbor_search::robust {

struct Geometry {
    std::array<double, 9> cell;
    std::array<bool, 3> active;
    std::array<std::array<Interval, 3>, 3> dual{};
    // Public shifts are n + wrap[source] - wrap[target]. Wrapped intervals
    // are enclosures computed directly from the original input, never from
    // rounded reconstructed coordinates.
    std::vector<std::array<int64_t, 3>> wraps;
    std::vector<std::array<Interval, 3>> wrapped;
    std::array<int64_t, 3> lower{};
    std::array<int64_t, 3> upper{};
    int64_t image_count = 1;
};

std::array<std::array<Interval, 3>, 3> certify_dual(
    const std::array<double, 9>& cell, const std::array<bool, 3>& active);

Geometry prepare_geometry(
    std::span<const double> positions, const double* cell, const uint8_t* pbc,
    double cutoff, int64_t max_images);

}  // namespace neighbor_search::robust
