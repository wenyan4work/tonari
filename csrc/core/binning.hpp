#pragma once

#include "errors.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace tonari::detail {

inline constexpr std::int64_t kCoordinateLimit = std::int64_t{1} << 50;

using Bin = std::array<std::int64_t, 3>;

inline bool bin_coordinate(long double position, double cutoff, std::int64_t& index) {
    const long double scaled = position / static_cast<long double>(cutoff);
    // Correctly-rounded IEEE division by cutoff > 0 and floor are monotonically
    // non-decreasing, so certified reach.lo <= t_lo <= reach.hi implies
    // bin_coordinate(reach.lo) <= bin_coordinate(t_lo) <= bin_coordinate(reach.hi).
    if (!std::isfinite(scaled) || std::abs(scaled) >= static_cast<long double>(kCoordinateLimit)) {
        return false;
    }
    index = static_cast<std::int64_t>(std::floor(scaled));
    return true;
}

// Clamping bin coordinates is monotone, so it may collapse distant bins but
// cannot exclude an image inside a query's certified coordinate range.
inline std::int64_t clamped_bin_floor(long double coordinate, double cutoff) {
    const long double scaled = coordinate / static_cast<long double>(cutoff);
    require_search(!std::isnan(scaled), "cell_list bin bounds are indeterminate");
    if (scaled >= static_cast<long double>(kCoordinateLimit)) {
        return kCoordinateLimit;
    }
    if (scaled <= -static_cast<long double>(kCoordinateLimit)) {
        return -kCoordinateLimit;
    }
    return static_cast<std::int64_t>(std::floor(scaled));
}

} // namespace tonari::detail
