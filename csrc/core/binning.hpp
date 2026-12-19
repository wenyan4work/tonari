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
    // Below 2^50 a correctly-rounded binary64 (or wider) division can move
    // floor by at most one. Queries include an extra bin on both sides.
    if (!std::isfinite(scaled) || std::abs(scaled) >= static_cast<long double>(kCoordinateLimit)) {
        return false;
    }
    index = static_cast<std::int64_t>(std::floor(scaled));
    return true;
}

// Clamping bin coordinates is monotone, so it may collapse distant bins but
// cannot exclude an image inside a query's coordinate range. Widen by one to
// cover division rounding: the nonsaturated quotients have |q| < 2^50.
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
