#pragma once

#include "exact_arithmetic.hpp"

#include <array>
#include <cstdint>

namespace tonari::detail {

inline constexpr std::int64_t kCoordinateLimit = std::int64_t{1} << 50;

// Certify an outward-rounded interval enclosure of the right inverse (dual
// basis) for the active periodic cell vectors. Raises InputError if the active
// cell vectors are linearly dependent, or SearchError if certification fails.
std::array<std::array<Interval, 3>, 3> certify_dual(const std::array<double, 9>& cell,
                                                    const std::array<bool, 3>& active);

} // namespace tonari::detail
