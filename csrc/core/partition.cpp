#include "partition.hpp"

#include "binning.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace tonari::detail {
namespace {

struct ExactInverse {
    std::array<Integer, 9> adjugate;
    Integer determinant;
};

ExactInverse exact_inverse(const std::array<double, 9>& matrix) {
    std::array<Integer, 9> entries;
    for (int i = 0; i < 9; ++i) {
        entries[i] = Integer::from_double(matrix[i]);
    }
    ExactInverse result;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            int rows[2];
            int cols[2];
            int nr = 0;
            int nc = 0;
            for (int i = 0; i < 3; ++i) {
                if (i != row) {
                    rows[nr++] = i;
                }
                if (i != col) {
                    cols[nc++] = i;
                }
            }
            Integer minor = entries[3 * rows[0] + cols[0]] * entries[3 * rows[1] + cols[1]] -
                            entries[3 * rows[0] + cols[1]] * entries[3 * rows[1] + cols[0]];
            result.adjugate[3 * col + row] = (row + col) % 2 ? -minor : std::move(minor);
        }
    }
    for (int col = 0; col < 3; ++col) {
        result.determinant = result.determinant + entries[col] * result.adjugate[3 * col];
    }
    if (result.determinant < Integer()) {
        result.determinant = -result.determinant;
        for (Integer& value : result.adjugate) {
            value = -value;
        }
    }
    return result;
}

Interval divide_positive(Interval value, long double divisor) {
    return {down(value.lo / divisor), up(value.hi / divisor)};
}

void validate_axis(int axis, int ranks) {
    require_input(axis >= 0 && axis < 3, "partition split axis must be 0, 1, or 2");
    require_input(ranks > 0, "partition rank count must be positive");
}

void validate_domain(bool periodic, std::int64_t lower, std::int64_t width) {
    require_input(lower >= -kCoordinateLimit && lower <= kCoordinateLimit && width >= 0 &&
                      width <= kCoordinateLimit && lower + width <= kCoordinateLimit,
                  "partition domain exceeds checked coordinate range");
    require_input(!periodic || (lower == 0 && width == 1),
                  "periodic partition domains must be [0, 1)");
}

void validate_real_domain(bool periodic, double lower, double upper) {
    require_input(std::isfinite(lower) && std::isfinite(upper) && lower <= upper,
                  "partition domain bounds must be finite and nondecreasing");
    require_input(!periodic || (lower == 0.0 && upper == 1.0),
                  "periodic partition domains must be [0, 1)");
}

int validate_cuts(bool periodic, const std::vector<double>& cuts) {
    require_input(cuts.size() >= 2 &&
                      cuts.size() - 1 <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                  "partition cuts must contain between two and INT_MAX+1 boundaries");
    for (std::size_t i = 0; i < cuts.size(); ++i) {
        require_input(std::isfinite(cuts[i]) && (i == 0 || cuts[i - 1] <= cuts[i]),
                      "partition cuts must be finite and nondecreasing");
    }
    validate_real_domain(periodic, cuts.front(), cuts.back());
    return static_cast<int>(cuts.size() - 1);
}

void validate_halo_input(const std::array<double, 3>& position, double cutoff,
                         std::int64_t max_images) {
    require_input(std::isfinite(cutoff) && cutoff > 0.0, "cutoff must be finite and positive");
    require_input(max_images >= 0, "halo image budget must be nonnegative");
    for (const double value : position) {
        require_input(std::isfinite(value), "positions must contain only finite values");
    }
}

} // namespace

Partition::Partition(const std::array<double, 9>& cell, const std::array<bool, 3>& active)
    : active_(active) {
    const FloatingEnvironment environment;
    for (const double value : cell) {
        require_input(std::isfinite(value), "cell must contain only finite values");
    }

    std::vector<int> inactive;
    for (int axis = 0; axis < 3; ++axis) {
        if (!active[axis]) {
            inactive.push_back(axis);
        }
    }
    int combinations = 1;
    for (std::size_t i = 0; i < inactive.size(); ++i) {
        combinations *= 3;
    }
    bool independent = false;
    bool certified = false;
    long double best_condition = std::numeric_limits<long double>::infinity();
    // Every independent subset of rows admits a completion by coordinate unit
    // vectors. Trying all <=27 completions avoids a tolerance-based rank test.
    // Conditioning selects performance only: every accepted inverse has its
    // own residual certificate, and all original active rows stay unchanged.
    for (int choice = 0; choice < combinations; ++choice) {
        std::array<double, 9> candidate = cell;
        int remaining = choice;
        for (const int axis : inactive) {
            for (int c = 0; c < 3; ++c) {
                candidate[3 * axis + c] = 0.0;
            }
            candidate[3 * axis + (axis + remaining % 3) % 3] = 1.0;
            remaining /= 3;
        }
        ExactInverse exact = exact_inverse(candidate);
        if (exact.determinant.is_zero()) {
            continue;
        }
        independent = true;
        try {
            const auto inverse = certify_dual(candidate, {true, true, true});
            long double matrix_norm = 0.0L;
            long double inverse_norm = 0.0L;
            for (int row = 0; row < 3; ++row) {
                long double matrix_sum = 0.0L;
                long double inverse_sum = 0.0L;
                for (int col = 0; col < 3; ++col) {
                    matrix_sum += std::abs(static_cast<long double>(candidate[3 * row + col]));
                    inverse_sum += magnitude(inverse[row][col]);
                }
                matrix_norm = std::max(matrix_norm, matrix_sum);
                inverse_norm = std::max(inverse_norm, inverse_sum);
            }
            const long double condition = matrix_norm * inverse_norm;
            if (!certified || condition < best_condition) {
                basis_ = candidate;
                inverse_ = inverse;
                adjugate_ = std::move(exact.adjugate);
                determinant_ = std::move(exact.determinant);
                best_condition = condition;
                certified = true;
            }
        } catch (const SearchError&) { // NOLINT(bugprone-empty-catch)
            // Another exact independent completion can have a better
            // certificate. Exhaust these choices before reporting failure.
        }
    }
    require_input(independent, "active periodic cell vectors must be linearly independent");
    require_search(certified, "geometry-certification failed: spatial coordinate completion");
}

Integer Partition::numerator(const std::array<double, 3>& position, int axis) const {
    Integer result;
    for (int c = 0; c < 3; ++c) {
        result = result + Integer::from_double(position[c]) * adjugate_[3 * c + axis];
    }
    return result;
}

std::int64_t Partition::exact_floor(const Integer& value) const {
    // Numerator and determinant both carry the same 2^-3222 scale. Therefore
    // comparison against determinant*n is exact, without rational division.
    require_search(!(value < determinant_.times_shift(-kCoordinateLimit)) &&
                       value < determinant_.times_shift(kCoordinateLimit),
                   "geometry-certification failed: representative wrap exceeds checked range");
    std::int64_t low = -kCoordinateLimit;
    std::int64_t high = kCoordinateLimit;
    while (high - low > 1) {
        const std::int64_t middle = low + (high - low) / 2;
        if (value < determinant_.times_shift(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }
    return low;
}

ChartPoint Partition::transform(const std::array<double, 3>& position) const {
    const FloatingEnvironment environment;
    for (const double value : position) {
        require_input(std::isfinite(value), "positions must contain only finite values");
    }
    ChartPoint result;
    for (int axis = 0; axis < 3; ++axis) {
        Interval coordinate;
        for (int c = 0; c < 3; ++c) {
            coordinate = coordinate + Interval(position[c]) * inverse_[c][axis];
        }
        if (active_[axis]) {
            const long double low = std::floor(coordinate.lo);
            const long double high = std::floor(coordinate.hi);
            if (std::isfinite(low) && low == high &&
                low >= static_cast<long double>(-kCoordinateLimit) &&
                low < static_cast<long double>(kCoordinateLimit)) {
                result.wraps[axis] = static_cast<std::int64_t>(low);
            } else {
                result.wraps[axis] = exact_floor(numerator(position, axis));
            }
            coordinate = coordinate - Interval(static_cast<long double>(result.wraps[axis]));
            // The exact floor additionally proves the unit interval, even if
            // cancellation makes the floating enclosure unnecessarily wide.
            coordinate.lo = std::isnan(coordinate.lo) ? 0.0L : std::max(0.0L, coordinate.lo);
            coordinate.hi = std::isnan(coordinate.hi) ? 1.0L : std::min(1.0L, coordinate.hi);
        }
        require_search(std::isfinite(coordinate.lo) && std::isfinite(coordinate.hi) &&
                           coordinate.lo <= coordinate.hi,
                       "geometry-certification failed: spatial coordinate enclosure");
        result.coordinates[axis] = coordinate;
    }
    return result;
}

int Partition::owner(const std::array<double, 3>& position, int split_axis, std::int64_t lower,
                     std::int64_t width, int ranks) const {
    const FloatingEnvironment environment;
    validate_axis(split_axis, ranks);
    validate_domain(active_[split_axis], lower, width);
    const ChartPoint point = transform(position);
    if (width > 0) {
        const Interval scaled = divide_positive(
            (point.coordinates[split_axis] - Interval(static_cast<long double>(lower))) *
                Interval(static_cast<long double>(ranks)),
            static_cast<long double>(width));
        const long double first = std::floor(scaled.lo);
        const long double last = std::floor(scaled.hi);
        if (scaled.lo >= 0.0L && scaled.hi < static_cast<long double>(ranks) && first == last) {
            return static_cast<int>(first);
        }
    }
    const Integer relative =
        numerator(position, split_axis) - determinant_.times_shift(point.wraps[split_axis] + lower);
    if (!width) {
        require_input(relative.is_zero(), "position is outside the partition domain");
        return ranks - 1;
    }
    const Integer scaled = relative.times_shift(ranks);
    const Integer denominator = determinant_.times_shift(width);
    const Integer endpoint = denominator.times_shift(ranks);
    require_input(!(scaled < Integer()) && !(endpoint < scaled),
                  "position is outside the partition domain");
    if (!(scaled < endpoint)) {
        require_input(!active_[split_axis], "position is outside the periodic partition domain");
        return ranks - 1;
    }
    int low = 0;
    int high = ranks;
    while (high - low > 1) {
        const int middle = low + (high - low) / 2;
        if (scaled < denominator.times_shift(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }
    return low;
}

int Partition::owner_with_cuts(const std::array<double, 3>& position, int split_axis,
                               const std::vector<double>& cuts) const {
    const FloatingEnvironment environment;
    validate_axis(split_axis, 1);
    const int ranks = validate_cuts(active_[split_axis], cuts);
    const ChartPoint point = transform(position);
    const Interval coordinate = point.coordinates[split_axis];
    Integer exact_coordinate;
    bool have_exact = false;
    auto compare = [&](double boundary) {
        if (coordinate.hi < static_cast<long double>(boundary)) {
            return -1;
        }
        if (coordinate.lo > static_cast<long double>(boundary)) {
            return 1;
        }
        if (!have_exact) {
            // (N - det*wrap) and det have the same 2^-3222 scaling.
            // Multiplication by the exact integer encoding of 1 or boundary
            // gives equal 2^-4296 scaling on both sides of the comparison.
            exact_coordinate = (numerator(position, split_axis) -
                                determinant_.times_shift(point.wraps[split_axis])) *
                               Integer::from_double(1.0);
            have_exact = true;
        }
        const Integer threshold = determinant_ * Integer::from_double(boundary);
        if (exact_coordinate < threshold) {
            return -1;
        }
        if (threshold < exact_coordinate) {
            return 1;
        }
        return 0;
    };
    require_input(compare(cuts.front()) >= 0, "position is outside the partition domain");
    const int at_end = compare(cuts.back());
    require_input(at_end <= 0, "position is outside the partition domain");
    if (at_end == 0) {
        require_input(!active_[split_axis], "position is outside the periodic partition domain");
        return ranks - 1;
    }
    int low = 0;
    int high = ranks;
    while (high - low > 1) {
        const int middle = low + (high - low) / 2;
        if (compare(cuts[middle]) < 0) {
            high = middle;
        } else {
            low = middle;
        }
    }
    return low;
}

std::vector<std::array<std::int64_t, 3>>
Partition::halo_images(const std::array<double, 3>& position, int split_axis,
                       const std::array<std::int64_t, 3>& lower,
                       const std::array<std::int64_t, 3>& width, int ranks, int destination,
                       double cutoff, std::int64_t max_images) const {
    const FloatingEnvironment environment;
    validate_axis(split_axis, ranks);
    require_input(destination >= 0 && destination < ranks,
                  "partition destination is outside the rank range");
    validate_halo_input(position, cutoff, max_images);
    for (int a = 0; a < 3; ++a) {
        validate_domain(active_[a], lower[a], width[a]);
    }
    if (width[split_axis] == 0 && destination != ranks - 1) {
        return {};
    }
    std::array<Interval, 3> left;
    std::array<Interval, 3> right;
    for (int axis = 0; axis < 3; ++axis) {
        left[axis] = Interval(static_cast<long double>(lower[axis]));
        right[axis] = Interval(static_cast<long double>(lower[axis] + width[axis]));
        if (axis == split_axis) {
            left[axis] = Interval(static_cast<long double>(lower[axis])) +
                         divide_positive(Interval(static_cast<long double>(width[axis])) *
                                             Interval(static_cast<long double>(destination)),
                                         static_cast<long double>(ranks));
            right[axis] = Interval(static_cast<long double>(lower[axis])) +
                          divide_positive(
                              Interval(static_cast<long double>(width[axis])) *
                                  Interval(static_cast<long double>(destination + std::int64_t{1})),
                              static_cast<long double>(ranks));
        }
    }
    return halo_in_box(position, left, right, cutoff, max_images);
}

std::vector<std::array<std::int64_t, 3>> Partition::halo_images_with_cuts(
    const std::array<double, 3>& position, int split_axis, const std::array<double, 3>& lower,
    const std::array<double, 3>& upper, const std::vector<double>& cuts, int destination,
    double cutoff, std::int64_t max_images) const {
    const FloatingEnvironment environment;
    validate_axis(split_axis, 1);
    const int ranks = validate_cuts(active_[split_axis], cuts);
    require_input(destination >= 0 && destination < ranks,
                  "partition destination is outside the rank range");
    validate_halo_input(position, cutoff, max_images);
    for (int a = 0; a < 3; ++a) {
        validate_real_domain(active_[a], lower[a], upper[a]);
    }
    require_input(cuts.front() == lower[split_axis] && cuts.back() == upper[split_axis],
                  "partition cut endpoints must equal the split-axis domain bounds");
    if (cuts[destination] == cuts[static_cast<std::size_t>(destination) + 1U] &&
        (active_[split_axis] || destination != ranks - 1)) {
        return {};
    }
    std::array<Interval, 3> left;
    std::array<Interval, 3> right;
    for (int a = 0; a < 3; ++a) {
        left[a] = Interval(lower[a]);
        right[a] = Interval(upper[a]);
    }
    left[split_axis] = Interval(cuts[destination]);
    right[split_axis] = Interval(cuts[static_cast<std::size_t>(destination) + 1U]);
    return halo_in_box(position, left, right, cutoff, max_images);
}

std::vector<std::array<std::int64_t, 3>>
Partition::halo_in_box(const std::array<double, 3>& position, const std::array<Interval, 3>& lower,
                       const std::array<Interval, 3>& upper, double cutoff,
                       std::int64_t max_images) const {
    const ChartPoint point = transform(position);
    std::array<std::int64_t, 3> start{};
    std::array<std::int64_t, 3> stop{};
    for (int axis = 0; axis < 3; ++axis) {
        Interval norm;
        for (int c = 0; c < 3; ++c) {
            norm = norm + Interval(magnitude(inverse_[c][axis]));
        }
        const Interval reach = Interval(cutoff) * norm;
        const long double expanded_low = (lower[axis] - reach).lo;
        const long double expanded_high = (upper[axis] + reach).hi;
        const Interval coordinate = point.coordinates[axis];
        if (!active_[axis]) {
            if (coordinate.hi < expanded_low || coordinate.lo > expanded_high) {
                return {};
            }
            continue;
        }
        const long double first = std::ceil((Interval(expanded_low) - Interval(coordinate.hi)).lo);
        const long double last = std::floor((Interval(expanded_high) - Interval(coordinate.lo)).hi);
        if (first > last) {
            return {};
        }
        require_search(std::isfinite(first) && std::isfinite(last) &&
                           first >= static_cast<long double>(-kCoordinateLimit) &&
                           last <= static_cast<long double>(kCoordinateLimit),
                       "geometry-certification failed: halo image range exceeds checked range");
        start[axis] = static_cast<std::int64_t>(first);
        stop[axis] = static_cast<std::int64_t>(last);
    }
    std::int64_t image_count = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const std::int64_t count = stop[axis] - start[axis] + 1;
        require_search(count <= max_images && image_count <= max_images / count,
                       "resource limit exceeded: halo images");
        image_count *= count;
    }
    require_search(image_count <= max_images, "resource limit exceeded: halo images");
    require_search(static_cast<std::uint64_t>(image_count) <=
                       std::vector<std::array<std::int64_t, 3>>().max_size(),
                   "resource limit exceeded: halo image allocation");
    std::vector<std::array<std::int64_t, 3>> images;
    images.reserve(static_cast<std::size_t>(image_count));
    for (std::int64_t x = start[0]; x <= stop[0]; ++x) {
        for (std::int64_t y = start[1]; y <= stop[1]; ++y) {
            for (std::int64_t z = start[2]; z <= stop[2]; ++z) {
                images.push_back({x, y, z});
            }
        }
    }
    return images;
}

} // namespace tonari::detail
