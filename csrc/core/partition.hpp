#pragma once

#include "geometry.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace tonari::detail {

struct ChartPoint {
    std::array<std::int64_t, 3> wraps{};
    // Coordinates in the completed basis, with active coordinates in [0, 1).
    // Endpoints are inclusive enclosures, so an upper endpoint may equal one.
    std::array<Interval, 3> coordinates{};
};

class Partition {
    std::array<double, 9> basis_{};
    std::array<bool, 3> active_{};
    std::array<std::array<Interval, 3>, 3> inverse_{};
    std::array<Integer, 9> adjugate_{};
    Integer determinant_;

    Integer numerator(const std::array<double, 3>& position, int axis) const;
    std::int64_t exact_floor(const Integer& value) const;
    std::vector<std::array<std::int64_t, 3>>
    halo_in_box(const std::array<double, 3>& position, const std::array<Interval, 3>& lower,
                const std::array<Interval, 3>& upper, double cutoff, std::int64_t max_images) const;

public:
    Partition(const std::array<double, 9>& cell, const std::array<bool, 3>& active);

    const std::array<double, 9>& basis() const { return basis_; }
    const std::array<bool, 3>& active() const { return active_; }
    const std::array<std::array<Interval, 3>, 3>& inverse_bounds() const { return inverse_; }

    ChartPoint transform(const std::array<double, 3>& position) const;

    // Split one chart coordinate into equal rational intervals. Interior
    // boundaries belong to the rank on their right. Only a nonperiodic final
    // endpoint is included; a zero-width nonperiodic domain belongs to the
    // last rank, leaving preceding domains empty.
    int owner(const std::array<double, 3>& position, int split_axis, std::int64_t lower,
              std::int64_t width, int ranks) const;

    // Nonuniform, represented-binary64 boundaries. Equal cuts are permitted:
    // ties go right and zero-width domains are empty, except for the included
    // final nonperiodic endpoint. Periodic endpoints must be zero and one.
    int owner_with_cuts(const std::array<double, 3>& position, int split_axis,
                        const std::vector<double>& cuts) const;

    // Return every periodic translation that can intersect the expanded
    // destination box. These shifts apply to canonically wrapped targets;
    // the public shift remains image + source_wrap - target_wrap.
    std::vector<std::array<std::int64_t, 3>>
    halo_images(const std::array<double, 3>& position, int split_axis,
                const std::array<std::int64_t, 3>& lower, const std::array<std::int64_t, 3>& width,
                int ranks, int destination, double cutoff, std::int64_t max_images) const;

    std::vector<std::array<std::int64_t, 3>>
    halo_images_with_cuts(const std::array<double, 3>& position, int split_axis,
                          const std::array<double, 3>& lower, const std::array<double, 3>& upper,
                          const std::vector<double>& cuts, int destination, double cutoff,
                          std::int64_t max_images) const;
};

} // namespace tonari::detail
