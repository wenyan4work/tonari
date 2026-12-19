#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tonari::detail {
namespace {

bool exactly_singular(const double* cell, const std::vector<int>& axes) {
    // Exact minors distinguish true dependence from a failed numerical
    // certificate. Each term in a minor has the same dyadic scaling.
    if (axes.size() == 1) {
        for (int c = 0; c < 3; ++c) {
            if (cell[3 * axes[0] + c] != 0.0) {
                return false;
            }
        }
        return true;
    }
    auto minor = [&](int a, int b) {
        return Integer::from_double(cell[3 * axes[0] + a]) *
                   Integer::from_double(cell[3 * axes[1] + b]) -
               Integer::from_double(cell[3 * axes[0] + b]) *
                   Integer::from_double(cell[3 * axes[1] + a]);
    };
    if (axes.size() == 2) {
        return minor(0, 1).is_zero() && minor(0, 2).is_zero() && minor(1, 2).is_zero();
    }
    return (minor(0, 1) * Integer::from_double(cell[3 * axes[2] + 2]) -
            minor(0, 2) * Integer::from_double(cell[3 * axes[2] + 1]) +
            minor(1, 2) * Integer::from_double(cell[3 * axes[2]]))
        .is_zero();
}

void certified_dual(Geometry& geometry, const std::vector<int>& axes) {
    const auto k = static_cast<int>(axes.size());
    if (!k) {
        return;
    }
    require_input(!exactly_singular(geometry.cell.data(), axes),
                  "active periodic cell vectors must be linearly independent");
    // Reorthogonalized QR of A^T constructs an approximate right inverse
    // without squaring the condition number. The certificate below, rather
    // than a heuristic rank tolerance, decides whether it is usable.
    long double q[3][3] = {};
    long double r[3][3] = {};
    long double b[3][3] = {};
    for (int a = 0; a < k; ++a) {
        long double v[3];
        for (int c = 0; c < 3; ++c) {
            v[c] = geometry.cell[3 * axes[a] + c];
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < a; ++previous) {
                long double dot = 0.0L;
                for (int c = 0; c < 3; ++c) {
                    dot += q[c][previous] * v[c];
                }
                r[previous][a] += dot;
                for (int c = 0; c < 3; ++c) {
                    v[c] -= dot * q[c][previous];
                }
            }
        }
        r[a][a] = std::hypot(v[0], v[1], v[2]);
        require_search(std::isfinite(r[a][a]) && r[a][a] > 0.0L,
                       "geometry-certification failed: QR construction");
        for (int c = 0; c < 3; ++c) {
            q[c][a] = v[c] / r[a][a];
        }
    }
    for (int a = 0; a < k; ++a) {
        long double y[3] = {};
        for (int row = 0; row < k; ++row) {
            long double value = row == a ? 1.0L : 0.0L;
            for (int col = 0; col < row; ++col) {
                value -= r[col][row] * y[col];
            }
            y[row] = value / r[row][row];
        }
        for (int c = 0; c < 3; ++c) {
            for (int row = 0; row < k; ++row) {
                b[c][a] += q[c][row] * y[row];
            }
        }
    }
    for (const auto& row : b) {
        for (int a = 0; a < k; ++a) {
            require_search(std::isfinite(row[a]),
                           "geometry-certification failed: nonfinite approximate right inverse");
        }
    }
    // E = I - A B~, with ||E||_inf < 1. The Neumann correction gives
    // B = B~(I-E)^-1, A B = I and
    // ||B-B~||_inf <= ||B~||_inf ||E||_inf / (1-||E||_inf).
    long double residual_norm = 0.0L;
    long double inverse_norm = 0.0L;
    for (int row = 0; row < k; ++row) {
        Interval row_sum;
        for (int col = 0; col < k; ++col) {
            Interval product;
            for (int c = 0; c < 3; ++c) {
                product =
                    product + Interval(geometry.cell[3 * axes[row] + c]) * Interval(b[c][col]);
            }
            row_sum = row_sum + Interval(magnitude(Interval(row == col ? 1.0L : 0.0L) - product));
        }
        residual_norm = std::max(residual_norm, row_sum.hi);
    }
    for (const auto& row : b) {
        Interval row_sum;
        for (int a = 0; a < k; ++a) {
            row_sum = row_sum + Interval(std::abs(row[a]));
        }
        inverse_norm = std::max(inverse_norm, row_sum.hi);
    }
    require_search(std::isfinite(residual_norm) && residual_norm < 1.0L,
                   "geometry-certification failed: right-inverse residual");
    const long double correction =
        up(up(inverse_norm * residual_norm) / down(1.0L - residual_norm));
    require_search(std::isfinite(correction),
                   "geometry-certification failed: dual enclosure overflow");
    for (int c = 0; c < 3; ++c) {
        for (int a = 0; a < k; ++a) {
            geometry.dual[c][axes[a]] = {down(b[c][a] - correction), up(b[c][a] + correction)};
        }
    }
}

} // namespace

std::array<std::array<Interval, 3>, 3> certify_dual(const std::array<double, 9>& cell,
                                                    const std::array<bool, 3>& active) {
    Geometry geometry;
    geometry.cell = cell;
    geometry.active = active;
    std::vector<int> axes;
    for (int a = 0; a < 3; ++a) {
        if (active[a]) {
            axes.push_back(a);
        }
    }
    certified_dual(geometry, axes);
    return geometry.dual;
}

Geometry prepare_geometry(std::span<const double> positions, const double* cell,
                          const std::uint8_t* pbc, double cutoff, std::int64_t max_images) {
    Geometry geometry;
    std::vector<int> axes;
    for (int i = 0; i < 9; ++i) {
        require_input(std::isfinite(cell[i]), "cell must contain only finite values");
        geometry.cell[i] = cell[i];
    }
    for (int a = 0; a < 3; ++a) {
        geometry.active[a] = pbc[a] != 0;
        if (geometry.active[a]) {
            axes.push_back(a);
        }
    }
    const std::size_t count = positions.size() / 3;
    geometry.wraps.resize(count);
    geometry.wrapped.resize(count);
    if (!count) {
        return geometry;
    }
    certified_dual(geometry, axes);
    std::array<long double, 3> minimum{};
    std::array<long double, 3> maximum{};
    minimum.fill(std::numeric_limits<long double>::infinity());
    maximum.fill(-std::numeric_limits<long double>::infinity());
    for (std::size_t atom = 0; atom < count; ++atom) {
        for (int c = 0; c < 3; ++c) {
            require_input(std::isfinite(positions[3 * atom + c]),
                          "positions must contain only finite values");
        }
        for (const int a : axes) {
            long double fractional = 0.0L;
            for (int c = 0; c < 3; ++c) {
                const Interval d = geometry.dual[c][a];
                fractional += positions[3 * atom + c] * (d.lo / 2.0L + d.hi / 2.0L);
            }
            require_search(
                std::isfinite(fractional) && std::abs(fractional) < 0x1p50L,
                "geometry-certification failed: representative wrap exceeds checked range");
            geometry.wraps[atom][a] = static_cast<std::int64_t>(std::floor(fractional));
        }
        for (int c = 0; c < 3; ++c) {
            Interval value(positions[3 * atom + c]);
            for (const int a : axes) {
                value = value - Interval(static_cast<long double>(geometry.wraps[atom][a])) *
                                    Interval(cell[3 * a + c]);
            }
            geometry.wrapped[atom][c] = value;
        }
        for (const int a : axes) {
            Interval fractional;
            for (int c = 0; c < 3; ++c) {
                fractional = fractional + geometry.wrapped[atom][c] * geometry.dual[c][a];
            }
            minimum[a] = std::min(minimum[a], fractional.lo);
            maximum[a] = std::max(maximum[a], fractional.hi);
        }
    }
    for (const int a : axes) {
        // The L1 column norm is an outward upper bound on its L2 norm;
        // avoiding sqrt also makes the enclosure independent of libm error.
        Interval norm;
        for (int c = 0; c < 3; ++c) {
            norm = norm + Interval(magnitude(geometry.dual[c][a]));
        }
        const Interval extent =
            Interval(maximum[a]) - Interval(minimum[a]) + Interval(cutoff) * norm;
        const long double bound = std::floor(extent.hi);
        require_search(std::isfinite(bound) && bound >= 0.0L && bound < 0x1p50L,
                       "geometry-certification failed: image range exceeds checked integer range");
        geometry.upper[a] = static_cast<std::int64_t>(bound);
        geometry.lower[a] = -geometry.upper[a];
        const std::int64_t factor = 2 * geometry.upper[a] + 1;
        require_search(factor <= max_images && geometry.image_count <= max_images / factor,
                       "resource limit exceeded: periodic images");
        geometry.image_count *= factor;
    }
    require_search(geometry.image_count <= max_images, "resource limit exceeded: periodic images");
    return geometry;
}

} // namespace tonari::detail
