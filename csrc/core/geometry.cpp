#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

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

} // namespace

std::array<std::array<Interval, 3>, 3> certify_dual(const std::array<double, 9>& cell,
                                                    const std::array<bool, 3>& active) {
    std::array<std::array<Interval, 3>, 3> dual{};
    std::vector<int> axes;
    for (int a = 0; a < 3; ++a) {
        if (active[a]) {
            axes.push_back(a);
        }
    }
    const auto k = static_cast<int>(axes.size());
    if (k == 0) {
        return dual;
    }
    require_input(!exactly_singular(cell.data(), axes),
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
            v[c] = cell[3 * axes[a] + c];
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
                product = product + Interval(cell[3 * axes[row] + c]) * Interval(b[c][col]);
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
            dual[c][axes[a]] = {down(b[c][a] - correction), up(b[c][a] + correction)};
        }
    }
    return dual;
}

} // namespace tonari::detail
