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

Interval fast_add(Interval a, Interval b) noexcept {
    constexpr long double kSafe = 0x1p400L;
    if (std::isfinite(a.lo) && std::isfinite(a.hi) && std::isfinite(b.lo) && std::isfinite(b.hi) &&
        std::abs(a.lo) <= kSafe && std::abs(a.hi) <= kSafe && std::abs(b.lo) <= kSafe &&
        std::abs(b.hi) <= kSafe) {
        const long double lo = a.lo + b.lo;
        const long double hi = a.hi + b.hi;
        constexpr long double kEps = 0x1p-51L;
        constexpr long double kSub = 0x1p-1000L;
        return {lo - (kEps * std::abs(lo) + kSub), hi + (kEps * std::abs(hi) + kSub)};
    }
    return a + b;
}

Interval fast_mul(Interval a, Interval b) noexcept {
    constexpr long double kSafe = 0x1p200L;
    if (std::isfinite(a.lo) && std::isfinite(a.hi) && std::isfinite(b.lo) && std::isfinite(b.hi) &&
        std::abs(a.lo) <= kSafe && std::abs(a.hi) <= kSafe && std::abs(b.lo) <= kSafe &&
        std::abs(b.hi) <= kSafe) {
        const long double p0 = a.lo * b.lo;
        const long double p1 = a.lo * b.hi;
        const long double p2 = a.hi * b.lo;
        const long double p3 = a.hi * b.hi;
        const long double lo = std::min({p0, p1, p2, p3});
        const long double hi = std::max({p0, p1, p2, p3});
        constexpr long double kEps = 0x1p-51L;
        constexpr long double kSub = 0x1p-1000L;
        return {lo - (kEps * std::abs(lo) + kSub), hi + (kEps * std::abs(hi) + kSub)};
    }
    return a * b;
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

    constexpr double kFastLimit = 0x1p80;
    bool fast_dual = std::isfinite(cutoff) && cutoff >= 0x1p-80;
    std::array<std::array<double, 3>, 3> dual_mid{};
    std::array<std::array<double, 3>, 3> dual_rad{};
    if (fast_dual) {
        for (const int a : axes) {
            for (int c = 0; c < 3; ++c) {
                if (std::abs(cell[3 * a + c]) > kFastLimit) {
                    fast_dual = false;
                }
                const Interval d = geometry.dual[c][a];
                if (!finite(d) || std::abs(d.lo) > kFastLimit || std::abs(d.hi) > kFastLimit) {
                    fast_dual = false;
                } else {
                    const auto mid = static_cast<double>(0.5L * (d.lo + d.hi));
                    const auto rad =
                        static_cast<double>(std::max(std::abs(d.hi - mid), std::abs(mid - d.lo))) *
                            (1.0 + 0x1p-48) +
                        0x1p-48 * std::abs(mid) + 0x1p-950;
                    if (!std::isfinite(mid) || !std::isfinite(rad)) {
                        fast_dual = false;
                    }
                    dual_mid[c][a] = mid;
                    dual_rad[c][a] = rad;
                }
            }
        }
    }

    for (std::size_t atom = 0; atom < count; ++atom) {
        const double p0 = positions[3 * atom];
        const double p1 = positions[3 * atom + 1];
        const double p2 = positions[3 * atom + 2];
        require_input(std::isfinite(p0) && std::isfinite(p1) && std::isfinite(p2),
                      "positions must contain only finite values");

        if (fast_dual && std::abs(p0) <= kFastLimit && std::abs(p1) <= kFastLimit &&
            std::abs(p2) <= kFastLimit) {
            if (axes.empty()) {
                geometry.wrapped[atom][0] = Interval(p0);
                geometry.wrapped[atom][1] = Interval(p1);
                geometry.wrapped[atom][2] = Interval(p2);
                continue;
            }
            bool atom_fast = true;
            std::array<std::int64_t, 3> wrap{};
            for (const int a : axes) {
                const double frac = p0 * dual_mid[0][a] + p1 * dual_mid[1][a] + p2 * dual_mid[2][a];
                if (!std::isfinite(frac) || std::abs(frac) >= 0x1p40) {
                    atom_fast = false;
                    break;
                }
                wrap[a] = static_cast<std::int64_t>(std::floor(frac));
            }
            std::array<double, 3> w_val{p0, p1, p2};
            std::array<double, 3> w_err{};
            if (atom_fast) {
                for (int c = 0; c < 3; ++c) {
                    double val = w_val[c];
                    double scale = std::abs(val);
                    for (const int a : axes) {
                        if (wrap[a] != 0) {
                            const double term = static_cast<double>(-wrap[a]) * cell[3 * a + c];
                            val += term;
                            scale += std::abs(term);
                        }
                    }
                    const double err = 0x1p-47 * scale + 0x1p-890;
                    if (!std::isfinite(val) || !std::isfinite(err) || err > 1e-6 * cutoff) {
                        atom_fast = false;
                        break;
                    }
                    w_val[c] = val;
                    w_err[c] = err;
                }
            }
            if (atom_fast) {
                std::array<double, 3> f_lo{};
                std::array<double, 3> f_hi{};
                for (const int a : axes) {
                    double fval = 0.0;
                    double ferr = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        const double dm = dual_mid[c][a];
                        const double dr = dual_rad[c][a];
                        const double prod = w_val[c] * dm;
                        fval += prod;
                        ferr += std::abs(w_val[c]) * dr + w_err[c] * (std::abs(dm) + dr) +
                                0x1p-48 * std::abs(prod);
                    }
                    ferr = (ferr + 0x1p-48 * std::abs(fval)) * (1.0 + 0x1p-45) + 0x1p-890;
                    f_lo[a] = fval - 2.0 * ferr;
                    f_hi[a] = fval + 2.0 * ferr;
                    if (!std::isfinite(f_lo[a]) || !std::isfinite(f_hi[a])) {
                        atom_fast = false;
                        break;
                    }
                }
                if (atom_fast) {
                    geometry.wraps[atom] = wrap;
                    for (int c = 0; c < 3; ++c) {
                        const double pad = 2.0 * w_err[c];
                        geometry.wrapped[atom][c] = Interval(w_val[c] - pad, w_val[c] + pad);
                    }
                    for (const int a : axes) {
                        minimum[a] = std::min(minimum[a], static_cast<long double>(f_lo[a]));
                        maximum[a] = std::max(maximum[a], static_cast<long double>(f_hi[a]));
                    }
                    continue;
                }
            }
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
                if (geometry.wraps[atom][a] != 0) {
                    const Interval term =
                        fast_mul(Interval(static_cast<long double>(-geometry.wraps[atom][a])),
                                 Interval(cell[3 * a + c]));
                    value = fast_add(value, term);
                }
            }
            geometry.wrapped[atom][c] = value;
        }
        for (const int a : axes) {
            Interval fractional;
            for (int c = 0; c < 3; ++c) {
                fractional =
                    fast_add(fractional, fast_mul(geometry.wrapped[atom][c], geometry.dual[c][a]));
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
