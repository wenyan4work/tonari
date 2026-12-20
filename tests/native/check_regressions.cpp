#include <tonari/cuda.hpp>

#include "exact_arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace tonari;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_unique(const std::vector<Edge>& edges) {
    check(std::ranges::is_sorted(edges), "edges are not lexicographically sorted");
    check(std::ranges::adjacent_find(edges) == edges.end(), "duplicate atom-image key");
}

void test_overflow() {
    const std::array<double, 6> positions{-0x1.fp1023, 0, 0, 0x1.fp1023, 0, 0};
    const std::array<double, 9> cell{0x1.8p1023};
    const std::array<std::int64_t, 2> offsets{0, 2};
    const std::array<std::uint8_t, 3> pbc{1, 0, 0};
    const BatchView<double> batch{positions, offsets, cell, pbc};
    // The differences and the shift * cell terms each overflow binary64.
    // On the only relevant images the exact remainder has magnitude 0x1.4p1022.
    constexpr double boundary = 0x1.4p1022;
    const std::vector<Edge> expected{{0, 0, 1, {-3, 0, 0}}, {0, 1, 0, {3, 0, 0}}};
    for (const auto algorithm : {Algorithm::brute_force, Algorithm::cell_list}) {
        const auto search = [&](double cutoff) {
            const SearchOptions options{
                .cutoff = cutoff, .algorithm = algorithm, .ordering = Ordering::lexicographic};
            const auto result = neighbor_list(batch, options, CudaExecution{});
            check_unique(result.edges);
            return result.edges;
        };
        check(search(0x1p1020).empty(), "overflow produced a false periodic edge");
        check(search(boundary).empty(), "overflow produced a false edge at equality");
        check(search(std::nextafter(boundary, 0.0)).empty(), "edge outside adjacent cutoff");
        check(search(std::nextafter(boundary, 0x1p1023)) == expected,
              "overflow lost an edge inside the cutoff");
    }
}

void test_exact_coordinate_rounding() {
    using detail::Integer;
    const auto one = Integer::from_double(1);
    const auto half_ulp =
        Integer::from_double(std::ldexp(1.0, -std::numeric_limits<long double>::digits));
    const double denormal = std::numeric_limits<double>::denorm_min();
    const auto tiny = Integer::from_double(denormal);
    check((one + half_ulp).coordinate_value() == 1.0L, "tie did not round to even");
    check((one + half_ulp + tiny).coordinate_value() == std::nextafter(1.0L, 2.0L),
          "sticky bit did not round up");
    check((-tiny).coordinate_value() == -denormal, "subnormal lost its magnitude or sign");
    const auto extent = Integer::from_double(0x1.fp1023);
    const auto cell = Integer::from_double(0x1.8p1023);
    check((extent + extent - cell.times_shift(3)).coordinate_value() == -0x1.4p1022L,
          "extreme coordinates lost their exact remainder");
}

void test_extreme_bin_coordinates() {
    constexpr std::int64_t atoms = 130;
    std::vector<double> positions(3 * atoms);
    for (std::int64_t atom = 2; atom < atoms; ++atom) {
        positions[3 * atom] = 4.0 * static_cast<double>(atom);
    }
    positions[3] = 0.25;
    const std::array<std::int64_t, 2> offsets{0, atoms};
    const std::array<double, 9> cell{};
    const std::array<std::uint8_t, 3> pbc{};
    const std::vector<Edge> expected{{0, 0, 1, {0, 0, 0}}, {0, 1, 0, {0, 0, 0}}};
    // Place an outlier beyond the 2^50 bin coordinate clamp so both target bins
    // and query endpoints exercise monotone clamped binning on CUDA.
    for (const double far : {0x1p52, 0x1p50 - 0.5}) {
        positions[3 * (atoms - 1)] = far;
        const BatchView<double> batch{positions, offsets, cell, pbc};
        for (const auto algorithm :
             {Algorithm::automatic, Algorithm::brute_force, Algorithm::cell_list}) {
            const SearchOptions options{
                .cutoff = 1.0, .algorithm = algorithm, .ordering = Ordering::lexicographic};
            const auto result = neighbor_list(batch, options, CudaExecution{});
            check_unique(result.edges);
            check(result.edges == expected, "extreme bin coordinates produced wrong keys");
        }
    }
}

} // namespace

int main() {
    try {
        test_overflow();
        test_exact_coordinate_rounding();
        test_extreme_bin_coordinates();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
