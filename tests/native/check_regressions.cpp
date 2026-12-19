#include <tonari/neighbor_list.hpp>

#include "exact_arithmetic.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
            const auto result = neighbor_list(batch, options);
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

void test_auto_bin_fallback() {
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
    // First hit the target-bin range, then put only the query's high endpoint
    // outside the range. The other sources still have an ordinary neighbor.
    for (const double far : {0x1p52, 0x1p50 - 0.5}) {
        positions[3 * (atoms - 1)] = far;
        const BatchView<double> batch{positions, offsets, cell, pbc};
        const auto search = [&](Algorithm algorithm) {
            const SearchOptions options{
                .cutoff = 1.0, .algorithm = algorithm, .ordering = Ordering::lexicographic};
            const auto result = neighbor_list(batch, options, CpuExecution{3});
            check_unique(result.edges);
            return result;
        };
        const auto automatic = search(Algorithm::automatic);
        check(automatic.edges == expected, "automatic fallback differs from expected keys");
        check(search(Algorithm::brute_force).edges == expected,
              "brute force differs from expected keys");
        check(automatic.diagnostics.brute_force_sources == atoms &&
                  automatic.diagnostics.cell_list_sources == 0,
              "automatic fallback diagnostics did not report brute force");
        try {
            static_cast<void>(search(Algorithm::cell_list));
        } catch (const SearchError& e) {
            check(std::string_view(e.what()).find("cell_list bin coordinate range") !=
                      std::string_view::npos,
                  "forced cell list reported the wrong error");
            continue;
        }
        throw std::runtime_error("forced cell list accepted an uncertified bin range");
    }
}

void test_worker_ownership() {
    // An exception from an arbitrary participant must reach the caller after
    // every worker has finished using the callback, and a later call can run.
    try {
        detail::parallel_for(100, 4, [](std::int64_t task) {
            if (task == 31) {
                throw SearchError("worker exception");
            }
        });
        throw std::runtime_error("worker exception was lost");
    } catch (const SearchError&) {
    }

    std::array<std::atomic<int>, 100> visits{};
    detail::parallel_for(static_cast<std::int64_t>(visits.size()), 4,
                         [&](std::int64_t task) { ++visits[task]; });
    for (const auto& visit : visits) {
        check(visit == 1, "worker skipped or duplicated a task");
    }
}

} // namespace

int main() {
    try {
        test_overflow();
        test_exact_coordinate_rounding();
        test_auto_bin_fallback();
        test_worker_ownership();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
