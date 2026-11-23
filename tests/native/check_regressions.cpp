#include "robust_neighbors_cpu.h"
#include "robust_arithmetic.h"
#include "thread_pool.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace neighbor_search;
using Key = std::tuple<int64_t, int64_t, int64_t, int32_t, int32_t, int32_t>;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<Key> keys(const PairBuffers& pairs) {
    std::vector<Key> result;
    for (const auto& chunk : pairs.chunks) {
        for (size_t i = 0; i < chunk.indices.size() / 2; ++i) {
            result.emplace_back(0, chunk.indices[2 * i], chunk.indices[2 * i + 1],
                chunk.shifts[3 * i], chunk.shifts[3 * i + 1], chunk.shifts[3 * i + 2]);
        }
    }
    std::sort(result.begin(), result.end());
    check(result.size() == pairs.pair_count, "reported pair count differs from key count");
    check(std::adjacent_find(result.begin(), result.end()) == result.end(),
          "duplicate atom-image key");
    return result;
}

void test_overflow() {
    const std::array<double, 6> positions{-0x1.fp1023, 0, 0, 0x1.fp1023, 0, 0};
    const std::array<double, 9> cell{0x1.8p1023};
    const std::array<int64_t, 2> offsets{0, 2};
    const std::array<uint8_t, 3> pbc{1, 0, 0};
    // The differences and the shift * cell terms each overflow binary64.
    // On the only relevant images the exact remainder has magnitude 0x1.4p1022.
    constexpr double boundary = 0x1.4p1022;
    const std::vector<Key> expected{{0, 0, 1, -3, 0, 0}, {0, 1, 0, 3, 0, 0}};
    for (const auto algorithm : {Algorithm::brute_force, Algorithm::cell_list}) {
        const auto search = [&](double cutoff) {
            return keys(robust_neighbor_list_cpu<double>(positions, offsets, cell, pbc,
                cutoff, PairMode::Full, algorithm, 1));
        };
        check(search(0x1p1020).empty(), "overflow produced a false periodic edge");
        check(search(boundary).empty(), "overflow produced a false edge at equality");
        check(search(std::nextafter(boundary, 0.0)).empty(), "edge outside adjacent cutoff");
        check(search(std::nextafter(boundary, 0x1p1023)) == expected,
              "overflow lost an edge inside the cutoff");
    }
}

void test_exact_coordinate_rounding() {
    using robust::Integer;
    const auto one = Integer::from_double(1);
    const auto half_ulp = Integer::from_double(
        std::ldexp(1.0, -std::numeric_limits<long double>::digits));
    const double denormal = std::numeric_limits<double>::denorm_min();
    const auto tiny = Integer::from_double(denormal);
    check((one + half_ulp).coordinate_value() == 1.L, "tie did not round to even");
    check((one + half_ulp + tiny).coordinate_value() == std::nextafter(1.L, 2.L),
          "sticky bit did not round up");
    check((-tiny).coordinate_value() == -denormal, "subnormal lost its magnitude or sign");
    const auto extent = Integer::from_double(0x1.fp1023);
    const auto cell = Integer::from_double(0x1.8p1023);
    check((extent + extent - cell.times_shift(3)).coordinate_value() == -0x1.4p1022L,
          "extreme coordinates lost their exact remainder");
}

void test_auto_bin_fallback() {
    constexpr int64_t atoms = 130;
    std::vector<double> positions(3 * atoms);
    for (int64_t atom = 2; atom < atoms; ++atom) positions[3 * atom] = 4.0 * atom;
    positions[3] = 0.25;
    const std::array<int64_t, 2> offsets{0, atoms};
    const std::array<double, 9> cell{};
    const std::array<uint8_t, 3> pbc{};
    const std::vector<Key> expected{{0, 0, 1, 0, 0, 0}, {0, 1, 0, 0, 0, 0}};
    // First hit the target-bin range, then put only the query's high endpoint
    // outside the range. The other sources still have an ordinary neighbor.
    for (const double far : {0x1p52, 0x1p50 - 0.5}) {
        positions[3 * (atoms - 1)] = far;
        const auto search = [&](Algorithm algorithm) {
            return robust_neighbor_list_cpu<double>(positions, offsets, cell, pbc, 1.0,
                PairMode::Full, algorithm, 3);
        };
        const auto automatic = search(Algorithm::automatic);
        check(keys(automatic) == expected, "automatic fallback differs from expected keys");
        check(keys(search(Algorithm::brute_force)) == expected, "brute force differs from expected keys");
        check(automatic.brute_force_sources == atoms && automatic.cell_list_sources == 0,
              "automatic fallback diagnostics did not report brute force");
        try {
            search(Algorithm::cell_list);
        } catch (const SearchError& e) {
            check(std::string_view(e.what()).find("cell_list bin coordinate range") !=
                std::string_view::npos, "forced cell list reported the wrong error");
            continue;
        }
        throw std::runtime_error("forced cell list accepted an uncertified bin range");
    }
}

void test_worker_ownership() {
    // An exception from an arbitrary participant must reach the caller after
    // every worker has finished using the callback, and a later call can run.
    try {
        parallel_for(100, 4, [](int64_t task) {
            if (task == 31) throw SearchError("worker exception");
        });
        throw std::runtime_error("worker exception was lost");
    } catch (const SearchError&) {
    }

    std::array<std::atomic<int>, 100> visits{};
    parallel_for(static_cast<int64_t>(visits.size()), 4,
                 [&](int64_t task) { ++visits[task]; });
    for (const auto& visit : visits) check(visit == 1, "worker skipped or duplicated a task");
}
}  // namespace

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
