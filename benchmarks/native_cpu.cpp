// Time the standalone CPU API and the historical robust CPU core with the
// same output contract. Define TONARI_CPU_BASELINE and link the historical CPU
// and geometry libraries to build the baseline executable. Each executable
// takes WORKLOAD THREADS REPEATS, verifies exact keys, and prints CSV samples.
#include <tonari/neighbor_list.hpp>

#ifdef TONARI_CPU_BASELINE
#include "robust_neighbors_cpu.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Position = std::array<int, 3>;
using tonari::Edge;

struct Workload {
    std::string_view name;
    std::vector<Position> units;
    Position period{};
    int radius = 20;
};

// All coordinates are exact multiples of 1/4. The wire is tilted out of all
// Cartesian planes and periodically translated representatives exercise public
// shifts outside the adjacent shell. Its cutoff exceeds the periodic edge.
Workload make_workload(std::string_view name) {
    Workload work{name, {}, {}};
    constexpr int side = 48;
    work.units.reserve(side * side);
    if (name == "tilted-wire") {
        work.period = {8, 2, 1};
        for (int y = 0; y < side; ++y) {
            for (int z = 0; z < side; ++z) {
                const int wrap = (y * side + z) % 9 - 4;
                work.units.push_back({-z + 8 * wrap, 4 * y + 4 * z + 2 * wrap,
                                      -8 * y + wrap});
            }
        }
    } else if (name == "point-cloud") {
        std::mt19937 random(843);
        for (int atom = 0; atom < side * side; ++atom) {
            work.units.push_back({static_cast<int>(random() % 320),
                                  static_cast<int>(random() % 320),
                                  static_cast<int>(random() % 320)});
        }
    } else {
        throw std::invalid_argument("choose tilted-wire or point-cloud");
    }
    return work;
}

int floor_divide(int value, int divisor) {
    const int quotient = value / divisor;
    return quotient - static_cast<int>(value % divisor < 0);
}

std::vector<Edge> expected_keys(const Workload& work) {
    const auto count = static_cast<std::int64_t>(work.units.size());
    std::vector<Edge> keys;
    for (std::int64_t source = 0; source < count; ++source) {
        for (std::int64_t target = 0; target < count; ++target) {
            Position difference{};
            for (int axis = 0; axis < 3; ++axis)
                difference[axis] = work.units[target][axis] - work.units[source][axis];
            int first = 0, last = 0;
            if (work.period[0] != 0) {
                // Every eligible shift satisfies the Cartesian x inequality.
                // Closed integer bounds include equality for the exact test.
                first = -floor_divide(work.radius + difference[0], work.period[0]);
                last = floor_divide(work.radius - difference[0], work.period[0]);
            }
            for (int shift = first; shift <= last; ++shift) {
                if (source == target && shift == 0) continue;
                int squared = 0;
                for (int axis = 0; axis < 3; ++axis) {
                    const int component = difference[axis] + shift * work.period[axis];
                    squared += component * component;
                }
                if (squared < work.radius * work.radius)
                    keys.push_back({0, source, target, {shift, 0, 0}});
            }
        }
    }
    return keys;
}

tonari::NeighborList<double> search(
    tonari::BatchView<double> input, double cutoff, int threads) {
#ifdef TONARI_CPU_BASELINE
    const auto pairs = neighbor_search::robust_neighbor_list_cpu<double>(
        input.positions, input.offsets, input.cells, input.pbc, cutoff,
        neighbor_search::PairMode::Full, neighbor_search::Algorithm::CellList, threads);
    tonari::NeighborList<double> result;
    result.edges.reserve(pairs.pair_count);
    const auto& chunks = std::get<std::vector<neighbor_search::PairBuffer>>(pairs.storage);
    for (const auto& chunk : chunks) {
        for (std::size_t edge = 0; edge < chunk.indices.size() / 2; ++edge) {
            result.edges.push_back({0, chunk.indices[2 * edge], chunk.indices[2 * edge + 1],
                {chunk.shifts[3 * edge], chunk.shifts[3 * edge + 1], chunk.shifts[3 * edge + 2]}});
        }
    }
    std::sort(result.edges.begin(), result.edges.end());
    result.diagnostics = {pairs.candidates, pairs.exact_resolutions, pairs.brute_force_sources,
                          pairs.cell_list_sources, pairs.images, pairs.target_nodes};
    return result;
#else
    const tonari::SearchOptions options{
        .cutoff = cutoff, .algorithm = tonari::Algorithm::cell_list,
        .ordering = tonari::Ordering::lexicographic};
    return tonari::neighbor_list(input, options, tonari::CpuExecution{threads});
#endif
}

void benchmark(const Workload& work, int threads, int repeats) {
    const auto count = static_cast<std::int64_t>(work.units.size());
    const double cutoff = work.radius * 0.25;
    std::vector<double> coordinates;
    coordinates.reserve(3 * work.units.size());
    for (const auto& position : work.units)
        for (int component : position) coordinates.push_back(component * 0.25);
    const std::array<double, 9> cell{
        work.period[0] * 0.25, work.period[1] * 0.25, work.period[2] * 0.25};
    const std::array<std::uint8_t, 3> pbc{static_cast<std::uint8_t>(work.period[0] != 0)};
    const std::array<std::int64_t, 2> offsets{0, count};
    const tonari::BatchView<double> input{coordinates, offsets, cell, pbc};
    const auto expected = expected_keys(work);
    const auto outside_shell = std::count_if(expected.begin(), expected.end(),
        [](const Edge& edge) { return std::abs(edge.shift[0]) > 1; });

    const auto check_output = [&](const tonari::NeighborList<double>& result) {
        const auto& keys = result.edges;
        if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
            throw std::runtime_error("duplicate edge key");
        if (keys != expected || result.diagnostics.cell_list_sources != work.units.size())
            throw std::runtime_error("full edge keys or executed algorithm differ");
    };
    for (int warmup = 0; warmup < 3; ++warmup) check_output(search(input, cutoff, threads));

    std::cout << "workload,threads,sample,seconds,atoms,edges,candidates,exact_resolutions,"
                 "cell_list_sources,images,target_nodes,cutoff,outside_first_shell\n"
              << std::setprecision(9);
    for (int sample = 0; sample < repeats; ++sample) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = search(input, cutoff, threads);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        check_output(result);
        const auto& d = result.diagnostics;
        std::cout << work.name << ',' << threads << ',' << sample << ',' << elapsed.count()
                  << ',' << count << ',' << result.edges.size() << ',' << d.candidates
                  << ',' << d.exact_resolutions << ',' << d.cell_list_sources << ',' << d.images
                  << ',' << d.target_nodes << ',' << cutoff << ',' << outside_shell << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("usage: native_cpu WORKLOAD THREADS REPEATS");
        const int threads = std::stoi(argv[2]);
        const int repeats = std::stoi(argv[3]);
        if (threads < 1 || repeats < 1) throw std::invalid_argument("use positive threads and repeats");
        benchmark(make_workload(argv[1]), threads, repeats);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
