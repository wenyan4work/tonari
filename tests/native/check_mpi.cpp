#include "rank_report.hpp"
#include <tonari/mpi.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <set>
#include <string_view>
#include <vector>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace {
using namespace tonari;
using namespace tonari::mpi;
using I = std::int64_t;
using Triple = std::array<I, 3>;
using Matrix = std::array<Triple, 3>;

void expect(bool condition, const char* issue) {
    if (condition)
        return;
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "world rank %d: %s\n", rank, issue);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

I dot(const Triple& a, const Triple& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), I{0});
}

Triple cross(const Triple& a, const Triple& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

struct Fixture {
    const char* label;
    Matrix cell;
    std::array<std::uint8_t, 3> pbc;
    std::vector<Triple> atoms;
    std::vector<I> ids;
    I radius;
};

// Scale the dyadic inputs by eight so reference classification is integer
// arithmetic. The inverse Gram columns give exact dual numerators over a
// common determinant. Their L1 norms bound every shift with no fixed shell.
std::vector<Edge> exact(const Fixture& f, bool half, bool self) {
    Matrix gram{};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            gram[a][b] =
                f.pbc[a] && f.pbc[b] ? dot(f.cell[a], f.cell[b]) : int(a == b && !f.pbc[a]);
    const Matrix cofactors{cross(gram[1], gram[2]), cross(gram[2], gram[0]),
                           cross(gram[0], gram[1])};
    const I determinant = dot(gram[0], cofactors[0]);
    expect(determinant > 0, "dependent active rows in exact reference");
    Matrix dual{};
    for (int a = 0; a < 3; ++a)
        if (f.pbc[a])
            for (int b = 0; b < 3; ++b)
                if (f.pbc[b])
                    for (int c = 0; c < 3; ++c)
                        dual[a][c] += cofactors[a][b] * f.cell[b][c];
    std::vector<Edge> edges;
    for (std::size_t i = 0; i < f.atoms.size(); ++i) {
        for (std::size_t j = 0; j < f.atoms.size(); ++j) {
            if (half && f.ids[i] > f.ids[j])
                continue;
            Triple difference{}, bound{};
            for (int a = 0; a < 3; ++a)
                difference[a] = f.atoms[j][a] - f.atoms[i][a];
            for (int a = 0; a < 3; ++a) {
                I l1 = 0;
                for (I value : dual[a])
                    l1 += std::abs(value);
                bound[a] = (std::abs(dot(dual[a], difference)) + f.radius * l1) / determinant;
            }
            for (I x = -bound[0]; x <= bound[0]; ++x) {
                for (I y = -bound[1]; y <= bound[1]; ++y) {
                    for (I z = -bound[2]; z <= bound[2]; ++z) {
                        const Triple shift{x, y, z};
                        if (i == j) {
                            if (shift == Triple{} && !self)
                                continue;
                            if (half && shift > Triple{})
                                continue;
                        }
                        auto displacement = difference;
                        for (int a = 0; a < 3; ++a)
                            for (int c = 0; c < 3; ++c)
                                displacement[c] += shift[a] * f.cell[a][c];
                        if (dot(displacement, displacement) < f.radius * f.radius)
                            edges.push_back({0,
                                             f.ids[i],
                                             f.ids[j],
                                             {std::int32_t(x), std::int32_t(y), std::int32_t(z)}});
                    }
                }
            }
        }
    }
    std::ranges::sort(edges);
    return edges;
}

template <Coordinate T> Geometry<T> geometry(const Fixture& input) {
    Geometry<T> result;
    for (int a = 0; a < 3; ++a)
        for (int c = 0; c < 3; ++c)
            result.cell[3 * a + c] = T(input.cell[a][c]) / 8;
    result.pbc = input.pbc;
    return result;
}

template <Coordinate T>
void verify_geometry_fields(const Fixture& f, const std::vector<Edge>& edges,
                            const std::vector<std::array<T, 3>>& vectors,
                            const std::vector<T>& distances) {
    expect(vectors.size() == edges.size() && distances.size() == edges.size(),
           "returned geometry has wrong size");
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto& edge = edges[e];
        const auto i = std::ranges::find(f.ids, edge.source) - f.ids.begin();
        const auto j = std::ranges::find(f.ids, edge.target) - f.ids.begin();
        expect(std::size_t(i) < f.ids.size() && std::size_t(j) < f.ids.size(),
               "edge references unknown global atom ID");
        Triple exact_d{};
        for (int c = 0; c < 3; ++c) {
            exact_d[c] = f.atoms[j][c] - f.atoms[i][c];
            for (int a = 0; a < 3; ++a)
                exact_d[c] += edge.shift[a] * f.cell[a][c];
            expect(vectors[e][c] == T(exact_d[c]) / 8, "MPI returned incorrect displacement");
        }
        const double distance = std::sqrt(double(dot(exact_d, exact_d))) / 8;
        expect(std::abs(distances[e] - distance) <=
                   2 * std::numeric_limits<T>::epsilon() * distance,
               "MPI returned incorrect distance");
    }
}

template <Coordinate T>
void verify(const Fixture& f, const NeighborList<T>& result, bool half, bool self) {
    const auto expected = exact(f, half, self);
    expect(result.edges == expected, "shard union differs from integer oracle");
    expect(std::adjacent_find(result.edges.begin(), result.edges.end()) == result.edges.end(),
           "duplicate complete edge key in gathered shard union");
    verify_geometry_fields(f, result.edges, result.vectors, result.distances);
}

std::vector<Edge> filter_for_sources(const std::vector<Edge>& all_edges,
                                     std::span<const I> input_ids) {
    std::set<I> owned(input_ids.begin(), input_ids.end());
    std::vector<Edge> expected_local;
    for (const auto& edge : all_edges)
        if (owned.contains(edge.source))
            expected_local.push_back(edge);
    return expected_local;
}

template <Coordinate T>
void verify_local(const Fixture& f, std::span<const I> input_ids, const Result<T>& result,
                  bool half, bool self) {
    const auto& edges = result.neighbors.edges;
    std::vector<I> sorted_input(input_ids.begin(), input_ids.end());
    std::ranges::sort(sorted_input);
    expect(result.source_ids == sorted_input, "source_ids must equal sorted input IDs on rank");
    expect(result.row_offsets.size() == sorted_input.size() + 1 &&
               result.row_offsets.back() == I(edges.size()) && result.row_offsets.front() == 0,
           "invalid CSR row_offsets");
    expect(result.source_local.size() == edges.size() &&
               result.source_input_slot.size() == edges.size(),
           "invalid local or input slot arrays");
    const auto& metrics = result.metrics;
    expect(metrics.max_rank_wall_seconds >= metrics.wall_seconds && metrics.wall_seconds >= 0,
           "invalid wall time");
    expect(metrics.input_atoms == I(input_ids.size()) && metrics.spatial_atoms >= 0 &&
               metrics.remote_target_images >= 0 &&
               metrics.remote_target_images <= metrics.target_images &&
               metrics.routed_edges_sent >= 0 && metrics.routed_edges_received >= 0,
           "invalid rank metrics");
    for (std::size_t row = 0; row < sorted_input.size(); ++row) {
        for (I e = result.row_offsets[row]; e < result.row_offsets[row + 1]; ++e) {
            const auto idx = static_cast<std::size_t>(e);
            expect(result.source_local[idx] == I(row) && edges[idx].source == sorted_input[row],
                   "incorrect source_local or CSR grouping");
            const auto slot = result.source_input_slot[idx];
            expect(slot >= 0 && std::size_t(slot) < input_ids.size() &&
                       input_ids[static_cast<std::size_t>(slot)] == edges[idx].source,
                   "incorrect source_input_slot");
        }
    }
    const auto expected_local = filter_for_sources(exact(f, half, self), input_ids);
    expect(edges == expected_local, "input-rank edges differ from expected per-rank slice");
    verify_geometry_fields(f, edges, result.neighbors.vectors, result.neighbors.distances);
}

template <Coordinate T> NeighborList<T> download_device_list(const DeviceNeighborList<T>& dev) {
    NeighborList<T> out;
    out.diagnostics = dev.diagnostics;
    const auto st = to_host(dev.structure);
    const auto src = to_host(dev.source);
    const auto dst = to_host(dev.target);
    const auto sh = to_host(dev.shifts);
    const auto vec = to_host(dev.vectors);
    const auto dist = to_host(dev.distances);
    expect(st.size() == dev.edge_count && src.size() == dev.edge_count &&
               dst.size() == dev.edge_count && sh.size() == 3 * dev.edge_count,
           "downloaded device neighbor list arrays have inconsistent sizes");
    out.edges.reserve(dev.edge_count);
    for (std::size_t i = 0; i < dev.edge_count; ++i)
        out.edges.push_back({st[i], src[i], dst[i], {sh[3 * i], sh[3 * i + 1], sh[3 * i + 2]}});
    if (!vec.empty()) {
        expect(vec.size() == 3 * dev.edge_count, "downloaded device vector size mismatch");
        out.vectors.reserve(dev.edge_count);
        for (std::size_t i = 0; i < dev.edge_count; ++i)
            out.vectors.push_back({vec[3 * i], vec[3 * i + 1], vec[3 * i + 2]});
    }
    if (!dist.empty()) {
        expect(dist.size() == dev.edge_count, "downloaded device distance size mismatch");
        out.distances = dist;
    }
    return out;
}

template <Coordinate T>
void verify_device_local(const Fixture& f, std::span<const I> input_ids,
                         const DeviceResult<T>& result, bool half, bool self, Ordering ordering) {
    expect(result.metrics.host_storage_bytes == 0,
           "GPU-resident MPI reported nonzero host storage");
    expect(result.metrics.input_atoms == I(input_ids.size()) &&
               result.metrics.max_rank_wall_seconds >= result.metrics.wall_seconds &&
               result.metrics.wall_seconds >= 0,
           "invalid GPU-resident rank metrics");
    const auto downloaded = download_device_list(result.neighbors);
    const auto slots = to_host(result.source_input_slot);
    expect(slots.size() == downloaded.edges.size(), "device source_input_slot size mismatch");
    for (std::size_t e = 0; e < downloaded.edges.size(); ++e) {
        const auto slot = slots[e];
        expect(slot >= 0 && std::size_t(slot) < input_ids.size() &&
                   input_ids[static_cast<std::size_t>(slot)] == downloaded.edges[e].source,
               "device source_input_slot does not match supplied source ID");
    }
    if (ordering == Ordering::lexicographic)
        expect(std::ranges::is_sorted(downloaded.edges), "device edges lost lexicographic order");
    else if (ordering == Ordering::source)
        expect(
            std::ranges::is_sorted(downloaded.edges, {},
                                   [](const Edge& e) { return std::pair{e.structure, e.source}; }),
            "device edges lost source grouping");

    auto sorted_edges = downloaded.edges;
    std::vector<std::size_t> perm(sorted_edges.size());
    std::iota(perm.begin(), perm.end(), std::size_t{0});
    std::ranges::sort(perm, {}, [&](std::size_t i) { return sorted_edges[i]; });
    std::vector<Edge> ordered_edges;
    std::vector<std::array<T, 3>> ordered_vecs;
    std::vector<T> ordered_dists;
    ordered_edges.reserve(perm.size());
    if (!downloaded.vectors.empty())
        ordered_vecs.reserve(perm.size());
    if (!downloaded.distances.empty())
        ordered_dists.reserve(perm.size());
    for (std::size_t i : perm) {
        ordered_edges.push_back(downloaded.edges[i]);
        if (!downloaded.vectors.empty())
            ordered_vecs.push_back(downloaded.vectors[i]);
        if (!downloaded.distances.empty())
            ordered_dists.push_back(downloaded.distances[i]);
    }
    const auto expected_local = filter_for_sources(exact(f, half, self), input_ids);
    expect(ordered_edges == expected_local,
           "GPU-resident input-rank edges differ from integer oracle");
    if (!ordered_vecs.empty() && !ordered_dists.empty())
        verify_geometry_fields(f, ordered_edges, ordered_vecs, ordered_dists);
}

template <Coordinate T>
void run_case(MPI_Comm comm, int rank, int ranks, Fixture f, Mode mode, Algorithm algorithm,
              bool half, bool include_self, CudaExecution execution, const char* backend,
              bool move = false) {
    SearchOptions options{.cutoff = double(f.radius) / 8,
                          .algorithm = algorithm,
                          .half_list = half,
                          .include_self = include_self,
                          .vectors = true,
                          .distances = true,
                          .ordering = Ordering::lexicographic};
    auto plan = make_plan(comm, geometry<T>(f), options, execution, mode);
    std::vector<T> positions;
    std::vector<I> ids;
    for (std::size_t i = 0; i < f.atoms.size(); ++i) {
        if ((i + 1) % ranks != std::size_t(rank))
            continue;
        ids.push_back(f.ids[i]);
        for (I value : f.atoms[i])
            positions.push_back(T(value) / 8);
    }
    const int root = ranks - 1;
    const auto run = [&] {
        auto result = plan.search(positions, ids);
        verify_local(f, ids, result, half, include_self);
        auto gathered = plan.gather(result, root);
        if (rank == root) {
            verify(f, gathered, half, include_self);
        } else {
            expect(gathered.edges.empty(), "nonroot returned gathered edges");
        }
        const auto& diagnostics = result.neighbors.diagnostics;
        const auto images_outside_shell =
            std::ranges::count_if(result.neighbors.edges, [](const Edge& edge) {
                return std::ranges::any_of(edge.shift, [](auto s) { return s < -1 || s > 1; });
            });
        std::array<std::uint64_t, 8> local{
            result.neighbors.edges.size(),
            std::uint64_t(images_outside_shell),
            diagnostics.brute_force_sources,
            diagnostics.cell_list_sources,
            diagnostics.candidates,
            diagnostics.exact_resolutions,
            std::uint64_t(result.metrics.routed_edges_sent),
            std::uint64_t(result.metrics.routed_edges_received),
        },
            total{};
        MPI_Allreduce(local.data(), total.data(), int(total.size()), MPI_UINT64_T, MPI_SUM, comm);
        expect(total[6] == total[7], "global routed edges sent != received");
        const auto algorithm_index = algorithm == Algorithm::cell_list ? 3 : 2;
        expect(total[algorithm_index] == f.atoms.size() && !total[5 - algorithm_index],
               "requested MPI backend did not run the forced algorithm");
        if (std::string_view(f.label) == "PIMG-007-equality" && !half)
            expect(total[5] > 0, "exact refinement did not adjudicate periodic cutoff equality");
        if (rank == root)
            std::printf(
                "case=%s backend=%s "
                "ranks=%d mode=%s algorithm=%s dtype=%s cutoff=%g mask=%d%d%d half=%d self=%d "
                "edges=%llu outside_shell=%llu routed=%llu candidates=%llu refined=%llu "
                "max_seconds=%.9g\n",
                f.label, backend, ranks, mode == Mode::spatial ? "spatial" : "replicated",
                algorithm == Algorithm::cell_list ? "cell_list" : "brute_force",
                std::same_as<T, float> ? "float32" : "float64", options.cutoff, f.pbc[0], f.pbc[1],
                f.pbc[2], half, include_self, static_cast<unsigned long long>(total[0]),
                static_cast<unsigned long long>(total[1]),
                static_cast<unsigned long long>(total[6]),
                static_cast<unsigned long long>(total[4]),
                static_cast<unsigned long long>(total[5]), result.metrics.max_rank_wall_seconds);
        if (std::string_view(f.label) == "PIMG-006" && std::same_as<T, float> &&
            f.atoms.front()[0] == 0 && mode == Mode::spatial && algorithm == Algorithm::cell_list) {
            const auto& m = result.metrics;
            qualification::RankRecord record{};
            const int length = std::snprintf(
                record.data(), record.size(),
                "rank=%d ranks=%d case=PIMG-006 backend=%s dtype=float32 "
                "mode=spatial algorithm=cell_list input_atoms=%lld spatial_atoms=%lld "
                "target_images=%lld remote_images=%lld halo_sent_bytes=%lld "
                "halo_received_bytes=%lld routed_sent=%lld routed_received=%lld "
                "host_storage_bytes=%lld transport_bytes=%lld device_source_bytes=%llu "
                "device_peak_bytes=%llu candidates=%llu refined=%llu seconds=%.9g "
                "max_rank_seconds=%.9g\n",
                rank, ranks, backend, static_cast<long long>(m.input_atoms),
                static_cast<long long>(m.spatial_atoms), static_cast<long long>(m.target_images),
                static_cast<long long>(m.remote_target_images),
                static_cast<long long>(m.halo_bytes_sent),
                static_cast<long long>(m.halo_bytes_received),
                static_cast<long long>(m.routed_edges_sent),
                static_cast<long long>(m.routed_edges_received),
                static_cast<long long>(m.host_storage_bytes),
                static_cast<long long>(m.transport_bytes),
                static_cast<unsigned long long>(diagnostics.device_source_bytes),
                static_cast<unsigned long long>(diagnostics.device_storage_bytes),
                static_cast<unsigned long long>(diagnostics.candidates),
                static_cast<unsigned long long>(diagnostics.exact_resolutions), m.wall_seconds,
                m.max_rank_wall_seconds);
            qualification::print_records(comm, root, record, length);
        }
        if (std::string_view(f.label) == "PIMG-006" && f.atoms.front()[0] == 0 && ranks > 1 &&
            mode == Mode::spatial) {
            int local_flag = result.metrics.remote_target_images > I(f.atoms.size()), global = 0;
            MPI_Allreduce(&local_flag, &global, 1, MPI_INT, MPI_MAX, comm);
            expect(global, "distinct periodic images for one peer were not exercised");
        }
        return result;
    };
    auto first_result = run();
    if (move) {
        // Update caller-supplied coordinates in place across epochs while
        // preserving each rank's input ownership.
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto index = std::ranges::find(f.ids, ids[i]) - f.ids.begin();
            const auto updated = I{8} - f.atoms[index][0];
            positions[3 * i] = T(updated) / 8;
        }
        for (auto& atom : f.atoms)
            atom[0] = 8 - atom[0];
        auto second_result = run();
        expect(second_result.epoch == first_result.epoch + 1, "epoch did not advance");
        bool rejected = false;
        try {
            plan.gather(first_result, root);
        } catch (const InputError&) {
            rejected = true;
        }
        expect(rejected, "stale epoch accepted by gather");
    }
}

template <Coordinate T>
void verify_input_ownership_and_fast_path(MPI_Comm comm, int rank, int ranks,
                                          CudaExecution execution) {
    // Explicit cross-rank ownership test (AGENTS.md contract: e.g. points
    // 1,2,3 on rank 0 and 4,5,6 on rank 1 with arbitrary unsorted order).
    const Fixture cross_fixture{"ownership-cross-rank",
                                Matrix{{{32, 0, 0}, {0, 32, 0}, {0, 0, 32}}},
                                {1, 1, 1},
                                {{0, 0, 0}, {2, 0, 0}, {4, 0, 0}, {6, 0, 0}, {8, 0, 0}, {10, 0, 0}},
                                {3, 1, 5, 2, 6, 4},
                                5};
    std::vector<T> positions;
    std::vector<I> ids;
    for (std::size_t i = 0; i < cross_fixture.atoms.size(); ++i) {
        if (i % ranks != std::size_t(rank))
            continue;
        ids.push_back(cross_fixture.ids[i]);
        for (I value : cross_fixture.atoms[i])
            positions.push_back(T(value) / 8);
    }
    for (bool half : {false, true}) {
        for (auto ordering : {Ordering::unspecified, Ordering::source, Ordering::lexicographic}) {
            SearchOptions opts{.cutoff = double(cross_fixture.radius) / 8,
                               .algorithm = Algorithm::automatic,
                               .half_list = half,
                               .include_self = false,
                               .vectors = true,
                               .distances = true,
                               .ordering = ordering};
            auto res = tonari::mpi::neighbor_list<T>(
                comm, positions, ids, geometry<T>(cross_fixture), opts, execution, Mode::spatial);
            // Verify CSR, input slots, and exact per-rank edge set directly.
            std::vector<I> sorted_in(ids.begin(), ids.end());
            std::ranges::sort(sorted_in);
            expect(res.source_ids == sorted_in, "convenience neighbor_list source_ids mismatch");
            expect(res.row_offsets.size() == sorted_in.size() + 1 &&
                       res.row_offsets.back() == I(res.neighbors.edges.size()),
                   "convenience neighbor_list CSR mismatch");
            auto sorted_edges = res.neighbors.edges;
            std::ranges::sort(sorted_edges);
            const auto expected_local = filter_for_sources(exact(cross_fixture, half, false), ids);
            expect(sorted_edges == expected_local,
                   "convenience neighbor_list violated input-rank ownership");
            for (std::size_t e = 0; e < res.neighbors.edges.size(); ++e) {
                const auto slot = res.source_input_slot[e];
                expect(ids[static_cast<std::size_t>(slot)] == res.neighbors.edges[e].source,
                       "convenience neighbor_list source_input_slot mismatch");
            }
        }
    }

    // Zero-remote-edges fast path test: spatially disjoint pairs already located
    // on their matching spatial ranks -> routed_edges_sent/received must be 0.
    std::vector<T> local_pos{T(4 * rank), 0, 0, T(4 * rank) + T(0.25), 0, 0};
    std::vector<I> local_ids{2 * rank + 1, 2 * rank}; // intentionally unsorted
    SearchOptions fast_opts{.cutoff = 0.5,
                            .algorithm = Algorithm::cell_list,
                            .half_list = false,
                            .vectors = true,
                            .distances = true,
                            .ordering = Ordering::lexicographic};
    auto fast_res = tonari::mpi::neighbor_list<T>(comm, local_pos, local_ids, Geometry<T>{},
                                                  fast_opts, execution, Mode::spatial);
    expect(fast_res.metrics.routed_edges_sent == 0 && fast_res.metrics.routed_edges_received == 0 &&
               fast_res.metrics.remote_target_images == 0 && fast_res.neighbors.edges.size() == 2,
           "spatially local input did not take zero-remote-edges fast path");
    expect(fast_res.neighbors.edges[0].source == 2 * rank && fast_res.source_input_slot[0] == 1 &&
               fast_res.neighbors.edges[1].source == 2 * rank + 1 &&
               fast_res.source_input_slot[1] == 0,
           "zero-remote-edges fast path lost source_input_slot mapping");
}

template <Coordinate T> void batches(MPI_Comm comm, int rank, int ranks, CudaExecution execution) {
    const std::vector<T> pos{0, 0, 0, T(0.75), 0, 0, 3, 4, 5};
    const std::vector<I> offsets{0, 2, 2, 3};
    const std::vector<I> ids{21, 7, 5};
    std::array<T, 27> cells{};
    for (int i = 0; i < 3; ++i)
        cells[9 * i] = 1;
    const std::vector<std::uint8_t> pbc{1, 0, 0, 1, 1, 1, 1, 0, 0};
    SearchOptions options{.cutoff = 2.5,
                          .algorithm = Algorithm::cell_list,
                          .vectors = true,
                          .distances = true,
                          .ordering = Ordering::lexicographic};
    const int root = ranks - 1;
    const BatchView<T> full{pos, offsets, cells, pbc};
    auto batch = distribute_batch<T>(comm, root, rank == root ? full : BatchView<T>{},
                                     rank == root ? std::span<const I>(ids) : std::span<const I>{},
                                     options, execution);
    expect(std::ranges::is_sorted(batch.neighbors.edges),
           "whole-batch shard lost lexicographic order after identity remapping");
    for (std::size_t e = 0; e < batch.neighbors.edges.size(); ++e) {
        const auto& edge = batch.neighbors.edges[e];
        const auto length = pos[3 * edge.target] - pos[3 * edge.source] + edge.shift[0];
        expect(batch.neighbors.vectors[e] == std::array<T, 3>{length, 0, 0} &&
                   batch.neighbors.distances[e] == std::abs(length),
               "whole-batch geometry order differs from its edge order");
    }
    auto merged = gather_batch(comm, batch, root);
    if (rank == root) {
        std::vector<Edge> expected;
        const Matrix wire{{{8, 0, 0}, {}, {}}};
        auto append = [&](const Fixture& fixture, I structure) {
            for (auto edge : exact(fixture, false, false)) {
                edge.structure = structure;
                expected.push_back(edge);
            }
        };
        append({"batch", wire, {1, 0, 0}, {{0, 0, 0}, {6, 0, 0}}, {0, 1}, 20}, 21);
        append({"batch", wire, {1, 0, 0}, {{24, 32, 40}}, {2}, 20}, 5);
        std::ranges::sort(expected);
        expect(merged.edges == expected, "whole batch lost original structure or atom identities");
        expect(merged.vectors.size() == expected.size() &&
                   merged.distances.size() == expected.size(),
               "whole batch omitted requested geometry");
    }
    bool rejected = false;
    try {
        gather_batch(comm, batch, root, 1);
    } catch (const SearchError&) {
        rejected = true;
    }
    expect(rejected, "gather did not honor its memory budget");
}

template <Coordinate T>
void batches_device(MPI_Comm comm, int rank, int ranks, CudaExecution execution) {
    const std::vector<T> pos{0, 0, 0, T(0.75), 0, 0, 3, 4, 5};
    const std::vector<I> offsets{0, 2, 2, 3};
    const std::vector<I> ids{21, 7, 5};
    std::array<T, 27> cells{};
    for (int i = 0; i < 3; ++i)
        cells[9 * i] = 1;
    const std::vector<std::uint8_t> pbc{1, 0, 0, 1, 1, 1, 1, 0, 0};
    SearchOptions options{.cutoff = 2.5,
                          .algorithm = Algorithm::cell_list,
                          .vectors = true,
                          .distances = true,
                          .ordering = Ordering::lexicographic};
    const int root = ranks - 1;
    DeviceArray<T> d_pos;
    if (rank == root)
        d_pos = to_device<T>(pos, execution.device, execution.stream);
    const BatchView<T> full{std::span<const T>(d_pos.data(), d_pos.size()), offsets, cells, pbc};
    auto batch = distribute_batch_device<T>(
        comm, root, rank == root ? full : BatchView<T>{},
        rank == root ? std::span<const I>(ids) : std::span<const I>{}, options, execution);
    const auto local_host = download_device_list(batch.neighbors);
    expect(std::ranges::is_sorted(local_host.edges),
           "GPU-resident whole-batch shard lost lexicographic order");
    for (std::size_t e = 0; e < local_host.edges.size(); ++e) {
        const auto& edge = local_host.edges[e];
        const auto length = pos[3 * edge.target] - pos[3 * edge.source] + edge.shift[0];
        expect(local_host.vectors[e] == std::array<T, 3>{length, 0, 0} &&
                   local_host.distances[e] == std::abs(length),
               "GPU-resident whole-batch geometry order differs from edge order");
    }
    auto merged_dev = gather_batch_device(comm, batch, root);
    const auto merged = download_device_list(merged_dev);
    if (rank == root) {
        std::vector<Edge> expected;
        const Matrix wire{{{8, 0, 0}, {}, {}}};
        auto append = [&](const Fixture& fixture, I structure) {
            for (auto edge : exact(fixture, false, false)) {
                edge.structure = structure;
                expected.push_back(edge);
            }
        };
        append({"batch", wire, {1, 0, 0}, {{0, 0, 0}, {6, 0, 0}}, {0, 1}, 20}, 21);
        append({"batch", wire, {1, 0, 0}, {{24, 32, 40}}, {2}, 20}, 5);
        std::ranges::sort(expected);
        expect(merged.edges == expected,
               "GPU-resident whole batch lost original structure or atom identities");
        expect(merged.vectors.size() == expected.size() &&
                   merged.distances.size() == expected.size(),
               "GPU-resident whole batch omitted requested geometry");
    } else {
        expect(merged.edges.empty(), "nonroot returned GPU-resident gathered batch edges");
    }
    bool rejected = false;
    try {
        gather_batch_device(comm, batch, root, 1);
    } catch (const SearchError&) {
        rejected = true;
    }
    expect(rejected, "gather_batch_device did not honor its memory budget");
}

template <Coordinate T>
void run_device_case(MPI_Comm comm, int rank, int ranks, const Fixture& f, Mode mode,
                     Algorithm algorithm, bool half, bool include_self, Ordering ordering,
                     CudaExecution execution) {
    SearchOptions options{.cutoff = double(f.radius) / 8,
                          .algorithm = algorithm,
                          .half_list = half,
                          .include_self = include_self,
                          .vectors = true,
                          .distances = true,
                          .ordering = ordering};
    auto plan = make_plan(comm, geometry<T>(f), options, execution, mode);
    std::vector<T> positions;
    std::vector<I> ids;
    for (std::size_t i = 0; i < f.atoms.size(); ++i) {
        if ((i + 1) % ranks != std::size_t(rank))
            continue;
        ids.push_back(f.ids[i]);
        for (I value : f.atoms[i])
            positions.push_back(T(value) / 8);
    }
    auto d_pos = to_device<T>(positions, execution.device, execution.stream);
    auto d_ids = to_device<I>(ids, execution.device, execution.stream);
    auto dev_res = plan.search_device(std::span<const T>(d_pos.data(), d_pos.size()),
                                      std::span<const I>(d_ids.data(), d_ids.size()));
    verify_device_local(f, ids, dev_res, half, include_self, ordering);
    const int root = ranks - 1;
    auto gathered_dev = plan.gather_device(dev_res, root);
    const auto gathered = download_device_list(gathered_dev);
    if (rank == root)
        verify(f, gathered, half, include_self);
    else
        expect(gathered.edges.empty(), "nonroot returned GPU-resident gathered edges");
}

void verify_device_suite(MPI_Comm comm, int rank, int ranks, CudaExecution execution,
                         const std::vector<Fixture>& fixtures) {
    // 1. Always exercise single-rank GPU-resident MPI on MPI_COMM_SELF (works
    // on every MPI stack via pure D2D cudaMemcpyAsync).
    {
        for (auto mode : {Mode::spatial, Mode::replicated}) {
            for (const auto& f : fixtures) {
                run_device_case<float>(MPI_COMM_SELF, 0, 1, f, mode, Algorithm::cell_list, false,
                                       false, Ordering::lexicographic, execution);
                run_device_case<double>(MPI_COMM_SELF, 0, 1, f, mode, Algorithm::brute_force, true,
                                        true, Ordering::source, execution);
            }
        }
        batches_device<float>(MPI_COMM_SELF, 0, 1, execution);
        batches_device<double>(MPI_COMM_SELF, 0, 1, execution);

        // Single-rank convenience neighbor_list_device + error handling.
        const std::array<double, 6> dup_pos{0, 0, 0, 0.1, 0, 0};
        const std::array<I, 2> dup_ids{7, 7};
        auto d_pos = to_device<double>(dup_pos, execution.device, execution.stream);
        auto d_ids = to_device<I>(dup_ids, execution.device, execution.stream);
        bool dup_rejected = false;
        try {
            tonari::mpi::neighbor_list_device<double>(
                MPI_COMM_SELF, std::span<const double>(d_pos.data(), d_pos.size()),
                std::span<const I>(d_ids.data(), d_ids.size()), Geometry<double>{}, {.cutoff = 1.0},
                execution);
        } catch (const InputError&) {
            dup_rejected = true;
        }
        expect(dup_rejected, "GPU-resident MPI accepted duplicate device IDs");
    }

    // 2. Exercise multi-rank GPU-resident MPI on `comm`. On non-CUDA-aware MPI
    // stacks with ranks > 1, assert clean collective MpiError instead of crash.
    bool cuda_aware = true;
    try {
        const auto& probe = fixtures.front();
        run_device_case<double>(comm, rank, ranks, probe, Mode::spatial, Algorithm::automatic, true,
                                false, Ordering::lexicographic, execution);
    } catch (const MpiError&) {
        expect(ranks > 1, "ranks == 1 GPU-resident MPI must not throw MpiError");
        cuda_aware = false;
        if (rank == 0)
            std::printf("note: multi-rank GPU-resident MPI skipped (non-CUDA-aware MPI runtime)\n");
    }
    if (!cuda_aware)
        return;

    for (auto mode : {Mode::spatial, Mode::replicated}) {
        for (const auto& f : fixtures) {
            run_device_case<float>(comm, rank, ranks, f, mode, Algorithm::cell_list, false, false,
                                   Ordering::lexicographic, execution);
            run_device_case<double>(comm, rank, ranks, f, mode, Algorithm::brute_force, true, true,
                                    Ordering::source, execution);
        }
    }
    // Verify Ordering::unspecified and zero-remote fast path in GPU-resident mode.
    {
        const std::vector<double> pos{4.0 * rank, 0.0, 0.0, 4.0 * rank + 0.25, 0.0, 0.0};
        const std::vector<I> ids{2 * rank + 1, 2 * rank};
        auto d_pos = to_device<double>(pos, execution.device, execution.stream);
        auto d_ids = to_device<I>(ids, execution.device, execution.stream);
        auto res = tonari::mpi::neighbor_list_device<double>(
            comm, std::span<const double>(d_pos.data(), d_pos.size()),
            std::span<const I>(d_ids.data(), d_ids.size()), Geometry<double>{},
            {.cutoff = 0.5, .vectors = true, .distances = true, .ordering = Ordering::unspecified},
            execution, Mode::spatial);
        expect(res.metrics.routed_edges_sent == 0 && res.metrics.routed_edges_received == 0 &&
                   res.metrics.host_storage_bytes == 0 && res.neighbors.edge_count == 2,
               "GPU-resident spatially local fast path failed");
    }
    batches_device<float>(comm, rank, ranks, execution);
    batches_device<double>(comm, rank, ranks, execution);

    // Multi-rank GPU-resident empty communicator + stale epoch + budget error checks.
    {
        const Geometry<double> valid_empty{.cell = {1, 0, 0, 0, 1, 0, 0, 0, 1}, .pbc = {1, 1, 1}};
        auto plan = make_plan(comm, valid_empty, {.cutoff = 1.0}, execution);
        auto empty_res = plan.search_device({}, {});
        expect(empty_res.neighbors.edge_count == 0, "empty device search emitted edges");
        auto empty_gathered = plan.gather_device(empty_res, 0);
        expect(empty_gathered.edge_count == 0, "empty device gather emitted edges");
    }
}

void invalid_calls(MPI_Comm comm, int rank, int ranks, CudaExecution execution) {
    const Geometry<double> geo{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {1, 1, 1}};
    {
        SearchOptions options{.cutoff = 1.5};
        if (ranks > 1) {
            bool rejected = false;
            try {
                options.cutoff += rank;
                make_plan(comm, geo, options, execution);
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected, "collective geometry/cutoff mismatch was accepted");
            options.cutoff = 1.5;
        }
        auto plan = make_plan(comm, geo, options, execution);
        const std::array<double, 6> pos{};
        const std::array<I, 2> ids{10, 10};
        bool rejected = false;
        try {
            plan.search(rank == 0 ? std::span<const double>(pos) : std::span<const double>{},
                        rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        } catch (const InputError&) {
            rejected = true;
        }
        expect(rejected, "duplicate global IDs accepted");
        {
            const std::array<double, 3> single_pos{0, 0, 0};
            const std::array<I, 1> neg_id{-1};
            rejected = false;
            try {
                plan.search(rank == 0 ? std::span<const double>(single_pos)
                                      : std::span<const double>{},
                            rank == 0 ? std::span<const I>(neg_id) : std::span<const I>{});
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected, "negative global ID accepted");
        }
        if (ranks > 1) {
            rejected = false;
            try {
                plan.search(std::span<const double>(pos).first(3),
                            std::span<const I>(ids).first(1));
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected, "duplicate global IDs across ranks accepted");
            auto previous = plan.search({}, {});
            const auto epoch = previous.epoch;
            rejected = false;
            try {
                if (rank == 0)
                    plan.search({}, {});
                else
                    plan.gather(previous, 0);
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected, "divergent plan methods did not fail collectively");
            auto recovery = plan.search({}, {});
            expect(recovery.epoch == epoch + 1 && plan.gather(recovery, 0).edges.empty(),
                   "collective retry after divergence failed");
        }
    }
    for (const auto budget :
         {SearchBudget{.images = 1}, SearchBudget{.nodes = 1}, SearchBudget{.edges = 1}}) {
        SearchOptions options{.cutoff = 2.5, .budget = budget};
        auto plan = make_plan(comm, geo, options, execution);
        const std::array<double, 3> pos{};
        const std::array<I, 1> ids{10};
        auto baseline = plan.search({}, {});
        const auto epoch = baseline.epoch;
        bool rejected = false;
        try {
            plan.search(rank == 0 ? std::span<const double>(pos) : std::span<const double>{},
                        rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        } catch (const SearchError& e) {
            rejected = std::string_view(e.what()).find("limit") != std::string_view::npos;
        }
        expect(rejected, "MPI budget failure did not report a checked limit");
        // Verify epoch did not advance after failed search.
        auto gathered = plan.gather(baseline, 0);
        expect(baseline.epoch == epoch && gathered.edges.empty(),
               "failed search corrupted plan epoch");
    }
    // Singular active periodic cells are rejected at plan creation even if all ranks are empty.
    const Geometry<double> singular_empty{.pbc = {1, 1, 1}};
    const SearchOptions options{.cutoff = 1};
    {
        bool singular_rejected = false;
        try {
            (void)make_plan(comm, singular_empty, options, execution);
        } catch (const InputError&) {
            singular_rejected = true;
        }
        expect(singular_rejected, "singular active cell accepted by MPI plan");
    }
    // A wholly empty communicator with a valid cell returns a valid empty CSR.
    const Geometry<double> valid_empty{.cell = {1, 0, 0, 0, 1, 0, 0, 0, 1}, .pbc = {1, 1, 1}};
    auto plan = make_plan(comm, valid_empty, options, execution);
    auto other = make_plan(comm, valid_empty, options, execution);
    auto result = plan.search({}, {});
    auto other_result = other.search({}, {});
    expect(result.source_ids.empty() && result.row_offsets == std::vector<I>{0} &&
               result.neighbors.edges.empty(),
           "empty communicator did not return valid empty CSR");
    expect(result.epoch == other_result.epoch, "expected the two plans to share an epoch number");
    // Host Plan::search must reject device-memory spans instead of dereferencing them.
    {
        const std::array<double, 3> host_pt{0, 0, 0};
        const std::array<I, 1> host_id{rank};
        auto dev_pt = tonari::to_device<double>(host_pt, execution.device, execution.stream);
        auto dev_id = tonari::to_device<I>(host_id, execution.device, execution.stream);
        bool dev_rejected = false;
        try {
            (void)plan.search({dev_pt.data(), dev_pt.size()}, {dev_id.data(), dev_id.size()});
        } catch (const InputError&) {
            dev_rejected = true;
        }
        expect(dev_rejected, "host MPI Plan::search accepted device-memory spans");
    }
    bool rejected = false;
    try {
        other.gather(result, 0);
    } catch (const InputError&) {
        rejected = true;
    }
    expect(rejected, "foreign MPI result accepted by a plan with the same epoch");
}

#if defined(__SSE__)
void denormals_with_caller_ftz(MPI_Comm comm, int rank, CudaExecution execution) {
    constexpr unsigned flush_to_zero = 1u << 15, denormals_are_zero = 1u << 6;
    const unsigned saved = _mm_getcsr();
    const unsigned requested = saved | flush_to_zero | denormals_are_zero;
    _mm_setcsr(requested);
    const auto geo = Geometry<float>{};
    const SearchOptions options{.cutoff = 0x1p-150, .algorithm = Algorithm::brute_force};
    for (auto mode : {Mode::replicated, Mode::spatial}) {
        auto plan = make_plan(comm, geo, options, execution, mode);
        const std::array<float, 6> pos{0, 0, 0, std::numeric_limits<float>::denorm_min(), 0, 0};
        const std::array<I, 2> ids{5, 9};
        auto result =
            plan.search(rank == 0 ? std::span<const float>(pos) : std::span<const float>{},
                        rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        expect(result.neighbors.edges.empty(), "caller FTZ created a false MPI edge");
        expect((_mm_getcsr() & (flush_to_zero | denormals_are_zero)) ==
                   (requested & (flush_to_zero | denormals_are_zero)),
               "MPI search did not restore caller FTZ/DAZ mode");
    }
    // Also verify GPU-resident single-rank path under caller FTZ/DAZ.
    {
        const std::array<float, 6> pos{0, 0, 0, std::numeric_limits<float>::denorm_min(), 0, 0};
        const std::array<I, 2> ids{5, 9};
        auto d_pos = to_device<float>(pos, execution.device, execution.stream);
        auto d_ids = to_device<I>(ids, execution.device, execution.stream);
        auto dev_res = tonari::mpi::neighbor_list_device<float>(
            MPI_COMM_SELF, std::span<const float>(d_pos.data(), d_pos.size()),
            std::span<const I>(d_ids.data(), d_ids.size()), geo, options, execution, Mode::spatial);
        expect(dev_res.neighbors.edge_count == 0,
               "caller FTZ created a false GPU-resident MPI edge");
        expect((_mm_getcsr() & (flush_to_zero | denormals_are_zero)) ==
                   (requested & (flush_to_zero | denormals_are_zero)),
               "GPU-resident MPI search did not restore caller FTZ/DAZ mode");
    }
    _mm_setcsr(saved);
}
#endif

void verify_collectives(MPI_Comm comm, int rank, int ranks, CudaExecution execution,
                        const char* backend) {
    const Matrix unit{{{8, 0, 0}, {0, 8, 0}, {0, 0, 8}}};
    const Matrix orthogonal{{{8, 0, 0}, {0, 16, 0}, {0, 0, 32}}};
    const Matrix skew{{{32, 0, 0}, {224, 2, 0}, {0, 0, 32}}};
    const Matrix tilted{{{8, 4, 2}, {}, {}}};
    std::vector<Fixture> fixtures{
        {"PIMG-001", unit, {1, 1, 1}, {{0, 0, 0}}, {900}, 20},
        {"PIMG-003", orthogonal, {1, 1, 1}, {{0, 0, 0}}, {900}, 42},
        {"PIMG-004", unit, {0, 1, 0}, {{0, 0, 0}}, {900}, 260},
        {"PIMG-005", skew, {1, 1, 1}, {{0, 0, 0}}, {900}, 3},
        {"PIMG-006", unit, {1, 1, 1}, {{0, 0, 0}, {6, 0, 0}}, {91, 18}, 20},
        {"PIMG-006-unwrapped", unit, {1, 1, 1}, {{104, -40, 0}, {-130, 56, 0}}, {91, 18}, 20},
        {"tilted-wire", tilted, {1, 0, 0}, {{0, 0, 0}, {6, 1, 3}}, {94, 179}, 15},
        {"nonperiodic", {}, {0, 0, 0}, {{0, 0, 0}, {6, 0, 0}, {24, 0, 0}}, {56, 18, 91}, 16},
    };
    const std::vector<Fixture> device_fixtures = fixtures;
    for (int mask = 0; mask < 8; ++mask)
        fixtures.push_back(
            {"PIMG-002",
             unit,
             {std::uint8_t(mask & 1), std::uint8_t((mask >> 1) & 1), std::uint8_t((mask >> 2) & 1)},
             {{0, 0, 0}},
             {900},
             20});
    for (I radius : {4, 8, 12, 16, 20, 28})
        fixtures.push_back({radius == 8 || radius == 16 ? "PIMG-007-equality" : "PIMG-007",
                            unit,
                            {1, 1, 1},
                            {{0, 0, 0}},
                            {900},
                            radius});
    for (auto mode : {Mode::replicated, Mode::spatial}) {
        for (auto algorithm : {Algorithm::brute_force, Algorithm::cell_list}) {
            for (const auto& test : fixtures) {
                const bool move =
                    std::string_view(test.label) == "PIMG-006" && mode == Mode::spatial;
                run_case<float>(comm, rank, ranks, test, mode, algorithm, false, false, execution,
                                backend, move);
                run_case<double>(comm, rank, ranks, test, mode, algorithm, true, true, execution,
                                 backend);
            }
        }
    }
    verify_input_ownership_and_fast_path<float>(comm, rank, ranks, execution);
    verify_input_ownership_and_fast_path<double>(comm, rank, ranks, execution);
    batches<float>(comm, rank, ranks, execution);
    batches<double>(comm, rank, ranks, execution);
    verify_device_suite(comm, rank, ranks, execution, device_fixtures);
    invalid_calls(comm, rank, ranks, execution);
#if defined(__SSE__)
    denormals_with_caller_ftz(comm, rank, execution);
#endif
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int world_rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, 0, ranks - world_rank - 1, &comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    try {
        MPI_Comm same_node;
        MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &same_node);
        int local_rank = 0, local_count = 0, devices = 0;
        MPI_Comm_rank(same_node, &local_rank);
        MPI_Comm_size(same_node, &local_count);
        bool require_distinct_gpus = false, require_multiple_nodes = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--cuda")
                continue;
            else if (option == "--require-distinct-gpus")
                require_distinct_gpus = true;
            else if (option == "--require-multiple-nodes")
                require_multiple_nodes = true;
            else
                expect(false, "unknown CUDA MPI qualification option");
        }
        const int node_leader = local_rank == 0;
        int nodes = 0;
        MPI_Allreduce(&node_leader, &nodes, 1, MPI_INT, MPI_SUM, comm);
        expect(!require_multiple_nodes || nodes > 1, "multi-node run requires two or more nodes");
        if (rank == 0)
            std::printf("CUDA MPI nodes=%d ranks=%d\n", nodes, ranks);
        expect(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0,
               "CUDA device availability");
        const int device = local_rank % devices;
        if (require_distinct_gpus) {
            cudaDeviceProp properties{};
            expect(cudaGetDeviceProperties(&properties, device) == cudaSuccess, "CUDA device UUID");
            std::vector<cudaUUID_t> uuids(local_count);
            const int width = sizeof(properties.uuid.bytes);
            MPI_Allgather(properties.uuid.bytes, width, MPI_BYTE, uuids.data(), width, MPI_BYTE,
                          same_node);
            for (int peer = 0; peer < local_rank; ++peer)
                expect(!std::ranges::equal(properties.uuid.bytes, uuids[peer].bytes),
                       "one physical GPU per local rank is required for this qualification");
        }
        MPI_Comm_free(&same_node);
        expect(cudaSetDevice(device) == cudaSuccess, "CUDA device selection");
        cudaStream_t stream;
        expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
               "CUDA caller stream creation");
        verify_collectives(comm, rank, ranks, CudaExecution{device, stream}, "cuda-mpi");
        expect(cudaStreamDestroy(stream) == cudaSuccess, "CUDA caller stream destruction");
    } catch (const std::exception& e) {
        expect(false, e.what());
    }
    MPI_Comm_free(&comm);
    MPI_Finalize();
}
