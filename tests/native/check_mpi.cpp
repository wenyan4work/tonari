#include "rank_report.hpp"
#include <tonari/mpi.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <set>
#include <string_view>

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
void verify(const Fixture& f, const NeighborList<T>& result, bool half, bool self) {
    const auto expected = exact(f, half, self);
    expect(result.edges == expected, "shard union differs from integer oracle");
    expect(std::adjacent_find(result.edges.begin(), result.edges.end()) == result.edges.end(),
           "duplicate complete edge key in gathered shard union");
    expect(result.vectors.size() == expected.size() && result.distances.size() == expected.size(),
           "gathered geometry has wrong size");
    for (std::size_t e = 0; e < result.edges.size(); ++e) {
        const auto& edge = result.edges[e];
        const auto i = std::ranges::find(f.ids, edge.source) - f.ids.begin();
        const auto j = std::ranges::find(f.ids, edge.target) - f.ids.begin();
        Triple exact_d{};
        for (int c = 0; c < 3; ++c) {
            exact_d[c] = f.atoms[j][c] - f.atoms[i][c];
            for (int a = 0; a < 3; ++a)
                exact_d[c] += edge.shift[a] * f.cell[a][c];
            expect(result.vectors[e][c] == T(exact_d[c]) / 8,
                   "MPI returned incorrect displacement");
        }
        const double distance = std::sqrt(double(dot(exact_d, exact_d))) / 8;
        expect(std::abs(result.distances[e] - distance) <=
                   2 * std::numeric_limits<T>::epsilon() * distance,
               "MPI returned incorrect distance");
    }
}

template <Coordinate T> void verify_local(const OwnedAtoms<T>& owned, const Result<T>& result) {
    const auto& edges = result.neighbors.edges;
    expect(std::ranges::equal(owned.ids(), result.owned_ids), "owned ID metadata mismatch");
    expect(result.row_offsets.size() == owned.ids().size() + 1 &&
               result.row_offsets.back() == I(edges.size()) && result.row_offsets.front() == 0,
           "invalid CSR offsets");
    expect(result.source_local.size() == edges.size() && result.target_local.size() == edges.size(),
           "invalid local index arrays");
    expect(result.target_positions.size() == result.targets.size(), "missing target coordinates");
    const auto& metrics = result.metrics;
    expect(metrics.max_rank_wall_seconds >= metrics.wall_seconds && metrics.wall_seconds >= 0,
           "invalid wall time");
    expect(metrics.target_images == I(result.targets.size()) &&
               metrics.owned_atoms == I(result.owned_ids.size()),
           "incorrect rank counts");
    std::set<std::pair<I, Triple>> ghosts;
    for (const auto& target : result.targets)
        expect(ghosts.emplace(target.id, target.image).second, "duplicate target image");
    for (std::size_t row = 0; row < owned.ids().size(); ++row) {
        for (I e = result.row_offsets[row]; e < result.row_offsets[row + 1]; ++e) {
            expect(result.source_local[e] == I(row) && edges[e].source == owned.ids()[row],
                   "incorrect owned source index");
            const auto slot = result.target_local[e];
            expect(slot >= 0 && std::size_t(slot) < result.targets.size() &&
                       result.targets[slot].id == edges[e].target,
                   "incorrect target image index");
        }
    }
}

template <Coordinate T, class Execution>
void run_case(MPI_Comm comm, int rank, int ranks, Fixture f, Mode mode, Algorithm algorithm,
              bool half, bool include_self, Execution execution, const char* backend,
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
    auto owned = plan.distribute(positions, ids);
    const int root = ranks - 1;
    const auto run = [&] {
        auto result = plan.build(owned);
        verify_local(owned, result);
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
        std::array<std::uint64_t, 6> local{
            result.neighbors.edges.size(),   std::uint64_t(images_outside_shell),
            diagnostics.brute_force_sources, diagnostics.cell_list_sources,
            diagnostics.candidates,          diagnostics.exact_resolutions},
            total{};
        MPI_Allreduce(local.data(), total.data(), int(total.size()), MPI_UINT64_T, MPI_SUM, comm);
        const auto algorithm_index = algorithm == Algorithm::cell_list ? 3 : 2;
        expect(total[algorithm_index] == f.atoms.size() && !total[5 - algorithm_index],
               "requested MPI backend did not run the forced algorithm");
        if (std::string_view(f.label) == "PIMG-007-equality" && !half)
            expect(total[5] > 0, "exact refinement did not adjudicate periodic cutoff equality");
        if (rank == root)
            std::printf(
                "case=%s backend=%s "
                "ranks=%d mode=%s algorithm=%s dtype=%s cutoff=%g mask=%d%d%d half=%d self=%d "
                "edges=%llu outside_shell=%llu candidates=%llu refined=%llu max_seconds=%.9g\n",
                f.label, backend, ranks, mode == Mode::spatial ? "spatial" : "replicated",
                algorithm == Algorithm::cell_list ? "cell_list" : "brute_force",
                std::same_as<T, float> ? "float32" : "float64", options.cutoff, f.pbc[0], f.pbc[1],
                f.pbc[2], half, include_self, static_cast<unsigned long long>(total[0]),
                static_cast<unsigned long long>(total[1]),
                static_cast<unsigned long long>(total[4]),
                static_cast<unsigned long long>(total[5]), result.metrics.max_rank_wall_seconds);
        if (std::string_view(f.label) == "PIMG-006" && std::same_as<T, float> &&
            f.atoms.front()[0] == 0 && mode == Mode::spatial && algorithm == Algorithm::cell_list) {
            const auto& m = result.metrics;
            qualification::RankRecord record{};
            const int length = std::snprintf(
                record.data(), record.size(),
                "rank=%d ranks=%d case=PIMG-006 backend=%s dtype=float32 "
                "mode=spatial algorithm=cell_list owned_atoms=%lld target_images=%lld "
                "remote_images=%lld halo_sent_bytes=%lld halo_received_bytes=%lld "
                "host_owned_bytes=%lld host_halo_bytes=%lld host_transport_bytes=%lld "
                "host_result_bytes=%lld device_source_bytes=%llu device_peak_bytes=%llu "
                "candidates=%llu refined=%llu seconds=%.9g max_rank_seconds=%.9g\n",
                rank, ranks, backend, static_cast<long long>(m.owned_atoms),
                static_cast<long long>(m.target_images),
                static_cast<long long>(m.remote_target_images),
                static_cast<long long>(m.halo_bytes_sent),
                static_cast<long long>(m.halo_bytes_received),
                static_cast<long long>(m.host_owned_storage_bytes),
                static_cast<long long>(m.host_halo_storage_bytes),
                static_cast<long long>(m.host_halo_transport_bytes),
                static_cast<long long>(m.host_result_storage_bytes),
                static_cast<unsigned long long>(diagnostics.device_source_bytes),
                static_cast<unsigned long long>(diagnostics.device_storage_bytes),
                static_cast<unsigned long long>(diagnostics.candidates),
                static_cast<unsigned long long>(diagnostics.exact_resolutions), m.wall_seconds,
                m.max_rank_wall_seconds);
            qualification::print_records(comm, root, record, length);
        }
        if (std::string_view(f.label) == "PIMG-006" && f.atoms.front()[0] == 0 && ranks > 1 &&
            mode == Mode::spatial) {
            int local = result.metrics.remote_target_images > I(f.atoms.size()), global = 0;
            MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, comm);
            expect(global, "distinct periodic images for one peer were not exercised");
        }
    };
    run();
    if (move) {
        auto stale = owned;
        for (std::size_t i = 0; i < owned.ids().size(); ++i) {
            const auto index = std::ranges::find(f.ids, owned.ids()[i]) - f.ids.begin();
            const auto updated = I{8} - f.atoms[index][0];
            owned.positions()[3 * i] = T(updated) / 8;
        }
        for (auto& atom : f.atoms)
            atom[0] = 8 - atom[0];
        run();
        if (ranks > 1 && mode == Mode::spatial) {
            int local = std::ranges::any_of(owned.previous_locations(), [&](const Origin& origin) {
                return origin.rank != rank;
            });
            int migrated = 0;
            MPI_Allreduce(&local, &migrated, 1, MPI_INT, MPI_MAX, comm);
            expect(migrated, "spatial migration changed no owner");
        }
        bool rejected = false;
        try {
            plan.build(stale);
        } catch (const InputError&) {
            rejected = true;
        }
        expect(rejected, "stale epoch accepted");
    }
}

template <Coordinate T, class Execution>
void batches(MPI_Comm comm, int rank, int ranks, Execution execution) {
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

template <class Execution>
void invalid_calls(MPI_Comm comm, int rank, int ranks, Execution execution) {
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
            plan.distribute(rank == 0 ? std::span<const double>(pos) : std::span<const double>{},
                            rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        } catch (const InputError&) {
            rejected = true;
        }
        expect(rejected, "duplicate global IDs accepted");
        if (ranks > 1) {
            rejected = false;
            try {
                plan.distribute(std::span<const double>(pos).first(3),
                                std::span<const I>(ids).first(1));
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected, "duplicate global IDs across ranks accepted");
            auto owned = plan.distribute({}, {});
            auto previous = plan.build(owned);
            const auto epoch = owned.epoch();
            rejected = false;
            try {
                if (rank == 0)
                    plan.build(owned);
                else
                    plan.gather(previous, 0);
            } catch (const InputError&) {
                rejected = true;
            }
            expect(rejected && owned.epoch() == epoch,
                   "divergent plan methods did not fail collectively");
            auto recovery = plan.build(owned);
            expect(plan.gather(recovery, 0).edges.empty(),
                   "collective retry after divergence failed");
        }
    }
    for (const auto budget :
         {SearchBudget{.images = 1}, SearchBudget{.nodes = 1}, SearchBudget{.edges = 1}}) {
        SearchOptions options{.cutoff = 2.5, .budget = budget};
        auto plan = make_plan(comm, geo, options, execution);
        const std::array<double, 3> pos{};
        const std::array<I, 1> ids{10};
        auto owned =
            plan.distribute(rank == 0 ? std::span<const double>(pos) : std::span<const double>{},
                            rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        const auto epoch = owned.epoch();
        bool rejected = false;
        try {
            plan.build(owned);
        } catch (const SearchError& e) {
            rejected = std::string_view(e.what()).find("limit") != std::string_view::npos;
        }
        expect(rejected && owned.epoch() == epoch,
               "MPI budget failure did not report a checked limit without advancing the epoch");
    }
    // A wholly empty communicator still returns a valid layout and CSR.
    const Geometry<double> singular_empty{.pbc = {1, 1, 1}};
    const SearchOptions options{.cutoff = 1};
    auto plan = make_plan(comm, singular_empty, options, execution);
    auto other = make_plan(comm, singular_empty, options, execution);
    auto owned = plan.distribute({}, {});
    auto other_owned = other.distribute({}, {});
    auto result = plan.build(owned);
    auto other_result = other.build(other_owned);
    verify_local(owned, result);
    expect(result.epoch == other_result.epoch, "expected the two plans to share an epoch number");
    bool rejected = false;
    try {
        other.gather(result, 0);
    } catch (const InputError&) {
        rejected = true;
    }
    expect(rejected, "foreign MPI result accepted by a plan with the same epoch");
}

#if defined(__SSE__)
template <class Execution>
void denormals_with_caller_ftz(MPI_Comm comm, int rank, Execution execution) {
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
        auto owned =
            plan.distribute(rank == 0 ? std::span<const float>(pos) : std::span<const float>{},
                            rank == 0 ? std::span<const I>(ids) : std::span<const I>{});
        auto result = plan.build(owned);
        expect(result.neighbors.edges.empty(), "caller FTZ created a false MPI edge");
        expect((_mm_getcsr() & (flush_to_zero | denormals_are_zero)) ==
                   (requested & (flush_to_zero | denormals_are_zero)),
               "MPI search did not restore caller FTZ/DAZ mode");
    }
    _mm_setcsr(saved);
}
#endif

template <class T>
void verify_collectives(MPI_Comm comm, int rank, int ranks, T execution, const char* backend) {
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
    batches<float>(comm, rank, ranks, execution);
    batches<double>(comm, rank, ranks, execution);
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
        const bool cuda = argc > 1 && std::string_view(argv[1]) == "--cuda";
        if (cuda) {
#ifdef TONARI_MPI_WITH_CUDA
            MPI_Comm same_node;
            MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &same_node);
            int local_rank = 0, local_count = 0, devices = 0;
            MPI_Comm_rank(same_node, &local_rank);
            MPI_Comm_size(same_node, &local_count);
            bool require_distinct_gpus = false, require_multiple_nodes = false;
            for (int i = 2; i < argc; ++i) {
                const std::string_view option = argv[i];
                if (option == "--require-distinct-gpus")
                    require_distinct_gpus = true;
                else if (option == "--require-multiple-nodes")
                    require_multiple_nodes = true;
                else
                    expect(false, "unknown CUDA MPI qualification option");
            }
            const int node_leader = local_rank == 0;
            int nodes = 0;
            MPI_Allreduce(&node_leader, &nodes, 1, MPI_INT, MPI_SUM, comm);
            expect(!require_multiple_nodes || nodes > 1,
                   "multi-node run requires two or more nodes");
            if (rank == 0)
                std::printf("CUDA MPI nodes=%d ranks=%d\n", nodes, ranks);
            expect(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0,
                   "CUDA device availability");
            const int device = local_rank % devices;
            if (require_distinct_gpus) {
                cudaDeviceProp properties{};
                expect(cudaGetDeviceProperties(&properties, device) == cudaSuccess,
                       "CUDA device UUID");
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
#else
            expect(false, "CUDA MPI test was requested in a CPU-only build");
#endif
        } else {
            verify_collectives(comm, rank, ranks, CpuExecution{2}, "cpu-mpi");
        }
    } catch (const std::exception& e) {
        expect(false, e.what());
    }
    MPI_Comm_free(&comm);
    MPI_Finalize();
}
