#include <tonari/cuda.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Real3 = std::array<long double, 3>;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

class Execution {
    int device_{};
    cudaStream_t stream_{};

    static void check(cudaError_t error) {
        if (error != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(error));
        }
    }

public:
    static constexpr std::string_view backend = "cuda";

    Execution() {
        check(cudaGetDevice(&device_));
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    ~Execution() { cudaStreamDestroy(stream_); }
    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;

    template <tonari::Coordinate T>
    tonari::NeighborList<T> search(tonari::BatchView<T> batch,
                                   const tonari::SearchOptions& options) const {
        auto result =
            tonari::neighbor_list(batch, options, tonari::CudaExecution{device_, stream_});
        check(cudaStreamQuery(stream_));
        return result;
    }
};

void print_edge(std::ostream& output, const tonari::Edge& edge) {
    output << '(' << edge.structure << ',' << edge.source << ',' << edge.target << ','
           << edge.shift[0] << ',' << edge.shift[1] << ',' << edge.shift[2] << ')';
}

tonari::Edge reverse(tonari::Edge edge) {
    std::swap(edge.source, edge.target);
    for (auto& component : edge.shift) {
        require(component != std::numeric_limits<std::int32_t>::min(),
                "fixture cannot reverse INT32_MIN shift");
        component = -component;
    }
    return edge;
}

void compare_keys(const std::vector<tonari::Edge>& observed,
                  const std::vector<tonari::Edge>& expected) {
    auto sorted = observed;
    std::sort(sorted.begin(), sorted.end());
    if (const auto duplicate = std::adjacent_find(sorted.begin(), sorted.end());
        duplicate != sorted.end()) {
        std::cerr << "duplicate full key ";
        print_edge(std::cerr, *duplicate);
        std::cerr << '\n';
        throw std::runtime_error("duplicate atom-image identity");
    }
    require(sorted == observed, "backend ignored lexicographic ordering");
    if (const auto [actual, wanted] =
            std::mismatch(sorted.begin(), sorted.end(), expected.begin(), expected.end());
        actual != sorted.end() || wanted != expected.end()) {
        std::cerr << "first difference (observed count " << sorted.size() << ", expected count "
                  << expected.size() << ')';
        if (actual != sorted.end()) {
            std::cerr << " observed ";
            print_edge(std::cerr, *actual);
        }
        if (wanted != expected.end()) {
            std::cerr << " expected ";
            print_edge(std::cerr, *wanted);
        }
        std::cerr << '\n';
        throw std::runtime_error("full neighbor keys differ");
    }
}

double read_hex(std::istream& input) {
    std::string hex;
    require(bool(input >> hex), "truncated coordinates");
    char* end = nullptr;
    const double value = std::strtod(hex.c_str(), &end);
    require(end == hex.data() + hex.size() && std::isfinite(value),
            "invalid represented coordinate");
    return value;
}

struct Fixture {
    std::string name, dtype, oracle;
    double cutoff{};
    std::array<std::uint8_t, 3> pbc{};
    std::array<double, 9> cell{};
    std::vector<double> points;
    std::vector<tonari::Edge> full;
};

bool read_fixture(std::istream& input, Fixture& value) {
    if (!(input >> value.name)) {
        require(input.eof(), "cannot read frozen fixture");
        return false;
    }
    require(bool(input >> value.dtype >> value.oracle), "truncated fixture header");
    value.cutoff = read_hex(input);
    std::size_t atoms;
    require(bool(input >> atoms), "truncated point count");
    for (auto& flag : value.pbc) {
        int bit;
        require(bool(input >> bit) && (bit == 0 || bit == 1), "invalid frozen PBC mask");
        flag = static_cast<std::uint8_t>(bit);
    }
    for (auto& x : value.cell) {
        x = read_hex(input);
    }
    value.points.resize(3 * atoms);
    for (auto& x : value.points) {
        x = read_hex(input);
    }
    std::size_t edges;
    require(bool(input >> edges), "truncated edge count");
    value.full.resize(edges);
    for (auto& edge : value.full) {
        auto& [x, y, z] = edge.shift;
        require(bool(input >> edge.source >> edge.target >> x >> y >> z),
                "truncated edge identity");
        require(edge.source >= 0 && static_cast<std::size_t>(edge.source) < atoms &&
                    edge.target >= 0 && static_cast<std::size_t>(edge.target) < atoms,
                "invalid frozen atom index");
    }
    require(std::is_sorted(value.full.begin(), value.full.end()) &&
                std::adjacent_find(value.full.begin(), value.full.end()) == value.full.end(),
            "invalid frozen edge ordering or duplicate frozen keys");
    return true;
}

template <tonari::Coordinate T>
void compare_geometry(const Fixture& fixture, const tonari::NeighborList<T>& result) {
    require(result.edges.size() == result.vectors.size(), "incorrect vector count");
    require(result.edges.size() == result.distances.size(), "incorrect distance count");
    for (std::size_t index = 0; index < result.edges.size(); ++index) {
        const auto& edge = result.edges[index];
        Real3 expected{}, rounding{};
        for (int c = 0; c < 3; ++c) {
            const auto source = static_cast<std::size_t>(edge.source);
            const auto target = static_cast<std::size_t>(edge.target);
            std::array<long double, 5> terms{
                fixture.points[3 * target + c], -fixture.points[3 * source + c],
                static_cast<long double>(fixture.cell[c]) * edge.shift[0],
                static_cast<long double>(fixture.cell[3 + c]) * edge.shift[1],
                static_cast<long double>(fixture.cell[6 + c]) * edge.shift[2]};
            // Cancel the two large opposite terms first in the dedicated
            // binary cancellation fixture. The residual is exactly 0.25.
            std::sort(terms.begin(), terms.end(),
                      [](long double a, long double b) { return std::abs(a) > std::abs(b); });
            expected[c] = std::accumulate(terms.begin(), terms.end(), 0.0L);
            if (!fixture.name.starts_with("filter-")) {
                for (auto term : terms) {
                    rounding[c] += std::abs(term) * std::numeric_limits<long double>::epsilon();
                }
            }
        }
        const auto compare = [](T observed, long double exact, long double reconstruction_error) {
            const long double tolerance =
                16 * (std::abs(exact) * std::numeric_limits<T>::epsilon() + reconstruction_error +
                      std::numeric_limits<T>::denorm_min());
            return std::abs(static_cast<long double>(observed) - exact) <= tolerance;
        };
        for (int c = 0; c < 3; ++c) {
            require(compare(result.vectors[index][c], expected[c], rounding[c]),
                    "displacement differs from independent reconstruction");
        }
        require(compare(result.distances[index], std::hypot(expected[0], expected[1], expected[2]),
                        std::hypot(rounding[0], rounding[1], rounding[2])),
                "distance differs from independent reconstruction");
    }
}

std::string_view algorithm_name(tonari::Algorithm algorithm) {
    switch (algorithm) {
    case tonari::Algorithm::automatic:
        return "automatic";
    case tonari::Algorithm::brute_force:
        return "brute_force";
    case tonari::Algorithm::cell_list:
        return "cell_list";
    }
    throw std::runtime_error("unknown algorithm");
}

void report(const Fixture& fixture, const tonari::SearchOptions& options,
            const tonari::Diagnostics& diagnostics, const std::vector<tonari::Edge>& observed,
            std::size_t expected_count) {
    std::array<std::int64_t, 3> maximum{};
    std::size_t distant{};
    for (const auto& edge : observed) {
        bool beyond_shell = false;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto magnitude = std::abs(std::int64_t(edge.shift[axis]));
            maximum[axis] = std::max(maximum[axis], magnitude);
            beyond_shell |= magnitude > 1;
        }
        distant += beyond_shell;
    }
    std::cout << "case=" << fixture.name << " oracle=" << fixture.oracle
              << " backend=" << Execution::backend
              << " requested=" << algorithm_name(options.algorithm)
              << " tensor_core=" << options.tensor_core
              << " brute_force_sources=" << diagnostics.brute_force_sources
              << " cell_list_sources=" << diagnostics.cell_list_sources
              << " tensor_core_sources=" << diagnostics.tensor_core_sources
              << " rank_count=1 cutoff=" << std::hexfloat << fixture.cutoff << std::defaultfloat
              << " pbc=";
    for (auto bit : fixture.pbc) {
        std::cout << int(bit);
    }
    std::cout << " active_edge_lengths=";
    for (int row = 0; row < 3; ++row) {
        if (fixture.pbc[row]) {
            std::cout << std::hypot(fixture.cell[3 * row], fixture.cell[3 * row + 1],
                                    fixture.cell[3 * row + 2])
                      << ',';
        }
    }
    std::cout << " max_shift=" << maximum[0] << ',' << maximum[1] << ',' << maximum[2]
              << " outside_first_shell=" << distant << " expected=" << expected_count
              << " observed=" << observed.size() << " candidates=" << diagnostics.candidates
              << " exact_resolutions=" << diagnostics.exact_resolutions
              << " half=" << options.half_list << " self=" << options.include_self
              << " status=passed\n";
}

template <tonari::Coordinate T>
void run_case(const Fixture& fixture, tonari::Algorithm algorithm, bool tensor_core,
              const Execution& execution,
              tonari::Algorithm automatic_path = tonari::Algorithm::automatic) {
    const auto atoms = static_cast<std::int64_t>(fixture.points.size() / 3);
    const std::array<std::int64_t, 2> offsets{0, atoms};
    const std::vector<T> points(fixture.points.begin(), fixture.points.end());
    const std::vector<T> cell(fixture.cell.begin(), fixture.cell.end());
    const tonari::BatchView<T> batch{points, offsets, cell, fixture.pbc};
    tonari::SearchOptions options;
    options.cutoff = fixture.cutoff;
    options.algorithm = algorithm;
    options.tensor_core = tensor_core;
    options.vectors = options.distances = true;
    options.ordering = tonari::Ordering::lexicographic;
    const bool check_pair_modes = fixture.name.starts_with("PIMG-");
    for (bool include_self : {false, true}) {
        if (include_self && !check_pair_modes) {
            break;
        }
        options.include_self = include_self;
        auto expected = fixture.full;
        if (include_self) {
            for (std::int64_t atom = 0; atom < atoms; ++atom) {
                expected.push_back({0, atom, atom, {0, 0, 0}});
            }
            std::sort(expected.begin(), expected.end());
        }

        std::vector<tonari::Edge> full;
        for (bool half : {false, true}) {
            if (half && !check_pair_modes) {
                break;
            }
            options.half_list = half;
            const auto result = execution.search(batch, options);
            auto wanted = expected;
            if (half) {
                std::erase_if(wanted, [](const auto& edge) { return edge > reverse(edge); });
            }
            compare_keys(result.edges, wanted);
            compare_geometry(fixture, result);
            const auto& diagnostics = result.diagnostics;
            const auto source_count = static_cast<std::uint64_t>(atoms);
            require(diagnostics.brute_force_sources + diagnostics.cell_list_sources == source_count,
                    "diagnostics did not account for every source");
            if (tensor_core) {
                require(diagnostics.tensor_core_sources == source_count,
                        "expected tensor core path did not run");
            } else {
                require(diagnostics.tensor_core_sources == 0,
                        "unexpected tensor core sources recorded");
            }
            const auto expected_path =
                algorithm == tonari::Algorithm::automatic ? automatic_path : algorithm;
            if (expected_path == tonari::Algorithm::brute_force) {
                require(diagnostics.brute_force_sources == source_count,
                        "expected brute force path did not run");
            } else if (expected_path == tonari::Algorithm::cell_list) {
                require(diagnostics.cell_list_sources == source_count,
                        "expected cell list path did not run");
            }
            if (fixture.name.starts_with("filter-") &&
                !(tensor_core && fixture.name.starts_with("filter-cancellation-inside-"))) {
                require(diagnostics.exact_resolutions > 0,
                        "ambiguous cutoff did not exercise GPU refinement");
            }
            if (!half && check_pair_modes) {
                full = result.edges;
            }
            if (half) {
                auto reconstructed = result.edges;
                for (const auto& edge : result.edges) {
                    if (const auto opposite = reverse(edge); opposite != edge) {
                        reconstructed.push_back(opposite);
                    }
                }
                std::sort(reconstructed.begin(), reconstructed.end());
                compare_keys(reconstructed, full);
            }
            report(fixture, options, diagnostics, result.edges, wanted.size());
        }
    }
}

template <tonari::Coordinate T>
void run_periodic_dispatch(const Execution& execution, tonari::Algorithm algorithm,
                           bool tensor_core, std::string_view dtype) {
    struct Scenario {
        std::int64_t atoms;
        std::int32_t max_shift;
        tonari::Algorithm automatic_path;
    };
    constexpr auto cells = tonari::Algorithm::cell_list;
    constexpr std::array scenarios{
        Scenario{255, 2, cells},
        Scenario{256, 2, cells},
        Scenario{257, 2, cells},
        Scenario{513, 2, cells},
        Scenario{3, 32, tonari::Algorithm::brute_force},
    };
    for (const auto& [atoms, max_shift, automatic_path] : scenarios) {
        Fixture fixture;
        fixture.name = "PIMG-004-dispatch-" + std::to_string(atoms) + "-m" +
                       std::to_string(max_shift) + "-" + std::string(dtype);
        fixture.dtype = dtype;
        fixture.oracle = "analytic-unit-wire";
        fixture.cutoff = max_shift + 0.5;
        fixture.pbc[0] = 1;
        fixture.cell[0] = 1;
        fixture.points.resize(3 * static_cast<std::size_t>(atoms));
        // Translation changes only x. Separation along y exceeds the cutoff,
        // so each atom contributes exactly the nonzero unit-wire translations
        // -max_shift through max_shift, and no cross-atom pair can be inside.
        for (std::int64_t atom = 0; atom < atoms; ++atom) {
            fixture.points[3 * static_cast<std::size_t>(atom) + 1] =
                static_cast<double>(atom) * (max_shift == 32 ? 100 : 10);
            for (std::int32_t shift = -max_shift; shift <= max_shift; ++shift) {
                if (shift != 0) {
                    fixture.full.push_back({0, atom, atom, {shift, 0, 0}});
                }
            }
        }
        try {
            run_case<T>(fixture, algorithm, tensor_core, execution, automatic_path);
        } catch (const std::exception& error) {
            throw std::runtime_error(fixture.name + ": " + error.what());
        }
    }
}

template <tonari::Coordinate T>
void run_budget_and_batch(const Execution& execution, tonari::Algorithm algorithm,
                          bool tensor_core) {
    const std::array<T, 6> points{};
    const std::array<T, 9> cube{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const std::array<std::uint8_t, 3> periodic{1, 1, 1};
    const std::array<std::int64_t, 2> single_offsets{0, 1};
    const tonari::BatchView<T> single{std::span{points}.first(3), single_offsets, cube, periodic};
    tonari::SearchOptions options;
    options.cutoff = 2.5;
    options.algorithm = algorithm;
    options.tensor_core = tensor_core;
    options.ordering = tonari::Ordering::lexicographic;

    constexpr std::array limits{std::pair{&tonari::SearchBudget::images, "image"},
                                std::pair{&tonari::SearchBudget::nodes, "node"},
                                std::pair{&tonari::SearchBudget::edges, "edge"}};
    std::array<std::string, limits.size()> errors;
    std::size_t resource = 0;
    for (const auto& [member, label] : limits) {
        auto limited = options;
        limited.budget.*member = 0;
        try {
            (void)execution.search(single, limited);
        } catch (const tonari::SearchError& error) {
            require(std::string_view(error.what()).find(label) != std::string_view::npos,
                    "resource failure omitted the exhausted resource");
            errors[resource] = error.what();
        }
        require(!errors[resource++].empty(), "search returned with inadequate budget");
    }

    const auto reference = execution.search(single, options);
    require(reference.edges.size() == 80, "PIMG-010 failed with adequate budgets");
    // Verify UINT64_MAX edge budget, empty DeviceNeighborList device metadata,
    // DeviceArray::detach_stream() after stream destruction, and singular empty cell rejection.
    {
        auto max_opts = options;
        max_opts.budget.edges = std::numeric_limits<std::uint64_t>::max();
        const auto max_ref = execution.search(single, max_opts);
        require(max_ref.edges.size() == 80, "UINT64_MAX edge budget failed");

        const std::array<T, 9> singular_cell{1, 0, 0, 2, 0, 0, 0, 0, 1};
        const std::array<std::int64_t, 2> empty_offsets{0, 0};
        const tonari::BatchView<T> empty_singular{{}, empty_offsets, singular_cell, periodic};
        bool rejected = false;
        try {
            (void)execution.search(empty_singular, options);
        } catch (const tonari::InputError&) {
            rejected = true;
        }
        require(rejected, "empty structure with singular active cell was not rejected");

        cudaStream_t custom_stream = nullptr;
        require(cudaStreamCreate(&custom_stream) == cudaSuccess, "cudaStreamCreate failed");
        const tonari::BatchView<T> empty_valid{{}, empty_offsets, cube, periodic};
        auto empty_dev = tonari::neighbor_list_device(
            empty_valid, options,
            tonari::CudaExecution{0, custom_stream, tonari::PositionMemory::device});
        require(empty_dev.device == 0 && empty_dev.structure.device() == 0 &&
                    empty_dev.source.device() == 0 && empty_dev.vectors.device() == 0,
                "empty DeviceNeighborList did not preserve execution device");
        empty_dev.structure.detach_stream();
        empty_dev.source.detach_stream();
        empty_dev.target.detach_stream();
        empty_dev.shifts.detach_stream();
        empty_dev.vectors.detach_stream();
        empty_dev.distances.detach_stream();
        require(cudaStreamDestroy(custom_stream) == cudaSuccess, "cudaStreamDestroy failed");
    }
    const std::array<std::uint64_t, limits.size()> demand{
        reference.diagnostics.images, reference.diagnostics.target_nodes, reference.edges.size()};
    for (std::size_t i = 0; i < limits.size(); ++i) {
        std::cout << "case=PIMG-010 backend=" << Execution::backend
                  << " requested=" << algorithm_name(algorithm)
                  << " rank_count=1 resource=" << limits[i].second
                  << " limit=0 demand=" << demand[i] << " error=" << errors[i]
                  << " status=passed\n";
    }
    const std::array<std::int64_t, 4> offsets{0, 1, 1, 2};
    std::array<T, 27> cells{};
    std::copy(cube.begin(), cube.end(), cells.begin());
    std::copy(cube.begin(), cube.end(), cells.begin() + 9);
    std::copy(cube.begin(), cube.end(), cells.begin() + 18);
    std::array<std::uint8_t, 9> flags{};
    flags.fill(1); // The middle structure is empty with a valid active cell.
    auto expected = reference.edges;
    for (auto edge : reference.edges) {
        edge.structure = 2;
        edge.source = edge.target = 1;
        expected.push_back(edge);
    }
    const auto batched =
        execution.search(tonari::BatchView<T>{points, offsets, cells, flags}, options);
    compare_keys(batched.edges, expected);
    require(batched.vectors.empty() && batched.distances.empty(),
            "unrequested floating outputs were allocated");
}

template <class Expected, class Function> void require_error(Function&& call, const char* message) {
    try {
        call();
    } catch (const Expected&) {
        return;
    }
    throw std::runtime_error(message);
}

template <tonari::Coordinate T>
void check_public_limits(const Execution& execution, tonari::Algorithm algorithm,
                         bool tensor_core) {
    std::array<T, 6> points{};
    std::array<T, 9> cell{};
    std::array<std::uint8_t, 3> pbc{1, 0, 0};
    std::array<std::int64_t, 2> offsets{0, 2};
    tonari::BatchView<T> batch{points, offsets, cell, pbc};
    tonari::SearchOptions options{
        .cutoff = 0.25, .algorithm = algorithm, .tensor_core = tensor_core};
    const auto search = [&] { return execution.search(batch, options); };
    require_error<tonari::InputError>(search, "dependent active rows accepted");
    cell[0] = 1;
    pbc[0] = 2;
    require_error<tonari::InputError>(search, "invalid periodic flag accepted");
    pbc[0] = 1;
    offsets[1] = 3;
    require_error<tonari::InputError>(search, "offset outside positions accepted");
    offsets[1] = 2;
    points[3] = std::numeric_limits<T>::infinity();
    require_error<tonari::InputError>(search, "infinite coordinate accepted");
    points[3] = T{0x1p32};
    require_error<tonari::SearchError>(search, "required unrepresentable public shift accepted");
    points[3] = 0;
    require(search().edges.size() == 2,
            "retry after checked errors lost coincident distinct atoms");
}

template <tonari::Coordinate T>
void run_archive(const char* path, const char* dtype, tonari::Algorithm algorithm, bool tensor_core,
                 const Execution& execution) {
    std::ifstream stream(path);
    std::string format;
    std::getline(stream, format);
    require(format == "TONARI_NATIVE_FIXTURES 1", "unknown or missing frozen format");
    std::size_t cases = 0;
    Fixture fixture;
    while (read_fixture(stream, fixture)) {
        if (fixture.dtype != dtype) {
            continue;
        }
        try {
            run_case<T>(fixture, algorithm, tensor_core, execution);
        } catch (const std::exception& error) {
            throw std::runtime_error(fixture.name + ": " + error.what());
        }
        ++cases;
    }
    require(cases > 0, "no frozen fixtures executed for this coordinate type");
}

template <tonari::Coordinate T>
void run_sparse_clouds(const Execution& execution, tonari::Algorithm algorithm, bool tensor_core,
                       std::string_view dtype) {
    // Analytic sparse nonperiodic clouds: 3-atom clusters spaced by 4.0 along x
    // (0.25 within a cluster, 0.375 cutoff). Exact pairs are intra-cluster only.
    for (const std::int64_t atoms : {32, 255, 256, 257, 513}) {
        Fixture fixture;
        fixture.name = "cloud-" + std::to_string(atoms) + "-" + std::string(dtype);
        fixture.dtype = dtype;
        fixture.oracle = "analytic-sparse-clusters";
        fixture.cutoff = 0.375;
        fixture.points.resize(3 * static_cast<std::size_t>(atoms));
        for (std::int64_t atom = 0; atom < atoms; ++atom) {
            const auto row = static_cast<std::size_t>(atom);
            fixture.points[3 * row] = static_cast<double>((atom / 3) * 4);
            fixture.points[3 * row + 1] = static_cast<double>(atom / 15) * 0.5;
            fixture.points[3 * row + 2] = (atom % 3 == 2) ? 0.25 : 0.0;
        }
        for (std::int64_t base = 0; base < atoms; base += 3) {
            const std::int64_t stop = std::min(atoms, base + 3);
            for (std::int64_t i = base; i < stop; ++i) {
                for (std::int64_t j = base; j < stop; ++j) {
                    if (i != j) {
                        fixture.full.push_back({0, i, j, {0, 0, 0}});
                    }
                }
            }
        }
        try {
            run_case<T>(fixture, algorithm, tensor_core, execution);
        } catch (const std::exception& error) {
            throw std::runtime_error(fixture.name + ": " + error.what());
        }
    }
}

template <tonari::Coordinate T>
void run(const char* const* argv, tonari::Algorithm algorithm, bool tensor_core,
         const Execution& execution) {
    run_archive<T>(argv[1], argv[2], algorithm, tensor_core, execution);
    run_sparse_clouds<T>(execution, algorithm, tensor_core, argv[2]);
    run_periodic_dispatch<T>(execution, algorithm, tensor_core, argv[2]);
    run_budget_and_batch<T>(execution, algorithm, tensor_core);
    check_public_limits<T>(execution, algorithm, tensor_core);
}
} // namespace

int main(int argc, const char* argv[]) {
    try {
        require(argc == 4, "expected primary archive, dtype and algorithm mode");
        const Execution execution;
        std::string_view name = argv[3];
        bool tensor_core = false;
        if (name.ends_with("_tc")) {
            tensor_core = true;
            name.remove_suffix(3);
        }
        tonari::Algorithm algorithm{};
        if (name == "automatic") {
            algorithm = tonari::Algorithm::automatic;
        } else if (name == "brute_force") {
            algorithm = tonari::Algorithm::brute_force;
        } else if (name == "cell_list") {
            algorithm = tonari::Algorithm::cell_list;
        } else {
            throw std::runtime_error("unknown requested algorithm");
        }
        const std::string_view dtype = argv[2];
        if (dtype == "float32") {
            run<float>(argv, algorithm, tensor_core, execution);
        } else if (dtype == "float64") {
            run<double>(argv, algorithm, tensor_core, execution);
        } else {
            throw std::runtime_error("unknown fixture coordinate type");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
