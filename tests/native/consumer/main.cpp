#include <tonari/cuda.hpp>
#ifdef USE_MPI
#include <iostream>
#include <string_view>
#include <tonari/mpi.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

template <class T> void check() {
    // Repeated offsets and a singular empty periodic structure precede a wire.
    const std::array<T, 3> positions{8, -1, 0};
    std::array<T, 18> cells{};
    cells[9] = 1;
    const std::array<std::uint8_t, 6> flags{1, 1, 1, 1, 0, 0};
    const std::array<std::int64_t, 3> offsets{0, 0, 1};
    const tonari::BatchView<T> batch{positions, offsets, cells, flags};
    tonari::SearchOptions options{.cutoff = 3.,
                                  .half_list = true,
                                  .vectors = true,
                                  .distances = true,
                                  .ordering = tonari::Ordering::lexicographic};
    const std::vector<tonari::Edge> expected{{1, 0, 0, {-2, 0, 0}}, {1, 0, 0, {-1, 0, 0}}};

    // 1. Non-resident (host I/O) CUDA mode
    const auto result = tonari::neighbor_list(batch, options, tonari::CudaExecution{});
    if (result.edges != expected ||
        std::adjacent_find(result.edges.begin(), result.edges.end()) != result.edges.end() ||
        result.vectors != std::vector<std::array<T, 3>>{{-2, 0, 0}, {-1, 0, 0}} ||
        result.distances != std::vector<T>{2, 1})
        throw std::runtime_error("installed CUDA host-I/O mode returned incorrect wire edges");

    // 2. GPU-resident CUDA mode
    auto dev_pos = tonari::to_device<T>(positions, 0);
    const tonari::BatchView<T> dev_batch{std::span<const T>(dev_pos.data(), dev_pos.size()),
                                         offsets, cells, flags};
    const auto dev_res = tonari::neighbor_list_device(
        dev_batch, options, tonari::CudaExecution{0, nullptr, tonari::PositionMemory::device});
    if (dev_res.edge_count != expected.size())
        throw std::runtime_error("installed CUDA GPU-resident mode returned wrong edge count");
    const auto h_struct = tonari::to_host(dev_res.structure);
    const auto h_src = tonari::to_host(dev_res.source);
    const auto h_dst = tonari::to_host(dev_res.target);
    const auto h_sh = tonari::to_host(dev_res.shifts);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (h_struct[i] != expected[i].structure || h_src[i] != expected[i].source ||
            h_dst[i] != expected[i].target || h_sh[3 * i] != expected[i].shift[0] ||
            h_sh[3 * i + 1] != expected[i].shift[1] || h_sh[3 * i + 2] != expected[i].shift[2])
            throw std::runtime_error("installed CUDA GPU-resident mode returned wrong edge keys");
    }
}

#ifdef USE_MPI
void check_mpi() {
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2)
        throw std::runtime_error("consumer expects two initial shards");
    const std::array<std::int64_t, 1> ids{rank == 0 ? 20 : 10};
    const std::array<double, 3> point{0.25 * rank, 0, 0};
    auto plan = tonari::mpi::make_plan(MPI_COMM_WORLD, tonari::mpi::Geometry<double>{},
                                       {.cutoff = 0.5, .half_list = true, .vectors = true},
                                       tonari::CudaExecution{});
    auto owned = plan.distribute(point, ids);
    const auto result = plan.gather(plan.build(owned), 0);
    const std::vector<tonari::Edge> expected{{0, 10, 20, {0, 0, 0}}};
    if (rank == 0 && (result.edges != expected ||
                      result.vectors != std::vector<std::array<double, 3>>{{-0.25, 0, 0}}))
        throw std::runtime_error("installed CUDA MPI backend lost an atom identity or vector");
    if (rank != 0 && !result.edges.empty())
        throw std::runtime_error("gather root mismatch");
}
#endif

int main(int argc, char** argv) {
#ifdef USE_MPI
    if (argc == 2) {
        MPI_Init(&argc, &argv);
        try {
            if (std::string_view(argv[1]) == "--mpi-cuda")
                check_mpi();
            else
                throw std::runtime_error("unknown consumer test");
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Finalize();
        return 0;
    }
#endif
    (void)argc;
    (void)argv;
    check<float>();
    check<double>();
}
