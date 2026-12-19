#include <tonari/neighbor_list.hpp>
#ifdef USE_CUDA
#include <tonari/cuda.hpp>
#endif
#ifdef USE_MPI
#include <iostream>
#include <string_view>
#include <tonari/mpi.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

template <class T, class Execution> void check(Execution execution) {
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
    const auto result = tonari::neighbor_list(batch, options, execution);
    const std::vector<tonari::Edge> expected{{1, 0, 0, {-2, 0, 0}}, {1, 0, 0, {-1, 0, 0}}};
    if (result.edges != expected ||
        std::adjacent_find(result.edges.begin(), result.edges.end()) != result.edges.end() ||
        result.vectors != std::vector<std::array<T, 3>>{{-2, 0, 0}, {-1, 0, 0}} ||
        result.distances != std::vector<T>{2, 1})
        throw std::runtime_error("installed backend returned incorrect wire edges or geometry");
}
#ifdef USE_MPI
template <class Execution> void check_mpi(Execution execution) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2)
        throw std::runtime_error("consumer expects two initial shards");
    const std::array<std::int64_t, 1> ids{rank == 0 ? 20 : 10};
    const std::array<double, 3> point{0.25 * rank, 0, 0};
    auto plan =
        tonari::mpi::make_plan(MPI_COMM_WORLD, tonari::mpi::Geometry<double>{},
                               {.cutoff = 0.5, .half_list = true, .vectors = true}, execution);
    auto owned = plan.distribute(point, ids);
    const auto result = plan.gather(plan.build(owned), 0);
    const std::vector<tonari::Edge> expected{{0, 10, 20, {0, 0, 0}}};
    if (rank == 0 && (result.edges != expected ||
                      result.vectors != std::vector<std::array<double, 3>>{{-0.25, 0, 0}}))
        throw std::runtime_error("installed MPI backend lost an atom identity or vector");
    if (rank != 0 && !result.edges.empty())
        throw std::runtime_error("gather root mismatch");
}
#endif

int main(int argc, char** argv) {
#ifdef USE_MPI
    if (argc == 2) {
        MPI_Init(&argc, &argv);
        try {
            if (std::string_view(argv[1]) == "--mpi")
                check_mpi(tonari::CpuExecution{});
#ifdef USE_CUDA
            else if (std::string_view(argv[1]) == "--mpi-cuda")
                check_mpi(tonari::CudaExecution{});
#endif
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
    check<float>(tonari::CpuExecution{});
    check<double>(tonari::CpuExecution{});
#ifdef USE_CUDA
    check<float>(tonari::CudaExecution{});
    check<double>(tonari::CudaExecution{});
#endif
}
