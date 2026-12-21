#include <tonari/cuda.hpp>
#ifdef TONARI_TEST_MPI
#include <iostream>
#include <string_view>
#include <tonari/mpi.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

template <class T> void check() {
    // Repeated offsets and an empty periodic structure precede a wire.
    const std::array<T, 3> positions{8, -1, 0};
    std::array<T, 18> cells{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0};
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

#ifdef TONARI_TEST_MPI
void check_mpi() {
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2)
        throw std::runtime_error("consumer expects two initial shards");
    const std::array<std::int64_t, 1> ids{rank == 0 ? 20 : 10};
    const std::array<double, 3> point{0.25 * rank, 0, 0};
    const tonari::SearchOptions options{.cutoff = 0.5, .half_list = true, .vectors = true};
    auto plan = tonari::mpi::make_plan(MPI_COMM_WORLD, tonari::mpi::Geometry<double>{}, options,
                                       tonari::CudaExecution{});
    const auto local = plan.search(point, ids);
    const std::vector<tonari::Edge> expected{{0, 10, 20, {0, 0, 0}}};
    const std::vector<std::array<double, 3>> expected_vec{{-0.25, 0, 0}};
    // Under half_list=true, canonical edge (10 -> 20) belongs to rank 1 (which supplied 10).
    if (rank == 0) {
        if (!local.neighbors.edges.empty() || local.source_ids != std::vector<std::int64_t>{20} ||
            local.row_offsets != std::vector<std::int64_t>{0, 0})
            throw std::runtime_error("input-rank ownership violation on rank 0");
    } else {
        if (local.neighbors.edges != expected || local.neighbors.vectors != expected_vec ||
            local.source_ids != std::vector<std::int64_t>{10} ||
            local.row_offsets != std::vector<std::int64_t>{0, 1} ||
            local.source_local != std::vector<std::int64_t>{0} ||
            local.source_input_slot != std::vector<std::int64_t>{0})
            throw std::runtime_error("input-rank ownership violation on rank 1");
    }
    const auto gathered = plan.gather(local, 0);
    if (rank == 0 && (gathered.edges != expected || gathered.vectors != expected_vec))
        throw std::runtime_error("installed CUDA MPI backend lost an atom identity or vector");
    if (rank != 0 && !gathered.edges.empty())
        throw std::runtime_error("gather root mismatch");

    // Verify single-rank GPU-resident MPI path (works on all MPI stacks via D2D).
    {
        const std::array<double, 6> two_pts{0.0, 0.0, 0.0, 0.25, 0.0, 0.0};
        const std::array<std::int64_t, 2> two_ids{20, 10};
        auto d_pos = tonari::to_device<double>(two_pts, 0);
        auto d_ids = tonari::to_device<std::int64_t>(two_ids, 0);
        const auto d_self = tonari::mpi::neighbor_list_device<double>(
            MPI_COMM_SELF, std::span<const double>(d_pos.data(), d_pos.size()),
            std::span<const std::int64_t>(d_ids.data(), d_ids.size()),
            tonari::mpi::Geometry<double>{}, options, tonari::CudaExecution{});
        if (d_self.neighbors.edge_count != 1 || tonari::to_host(d_self.neighbors.source)[0] != 10 ||
            tonari::to_host(d_self.neighbors.target)[0] != 20 ||
            tonari::to_host(d_self.source_input_slot)[0] != 1)
            throw std::runtime_error("single-rank GPU-resident MPI returned incorrect edge");
    }

    // Verify multi-rank GPU-resident MPI path when CUDA-aware MPI is available.
    try {
        auto d_pos = tonari::to_device<double>(point, 0);
        auto d_ids = tonari::to_device<std::int64_t>(ids, 0);
        const auto d_local =
            plan.search_device(std::span<const double>(d_pos.data(), d_pos.size()),
                               std::span<const std::int64_t>(d_ids.data(), d_ids.size()));
        if (rank == 0 && d_local.neighbors.edge_count != 0)
            throw std::runtime_error("GPU-resident input-rank ownership violation on rank 0");
        if (rank == 1 && (d_local.neighbors.edge_count != 1 ||
                          tonari::to_host(d_local.neighbors.source)[0] != 10 ||
                          tonari::to_host(d_local.neighbors.target)[0] != 20 ||
                          tonari::to_host(d_local.source_input_slot)[0] != 0))
            throw std::runtime_error("GPU-resident input-rank ownership violation on rank 1");
        const auto d_gathered = plan.gather_device(d_local, 0);
        if (rank == 0 && d_gathered.edge_count != 1)
            throw std::runtime_error("GPU-resident gather_device returned wrong edge count");
        if (rank != 0 && d_gathered.edge_count != 0)
            throw std::runtime_error("GPU-resident gather_device root mismatch");
    } catch (const tonari::mpi::MpiError&) {
        // Non-CUDA-aware MPI stacks cleanly report MpiError for multi-rank device collectives.
    }
}
#endif

int main(int argc, char** argv) {
#ifdef TONARI_TEST_MPI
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
