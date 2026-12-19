#include "rank_report.hpp"
#include <tonari/mpi.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {

using Count = std::int64_t;

[[noreturn]] void fail(int rank, const char* message) {
    std::fprintf(stderr, "capacity rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

void cuda_check(int rank, cudaError_t error) {
    if (error != cudaSuccess)
        fail(rank, cudaGetErrorString(error));
}

} // namespace

// Launch with exactly one rank per GPU. Each rank creates its own input.
// Use --require-multiple-nodes when qualifying the transport on several nodes.
// Choose a positive even atom count that exceeds the largest single device's
// usable memory across all source arrays and still fits each device's shard.
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 0, local_rank = 0, local_ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_ranks);
    int local_leader = local_rank == 0, nodes = 0;
    MPI_Allreduce(&local_leader, &nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    Count n = 0;
    bool require_multi_node = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--require-multiple-nodes") {
            require_multi_node = true;
            continue;
        }
        constexpr std::string_view option = "--atoms-per-rank=";
        if (!arg.starts_with(option))
            fail(rank, "unknown option");
        arg.remove_prefix(option.size());
        const auto [end, ec] = std::from_chars(arg.begin(), arg.end(), n);
        if (ec != std::errc{} || end != arg.end())
            fail(rank, "invalid atom count");
    }
    // Keep the 1/4 separation between paired atoms exactly representable.
    if (ranks < 2 || n < 2 || n % 2 || n > (Count{1} << 47) / ranks)
        fail(rank, "need two or more ranks and a positive even atom count per rank");
    if (require_multi_node && nodes < 2)
        fail(rank, "multi-node run requires two or more nodes");

    int devices = 0;
    cuda_check(rank, cudaGetDeviceCount(&devices));
    if (devices <= 0)
        fail(rank, "no CUDA device is visible");
    const int device = local_rank % devices;
    cudaDeviceProp properties{};
    cuda_check(rank, cudaGetDeviceProperties(&properties, device));
    std::vector<cudaUUID_t> uuids(local_ranks);
    const int width = sizeof(properties.uuid.bytes);
    MPI_Allgather(properties.uuid.bytes, width, MPI_BYTE, uuids.data(), width, MPI_BYTE, node);
    for (int peer = 0; peer < local_rank; ++peer)
        if (std::ranges::equal(properties.uuid.bytes, uuids[peer].bytes))
            fail(rank, "need distinct physical GPUs for all local ranks");
    MPI_Comm_free(&node);
    cuda_check(rank, cudaSetDevice(device));
    cudaStream_t stream;
    cuda_check(rank, cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::size_t free = 0, total = 0;
    cuda_check(rank, cudaMemGetInfo(&free, &total));
    const std::uint64_t usable = free;
    std::uint64_t largest_usable = 0;
    MPI_Allreduce(&usable, &largest_usable, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

    try {
        tonari::SearchOptions options{.cutoff = 0.5,
                                      .algorithm = tonari::Algorithm::cell_list,
                                      .ordering = tonari::Ordering::source,
                                      .budget = {.images = 2 * n, .nodes = 2 * n, .edges = 2 * n}};
        auto plan = tonari::mpi::make_plan(MPI_COMM_WORLD, tonari::mpi::Geometry<double>{}, options,
                                           tonari::CudaExecution{device, stream});
        tonari::mpi::OwnedAtoms<double> owned;
        {
            std::vector<double> positions(3 * n);
            std::vector<Count> ids(n);
            for (Count i = 0; i < n; ++i) {
                const auto global = n * rank + i;
                positions[3 * i] = 4.0 * (global / 2) + (global % 2) * 0.25;
                ids[i] = 2 * global + 1;
            }
            owned = plan.distribute(positions, ids);
        }
        const auto result = plan.build(owned);
        if (Count(result.owned_ids.size()) != n || Count(result.neighbors.edges.size()) != n ||
            result.metrics.remote_target_images != 0 || result.metrics.target_images != n)
            fail(rank,
                 "capacity case must preserve locally owned pairs and prevent target replication");
        for (Count i = 0; i < n; ++i) {
            const auto global = n * rank + i;
            const tonari::Edge expected{0, 2 * global + 1, 2 * (global ^ 1) + 1, {}};
            if (result.neighbors.edges[i] != expected)
                fail(rank, "capacity edge key differs from expected");
        }
        const auto& diagnostics = result.neighbors.diagnostics;
        if (diagnostics.cell_list_sources != std::uint64_t(n) ||
            diagnostics.device_source_bytes == 0 ||
            diagnostics.device_source_bytes > diagnostics.device_storage_bytes)
            fail(rank, "CUDA search did not report cell-list execution and device storage");
        std::uint64_t unique_source_bytes = 0;
        MPI_Allreduce(&diagnostics.device_source_bytes, &unique_source_bytes, 1, MPI_UINT64_T,
                      MPI_SUM, MPI_COMM_WORLD);
        const auto& metrics = result.metrics;
        char processor[MPI_MAX_PROCESSOR_NAME]{};
        int processor_name_size = 0;
        MPI_Get_processor_name(processor, &processor_name_size);
        qualification::RankRecord record{};
        const int length = std::snprintf(
            record.data(), record.size(),
            "capacity rank=%d host=%.*s device=%d device_total_bytes=%llu "
            "device_usable_bytes=%llu device_source_bytes=%llu device_workspace_peak_bytes=%llu "
            "host_owned_bytes=%lld host_halo_bytes=%lld host_result_bytes=%lld "
            "host_halo_transport_bytes=%lld halo_bytes_sent=%lld halo_bytes_received=%lld "
            "refined=%llu candidates=%llu wall_seconds=%.9g max_rank_wall_seconds=%.9g\n",
            rank, processor_name_size, processor, device, static_cast<unsigned long long>(total),
            static_cast<unsigned long long>(usable),
            static_cast<unsigned long long>(diagnostics.device_source_bytes),
            static_cast<unsigned long long>(diagnostics.device_storage_bytes),
            static_cast<long long>(metrics.host_owned_storage_bytes),
            static_cast<long long>(metrics.host_halo_storage_bytes),
            static_cast<long long>(metrics.host_result_storage_bytes),
            static_cast<long long>(metrics.host_halo_transport_bytes),
            static_cast<long long>(metrics.halo_bytes_sent),
            static_cast<long long>(metrics.halo_bytes_received),
            static_cast<unsigned long long>(diagnostics.exact_resolutions),
            static_cast<unsigned long long>(diagnostics.candidates), metrics.wall_seconds,
            metrics.max_rank_wall_seconds);
        qualification::print_records(MPI_COMM_WORLD, 0, record, length);
        if (rank == 0)
            std::printf(
                "capacity nodes=%d ranks=%d unique_source_bytes=%llu largest_usable_bytes=%llu\n",
                nodes, ranks, static_cast<unsigned long long>(unique_source_bytes),
                static_cast<unsigned long long>(largest_usable));
        // Only unique owned source arrays count towards the required device
        // bytes. Sort/scan workspaces, duplicate halos, and tile scratch do not.
        if (unique_source_bytes <= largest_usable)
            fail(rank, "increase atoms per rank to exceed one GPU's usable memory");
    } catch (const std::exception& error) {
        fail(rank, error.what());
    }
    cuda_check(rank, cudaStreamDestroy(stream));
    MPI_Finalize();
}
