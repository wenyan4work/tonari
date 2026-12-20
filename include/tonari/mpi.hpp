#pragma once

#include <mpi.h>
#include <tonari/cuda.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace tonari::mpi {

class MpiError : public SearchError {
public:
    using SearchError::SearchError;
};

enum class Mode : std::uint8_t { replicated, spatial };

template <Coordinate T> struct Geometry {
    std::array<T, 9> cell{};
    std::array<std::uint8_t, 3> pbc{};
};

template <Coordinate T> class Plan;

struct RankMetrics {
    std::int64_t input_atoms{};
    std::int64_t spatial_atoms{};
    std::int64_t target_images{};
    std::int64_t remote_target_images{};
    std::int64_t halo_bytes_sent{};
    std::int64_t halo_bytes_received{};
    std::int64_t routed_edges_sent{};
    std::int64_t routed_edges_received{};
    std::int64_t routed_edge_bytes_sent{};
    std::int64_t routed_edge_bytes_received{};
    std::int64_t host_storage_bytes{};
    std::int64_t transport_bytes{};
    double wall_seconds{};
    double max_rank_wall_seconds{};
};

// Host-resident distributed neighbor search result for the points supplied on
// this rank. Every edge whose source point was supplied on this rank is
// returned here (under half_list=true, the canonical smaller edge's source
// determines ownership). Edges are ordered by ascending source_ids (or full
// lexicographic key when Ordering::lexicographic is requested).
template <Coordinate T> struct Result {
    NeighborList<T> neighbors;
    // Sorted ascending global IDs of points supplied on this rank.
    std::vector<std::int64_t> source_ids;
    // CSR row offsets of length source_ids.size() + 1 into neighbors.edges.
    std::vector<std::int64_t> row_offsets;
    // Per-edge index into source_ids ([0, source_ids.size())).
    std::vector<std::int64_t> source_local;
    // Per-edge caller input index ([0, n_r)) on this rank.
    std::vector<std::int64_t> source_input_slot;
    RankMetrics metrics;
    std::uint64_t epoch{};

private:
    friend class Plan<T>;
    std::weak_ptr<const void> plan_;
};

// GPU-resident distributed neighbor search result for the points supplied on
// this rank. Every edge array (neighbors and source_input_slot) resides in
// CUDA device memory on (neighbors.device, neighbors.stream) without host
// coordinate or neighbor result round-trips.
template <Coordinate T> struct DeviceResult {
    DeviceNeighborList<T> neighbors;
    // Per-edge caller input index ([0, n_r)) on this rank, in device memory.
    DeviceArray<std::int64_t> source_input_slot;
    RankMetrics metrics;
    std::uint64_t epoch{};

private:
    friend class Plan<T>;
    std::weak_ptr<const void> plan_;
};

// Collective CUDA+MPI plan over a duplicate of an application-owned
// intracommunicator. Spatial decomposition, atom migration, and halo/target
// replication are internal execution strategies only: at the API boundary,
// every edge is returned to the rank that supplied its source point.
// Calls complete MPI traffic and any CUDA writes before return. Keep the plan
// alive through all collectives and destroy it on every rank before
// MPI_Finalize. Use one caller at a time.
template <Coordinate T> class Plan {
public:
    Plan(MPI_Comm comm, Geometry<T> geometry, const SearchOptions& options,
         CudaExecution execution = {}, Mode mode = Mode::spatial);
    ~Plan();
    Plan(Plan&&) noexcept;
    Plan& operator=(Plan&&) = delete;

    // Non-resident (Host+MPI) search: host positions (3*n_r) and globally
    // unique nonnegative IDs (n_r) per rank; returns host neighbor arrays for
    // all edges whose source point was supplied on this rank.
    Result<T> search(std::span<const T> positions, std::span<const std::int64_t> ids);

    // GPU-resident+MPI search: CUDA device positions (3*n_r) and device IDs
    // (n_r) on (execution.device, execution.stream); returns device neighbor
    // arrays on the same (device, stream) with zero host coordinate/result
    // round-trips. Requires CUDA-aware MPI when communicator size > 1.
    DeviceResult<T> search_device(std::span<const T> device_positions,
                                  std::span<const std::int64_t> device_ids);

    // Optional helper: gather distributed host results onto root in
    // lexicographic order. Non-root ranks return an empty NeighborList.
    NeighborList<T> gather(const Result<T>& result, int root,
                           std::int64_t max_bytes = std::numeric_limits<std::int64_t>::max());

    // Optional helper: gather distributed device results onto root in
    // lexicographic order without host coordinate/result round-trips.
    // Non-root ranks return an empty DeviceNeighborList.
    DeviceNeighborList<T>
    gather_device(const DeviceResult<T>& result, int root,
                  std::int64_t max_bytes = std::numeric_limits<std::int64_t>::max());

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

template <Coordinate T>
Plan<T> make_plan(MPI_Comm comm, Geometry<T> geometry, const SearchOptions& options,
                  CudaExecution execution = {}, Mode mode = Mode::spatial) {
    return Plan<T>(comm, geometry, options, execution, mode);
}

// Convenience one-shot Host+MPI distributed neighbor search.
template <Coordinate T>
Result<T> neighbor_list(MPI_Comm comm, std::type_identity_t<std::span<const T>> positions,
                        std::span<const std::int64_t> ids, Geometry<T> geometry,
                        const SearchOptions& options, CudaExecution execution = {},
                        Mode mode = Mode::spatial) {
    auto plan = make_plan(comm, geometry, options, execution, mode);
    return plan.search(positions, ids);
}

// Convenience one-shot GPU-resident+MPI distributed neighbor search.
template <Coordinate T>
DeviceResult<T> neighbor_list_device(MPI_Comm comm,
                                     std::type_identity_t<std::span<const T>> device_positions,
                                     std::span<const std::int64_t> device_ids, Geometry<T> geometry,
                                     const SearchOptions& options, CudaExecution execution = {},
                                     Mode mode = Mode::spatial) {
    auto plan = make_plan(comm, geometry, options, execution, mode);
    return plan.search_device(device_positions, device_ids);
}

template <Coordinate T> struct BatchResult {
    NeighborList<T> neighbors;
    std::vector<std::int64_t> structure_ids, first_atoms;
};

template <Coordinate T> struct DeviceBatchResult {
    DeviceNeighborList<T> neighbors;
    std::vector<std::int64_t> structure_ids, first_atoms;
};

// Only root supplies a valid host batch and one nonnegative unique ID per
// structure. Entire structures are assigned round-robin. Edges retain their
// supplied structure IDs and original concatenated atom indices.
template <Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm comm, int root, BatchView<T> batch,
                                std::span<const std::int64_t> ids, const SearchOptions& options,
                                CudaExecution execution = {});

// Root gets all edges in lexicographic order. Every other rank returns an
// empty result. max_bytes caps the root's receive and returned edge storage.
template <Coordinate T>
NeighborList<T> gather_batch(MPI_Comm comm, const BatchResult<T>& result, int root,
                             std::int64_t max_bytes = std::numeric_limits<std::int64_t>::max());

// GPU-resident whole-batch distribution: on root, batch.positions must point
// to CUDA device memory on (execution.device, execution.stream) while small
// per-structure metadata (offsets, cells, pbc, ids) resides on host. Returned
// neighbor arrays reside in CUDA device memory on each rank with no host
// coordinate/result round-trips. Requires CUDA-aware MPI when size > 1.
template <Coordinate T>
DeviceBatchResult<T> distribute_batch_device(MPI_Comm comm, int root, BatchView<T> batch,
                                             std::span<const std::int64_t> ids,
                                             const SearchOptions& options,
                                             CudaExecution execution = {});

// Root gets all device edges in lexicographic order without host round-trips.
// Every other rank returns an empty DeviceNeighborList.
template <Coordinate T>
DeviceNeighborList<T>
gather_batch_device(MPI_Comm comm, const DeviceBatchResult<T>& result, int root,
                    std::int64_t max_bytes = std::numeric_limits<std::int64_t>::max());

} // namespace tonari::mpi
