#pragma once

#include <mpi.h>
#include <tonari/neighbor_list.hpp>

#ifdef TONARI_MPI_WITH_CUDA
#include <tonari/cuda.hpp>
#endif

#include <cstddef>
#include <memory>

namespace tonari::mpi {

class MpiError : public SearchError {
public:
    using SearchError::SearchError;
};

enum class Mode { replicated, spatial };

template<Coordinate T>
struct Geometry {
    std::array<T, 9> cell{};
    std::array<std::uint8_t, 3> pbc{};
};

struct Origin {
    int rank;
    std::int64_t slot;
};

template<Coordinate T> class Plan;

template<Coordinate T>
class OwnedAtoms {
public:
    // Update Cartesian positions in place between builds. MPI keeps IDs and
    // provenance aligned; call distribute for insertion, deletion, or reordering.
    std::span<T> positions() { return positions_; }
    std::span<const T> positions() const { return positions_; }
    std::span<const std::int64_t> ids() const { return ids_; }
    std::span<const Origin> original_locations() const { return original_; }
    std::span<const Origin> previous_locations() const { return previous_; }
    std::uint64_t epoch() const { return epoch_; }

private:
    friend class Plan<T>;
    std::vector<T> positions_;
    std::vector<std::int64_t> ids_;
    std::vector<Origin> original_, previous_;
    std::weak_ptr<const void> plan_;
    std::uint64_t epoch_{};
};

struct TargetImage {
    std::int64_t id;
    Origin owner;
    std::array<std::int64_t, 3> wrap, image;
};

struct RankMetrics {
    std::int64_t owned_atoms{}, target_images{}, remote_target_images{};
    std::int64_t halo_bytes_sent{}, halo_bytes_received{};
    std::int64_t host_halo_storage_bytes{}, host_owned_storage_bytes{};
    std::int64_t host_result_storage_bytes{}, host_halo_transport_bytes{};
    double wall_seconds{}, max_rank_wall_seconds{};
};

template<Coordinate T>
struct Result {
    NeighborList<T> neighbors;
    std::vector<std::int64_t> owned_ids, row_offsets;
    std::vector<std::int64_t> source_local, target_local;
    std::vector<TargetImage> targets;
    std::vector<std::array<T, 3>> target_positions;
    RankMetrics metrics;
    std::uint64_t epoch{};

private:
    friend class Plan<T>;
    std::weak_ptr<const void> plan_;
};

// Collective plan over a duplicate of an application-owned intracommunicator.
// Calls complete MPI traffic and any CUDA writes before return. CPU and CUDA
// plans borrow host input spans. Keep the plan alive through all collectives
// and destroy it on every rank before MPI_Finalize. Use one caller at a time.
template<Coordinate T>
class Plan {
public:
    Plan(MPI_Comm, Geometry<T>, const SearchOptions&, CpuExecution,
         Mode = Mode::spatial);
#ifdef TONARI_MPI_WITH_CUDA
    Plan(MPI_Comm, Geometry<T>, const SearchOptions&, CudaExecution,
         Mode = Mode::spatial);
#endif
    ~Plan();
    Plan(Plan&&) noexcept;
    Plan& operator=(Plan&&) = delete;

    OwnedAtoms<T> distribute(std::span<const T> positions,
                             std::span<const std::int64_t> ids);

    // Atom migration updates layout on success. As with distribute, the next
    // call must use the returned layout epoch. Failures leave the layout intact.
    Result<T> build(OwnedAtoms<T>& layout);
    NeighborList<T> gather(const Result<T>& result, int root,
                           std::int64_t max_bytes = INT64_MAX);

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

template<Coordinate T, class Execution>
Plan<T> make_plan(MPI_Comm comm, Geometry<T> geometry, const SearchOptions& options,
                  Execution execution, Mode mode = Mode::spatial) {
    return Plan<T>(comm, geometry, options, execution, mode);
}

template<Coordinate T>
struct BatchResult {
    NeighborList<T> neighbors;
    std::vector<std::int64_t> structure_ids, first_atoms;
};

// Only root supplies a valid batch and one nonnegative unique ID per
// structure. Entire structures are assigned round-robin. Edges retain their
// supplied structure IDs and original concatenated atom indices. All input
// buffers live on the host, including when execution is CUDA.
template<Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm, int root, BatchView<T>, std::span<const std::int64_t> ids,
                                const SearchOptions&, CpuExecution = {});
#ifdef TONARI_MPI_WITH_CUDA
template<Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm, int root, BatchView<T>, std::span<const std::int64_t> ids,
                                const SearchOptions&, CudaExecution);
#endif

// Root gets all edges in lexicographic order. Every other rank returns an
// empty result. max_bytes caps the root's receive and returned edge storage.
template<Coordinate T>
NeighborList<T> gather_batch(MPI_Comm, const BatchResult<T>&, int root,
                             std::int64_t max_bytes = INT64_MAX);

} // namespace tonari::mpi
