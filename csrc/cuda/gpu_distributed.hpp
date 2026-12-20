#pragma once

// MPI-agnostic GPU-resident distributed partitioning, halo generation, and
// input-rank edge routing primitives. Contains zero MPI header dependencies so
// all GPU kernels compile into tonari::cuda and are directly testable on GPU.

#include "exact_arithmetic.hpp"
#include <tonari/cuda.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace tonari::cuda_detail::dist {

template <Coordinate T> struct AtomPacket {
    std::int64_t id{};
    std::int64_t origin_rank{};
    std::int64_t origin_slot{};
    T pos[3]{};
    T pad{};
};

template <Coordinate T> struct TargetPacket {
    std::int64_t id{};
    std::int64_t wrap[3]{};
    std::int64_t image[3]{};
    T pos[3]{};
    T pad{};
};

template <Coordinate T> struct EdgePacket {
    std::int64_t structure{};
    std::int64_t source{};
    std::int64_t target{};
    std::int64_t source_input_slot{};
    std::int32_t shift[3]{};
    std::int32_t pad{};
    T vec[3]{};
    T dist{};
};

static_assert(sizeof(AtomPacket<float>) == 40 && sizeof(AtomPacket<double>) == 56);
static_assert(sizeof(TargetPacket<float>) == 72 && sizeof(TargetPacket<double>) == 88);
static_assert(sizeof(EdgePacket<float>) == 64 && sizeof(EdgePacket<double>) == 80);

template <class Packet> struct DeviceBuckets {
    DeviceArray<Packet> data;
    std::vector<std::int64_t> counts;
};

struct ScaledInverse {
    double lo[3][3]{};
    double hi[3][3]{};
    double mid[3][3]{};
    int exp[3]{};
    std::uint8_t active[3]{};
};

struct ChartBounds {
    std::array<double, 3> lower{};
    std::array<double, 3> upper{};
};

template <Coordinate T> struct SpatialShard {
    DeviceArray<T> positions;
    DeviceArray<std::int64_t> ids;
    DeviceArray<std::int64_t> wraps;
    DeviceArray<std::int32_t> origin_rank;
    DeviceArray<std::int64_t> origin_slot;
    DeviceArray<double> chart_lo;
    DeviceArray<double> chart_hi;
    ChartBounds bounds{};
    std::size_t count{};
};

template <Coordinate T> struct UnpackedTargets {
    DeviceArray<T> positions;
    DeviceArray<std::int64_t> ids;
    DeviceArray<std::int64_t> wraps;
    DeviceArray<std::int64_t> images;
    std::size_t count{};
};

struct EdgeRoutingPlan {
    DeviceArray<std::int32_t> dest_rank;
    DeviceArray<std::int64_t> source_input_slot;
    std::vector<std::int64_t> counts;
    bool has_remote_edges = false;
};

ScaledInverse make_scaled_inverse(const std::array<std::array<tonari::detail::Interval, 3>, 3>& inv,
                                  const std::array<bool, 3>& active);

template <Coordinate T>
void validate_device_shard(std::span<const T> d_positions, std::span<const std::int64_t> d_ids,
                           int device, cudaStream_t stream);

DeviceBuckets<std::int64_t> bucket_ids_by_rank_device(std::span<const std::int64_t> d_ids,
                                                      int ranks, int device, cudaStream_t stream);

void check_unique_ids_device(const std::int64_t* d_ids, std::size_t count, int device,
                             cudaStream_t stream);

template <Coordinate T>
ChartBounds compute_chart_bounds_device(std::span<const T> d_positions, const ScaledInverse& inv,
                                        int device, cudaStream_t stream);

template <Coordinate T>
DeviceBuckets<AtomPacket<T>>
bucket_atoms_for_migration_device(std::span<const T> d_positions,
                                  std::span<const std::int64_t> d_ids, int rank, int ranks,
                                  bool replicated, int split_axis, std::span<const double> cuts,
                                  const ScaledInverse& inv, int device, cudaStream_t stream);

template <Coordinate T>
SpatialShard<T> unpack_migrated_atoms_device(const AtomPacket<T>* d_packets, std::size_t count,
                                             const ScaledInverse& inv, int device,
                                             cudaStream_t stream);

template <Coordinate T>
DeviceBuckets<TargetPacket<T>> build_halo_packets_device(
    const SpatialShard<T>& shard, int ranks, std::span<const int> rank_nonempty,
    std::span<const double> all_rank_bounds_6, const ScaledInverse& inv,
    const std::array<double, 3>& reach, std::int64_t image_budget, int device, cudaStream_t stream);

template <Coordinate T>
UnpackedTargets<T> unpack_target_packets_device(const TargetPacket<T>* d_packets, std::size_t count,
                                                int device, cudaStream_t stream);

template <Coordinate T>
EdgeRoutingPlan analyze_edge_destinations_device(const DeviceNeighborList<T>& local_edges,
                                                 const SpatialShard<T>& shard, int my_rank,
                                                 int ranks, int device, cudaStream_t stream);

template <Coordinate T>
DeviceArray<EdgePacket<T>>
pack_routed_edges_device(const DeviceNeighborList<T>& local_edges, const EdgeRoutingPlan& plan,
                         bool need_vectors, bool need_distances, int device, cudaStream_t stream);

template <Coordinate T>
void unpack_and_sort_edge_packets_device(const EdgePacket<T>* d_packets, std::size_t count,
                                         bool need_vectors, bool need_distances, Ordering ordering,
                                         int device, cudaStream_t stream,
                                         DeviceNeighborList<T>& out_neighbors,
                                         DeviceArray<std::int64_t>& out_source_input_slot);

template <Coordinate T>
void sort_device_edges_with_slots(DeviceNeighborList<T>& neighbors,
                                  DeviceArray<std::int64_t>& source_input_slot, Ordering ordering,
                                  int device, cudaStream_t stream);

template <Coordinate T>
DeviceArray<EdgePacket<T>> pack_device_edges_for_gather(const DeviceNeighborList<T>& neighbors,
                                                        bool need_vectors, bool need_distances,
                                                        int device, cudaStream_t stream);

template <Coordinate T>
void remap_batch_edges_device(DeviceNeighborList<T>& neighbors,
                              std::span<const std::int64_t> structure_ids,
                              std::span<const std::int64_t> first_atoms,
                              std::span<const std::int64_t> local_offsets, int device,
                              cudaStream_t stream);

} // namespace tonari::cuda_detail::dist
