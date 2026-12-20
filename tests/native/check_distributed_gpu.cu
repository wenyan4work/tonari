#include "gpu_distributed.hpp"
#include "partition.hpp"

#include <tonari/cuda.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace tonari;
using namespace tonari::cuda_detail::dist;
using tonari::detail::FloatingEnvironment;
using tonari::detail::Interval;
using tonari::detail::Partition;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_cuda(cudaError_t status, const char* message) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
    }
}

template <class ErrorType, class Fn> void expect_throw(Fn&& fn, const char* message) {
    bool caught = false;
    try {
        fn();
    } catch (const ErrorType&) {
        caught = true;
    }
    check(caught, message);
}

template <class Packet>
DeviceArray<Packet> alloc_dev(std::size_t count, int device, cudaStream_t stream) {
    if (count == 0U) {
        return DeviceArray<Packet>(nullptr, 0U, 0U, device, stream, false);
    }
    bool async_pool = false;
    void* raw = tonari::cuda_detail::allocate_device_bytes(count * sizeof(Packet), device, stream,
                                                           async_pool);
    return DeviceArray<Packet>(static_cast<Packet*>(raw), count, count, device, stream, async_pool);
}

// Simulate MPI_Alltoallv across `ranks` ranks purely in CUDA device memory
// using device-to-device cudaMemcpyAsync.
template <class Packet>
std::vector<DeviceArray<Packet>> alltoall_device(const std::vector<DeviceBuckets<Packet>>& send,
                                                 int ranks, int device, cudaStream_t stream) {
    std::vector<std::size_t> recv_totals(static_cast<std::size_t>(ranks), 0U);
    for (int src = 0; src < ranks; ++src) {
        check(send[static_cast<std::size_t>(src)].counts.size() == static_cast<std::size_t>(ranks),
              "alltoall send bucket count size mismatch");
        for (int dst = 0; dst < ranks; ++dst) {
            recv_totals[static_cast<std::size_t>(dst)] += static_cast<std::size_t>(
                send[static_cast<std::size_t>(src)].counts[static_cast<std::size_t>(dst)]);
        }
    }
    std::vector<DeviceArray<Packet>> recv;
    recv.reserve(static_cast<std::size_t>(ranks));
    for (int dst = 0; dst < ranks; ++dst) {
        recv.push_back(
            alloc_dev<Packet>(recv_totals[static_cast<std::size_t>(dst)], device, stream));
    }
    std::vector<std::size_t> recv_cursors(static_cast<std::size_t>(ranks), 0U);
    for (int src = 0; src < ranks; ++src) {
        std::size_t send_offset = 0U;
        const auto& bucket = send[static_cast<std::size_t>(src)];
        for (int dst = 0; dst < ranks; ++dst) {
            const auto cnt = static_cast<std::size_t>(bucket.counts[static_cast<std::size_t>(dst)]);
            if (cnt > 0U) {
                check_cuda(cudaMemcpyAsync(recv[static_cast<std::size_t>(dst)].data() +
                                               recv_cursors[static_cast<std::size_t>(dst)],
                                           bucket.data.data() + send_offset, cnt * sizeof(Packet),
                                           cudaMemcpyDeviceToDevice, stream),
                           "simulate MPI_Alltoallv D2D copy");
                recv_cursors[static_cast<std::size_t>(dst)] += cnt;
                send_offset += cnt;
            }
        }
        check(send_offset == bucket.data.size(), "alltoall send bucket total mismatch");
    }
    return recv;
}

template <Coordinate T> struct FullEdge {
    Edge edge;
    std::array<T, 3> vec{};
    T dist{};
};

template <Coordinate T>
std::array<double, 3> compute_certified_reach(const Partition& partition, double cutoff) {
    const FloatingEnvironment env;
    const auto& inv = partition.inverse_bounds();
    std::array<double, 3> reach{};
    for (int a = 0; a < 3; ++a) {
        Interval norm;
        for (int c = 0; c < 3; ++c) {
            norm = norm + Interval(tonari::detail::magnitude(inv[c][a]));
        }
        const Interval r = Interval(cutoff) * norm;
        if (!tonari::detail::finite(r) || r.hi > std::numeric_limits<double>::max()) {
            reach[a] = std::numeric_limits<double>::infinity();
        } else {
            double hi = static_cast<double>(r.hi);
            if (static_cast<long double>(hi) < r.hi) {
                hi = std::nextafter(hi, std::numeric_limits<double>::infinity());
            }
            reach[a] = hi;
        }
    }
    return reach;
}

template <Coordinate T>
void verify_simulated_mpi_case(const std::vector<std::vector<T>>& rank_pos,
                               const std::vector<std::vector<std::int64_t>>& rank_ids,
                               const std::array<T, 9>& cell, const std::array<std::uint8_t, 3>& pbc,
                               const SearchOptions& options, bool replicated, cudaStream_t stream,
                               bool expect_fast_local_path = false,
                               bool check_cross_rank_seen = false) {
    const int ranks = static_cast<int>(rank_pos.size());
    check(ranks > 0 && rank_ids.size() == static_cast<std::size_t>(ranks),
          "invalid simulated rank count");

    // 1. Upload inputs per rank and validate on device.
    std::vector<DeviceArray<T>> d_pos;
    std::vector<DeviceArray<std::int64_t>> d_ids;
    d_pos.reserve(static_cast<std::size_t>(ranks));
    d_ids.reserve(static_cast<std::size_t>(ranks));
    bool any_nonempty = false;
    for (int r = 0; r < ranks; ++r) {
        d_pos.push_back(to_device<T>(rank_pos[static_cast<std::size_t>(r)], 0, stream));
        d_ids.push_back(to_device<std::int64_t>(rank_ids[static_cast<std::size_t>(r)], 0, stream));
        validate_device_shard<T>(
            std::span<const T>(d_pos.back().data(), d_pos.back().size()),
            std::span<const std::int64_t>(d_ids.back().data(), d_ids.back().size()), 0, stream);
        any_nonempty = any_nonempty || !d_ids.back().empty();
    }

    // 2. Global ID uniqueness check via bucket_ids_by_rank_device + D2D alltoall +
    // check_unique_ids.
    {
        std::vector<DeviceBuckets<std::int64_t>> id_buckets;
        id_buckets.reserve(static_cast<std::size_t>(ranks));
        for (int r = 0; r < ranks; ++r) {
            id_buckets.push_back(bucket_ids_by_rank_device(
                std::span<const std::int64_t>(d_ids[static_cast<std::size_t>(r)].data(),
                                              d_ids[static_cast<std::size_t>(r)].size()),
                ranks, 0, stream));
        }
        auto recv_ids = alltoall_device(id_buckets, ranks, 0, stream);
        for (int r = 0; r < ranks; ++r) {
            check_unique_ids_device(recv_ids[static_cast<std::size_t>(r)].data(),
                                    recv_ids[static_cast<std::size_t>(r)].size(), 0, stream);
        }
    }

    // 3. Domain chart bounds, cuts, migration, halo, explicit search, and input-rank edge routing.
    std::vector<DeviceNeighborList<T>> final_edges(static_cast<std::size_t>(ranks));
    std::vector<DeviceArray<std::int64_t>> final_slots(static_cast<std::size_t>(ranks));

    if (any_nonempty) {
        std::array<double, 9> cell_d{};
        for (int i = 0; i < 9; ++i) {
            cell_d[static_cast<std::size_t>(i)] = static_cast<double>(cell[i]);
        }
        const std::array<bool, 3> active{pbc[0] != 0, pbc[1] != 0, pbc[2] != 0};
        const Partition partition(cell_d, active);
        const ScaledInverse inv = make_scaled_inverse(partition.inverse_bounds(), active);

        std::array<double, 3> lower{std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::infinity()};
        std::array<double, 3> upper{-std::numeric_limits<double>::infinity(),
                                    -std::numeric_limits<double>::infinity(),
                                    -std::numeric_limits<double>::infinity()};
        for (int r = 0; r < ranks; ++r) {
            const ChartBounds b = compute_chart_bounds_device<T>(
                std::span<const T>(d_pos[static_cast<std::size_t>(r)].data(),
                                   d_pos[static_cast<std::size_t>(r)].size()),
                inv, 0, stream);
            for (int a = 0; a < 3; ++a) {
                lower[a] = std::min(lower[a], b.lower[a]);
                upper[a] = std::max(upper[a], b.upper[a]);
            }
        }
        int split_axis = 0;
        long double longest = -1.0L;
        for (int a = 0; a < 3; ++a) {
            if (active[a]) {
                lower[a] = 0.0;
                upper[a] = 1.0;
            }
            const double* row = partition.basis().data() + 3 * a;
            const long double len =
                std::hypot(static_cast<long double>(row[0]), static_cast<long double>(row[1]),
                           static_cast<long double>(row[2])) *
                (static_cast<long double>(upper[a]) - static_cast<long double>(lower[a]));
            if (len > longest) {
                longest = len;
                split_axis = a;
            }
        }
        std::vector<double> cuts;
        if (!replicated && ranks > 1) {
            cuts.resize(static_cast<std::size_t>(ranks) + 1U);
            for (int i = 0; i <= ranks; ++i) {
                cuts[static_cast<std::size_t>(i)] =
                    std::lerp(lower[split_axis], upper[split_axis], double(i) / ranks);
            }
        }

        // Migrate atoms.
        std::vector<DeviceBuckets<AtomPacket<T>>> mig_send;
        mig_send.reserve(static_cast<std::size_t>(ranks));
        for (int r = 0; r < ranks; ++r) {
            mig_send.push_back(bucket_atoms_for_migration_device<T>(
                std::span<const T>(d_pos[static_cast<std::size_t>(r)].data(),
                                   d_pos[static_cast<std::size_t>(r)].size()),
                std::span<const std::int64_t>(d_ids[static_cast<std::size_t>(r)].data(),
                                              d_ids[static_cast<std::size_t>(r)].size()),
                r, ranks, replicated, split_axis, cuts, inv, 0, stream));
        }
        auto mig_recv = alltoall_device(mig_send, ranks, 0, stream);

        std::vector<SpatialShard<T>> shards;
        shards.reserve(static_cast<std::size_t>(ranks));
        std::vector<int> rank_nonempty(static_cast<std::size_t>(ranks), 0);
        std::vector<double> all_bounds_6(static_cast<std::size_t>(ranks) * 6U, 0.0);
        for (int r = 0; r < ranks; ++r) {
            shards.push_back(unpack_migrated_atoms_device<T>(
                mig_recv[static_cast<std::size_t>(r)].data(),
                mig_recv[static_cast<std::size_t>(r)].size(), inv, 0, stream));
            const auto& sh = shards.back();
            if (sh.count > 0U) {
                rank_nonempty[static_cast<std::size_t>(r)] = 1;
                for (int a = 0; a < 3; ++a) {
                    all_bounds_6[static_cast<std::size_t>(6 * r + a)] = sh.bounds.lower[a];
                    all_bounds_6[static_cast<std::size_t>(6 * r + 3 + a)] = sh.bounds.upper[a];
                }
            }
        }

        // Build halo packets and exchange.
        const auto reach = compute_certified_reach<T>(partition, options.cutoff);
        std::vector<DeviceBuckets<TargetPacket<T>>> halo_send;
        halo_send.reserve(static_cast<std::size_t>(ranks));
        for (int r = 0; r < ranks; ++r) {
            halo_send.push_back(build_halo_packets_device<T>(
                shards[static_cast<std::size_t>(r)], ranks, rank_nonempty, all_bounds_6, inv, reach,
                options.budget.images, 0, stream));
        }
        auto halo_recv = alltoall_device(halo_send, ranks, 0, stream);

        std::vector<UnpackedTargets<T>> targets;
        targets.reserve(static_cast<std::size_t>(ranks));
        for (int r = 0; r < ranks; ++r) {
            targets.push_back(unpack_target_packets_device<T>(
                halo_recv[static_cast<std::size_t>(r)].data(),
                halo_recv[static_cast<std::size_t>(r)].size(), 0, stream));
        }

        // Local GPU-resident explicit search + edge destination analysis.
        std::vector<DeviceNeighborList<T>> local_edges;
        std::vector<EdgeRoutingPlan> plans;
        local_edges.reserve(static_cast<std::size_t>(ranks));
        plans.reserve(static_cast<std::size_t>(ranks));
        bool any_remote = false;
        SearchOptions local_opt = options;
        local_opt.ordering = Ordering::unspecified;
        for (int r = 0; r < ranks; ++r) {
            const auto& sh = shards[static_cast<std::size_t>(r)];
            const auto& tg = targets[static_cast<std::size_t>(r)];
            ExplicitImages<T> view{
                std::span<const T>(sh.positions.data(), sh.positions.size()),
                std::span<const std::int64_t>(sh.ids.data(), sh.ids.size()),
                std::span<const std::int64_t>(sh.wraps.data(), sh.wraps.size()),
                std::span<const T>(tg.positions.data(), tg.positions.size()),
                std::span<const std::int64_t>(tg.ids.data(), tg.ids.size()),
                std::span<const std::int64_t>(tg.wraps.data(), tg.wraps.size()),
                std::span<const std::int64_t>(tg.images.data(), tg.images.size()),
                cell};
            local_edges.push_back(search_explicit_images_device<T>(
                view, local_opt, CudaExecution{0, stream, PositionMemory::device}));
            plans.push_back(
                analyze_edge_destinations_device<T>(local_edges.back(), sh, r, ranks, 0, stream));
            any_remote = any_remote || plans.back().has_remote_edges;
        }
        if (expect_fast_local_path) {
            check(!any_remote, "expected fast local-only path with zero remote edges");
        }

        // Route edges back to input ranks (or take fast local path).
        if (!any_remote) {
            for (int r = 0; r < ranks; ++r) {
                sort_device_edges_with_slots<T>(
                    local_edges[static_cast<std::size_t>(r)],
                    plans[static_cast<std::size_t>(r)].source_input_slot, options.ordering, 0,
                    stream);
                final_edges[static_cast<std::size_t>(r)] =
                    std::move(local_edges[static_cast<std::size_t>(r)]);
                final_slots[static_cast<std::size_t>(r)] =
                    std::move(plans[static_cast<std::size_t>(r)].source_input_slot);
            }
        } else {
            std::vector<DeviceBuckets<EdgePacket<T>>> edge_send;
            edge_send.reserve(static_cast<std::size_t>(ranks));
            for (int r = 0; r < ranks; ++r) {
                DeviceBuckets<EdgePacket<T>> b;
                b.data = pack_routed_edges_device<T>(local_edges[static_cast<std::size_t>(r)],
                                                     plans[static_cast<std::size_t>(r)],
                                                     options.vectors, options.distances, 0, stream);
                b.counts = plans[static_cast<std::size_t>(r)].counts;
                edge_send.push_back(std::move(b));
            }
            auto edge_recv = alltoall_device(edge_send, ranks, 0, stream);
            for (int r = 0; r < ranks; ++r) {
                const Diagnostics saved_diag = local_edges[static_cast<std::size_t>(r)].diagnostics;
                final_edges[static_cast<std::size_t>(r)].diagnostics = saved_diag;
                unpack_and_sort_edge_packets_device<T>(
                    edge_recv[static_cast<std::size_t>(r)].data(),
                    edge_recv[static_cast<std::size_t>(r)].size(), options.vectors,
                    options.distances, options.ordering, 0, stream,
                    final_edges[static_cast<std::size_t>(r)],
                    final_slots[static_cast<std::size_t>(r)]);
                check(final_edges[static_cast<std::size_t>(r)].diagnostics.candidates ==
                              saved_diag.candidates &&
                          final_edges[static_cast<std::size_t>(r)].diagnostics.gpu_search_ns ==
                              saved_diag.gpu_search_ns,
                      "unpack_and_sort_edge_packets_device failed to preserve diagnostics");
            }
        }
    }

    // 4. Build single-GPU reference by sorting all atoms by ascending global ID so
    // half_list canonical comparison matches global ID ordering identically.
    struct AtomRec {
        std::int64_t id;
        int owner_rank;
        std::int64_t owner_slot;
        std::array<T, 3> pos;
    };
    std::vector<AtomRec> all_atoms;
    std::map<std::int64_t, std::pair<int, std::int64_t>> id_owner;
    for (int r = 0; r < ranks; ++r) {
        const auto& ids = rank_ids[static_cast<std::size_t>(r)];
        const auto& pos = rank_pos[static_cast<std::size_t>(r)];
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            all_atoms.push_back(AtomRec{ids[slot],
                                        r,
                                        static_cast<std::int64_t>(slot),
                                        {pos[3 * slot], pos[3 * slot + 1], pos[3 * slot + 2]}});
            id_owner[ids[slot]] = {r, static_cast<std::int64_t>(slot)};
        }
    }
    std::ranges::sort(all_atoms, {}, &AtomRec::id);

    std::vector<T> ref_pos;
    ref_pos.reserve(3U * all_atoms.size());
    for (const auto& atom : all_atoms) {
        ref_pos.push_back(atom.pos[0]);
        ref_pos.push_back(atom.pos[1]);
        ref_pos.push_back(atom.pos[2]);
    }
    const std::array<std::int64_t, 2> ref_offsets{0, static_cast<std::int64_t>(all_atoms.size())};
    SearchOptions ref_opt = options;
    ref_opt.ordering = Ordering::lexicographic;
    const auto ref = neighbor_list<T>(BatchView<T>{ref_pos, ref_offsets, cell, pbc}, ref_opt,
                                      CudaExecution{0, stream});

    std::vector<FullEdge<T>> expected;
    expected.reserve(ref.edges.size());
    for (std::size_t i = 0; i < ref.edges.size(); ++i) {
        Edge e = ref.edges[i];
        e.source = all_atoms[static_cast<std::size_t>(e.source)].id;
        e.target = all_atoms[static_cast<std::size_t>(e.target)].id;
        FullEdge<T> fe{e, {}, T{0}};
        if (options.vectors) {
            fe.vec = ref.vectors[i];
        }
        if (options.distances) {
            fe.dist = ref.distances[i];
        }
        expected.push_back(fe);
    }
    std::ranges::sort(expected, {}, &FullEdge<T>::edge);

    // 5. Verify per-rank input ownership, source_input_slot, ordering, cross-rank edges,
    // and disjoint union equality with zero duplicates.
    std::vector<FullEdge<T>> distributed_union;
    bool saw_cross_rank = false;
    for (int r = 0; r < ranks; ++r) {
        const auto& dl = final_edges[static_cast<std::size_t>(r)];
        const auto h_struct = to_host(dl.structure);
        const auto h_src = to_host(dl.source);
        const auto h_dst = to_host(dl.target);
        const auto h_sh = to_host(dl.shifts);
        const auto h_vec = to_host(dl.vectors);
        const auto h_dist = to_host(dl.distances);
        const auto h_slot = to_host(final_slots[static_cast<std::size_t>(r)]);

        check(h_struct.size() == dl.edge_count && h_src.size() == dl.edge_count &&
                  h_dst.size() == dl.edge_count && h_sh.size() == 3U * dl.edge_count &&
                  h_slot.size() == dl.edge_count,
              "distributed edge array lengths inconsistent");
        check(h_vec.size() == (options.vectors ? 3U * dl.edge_count : 0U),
              "distributed vectors length mismatch");
        check(h_dist.size() == (options.distances ? dl.edge_count : 0U),
              "distributed distances length mismatch");

        for (std::size_t i = 0; i < dl.edge_count; ++i) {
            const Edge e{h_struct[i],
                         h_src[i],
                         h_dst[i],
                         {h_sh[3 * i + 0], h_sh[3 * i + 1], h_sh[3 * i + 2]}};
            // (a) Input-rank ownership and source_input_slot check.
            const auto src_it = id_owner.find(e.source);
            check(src_it != id_owner.end(), "distributed edge source ID unknown");
            check(src_it->second.first == r,
                  "edge returned on wrong rank (does not match source input rank)");
            check(src_it->second.second == h_slot[i],
                  "source_input_slot does not match caller input index on rank");
            check(rank_ids[static_cast<std::size_t>(r)][static_cast<std::size_t>(h_slot[i])] ==
                      e.source,
                  "rank_ids[source_input_slot] != edge.source");

            const auto dst_it = id_owner.find(e.target);
            check(dst_it != id_owner.end(), "distributed edge target ID unknown");
            if (dst_it->second.first != r) {
                saw_cross_rank = true;
            }

            // Ordering check.
            if (i > 0U) {
                const Edge prev{
                    h_struct[i - 1],
                    h_src[i - 1],
                    h_dst[i - 1],
                    {h_sh[3 * (i - 1) + 0], h_sh[3 * (i - 1) + 1], h_sh[3 * (i - 1) + 2]}};
                if (options.ordering == Ordering::source) {
                    check(std::tie(prev.structure, prev.source) <= std::tie(e.structure, e.source),
                          "Ordering::source violated on rank");
                } else if (options.ordering == Ordering::lexicographic) {
                    check(prev < e, "Ordering::lexicographic violated or duplicate edge on rank");
                }
            }

            FullEdge<T> fe{e, {}, T{0}};
            if (options.vectors) {
                fe.vec = {h_vec[3 * i + 0], h_vec[3 * i + 1], h_vec[3 * i + 2]};
            }
            if (options.distances) {
                fe.dist = h_dist[i];
            }
            distributed_union.push_back(fe);
        }
    }
    if (check_cross_rank_seen) {
        check(saw_cross_rank, "test case expected cross-rank target edges");
    }

    std::ranges::sort(distributed_union, {}, &FullEdge<T>::edge);
    check(distributed_union.size() == expected.size(),
          "distributed union edge count differs from single-GPU reference");
    const T tol = T{32} * std::numeric_limits<T>::epsilon();
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (i > 0U) {
            check(distributed_union[i - 1].edge < distributed_union[i].edge,
                  "duplicate edge in distributed union");
        }
        check(distributed_union[i].edge == expected[i].edge,
              "distributed edge key differs from single-GPU reference");
        if (options.vectors) {
            for (int c = 0; c < 3; ++c) {
                const T scale = std::max<T>(
                    {T{1}, std::abs(expected[i].vec[c]), static_cast<T>(options.cutoff)});
                check(std::abs(distributed_union[i].vec[c] - expected[i].vec[c]) <= tol * scale,
                      "distributed vector differs from single-GPU reference");
            }
        }
        if (options.distances) {
            const T scale =
                std::max<T>({T{1}, std::abs(expected[i].dist), static_cast<T>(options.cutoff)});
            check(std::abs(distributed_union[i].dist - expected[i].dist) <= tol * scale,
                  "distributed distance differs from single-GPU reference");
        }
    }

    // 6. Verify pack_device_edges_for_gather + D2D gather to root 0 + lex unpack.
    {
        std::vector<DeviceBuckets<EdgePacket<T>>> g_send(static_cast<std::size_t>(ranks));
        for (int r = 0; r < ranks; ++r) {
            g_send[static_cast<std::size_t>(r)].counts.assign(static_cast<std::size_t>(ranks), 0);
            g_send[static_cast<std::size_t>(r)].counts[0] =
                static_cast<std::int64_t>(final_edges[static_cast<std::size_t>(r)].edge_count);
            g_send[static_cast<std::size_t>(r)].data =
                pack_device_edges_for_gather<T>(final_edges[static_cast<std::size_t>(r)],
                                                options.vectors, options.distances, 0, stream);
        }
        auto g_recv = alltoall_device(g_send, ranks, 0, stream);
        DeviceNeighborList<T> gathered;
        DeviceArray<std::int64_t> gathered_slots;
        unpack_and_sort_edge_packets_device<T>(g_recv[0].data(), g_recv[0].size(), options.vectors,
                                               options.distances, Ordering::lexicographic, 0,
                                               stream, gathered, gathered_slots);
        check(gathered.edge_count == expected.size(),
              "gathered device edge count differs from reference");
        const auto gs = to_host(gathered.source);
        const auto gt = to_host(gathered.target);
        const auto gsh = to_host(gathered.shifts);
        const auto gv = to_host(gathered.vectors);
        const auto gd = to_host(gathered.distances);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(gs[i] == expected[i].edge.source && gt[i] == expected[i].edge.target &&
                      gsh[3 * i + 0] == expected[i].edge.shift[0] &&
                      gsh[3 * i + 1] == expected[i].edge.shift[1] &&
                      gsh[3 * i + 2] == expected[i].edge.shift[2],
                  "gathered edge key mismatch");
            if (options.vectors) {
                for (int c = 0; c < 3; ++c) {
                    const T scale = std::max<T>(
                        {T{1}, std::abs(expected[i].vec[c]), static_cast<T>(options.cutoff)});
                    check(std::abs(gv[3 * i + c] - expected[i].vec[c]) <= tol * scale,
                          "gathered vector mismatch");
                }
            }
            if (options.distances) {
                const T scale =
                    std::max<T>({T{1}, std::abs(expected[i].dist), static_cast<T>(options.cutoff)});
                check(std::abs(gd[i] - expected[i].dist) <= tol * scale,
                      "gathered distance mismatch");
            }
        }
    }
}

template <Coordinate T>
void split_unsorted_across_ranks(const std::vector<std::array<T, 3>>& pts,
                                 const std::vector<std::int64_t>& ids, int ranks,
                                 std::vector<std::vector<T>>& rank_pos,
                                 std::vector<std::vector<std::int64_t>>& rank_ids,
                                 bool leave_one_empty = false) {
    rank_pos.assign(static_cast<std::size_t>(ranks), {});
    rank_ids.assign(static_cast<std::size_t>(ranks), {});
    const int active_ranks = (leave_one_empty && ranks > 1) ? ranks - 1 : ranks;
    // Deliberately scramble assignment across ranks and within each rank.
    // Multiplier 5 is coprime to 1, 2, 3, and 4 so every active rank gets atoms.
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const int r = static_cast<int>((i * 5U + 1U) % static_cast<std::size_t>(active_ranks));
        rank_pos[static_cast<std::size_t>(r)].push_back(pts[i][0]);
        rank_pos[static_cast<std::size_t>(r)].push_back(pts[i][1]);
        rank_pos[static_cast<std::size_t>(r)].push_back(pts[i][2]);
        rank_ids[static_cast<std::size_t>(r)].push_back(ids[i]);
    }
}

template <Coordinate T> void test_precision_suite(cudaStream_t stream) {
    // Skewed triclinic 3P crystal with unwrapped coordinates and sparse unsorted global IDs.
    const std::array<T, 9> skew_cell{T{3.2}, T{0.0},  T{0.0}, T{1.7}, T{2.9},
                                     T{0.0}, T{-0.9}, T{1.3}, T{2.7}};
    const std::vector<std::array<T, 3>> skew_pts{
        {T{0.1}, T{0.2}, T{0.3}},
        {T{1.5}, T{0.4}, T{0.5}},
        {T{2.8}, T{2.6}, T{2.4}},
        {T{3.2 * 17.0 + 0.3}, T{2.9 * -11.0 + 0.1}, T{2.7 * 9.0 + 0.2}},
        {T{1.7 * 5.0 + 1.1}, T{2.9 * 5.0 + 1.8}, T{0.9}},
        {T{-0.9 * 8.0 + 2.1}, T{1.3 * 8.0 + 0.5}, T{2.7 * 8.0 + 2.5}},
        {T{0.6}, T{2.1}, T{1.2}},
        {T{2.4}, T{1.1}, T{0.1}},
        {T{1.9}, T{2.4}, T{1.9}},
        {T{0.2}, T{0.9}, T{2.6}},
        {T{2.9}, T{0.2}, T{1.4}},
        {T{1.2}, T{1.7}, T{0.8}},
    };
    const std::vector<std::int64_t> sparse_ids{901, 4, 77, 12, 5000, 33, 0, 888, 19, 42, 650, 7};

    // Matrix over ranks 1..4, spatial vs replicated, half_list, include_self, orderings.
    for (const int ranks : {1, 2, 3, 4}) {
        std::vector<std::vector<T>> rpos;
        std::vector<std::vector<std::int64_t>> rids;
        split_unsorted_across_ranks(skew_pts, sparse_ids, ranks, rpos, rids, ranks == 4);

        for (const bool replicated : {false, true}) {
            for (const bool half : {false, true}) {
                for (const bool self : {false, true}) {
                    SearchOptions opt;
                    opt.cutoff = 2.6;
                    opt.half_list = half;
                    opt.include_self = self;
                    opt.vectors = true;
                    opt.distances = true;
                    opt.ordering = (ranks == 2 && !replicated)
                                       ? Ordering::unspecified
                                       : (half ? Ordering::source : Ordering::lexicographic);
                    verify_simulated_mpi_case<T>(rpos, rids, skew_cell, {1, 1, 1}, opt, replicated,
                                                 stream, false, ranks > 1);
                }
            }
        }
    }

    // Explicit check of all three Ordering modes with vectors/distances toggled off too,
    // plus optional Tensor Core acceleration across distributed shards.
    {
        std::vector<std::vector<T>> rpos;
        std::vector<std::vector<std::int64_t>> rids;
        split_unsorted_across_ranks(skew_pts, sparse_ids, 3, rpos, rids);
        for (const Ordering ord :
             {Ordering::unspecified, Ordering::source, Ordering::lexicographic}) {
            SearchOptions opt;
            opt.cutoff = 2.4;
            opt.vectors = false;
            opt.distances = false;
            opt.ordering = ord;
            verify_simulated_mpi_case<T>(rpos, rids, skew_cell, {1, 1, 1}, opt, false, stream,
                                         false, true);
        }
        for (const bool half : {false, true}) {
            SearchOptions tc_opt;
            tc_opt.cutoff = 2.4;
            tc_opt.algorithm = Algorithm::cell_list;
            tc_opt.tensor_core = true;
            tc_opt.half_list = half;
            tc_opt.vectors = true;
            tc_opt.distances = true;
            tc_opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<T>(rpos, rids, skew_cell, {1, 1, 1}, tc_opt, false, stream,
                                         false, true);
        }
    }

    // Partial periodicity: 0P, 1P (each axis), 2P (each pair), with multi-rank cross-rank targets.
    const std::array<std::array<std::uint8_t, 3>, 7> pbc_cases{{
        {0, 0, 0},
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1},
        {1, 1, 0},
        {1, 0, 1},
        {0, 1, 1},
    }};
    for (const auto& pbc : pbc_cases) {
        std::vector<std::vector<T>> rpos;
        std::vector<std::vector<std::int64_t>> rids;
        split_unsorted_across_ranks(skew_pts, sparse_ids, 3, rpos, rids);
        SearchOptions opt;
        opt.cutoff = 3.5;
        opt.half_list = true;
        opt.include_self = false;
        opt.vectors = true;
        opt.distances = true;
        opt.ordering = Ordering::lexicographic;
        verify_simulated_mpi_case<T>(rpos, rids, skew_cell, pbc, opt, false, stream, false, false);
    }

    // Multi-shell cutoff (> 2.5x cell edge, shifts beyond [-1, 1]^3 and nonzero self-images).
    {
        const std::array<T, 9> small_cell{T{1.0}, T{0.0}, T{0.0}, T{0.3}, T{1.0},
                                          T{0.0}, T{0.1}, T{0.2}, T{1.0}};
        const std::vector<std::array<T, 3>> small_pts{
            {T{0.0}, T{0.0}, T{0.0}},
            {T{0.5}, T{0.5}, T{0.5}},
            {T{5.2}, T{-3.7}, T{2.1}},
            {T{0.8}, T{0.1}, T{0.9}},
        };
        const std::vector<std::int64_t> small_ids{55, 10, 99, 2};
        std::vector<std::vector<T>> rpos;
        std::vector<std::vector<std::int64_t>> rids;
        split_unsorted_across_ranks(small_pts, small_ids, 4, rpos, rids);
        for (const bool half : {false, true}) {
            SearchOptions opt;
            opt.cutoff = 2.75;
            opt.half_list = half;
            opt.include_self = !half;
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<T>(rpos, rids, small_cell, {1, 1, 1}, opt, false, stream,
                                         false, true);
        }
    }

    // Fast local-only path (!any_remote): inputs already spatially localized on ranks,
    // still exercising cross-rank target halos!
    {
        const std::array<T, 9> zero_cell{};
        const std::vector<std::vector<T>> local_pos{
            {T{0.0}, T{0.0}, T{0.0}, T{0.4}, T{0.1}, T{0.0}, T{0.9}, T{0.0}, T{0.0}},
            {T{1.2}, T{0.0}, T{0.0}, T{1.6}, T{0.2}, T{0.0}, T{2.0}, T{0.0}, T{0.0}},
        };
        const std::vector<std::vector<std::int64_t>> local_ids{
            {30, 10, 20},
            {60, 40, 50},
        };
        SearchOptions opt;
        opt.cutoff = 0.6;
        opt.half_list = false;
        opt.vectors = true;
        opt.distances = true;
        opt.ordering = Ordering::lexicographic;
        verify_simulated_mpi_case<T>(local_pos, local_ids, zero_cell, {0, 0, 0}, opt, false, stream,
                                     true, true);
    }

    // Extreme exponents: denorm_min in both 0P and 3P periodic cells!
    {
        const T dmin = std::numeric_limits<T>::denorm_min();
        // 0P denorm_min
        {
            const std::array<T, 9> zero_cell{};
            const std::vector<std::vector<T>> dpos{
                {T{0}, T{0}, T{0}, T{3} * dmin, T{0}, T{0}},
                {dmin, T{0}, T{0}, T{10} * dmin, T{0}, T{0}},
            };
            const std::vector<std::vector<std::int64_t>> dids{{7, 2}, {5, 1}};
            SearchOptions opt;
            opt.cutoff = std::same_as<T, float> ? 1.5 * static_cast<double>(dmin)
                                                : 2.0 * static_cast<double>(dmin);
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<T>(dpos, dids, zero_cell, {0, 0, 0}, opt, false, stream,
                                         false, true);
        }
        // 3P denorm_min cell (tests ScaledInverse with exp ~ +1072 for double / +147 for float!)
        {
            const T a = T{8} * dmin;
            const std::array<T, 9> tiny_cell{a, 0, 0, 0, a, 0, 0, 0, a};
            const std::vector<std::vector<T>> dpos{
                {T{0}, T{0}, T{0}},
                {T{7} * dmin, T{0}, T{0}},
                {T{1} * dmin, T{0}, T{0}},
            };
            const std::vector<std::vector<std::int64_t>> dids{{100}, {5}, {50}};
            SearchOptions opt;
            opt.cutoff = std::same_as<T, float> ? 1.5 * static_cast<double>(dmin)
                                                : 2.0 * static_cast<double>(dmin);
            opt.half_list = true;
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<T>(dpos, dids, tiny_cell, {1, 1, 1}, opt, false, stream,
                                         false, true);
        }
        // Large unwrapped periodic coordinates (10^6 lattice vectors) + exact shift reconstruction.
        if constexpr (std::same_as<T, double>) {
            const std::array<double, 9> ucell{3.0, 0.0, 0.0, 0.5, 3.0, 0.0, 0.0, 0.0, 3.0};
            const double big = 1048576.0;
            const std::vector<std::vector<double>> upos{
                {0.2, 0.2, 0.2, 3.0 * big + 0.5, 0.2, 0.2},
                {-3.0 * big + 0.3, 0.2, 0.2},
                {3.0 * big + 2.9, 0.2, 0.2},
            };
            const std::vector<std::vector<std::int64_t>> uids{{40, 10}, {20}, {30}};
            SearchOptions opt;
            opt.cutoff = 0.6;
            opt.half_list = true;
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<double>(upos, uids, ucell, {1, 1, 1}, opt, false, stream,
                                              false, true);
        }

        // Exact periodic lattice-boundary points (stress-tests fl != fh unclamped interval math).
        {
            const std::array<T, 9> bcell{T{3.0}, T{0.0},  T{0.0}, T{1.7}, T{2.9},
                                         T{0.0}, T{-0.9}, T{1.3}, T{2.7}};
            const std::vector<std::array<T, 3>> bpts{
                {T{0.0}, T{0.0}, T{0.0}},
                {T{3.0}, T{0.0}, T{0.0}},
                {std::nextafter(T{3.0}, T{0.0}), T{0.0}, T{0.0}},
                {std::nextafter(T{3.0}, T{4.0}), T{0.0}, T{0.0}},
                {T{1.7}, T{2.9}, T{0.0}},
                {T{3.0 + 1.7 - 0.9}, T{2.9 + 1.3}, T{2.7}},
                {T{-3.0}, T{0.0}, T{0.0}},
                {T{0.05}, T{0.0}, T{0.0}},
            };
            const std::vector<std::int64_t> bids{80, 10, 50, 20, 70, 30, 60, 40};
            std::vector<std::vector<T>> rpos;
            std::vector<std::vector<std::int64_t>> rids;
            split_unsorted_across_ranks(bpts, bids, 4, rpos, rids);
            for (const bool half : {false, true}) {
                SearchOptions opt;
                opt.cutoff = 0.2;
                opt.half_list = half;
                opt.vectors = true;
                opt.distances = true;
                opt.ordering = Ordering::lexicographic;
                verify_simulated_mpi_case<T>(rpos, rids, bcell, {1, 1, 1}, opt, false, stream,
                                             false, true);
            }
        }

        // 2^62 catastrophic cancellation across 2 ranks (exact boundary exclusion & inclusion).
        {
            const T width = std::ldexp(T{1}, 62);
            const std::array<T, 9> ccell{width, 0, 0, 0, 0, 0, 0, 0, 0};
            const std::vector<std::vector<T>> cpos{
                {T{0.25}, T{0}, T{0}},
                {width, T{0}, T{0}},
            };
            const std::vector<std::vector<std::int64_t>> cids{{15}, {3}};
            SearchOptions opt;
            opt.cutoff = 0.25; // exact boundary: strictly `<`, must yield 0 edges!
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<T>(cpos, cids, ccell, {1, 0, 0}, opt, false, stream, false,
                                         false);
            opt.cutoff = 0.5; // strictly inside: cross-rank edge with exact shift +/-1!
            verify_simulated_mpi_case<T>(cpos, cids, ccell, {1, 0, 0}, opt, false, stream, false,
                                         true);
        }

        // Subnormal/normal 0x1p-1022 ldexp boundary scaling test in FP64.
        if constexpr (std::same_as<T, double>) {
            const double huge_edge = 0x1p+1022;
            const std::array<double, 9> hcell{huge_edge, 0, 0, 0, 1, 0, 0, 0, 1};
            const std::vector<std::vector<double>> hpos{
                {0.0, 0.0, 0.0},
                {std::nextafter(1.0, 0.0), 0.0, 0.0},
            };
            const std::vector<std::vector<std::int64_t>> hids{{8}, {2}};
            SearchOptions opt;
            opt.cutoff = 1.0;
            opt.half_list = false;
            opt.vectors = true;
            opt.distances = true;
            opt.ordering = Ordering::lexicographic;
            verify_simulated_mpi_case<double>(hpos, hids, hcell, {1, 0, 0}, opt, false, stream,
                                              false, true);
        }
    }

    // Zero-width domain (all points share identical coordinates on split axis) and empty system.
    {
        const std::array<T, 9> zero_cell{};
        const std::vector<std::vector<T>> plane_pos{
            {T{5.0}, T{5.0}, T{5.0}},
            {T{5.0}, T{5.0}, T{5.0}},
            {T{5.0}, T{5.0}, T{5.0}},
        };
        const std::vector<std::vector<std::int64_t>> plane_ids{{9}, {3}, {6}};
        SearchOptions opt;
        opt.cutoff = 1.0;
        opt.vectors = true;
        opt.distances = true;
        opt.ordering = Ordering::lexicographic;
        verify_simulated_mpi_case<T>(plane_pos, plane_ids, zero_cell, {0, 0, 0}, opt, false, stream,
                                     false, true);

        const std::vector<std::vector<T>> empty_pos{{}, {}, {}};
        const std::vector<std::vector<std::int64_t>> empty_ids{{}, {}, {}};
        verify_simulated_mpi_case<T>(empty_pos, empty_ids, zero_cell, {0, 0, 0}, opt, false, stream,
                                     false, false);
    }
}

template <Coordinate T> void test_padding_zero_init(cudaStream_t stream) {
    const std::array<T, 6> pos{T{0.0}, T{0.0}, T{0.0}, T{0.5}, T{0.0}, T{0.0}};
    const std::array<std::int64_t, 2> ids{11, 22};
    auto d_pos = to_device<T>(pos, 0, stream);
    auto d_ids = to_device<std::int64_t>(ids, 0, stream);

    const std::array<double, 9> cell_d{2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0};
    const std::array<bool, 3> active{true, true, true};
    const Partition partition(cell_d, active);
    const ScaledInverse inv = make_scaled_inverse(partition.inverse_bounds(), active);

    auto atom_buckets = bucket_atoms_for_migration_device<T>(
        std::span<const T>(d_pos.data(), d_pos.size()),
        std::span<const std::int64_t>(d_ids.data(), d_ids.size()), 0, 1, true, 0, {}, inv, 0,
        stream);
    const auto h_atoms = to_host(atom_buckets.data);
    check(h_atoms.size() == 2U, "padding test atom count mismatch");
    const T zero_t{0};
    for (const auto& pkt : h_atoms) {
        check(std::memcmp(&pkt.pad, &zero_t, sizeof(T)) == 0, "AtomPacket pad not zeroed");
    }

    auto shard = unpack_migrated_atoms_device<T>(atom_buckets.data.data(), atom_buckets.data.size(),
                                                 inv, 0, stream);
    const std::array<int, 1> nonempty{1};
    const std::array<double, 6> bounds_6{shard.bounds.lower[0], shard.bounds.lower[1],
                                         shard.bounds.lower[2], shard.bounds.upper[0],
                                         shard.bounds.upper[1], shard.bounds.upper[2]};
    const auto reach = compute_certified_reach<T>(partition, 1.0);
    auto halo =
        build_halo_packets_device<T>(shard, 1, nonempty, bounds_6, inv, reach, 1000, 0, stream);
    const auto h_targets = to_host(halo.data);
    check(!h_targets.empty(), "padding test halo packets unexpectedly empty");
    for (const auto& pkt : h_targets) {
        check(std::memcmp(&pkt.pad, &zero_t, sizeof(T)) == 0, "TargetPacket pad not zeroed");
    }

    const std::array<T, 9> cell_t{T{2}, 0, 0, 0, T{2}, 0, 0, 0, T{2}};
    auto unpacked = unpack_target_packets_device<T>(halo.data.data(), halo.data.size(), 0, stream);
    SearchOptions opt;
    opt.cutoff = 1.0;
    opt.vectors = false;
    opt.distances = false;
    ExplicitImages<T> view{
        std::span<const T>(shard.positions.data(), shard.positions.size()),
        std::span<const std::int64_t>(shard.ids.data(), shard.ids.size()),
        std::span<const std::int64_t>(shard.wraps.data(), shard.wraps.size()),
        std::span<const T>(unpacked.positions.data(), unpacked.positions.size()),
        std::span<const std::int64_t>(unpacked.ids.data(), unpacked.ids.size()),
        std::span<const std::int64_t>(unpacked.wraps.data(), unpacked.wraps.size()),
        std::span<const std::int64_t>(unpacked.images.data(), unpacked.images.size()),
        cell_t};
    auto edges = search_explicit_images_device<T>(view, opt,
                                                  CudaExecution{0, stream, PositionMemory::device});
    auto plan = analyze_edge_destinations_device<T>(edges, shard, 0, 1, 0, stream);
    auto routed = pack_routed_edges_device<T>(edges, plan, false, false, 0, stream);
    auto gathered = pack_device_edges_for_gather<T>(edges, false, false, 0, stream);
    const auto h_routed = to_host(routed);
    const auto h_gathered = to_host(gathered);
    check(!h_routed.empty() && h_routed.size() == h_gathered.size(),
          "padding test edge packet count mismatch");
    const std::int32_t zero_i32 = 0;
    for (std::size_t i = 0; i < h_routed.size(); ++i) {
        check(std::memcmp(&h_routed[i].pad, &zero_i32, sizeof(std::int32_t)) == 0 &&
                  std::memcmp(&h_routed[i].dist, &zero_t, sizeof(T)) == 0 &&
                  std::memcmp(h_routed[i].vec, std::array<T, 3>{T{0}, T{0}, T{0}}.data(),
                              3U * sizeof(T)) == 0,
              "routed EdgePacket pad/unused fields not zeroed");
        check(std::memcmp(&h_gathered[i].pad, &zero_i32, sizeof(std::int32_t)) == 0 &&
                  h_gathered[i].source_input_slot == 0 &&
                  std::memcmp(&h_gathered[i].dist, &zero_t, sizeof(T)) == 0 &&
                  std::memcmp(h_gathered[i].vec, std::array<T, 3>{T{0}, T{0}, T{0}}.data(),
                              3U * sizeof(T)) == 0,
              "gather EdgePacket pad/unused fields not zeroed");
    }
}

template <Coordinate T> void test_remap_batch_edges(cudaStream_t stream) {
    // 3 structures with sizes 3, 2, 4 -> local_offsets = {0, 3, 5, 9}.
    const std::vector<T> host_pos{
        // Structure 0 (3 atoms)
        T{0.0},
        T{0.0},
        T{0.0},
        T{0.5},
        T{0.0},
        T{0.0},
        T{0.9},
        T{0.0},
        T{0.0},
        // Structure 1 (2 atoms)
        T{0.0},
        T{0.0},
        T{0.0},
        T{0.4},
        T{0.2},
        T{0.0},
        // Structure 2 (4 atoms)
        T{0.0},
        T{0.0},
        T{0.0},
        T{0.3},
        T{0.0},
        T{0.0},
        T{0.6},
        T{0.0},
        T{0.0},
        T{1.5},
        T{0.0},
        T{0.0},
    };
    const std::array<std::int64_t, 4> local_offsets{0, 3, 5, 9};
    const std::array<T, 27> cells{
        T{2}, 0, 0, 0, T{2}, 0, 0, 0, T{2}, 0, 0, 0, 0,    0,
        0,    0, 0, 0, T{3}, 0, 0, 0, T{3}, 0, 0, 0, T{3},
    };
    const std::array<std::uint8_t, 9> pbcs{1, 1, 1, 0, 0, 0, 1, 0, 0};
    const std::array<std::int64_t, 3> structure_ids{10, 42, 7};
    const std::array<std::int64_t, 3> first_atoms{100, 500, 200};

    SearchOptions opt;
    opt.cutoff = 0.7;
    opt.vectors = true;
    opt.distances = true;
    opt.ordering = Ordering::lexicographic;

    auto d_pos = to_device<T>(host_pos, 0, stream);
    auto dev_res = neighbor_list_device<T>(
        BatchView<T>{std::span<const T>(d_pos.data(), d_pos.size()), local_offsets, cells, pbcs},
        opt, CudaExecution{0, stream, PositionMemory::device});
    const auto host_ref = neighbor_list<T>(BatchView<T>{host_pos, local_offsets, cells, pbcs}, opt,
                                           CudaExecution{0, stream});

    // Test with local_offsets of size B + 1.
    remap_batch_edges_device<T>(dev_res, structure_ids, first_atoms, local_offsets, 0, stream);
    check(dev_res.edge_count == host_ref.edges.size(), "remapped batch edge count mismatch");
    const auto rs = to_host(dev_res.structure);
    const auto rsrc = to_host(dev_res.source);
    const auto rdst = to_host(dev_res.target);
    const auto rsh = to_host(dev_res.shifts);
    for (std::size_t i = 0; i < host_ref.edges.size(); ++i) {
        const auto s = static_cast<std::size_t>(host_ref.edges[i].structure);
        const std::int64_t exp_struct = structure_ids[s];
        const std::int64_t exp_src = first_atoms[s] + (host_ref.edges[i].source - local_offsets[s]);
        const std::int64_t exp_dst = first_atoms[s] + (host_ref.edges[i].target - local_offsets[s]);
        check(rs[i] == exp_struct && rsrc[i] == exp_src && rdst[i] == exp_dst &&
                  rsh[3 * i + 0] == host_ref.edges[i].shift[0] &&
                  rsh[3 * i + 1] == host_ref.edges[i].shift[1] &&
                  rsh[3 * i + 2] == host_ref.edges[i].shift[2],
              "remapped batch edge mismatch");
    }

    // Also test pack_device_edges_for_gather + lex unpack on remapped batch edges
    // (note structure_ids {10, 42, 7} are unsorted, so lex unpack reorders structure 7 first!).
    auto packed = pack_device_edges_for_gather<T>(dev_res, true, true, 0, stream);
    DeviceNeighborList<T> gathered;
    DeviceArray<std::int64_t> slots;
    unpack_and_sort_edge_packets_device<T>(packed.data(), packed.size(), true, true,
                                           Ordering::lexicographic, 0, stream, gathered, slots);
    const auto gs = to_host(gathered.structure);
    const auto gsrc = to_host(gathered.source);
    const auto gdst = to_host(gathered.target);
    check(gs.size() == host_ref.edges.size(), "gathered batch edge count mismatch");
    for (std::size_t i = 1; i < gs.size(); ++i) {
        check(std::tie(gs[i - 1], gsrc[i - 1], gdst[i - 1]) <= std::tie(gs[i], gsrc[i], gdst[i]),
              "gathered batch edges not lexicographically sorted");
    }

    // Also verify local_offsets of size B works.
    auto dev_res2 = neighbor_list_device<T>(
        BatchView<T>{std::span<const T>(d_pos.data(), d_pos.size()), local_offsets, cells, pbcs},
        opt, CudaExecution{0, stream, PositionMemory::device});
    remap_batch_edges_device<T>(dev_res2, structure_ids, first_atoms,
                                std::span<const std::int64_t>(local_offsets.data(), 3U), 0, stream);
    check(to_host(dev_res2.structure) == rs && to_host(dev_res2.source) == rsrc &&
              to_host(dev_res2.target) == rdst,
          "remap_batch_edges_device with size-B local_offsets mismatch");
}

template <Coordinate T> void test_error_cases(cudaStream_t stream) {
    // 1. Duplicate IDs -> InputError.
    {
        const std::array<std::int64_t, 4> dup_ids{5, 1, 9, 5};
        auto d_dup = to_device<std::int64_t>(dup_ids, 0, stream);
        expect_throw<InputError>(
            [&] { check_unique_ids_device(d_dup.data(), d_dup.size(), 0, stream); },
            "check_unique_ids_device accepted duplicate IDs");
    }

    // 2. Negative IDs -> InputError.
    {
        const std::array<T, 6> pos{0, 0, 0, 1, 0, 0};
        const std::array<std::int64_t, 2> neg_ids{4, -1};
        auto d_pos = to_device<T>(pos, 0, stream);
        auto d_ids = to_device<std::int64_t>(neg_ids, 0, stream);
        expect_throw<InputError>(
            [&] {
                validate_device_shard<T>(std::span<const T>(d_pos.data(), d_pos.size()),
                                         std::span<const std::int64_t>(d_ids.data(), d_ids.size()),
                                         0, stream);
            },
            "validate_device_shard accepted negative ID");
        expect_throw<InputError>(
            [&] {
                static_cast<void>(bucket_ids_by_rank_device(
                    std::span<const std::int64_t>(d_ids.data(), d_ids.size()), 2, 0, stream));
            },
            "bucket_ids_by_rank_device accepted negative ID");
    }

    // 3. Non-finite coordinates (NaN and Inf) -> InputError.
    for (const T bad : {std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
                        -std::numeric_limits<T>::infinity()}) {
        const std::array<T, 6> bad_pos{0, bad, 0, 1, 0, 0};
        const std::array<std::int64_t, 2> ids{0, 1};
        auto d_pos = to_device<T>(bad_pos, 0, stream);
        auto d_ids = to_device<std::int64_t>(ids, 0, stream);
        expect_throw<InputError>(
            [&] {
                validate_device_shard<T>(std::span<const T>(d_pos.data(), d_pos.size()),
                                         std::span<const std::int64_t>(d_ids.data(), d_ids.size()),
                                         0, stream);
            },
            "validate_device_shard accepted non-finite coordinate");

        const Partition partition({1, 0, 0, 0, 1, 0, 0, 0, 1}, {false, false, false});
        const ScaledInverse inv =
            make_scaled_inverse(partition.inverse_bounds(), {false, false, false});
        expect_throw<InputError>(
            [&] {
                static_cast<void>(compute_chart_bounds_device<T>(
                    std::span<const T>(d_pos.data(), d_pos.size()), inv, 0, stream));
            },
            "compute_chart_bounds_device accepted non-finite coordinate");
    }

    // 4. Host pointer passed to device API -> InputError.
    {
        const std::array<T, 3> h_pos{0, 0, 0};
        const std::array<std::int64_t, 1> h_ids{0};
        expect_throw<InputError>([&] { validate_device_shard<T>(h_pos, h_ids, 0, stream); },
                                 "validate_device_shard accepted host pointers");
    }

    // 5. Exceeded halo image budget -> SearchError.
    {
        const std::array<T, 6> pos{0, 0, 0, T{0.5}, T{0.5}, T{0.5}};
        const std::array<std::int64_t, 2> ids{0, 1};
        auto d_pos = to_device<T>(pos, 0, stream);
        auto d_ids = to_device<std::int64_t>(ids, 0, stream);
        const Partition partition({1, 0, 0, 0, 1, 0, 0, 0, 1}, {true, true, true});
        const ScaledInverse inv =
            make_scaled_inverse(partition.inverse_bounds(), {true, true, true});
        auto mig = bucket_atoms_for_migration_device<T>(
            std::span<const T>(d_pos.data(), d_pos.size()),
            std::span<const std::int64_t>(d_ids.data(), d_ids.size()), 0, 1, true, 0, {}, inv, 0,
            stream);
        auto shard =
            unpack_migrated_atoms_device<T>(mig.data.data(), mig.data.size(), inv, 0, stream);
        const std::array<int, 1> nonempty{1};
        const std::array<double, 6> bounds_6{shard.bounds.lower[0], shard.bounds.lower[1],
                                             shard.bounds.lower[2], shard.bounds.upper[0],
                                             shard.bounds.upper[1], shard.bounds.upper[2]};
        const auto reach = compute_certified_reach<T>(partition, 3.0);
        expect_throw<SearchError>(
            [&] {
                static_cast<void>(build_halo_packets_device<T>(shard, 1, nonempty, bounds_6, inv,
                                                               reach, 10, 0, stream));
            },
            "build_halo_packets_device did not raise SearchError when halo budget exceeded");
        expect_throw<SearchError>(
            [&] {
                static_cast<void>(build_halo_packets_device<T>(shard, 1, nonempty, bounds_6, inv,
                                                               reach, 0, 0, stream));
            },
            "build_halo_packets_device did not raise SearchError for zero halo budget");
    }
}

} // namespace

int main() {
    try {
        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreate(&stream), "create CUDA test stream");
        try {
            test_precision_suite<float>(stream);
            test_precision_suite<double>(stream);
            test_padding_zero_init<float>(stream);
            test_padding_zero_init<double>(stream);
            test_remap_batch_edges<float>(stream);
            test_remap_batch_edges<double>(stream);
            test_error_cases<float>(stream);
            test_error_cases<double>(stream);
        } catch (...) {
            cudaStreamDestroy(stream);
            throw;
        }
        check_cuda(cudaStreamDestroy(stream), "destroy CUDA test stream");
        std::cout << "distributed GPU tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
