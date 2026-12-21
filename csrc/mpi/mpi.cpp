#include "geometry.hpp"
#include "gpu_distributed.hpp"
#include "partition.hpp"
#include "transport.hpp"
#include "validation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace tonari::mpi {
namespace {

namespace dist = tonari::cuda_detail::dist;
using detail::bytes;
using detail::check;
using detail::Count;
using detail::count;
using detail::exchange_device_packets;
using detail::exchange_payload;
using detail::Runtime;
using detail::sum;
using tonari::detail::FloatingEnvironment;
using tonari::detail::Interval;
using tonari::detail::magnitude;
using tonari::detail::Partition;
using tonari::detail::validate_options;

enum class Operation : std::uint8_t {
    plan,
    search,
    search_device,
    gather,
    gather_device,
    batch,
    batch_device,
    gather_batch,
    gather_batch_device,
};

template <Coordinate T> constexpr std::uint64_t real_tag = sizeof(T);

std::uint64_t option_bits(double value) {
    return std::bit_cast<std::uint64_t>(value);
}

template <Coordinate T>
void agree_options(const Runtime& rt, const SearchOptions& options, const CudaExecution& cuda,
                   bool allow_device_positions) {
    rt.agree(std::array<std::uint64_t, 8>{
        real_tag<T>, option_bits(options.cutoff), std::uint64_t(options.algorithm),
        std::uint64_t(options.ordering),
        options.half_list | (std::uint64_t(options.include_self) << 1) |
            (std::uint64_t(options.vectors) << 2) | (std::uint64_t(options.distances) << 3) |
            (std::uint64_t(options.tensor_core) << 4),
        std::uint64_t(options.budget.images), std::uint64_t(options.budget.nodes),
        std::uint64_t(options.budget.edges)});
    rt.prepare([&] {
        validate_options(options);
        if (cuda.device < 0)
            throw InputError("CUDA execution requires a nonnegative device index");
        if (cuda.positions != PositionMemory::host && cuda.positions != PositionMemory::device)
            throw InputError("invalid CUDA position memory mode");
        if (!allow_device_positions && cuda.positions != PositionMemory::host)
            throw InputError("host MPI operation requires host-resident position spans");
        detail::validate_cuda_stream(cuda.device, cuda.stream);
    });
}

template <Coordinate T> void agree_geometry(const Runtime& rt, const Geometry<T>& geo, Mode mode) {
    std::array<std::uint64_t, 13> values{};
    values[0] = std::uint64_t(mode);
    for (int i = 0; i < 9; ++i)
        values[1 + i] = option_bits(geo.cell[i]);
    for (int i = 0; i < 3; ++i)
        values[10 + i] = geo.pbc[i];
    rt.agree(values);
    rt.prepare([&] {
        if (mode != Mode::replicated && mode != Mode::spatial)
            throw InputError("unknown MPI distribution mode");
        if (!std::all_of(geo.cell.begin(), geo.cell.end(), [](T x) { return std::isfinite(x); }))
            throw InputError("cell must contain only finite values");
        if (std::any_of(geo.pbc.begin(), geo.pbc.end(), [](auto p) { return p > 1; }))
            throw InputError("periodicity flags must be 0 or 1");
        std::array<double, 9> cell_d{};
        for (int i = 0; i < 9; ++i)
            cell_d[i] = static_cast<double>(geo.cell[i]);
        const std::array<bool, 3> active{geo.pbc[0] != 0, geo.pbc[1] != 0, geo.pbc[2] != 0};
        (void)tonari::detail::certify_dual(cell_d, active);
    });
}

template <class U> void require_host_span(std::span<const U> span) {
    if (span.empty())
        return;
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, span.data());
    if (err != cudaSuccess) {
        cudaGetLastError();
        throw InputError("host MPI shard pointer could not be inspected");
    }
    if (attr.type != cudaMemoryTypeHost && attr.type != cudaMemoryTypeUnregistered)
        throw InputError("host MPI shard must reside in host memory");
}

template <Coordinate T>
void validate_shard(std::span<const T> positions, std::span<const Count> ids) {
    if (positions.size() % 3 || positions.size() / 3 != ids.size())
        throw InputError("positions must contain one Cartesian triple per atom ID");
    require_host_span(positions);
    require_host_span(ids);
    if (!std::all_of(positions.begin(), positions.end(), [](T x) { return std::isfinite(x); }))
        throw InputError("positions must contain only finite values");
    if (std::any_of(ids.begin(), ids.end(), [](Count id) { return id < 0; }))
        throw InputError("global atom IDs must be nonnegative");
}

Count validate_ids(const Runtime& rt, std::span<const Count> ids) {
    std::vector<std::vector<Count>> buckets;
    rt.prepare([&] {
        buckets.resize(rt.size);
        // Route each ID to one verifier. Every possible duplicate meets on
        // that rank without gathering all IDs on every process.
        for (Count id : ids)
            buckets[id % rt.size].push_back(id);
    });
    auto transfer = exchange_payload(rt, buckets);
    rt.prepare([&] {
        auto& sorted = transfer.data;
        std::ranges::sort(sorted);
        if (std::ranges::adjacent_find(sorted) != sorted.end())
            throw InputError("global atom IDs must be unique");
    });
    return transfer.transport_bytes;
}

struct Domain {
    std::optional<Partition> partition;
    int axis{};
    std::array<double, 3> lower{}, upper{};
    std::vector<double> cuts;
};

double outward_endpoint(long double bound, bool upper) {
    if (!std::isfinite(bound) || std::abs(bound) > std::numeric_limits<double>::max())
        throw SearchError(
            "geometry-certification failed: MPI chart endpoint exceeds binary64 range");
    auto rounded = static_cast<double>(bound);
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    if (upper ? rounded < bound : rounded > bound)
        rounded = std::nextafter(rounded, upper ? kInfinity : -kInfinity);
    return rounded;
}

std::array<double, 3> compute_reach(const Partition& partition, double cutoff) {
    std::array<double, 3> reach{};
    const auto& inv = partition.inverse_bounds();
    const auto& active = partition.active();
    for (int axis = 0; axis < 3; ++axis) {
        Interval norm;
        for (int c = 0; c < 3; ++c)
            norm = norm + Interval(magnitude(inv[c][axis]));
        const Interval expanded = Interval(cutoff) * norm;
        if (!active[axis] &&
            (!std::isfinite(expanded.hi) || expanded.hi > std::numeric_limits<double>::max())) {
            reach[axis] = std::numeric_limits<double>::infinity();
        } else {
            reach[axis] = outward_endpoint(expanded.hi, true);
        }
    }
    return reach;
}

template <Coordinate T> std::array<double, 3> point(std::span<const T> pos, std::size_t row) {
    return {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]};
}

template <Coordinate T>
void finalize_domain_cuts(Domain& domain, const Geometry<T>& geo, int ranks, Mode mode) {
    if (!domain.partition.has_value())
        throw SearchError("MPI partition is not initialized");
    const auto& partition = *domain.partition;
    long double longest = -1;
    for (int axis = 0; axis < 3; ++axis) {
        if (geo.pbc[axis]) {
            domain.lower[axis] = 0.0;
            domain.upper[axis] = 1.0;
        }
        if (!std::isfinite(domain.lower[axis]) || !std::isfinite(domain.upper[axis]) ||
            domain.lower[axis] > domain.upper[axis])
            throw SearchError("geometry-certification failed: nonfinite MPI domain bounds");
        const auto* row = partition.basis().data() + 3 * axis;
        const auto length =
            std::hypot(static_cast<long double>(row[0]), static_cast<long double>(row[1]),
                       static_cast<long double>(row[2])) *
            (static_cast<long double>(domain.upper[axis]) - domain.lower[axis]);
        if (length > longest) {
            domain.axis = axis;
            longest = length;
        }
    }
    const int domains = mode == Mode::replicated ? 1 : ranks;
    domain.cuts.resize(static_cast<std::size_t>(domains) + 1);
    const double start = domain.lower[domain.axis];
    const double end = domain.upper[domain.axis];
    for (std::size_t i = 0; i < domain.cuts.size(); ++i)
        domain.cuts[i] = std::lerp(start, end, static_cast<double>(i) / domains);
}

template <Coordinate T>
Domain make_domain(const Runtime& rt, std::span<const T> pos, const Geometry<T>& geo, Mode mode) {
    Domain result;
    std::array<double, 3> lower, upper;
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    lower.fill(kInfinity);
    upper.fill(-kInfinity);
    rt.prepare([&] {
        std::array<double, 9> cell;
        std::copy(geo.cell.begin(), geo.cell.end(), cell.begin());
        result.partition.emplace(
            cell, std::array<bool, 3>{bool(geo.pbc[0]), bool(geo.pbc[1]), bool(geo.pbc[2])});
        for (std::size_t row = 0; row < pos.size() / 3; ++row) {
            const auto chart = result.partition->transform(point(pos, row));
            for (int axis = 0; axis < 3; ++axis) {
                if (geo.pbc[axis])
                    continue;
                auto coord = chart.coordinates[axis];
                lower[axis] = std::min(lower[axis], outward_endpoint(coord.lo, false));
                upper[axis] = std::max(upper[axis], outward_endpoint(coord.hi, true));
            }
        }
    });
    check(MPI_Allreduce(lower.data(), result.lower.data(), 3, MPI_DOUBLE, MPI_MIN, rt.comm()),
          "MPI_Allreduce(chart lower bounds)");
    check(MPI_Allreduce(upper.data(), result.upper.data(), 3, MPI_DOUBLE, MPI_MAX, rt.comm()),
          "MPI_Allreduce(chart upper bounds)");
    rt.prepare([&] { finalize_domain_cuts(result, geo, rt.size, mode); });
    return result;
}

template <Coordinate T> using AtomWire = detail::Wire<T, 3, 3>;
template <Coordinate T> using TargetWire = detail::Wire<T, 3, 7>;
template <Coordinate T> using EdgeWire = detail::Wire<T, 4, 6>;
template <Coordinate T> using RoutedEdgeWire = detail::Wire<T, 4, 7>;
template <Coordinate T> using StructureWire = detail::Wire<T, 9, 3, 3>;

template <Coordinate T>
detail::Transfer<AtomWire<T>> migrate_atoms(const Runtime& rt, std::span<const T> positions,
                                            std::span<const Count> ids, const Domain& domain,
                                            Mode mode) {
    std::vector<std::vector<AtomWire<T>>> outgoing;
    rt.prepare([&] {
        outgoing.resize(rt.size);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int destination = mode == Mode::replicated
                                        ? int(ids[i] % rt.size)
                                        : domain.partition->owner_with_cuts(
                                              point(positions, i), domain.axis, domain.cuts);
            AtomWire<T> wire;
            std::copy_n(positions.begin() + 3 * i, 3, wire.reals.begin());
            wire.ints = {ids[i], rt.rank, count(i)};
            outgoing[destination].push_back(wire);
        }
    });
    auto transfer = exchange_payload(rt, outgoing);
    std::ranges::sort(transfer.data, {}, [](const auto& wire) { return wire.ints[0]; });
    return transfer;
}

template <Coordinate T> Count result_bytes(Count n, bool vectors, bool distances) {
    return bytes(n, sizeof(Edge) + (vectors ? sizeof(std::array<T, 3>) : 0) +
                        (distances ? sizeof(T) : 0));
}

template <Coordinate T> Count device_result_bytes(Count n, bool vectors, bool distances) {
    return bytes(n, 3 * Count(sizeof(std::int64_t)) + 3 * Count(sizeof(std::int32_t)) +
                        (vectors ? 3 * Count(sizeof(T)) : 0) + (distances ? Count(sizeof(T)) : 0));
}

template <Coordinate T>
NeighborList<T> gather_edges(const Runtime& rt, const NeighborList<T>& neighbors, int root,
                             Count max_bytes, bool vectors, bool distances) {
    constexpr Count width = sizeof(EdgeWire<T>);
    Count receive_limit = 0;
    std::vector<std::vector<EdgeWire<T>>> outgoing;
    rt.prepare([&] {
        if (root < 0 || root >= rt.size || max_bytes < 0)
            throw InputError("invalid MPI gather root or memory budget");
        if ((vectors ? neighbors.edges.size() : 0) != neighbors.vectors.size() ||
            (distances ? neighbors.edges.size() : 0) != neighbors.distances.size())
            throw InputError("gather geometry fields do not match the edge array");
        receive_limit = max_bytes / sum(width, result_bytes<T>(1, vectors, distances));
        outgoing.resize(rt.size);
        auto& send = outgoing[root];
        if (count(neighbors.edges.size()) > receive_limit)
            throw SearchError("MPI gather memory limit exceeded by a local shard");
        send.reserve(neighbors.edges.size());
        for (std::size_t i = 0; i < neighbors.edges.size(); ++i) {
            const auto& edge = neighbors.edges[i];
            EdgeWire<T> wire;
            wire.ints = {edge.structure, edge.source,   edge.target,
                         edge.shift[0],  edge.shift[1], edge.shift[2]};
            if (vectors)
                std::copy(neighbors.vectors[i].begin(), neighbors.vectors[i].end(),
                          wire.reals.begin());
            if (distances)
                wire.reals[3] = neighbors.distances[i];
            send.push_back(wire);
        }
    });
    auto incoming = exchange_payload(rt, outgoing, receive_limit);
    NeighborList<T> result;
    rt.prepare([&] {
        auto& buffer = incoming.data;
        if (rt.rank != root)
            return;
        std::ranges::sort(buffer, {}, &EdgeWire<T>::ints);
        result.edges.reserve(buffer.size());
        if (vectors)
            result.vectors.reserve(buffer.size());
        if (distances)
            result.distances.reserve(buffer.size());
        for (const auto& wire : buffer) {
            const auto& fields = wire.ints;
            result.edges.push_back(
                {fields[0],
                 fields[1],
                 fields[2],
                 {std::int32_t(fields[3]), std::int32_t(fields[4]), std::int32_t(fields[5])}});
            if (vectors)
                result.vectors.push_back({wire.reals[0], wire.reals[1], wire.reals[2]});
            if (distances)
                result.distances.push_back(wire.reals[3]);
        }
    });
    return result;
}

template <Coordinate T>
DeviceNeighborList<T> gather_device_edges(const Runtime& rt, const DeviceNeighborList<T>& neighbors,
                                          int root, Count max_bytes, bool vectors, bool distances,
                                          int device, cudaStream_t stream) {
    constexpr Count width = sizeof(dist::EdgePacket<T>);
    Count receive_limit = 0;
    std::vector<Count> send_counts;
    DeviceArray<dist::EdgePacket<T>> send_packets;
    rt.prepare([&] {
        if (rt.size > 1)
            detail::require_cuda_aware_mpi();
        if (root < 0 || root >= rt.size || max_bytes < 0)
            throw InputError("invalid MPI gather root or memory budget");
        detail::validate_cuda_stream(device, stream);
        if (neighbors.device != device || neighbors.stream != stream)
            throw InputError("device neighbor list does not match execution device or stream");
        const std::size_t n = neighbors.edge_count;
        if (neighbors.structure.size() != n || neighbors.source.size() != n ||
            neighbors.target.size() != n || neighbors.shifts.size() != 3 * n)
            throw InputError("device neighbor list arrays have inconsistent sizes");
        if ((vectors ? 3 * n : 0) != neighbors.vectors.size() ||
            (distances ? n : 0) != neighbors.distances.size())
            throw InputError("gather geometry fields do not match the device edge arrays");
        const Count per_edge = sum(width, device_result_bytes<T>(1, vectors, distances));
        receive_limit = max_bytes / per_edge;
        if (count(n) > receive_limit)
            throw SearchError("MPI gather memory limit exceeded by a local shard");
        send_counts.assign(rt.size, 0);
        send_counts[root] = count(n);
        if (n > 0) {
            send_packets = dist::pack_device_edges_for_gather<T>(neighbors, vectors, distances,
                                                                 device, stream);
        }
    });
    auto incoming = exchange_device_packets<dist::EdgePacket<T>>(
        rt, send_packets.data(), send_counts, device, stream, receive_limit);
    send_packets.reset();

    DeviceNeighborList<T> result;
    result.device = device;
    result.stream = stream;
    rt.prepare([&] {
        if (rt.rank != root)
            return;
        if (!incoming.data.empty()) {
            DeviceArray<std::int64_t> ignored_slots;
            dist::unpack_and_sort_edge_packets_device<T>(
                incoming.data.data(), incoming.data.size(), vectors, distances,
                Ordering::lexicographic, device, stream, result, ignored_slots);
        }
        const detail::DeviceScope scope(device);
        detail::cuda_check(cudaStreamSynchronize(stream),
                           "cudaStreamSynchronize(gather_device_edges)");
    });
    return result;
}

} // namespace

template <Coordinate T> struct Plan<T>::Impl {
    std::optional<Runtime> runtime;
    Geometry<T> geometry{};
    SearchOptions options{};
    CudaExecution execution{};
    Mode mode{};
    std::uint64_t epoch{};

    const Runtime& rt() const {
        if (!runtime.has_value())
            throw InputError("MPI plan runtime is not initialized");
        return *runtime;
    }

    static std::shared_ptr<Impl> make(MPI_Comm comm, Geometry<T> geometry,
                                      const SearchOptions& options, CudaExecution exec, Mode mode) {
        Runtime rt(comm);
        rt.agree(std::array{std::uint64_t(Operation::plan)});
        std::optional<FloatingEnvironment> environment;
        rt.prepare([&] { environment.emplace(); });
        agree_options<T>(rt, options, exec, /*allow_device_positions=*/true);
        agree_geometry(rt, geometry, mode);
        std::shared_ptr<Impl> next;
        rt.prepare([&] { next = std::make_shared<Impl>(); });
        next->runtime.emplace(std::move(rt));
        next->geometry = geometry;
        next->options = options;
        next->execution = exec;
        next->mode = mode;
        return next;
    }
};

template <Coordinate T>
Plan<T>::Plan(MPI_Comm comm, Geometry<T> geo, const SearchOptions& options, CudaExecution execution,
              Mode mode)
    : impl_(Impl::make(comm, geo, options, execution, mode)) {}

template <Coordinate T> Plan<T>::~Plan() = default;
template <Coordinate T> Plan<T>::Plan(Plan&&) noexcept = default;

template <Coordinate T>
Result<T> Plan<T>::search(std::span<const T> positions, std::span<const Count> ids) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    auto& plan = *impl_;
    const auto& rt = plan.rt();
    const double start = MPI_Wtime();
    rt.agree(std::array{std::uint64_t(Operation::search), plan.epoch});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] {
        environment.emplace();
        if (plan.epoch == std::numeric_limits<std::uint64_t>::max())
            throw SearchError("MPI plan epoch exhausted");
        validate_shard(positions, ids);
    });

    int local_nonempty = !ids.empty() ? 1 : 0;
    int any_nonempty = 0;
    check(MPI_Allreduce(&local_nonempty, &any_nonempty, 1, MPI_INT, MPI_MAX, rt.comm()),
          "MPI_Allreduce(nonempty domain)");
    if (!any_nonempty) {
        Result<T> result;
        result.row_offsets = {0};
        result.metrics.wall_seconds = MPI_Wtime() - start;
        check(MPI_Allreduce(&result.metrics.wall_seconds, &result.metrics.max_rank_wall_seconds, 1,
                            MPI_DOUBLE, MPI_MAX, rt.comm()),
              "MPI_Allreduce(max rank wall time)");
        result.epoch = ++plan.epoch;
        result.plan_ = impl_;
        return result;
    }

    const Count id_transport_bytes = validate_ids(rt, ids);
    const auto domain = make_domain(rt, positions, plan.geometry, plan.mode);
    auto migrated = migrate_atoms(rt, positions, ids, domain, plan.mode);
    const Count migrated_transport_bytes = migrated.transport_bytes;

    std::vector<T> spatial_positions;
    std::vector<Count> spatial_ids;
    std::vector<int> spatial_origin_rank;
    std::vector<Count> spatial_origin_slot;
    rt.prepare([&] {
        const auto m = migrated.data.size();
        spatial_positions.reserve(m * 3);
        spatial_ids.reserve(m);
        spatial_origin_rank.reserve(m);
        spatial_origin_slot.reserve(m);
        for (const auto& wire : migrated.data) {
            spatial_positions.insert(spatial_positions.end(), wire.reals.begin(), wire.reals.end());
            spatial_ids.push_back(wire.ints[0]);
            spatial_origin_rank.push_back(static_cast<int>(wire.ints[1]));
            spatial_origin_slot.push_back(wire.ints[2]);
        }
    });
    migrated.data.clear();

    auto active_ranks = rt.allgather(int(!spatial_ids.empty()), MPI_INT);
    std::vector<Count> source_wraps;
    std::vector<std::vector<TargetWire<T>>> outgoing_halos;
    rt.prepare([&] {
        outgoing_halos.resize(rt.size);
        source_wraps.reserve(spatial_positions.size());
        Count sent_images = 0;
        const auto budget_count = [](std::uint64_t v) -> Count {
            return static_cast<Count>(std::min<std::uint64_t>(
                v, static_cast<std::uint64_t>(std::numeric_limits<Count>::max())));
        };
        const Count image_limit = budget_count(plan.options.budget.images);
        const auto append = [&](const auto& wraps, const auto& images, std::size_t source,
                                int peer) {
            sent_images = sum(sent_images, count(images.size()));
            if (sent_images > image_limit)
                throw SearchError("MPI halo image budget exceeded: demand at least " +
                                  std::to_string(sent_images) + ", limit " +
                                  std::to_string(image_limit));
            for (const auto& image : images) {
                TargetWire<T> packet;
                std::copy_n(spatial_positions.begin() + 3 * source, 3, packet.reals.begin());
                packet.ints = {spatial_ids[source],
                               wraps[0],
                               wraps[1],
                               wraps[2],
                               image[0],
                               image[1],
                               image[2]};
                outgoing_halos[peer].push_back(packet);
            }
        };
        for (std::size_t source = 0; source < spatial_ids.size(); ++source) {
            const auto original = point(std::span<const T>(spatial_positions), source);
            const auto wraps = domain.partition->transform(original).wraps;
            source_wraps.insert(source_wraps.end(), wraps.begin(), wraps.end());
            const auto images_for = [&](int destination) {
                return domain.partition->halo_images_with_cuts(
                    original, domain.axis, domain.lower, domain.upper, domain.cuts, destination,
                    plan.options.cutoff, image_limit - sent_images);
            };
            if (plan.mode == Mode::replicated) {
                const auto images = images_for(0);
                for (int peer = 0; peer < rt.size; ++peer)
                    if (active_ranks[peer])
                        append(wraps, images, source, peer);
            } else {
                for (int peer = 0; peer < rt.size; ++peer)
                    if (active_ranks[peer])
                        append(wraps, images_for(peer), source, peer);
            }
        }
    });

    const Count node_limit = static_cast<Count>(std::min<std::uint64_t>(
        plan.options.budget.nodes, static_cast<std::uint64_t>(std::numeric_limits<Count>::max())));
    auto incoming_halos = exchange_payload(rt, outgoing_halos, node_limit);
    outgoing_halos.clear();
    const Count total_target_images = count(incoming_halos.data.size());
    const Count remote_target_images = total_target_images - incoming_halos.received[rt.rank];
    const Count remote_halo_sent =
        std::accumulate(incoming_halos.sent.begin(), incoming_halos.sent.end(), Count{0}) -
        incoming_halos.sent[rt.rank];
    const Count halo_transport_bytes = incoming_halos.transport_bytes;

    const Ordering host_ordering =
        plan.options.ordering == Ordering::unspecified ? Ordering::source : plan.options.ordering;

    NeighborList<T> local_edges;
    std::vector<int> edge_dest;
    std::vector<Count> edge_slot;
    int local_has_remote = 0;
    rt.prepare([&] {
        std::vector<T> target_positions;
        std::vector<Count> target_ids, target_wraps, target_images;
        const auto triples = bytes(count(incoming_halos.data.size()), 3);
        target_positions.reserve(static_cast<std::size_t>(triples));
        target_ids.reserve(incoming_halos.data.size());
        target_wraps.reserve(static_cast<std::size_t>(triples));
        target_images.reserve(static_cast<std::size_t>(triples));
        for (const auto& packet : incoming_halos.data) {
            const auto& meta = packet.ints;
            target_positions.insert(target_positions.end(), packet.reals.begin(),
                                    packet.reals.end());
            target_ids.push_back(meta[0]);
            target_wraps.insert(target_wraps.end(), {meta[1], meta[2], meta[3]});
            target_images.insert(target_images.end(), {meta[4], meta[5], meta[6]});
        }
        incoming_halos.data.clear();

        SearchOptions local_opts = plan.options;
        local_opts.ordering = host_ordering;
        CudaExecution host_exec = plan.execution;
        host_exec.positions = PositionMemory::host;
        local_edges = tonari::search_explicit_images<T>(
            ExplicitImages<T>{spatial_positions, spatial_ids, source_wraps, target_positions,
                              target_ids, target_wraps, target_images, plan.geometry.cell},
            local_opts, host_exec);

        edge_dest.reserve(local_edges.edges.size());
        edge_slot.reserve(local_edges.edges.size());
        for (const auto& edge : local_edges.edges) {
            const auto it = std::ranges::lower_bound(spatial_ids, edge.source);
            if (it == spatial_ids.end() || *it != edge.source)
                throw SearchError("local search emitted an unowned source");
            const auto idx = static_cast<std::size_t>(it - spatial_ids.begin());
            const int dest = spatial_origin_rank[idx];
            edge_dest.push_back(dest);
            edge_slot.push_back(spatial_origin_slot[idx]);
            if (dest != rt.rank)
                local_has_remote = 1;
        }
    });

    int any_remote = 0;
    check(MPI_Allreduce(&local_has_remote, &any_remote, 1, MPI_INT, MPI_MAX, rt.comm()),
          "MPI_Allreduce(remote edge check)");

    Result<T> result;
    Count routed_sent = 0;
    Count routed_received = 0;
    Count routed_transport_bytes = 0;
    if (!any_remote) {
        // Fast path: every edge already resides on its source point's input rank.
        result.neighbors = std::move(local_edges);
        result.source_input_slot = std::move(edge_slot);
    } else {
        std::vector<std::vector<RoutedEdgeWire<T>>> outgoing_edges;
        const Diagnostics saved_diag = local_edges.diagnostics;
        rt.prepare([&] {
            outgoing_edges.resize(rt.size);
            for (std::size_t e = 0; e < local_edges.edges.size(); ++e) {
                const auto& edge = local_edges.edges[e];
                RoutedEdgeWire<T> wire;
                wire.ints = {edge.structure, edge.source,   edge.target, edge.shift[0],
                             edge.shift[1],  edge.shift[2], edge_slot[e]};
                if (plan.options.vectors)
                    std::copy(local_edges.vectors[e].begin(), local_edges.vectors[e].end(),
                              wire.reals.begin());
                if (plan.options.distances)
                    wire.reals[3] = local_edges.distances[e];
                outgoing_edges[edge_dest[e]].push_back(wire);
            }
        });
        local_edges = {};
        edge_dest.clear();
        edge_slot.clear();

        const Count edge_limit = static_cast<Count>(
            std::min<std::uint64_t>(plan.options.budget.edges,
                                    static_cast<std::uint64_t>(std::numeric_limits<Count>::max())));
        auto incoming_edges = exchange_payload(rt, outgoing_edges, edge_limit);
        outgoing_edges.clear();
        routed_sent =
            std::accumulate(incoming_edges.sent.begin(), incoming_edges.sent.end(), Count{0}) -
            incoming_edges.sent[rt.rank];
        routed_received = std::accumulate(incoming_edges.received.begin(),
                                          incoming_edges.received.end(), Count{0}) -
                          incoming_edges.received[rt.rank];
        routed_transport_bytes = incoming_edges.transport_bytes;

        rt.prepare([&] {
            auto& buffer = incoming_edges.data;
            if (host_ordering == Ordering::lexicographic) {
                std::ranges::sort(buffer, {}, [](const RoutedEdgeWire<T>& w) {
                    return std::tuple{w.ints[0], w.ints[1], w.ints[2],
                                      w.ints[3], w.ints[4], w.ints[5]};
                });
            } else {
                std::ranges::sort(buffer, {}, [](const RoutedEdgeWire<T>& w) {
                    return std::tuple{w.ints[0], w.ints[1]};
                });
            }
            result.neighbors.edges.reserve(buffer.size());
            if (plan.options.vectors)
                result.neighbors.vectors.reserve(buffer.size());
            if (plan.options.distances)
                result.neighbors.distances.reserve(buffer.size());
            result.source_input_slot.reserve(buffer.size());
            for (const auto& wire : buffer) {
                const auto& f = wire.ints;
                result.neighbors.edges.push_back(
                    {f[0],
                     f[1],
                     f[2],
                     {std::int32_t(f[3]), std::int32_t(f[4]), std::int32_t(f[5])}});
                if (plan.options.vectors)
                    result.neighbors.vectors.push_back(
                        {wire.reals[0], wire.reals[1], wire.reals[2]});
                if (plan.options.distances)
                    result.neighbors.distances.push_back(wire.reals[3]);
                result.source_input_slot.push_back(f[6]);
            }
            result.neighbors.diagnostics = saved_diag;
        });
    }

    rt.prepare([&] {
        result.source_ids.assign(ids.begin(), ids.end());
        std::ranges::sort(result.source_ids);
        result.row_offsets.assign(result.source_ids.size() + 1, 0);
        result.source_local.reserve(result.neighbors.edges.size());
        Count previous = -1;
        for (const auto& edge : result.neighbors.edges) {
            const auto it = std::ranges::lower_bound(result.source_ids, edge.source);
            if (it == result.source_ids.end() || *it != edge.source)
                throw SearchError("returned edge source was not supplied on this input rank");
            const auto local_idx = static_cast<Count>(it - result.source_ids.begin());
            if (local_idx < previous)
                throw SearchError("returned edges are not grouped by ascending source ID");
            previous = local_idx;
            result.source_local.push_back(local_idx);
            ++result.row_offsets[static_cast<std::size_t>(local_idx) + 1];
        }
        for (std::size_t i = 1; i < result.row_offsets.size(); ++i)
            result.row_offsets[i] = sum(result.row_offsets[i], result.row_offsets[i - 1]);

        auto& metrics = result.metrics;
        metrics.input_atoms = count(ids.size());
        metrics.spatial_atoms = count(spatial_ids.size());
        metrics.target_images = total_target_images;
        metrics.remote_target_images = remote_target_images;
        constexpr Count halo_payload = 3 * sizeof(T) + 7 * sizeof(Count);
        constexpr Count edge_payload = 4 * sizeof(T) + 7 * sizeof(Count);
        metrics.halo_bytes_sent = bytes(remote_halo_sent, halo_payload);
        metrics.halo_bytes_received = bytes(remote_target_images, halo_payload);
        metrics.routed_edges_sent = routed_sent;
        metrics.routed_edges_received = routed_received;
        metrics.routed_edge_bytes_sent = bytes(routed_sent, edge_payload);
        metrics.routed_edge_bytes_received = bytes(routed_received, edge_payload);
        const Count edge_count = count(result.neighbors.edges.size());
        metrics.host_storage_bytes =
            sum(result_bytes<T>(edge_count, plan.options.vectors, plan.options.distances),
                bytes(sum(count(result.row_offsets.size()),
                          sum(metrics.input_atoms, bytes(edge_count, 2))),
                      sizeof(Count)));
        metrics.transport_bytes = sum(sum(id_transport_bytes, migrated_transport_bytes),
                                      sum(halo_transport_bytes, routed_transport_bytes));
    });

    result.metrics.wall_seconds = MPI_Wtime() - start;
    check(MPI_Allreduce(&result.metrics.wall_seconds, &result.metrics.max_rank_wall_seconds, 1,
                        MPI_DOUBLE, MPI_MAX, rt.comm()),
          "MPI_Allreduce(max rank wall time)");
    result.epoch = ++plan.epoch;
    result.plan_ = impl_;
    return result;
}

template <Coordinate T>
DeviceResult<T> Plan<T>::search_device(std::span<const T> device_positions,
                                       std::span<const Count> device_ids) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    auto& plan = *impl_;
    const auto& rt = plan.rt();
    const double start = MPI_Wtime();
    rt.agree(std::array{std::uint64_t(Operation::search_device), plan.epoch});
    const int dev = plan.execution.device;
    const cudaStream_t stream = plan.execution.stream;
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] {
        environment.emplace();
        if (plan.epoch == std::numeric_limits<std::uint64_t>::max())
            throw SearchError("MPI plan epoch exhausted");
        if (rt.size > 1)
            detail::require_cuda_aware_mpi();
        detail::validate_cuda_stream(dev, stream);
        dist::validate_device_shard<T>(device_positions, device_ids, dev, stream);
    });

    const Count input_atoms = count(device_ids.size());
    int local_nonempty = !device_ids.empty() ? 1 : 0;
    int any_nonempty = 0;
    check(MPI_Allreduce(&local_nonempty, &any_nonempty, 1, MPI_INT, MPI_MAX, rt.comm()),
          "MPI_Allreduce(nonempty device domain)");
    if (!any_nonempty) {
        DeviceResult<T> result;
        result.neighbors.device = dev;
        result.neighbors.stream = stream;
        result.source_input_slot = DeviceArray<std::int64_t>(nullptr, 0, 0, dev, stream, false);
        result.metrics.wall_seconds = MPI_Wtime() - start;
        check(MPI_Allreduce(&result.metrics.wall_seconds, &result.metrics.max_rank_wall_seconds, 1,
                            MPI_DOUBLE, MPI_MAX, rt.comm()),
              "MPI_Allreduce(max rank wall time)");
        result.epoch = ++plan.epoch;
        result.plan_ = impl_;
        return result;
    }

    // 1. Validate global uniqueness of atom IDs completely on GPU.
    Count id_transport_bytes = 0;
    if (rt.size == 1) {
        rt.prepare([&] {
            if (!device_ids.empty())
                dist::check_unique_ids_device(device_ids.data(), device_ids.size(), dev, stream);
        });
    } else {
        dist::DeviceBuckets<Count> id_buckets;
        rt.prepare([&] {
            if (device_ids.empty())
                id_buckets.counts.assign(rt.size, 0);
            else
                id_buckets = dist::bucket_ids_by_rank_device(device_ids, rt.size, dev, stream);
        });
        auto recv_ids = exchange_device_packets<Count>(rt, id_buckets.data.data(),
                                                       id_buckets.counts, dev, stream);
        id_buckets.data.reset();
        id_transport_bytes = recv_ids.transport_bytes;
        rt.prepare([&] {
            if (!recv_ids.data.empty())
                dist::check_unique_ids_device(recv_ids.data.data(), recv_ids.data.size(), dev,
                                              stream);
        });
        recv_ids.data.reset();
    }

    // 2. Compute certified inverse & global domain cuts (scalar metadata only).
    Domain domain;
    dist::ScaledInverse scaled_inv{};
    dist::ChartBounds local_bounds;
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    local_bounds.lower.fill(kInfinity);
    local_bounds.upper.fill(-kInfinity);
    rt.prepare([&] {
        std::array<double, 9> cell{};
        std::copy(plan.geometry.cell.begin(), plan.geometry.cell.end(), cell.begin());
        domain.partition.emplace(cell, std::array<bool, 3>{bool(plan.geometry.pbc[0]),
                                                           bool(plan.geometry.pbc[1]),
                                                           bool(plan.geometry.pbc[2])});
        scaled_inv = dist::make_scaled_inverse(domain.partition->inverse_bounds(),
                                               domain.partition->active());
        if (!device_positions.empty()) {
            local_bounds =
                dist::compute_chart_bounds_device<T>(device_positions, scaled_inv, dev, stream);
        }
    });
    check(MPI_Allreduce(local_bounds.lower.data(), domain.lower.data(), 3, MPI_DOUBLE, MPI_MIN,
                        rt.comm()),
          "MPI_Allreduce(device chart lower bounds)");
    check(MPI_Allreduce(local_bounds.upper.data(), domain.upper.data(), 3, MPI_DOUBLE, MPI_MAX,
                        rt.comm()),
          "MPI_Allreduce(device chart upper bounds)");
    std::array<double, 3> reach{};
    rt.prepare([&] {
        finalize_domain_cuts(domain, plan.geometry, rt.size, plan.mode);
        reach = compute_reach(domain.partition.value(), plan.options.cutoff);
    });

    // 3. Internal spatial migration on GPU via CUDA-aware MPI.
    dist::DeviceBuckets<dist::AtomPacket<T>> atom_buckets;
    rt.prepare([&] {
        if (device_ids.empty()) {
            atom_buckets.counts.assign(rt.size, 0);
        } else {
            atom_buckets = dist::bucket_atoms_for_migration_device<T>(
                device_positions, device_ids, rt.rank, rt.size, plan.mode == Mode::replicated,
                domain.axis, domain.cuts, scaled_inv, dev, stream);
        }
    });
    auto migrated = exchange_device_packets<dist::AtomPacket<T>>(rt, atom_buckets.data.data(),
                                                                 atom_buckets.counts, dev, stream);
    atom_buckets.data.reset();
    const Count migrated_transport_bytes = migrated.transport_bytes;

    dist::SpatialShard<T> shard;
    rt.prepare([&] {
        if (migrated.data.empty()) {
            shard.bounds.lower.fill(kInfinity);
            shard.bounds.upper.fill(-kInfinity);
            shard.count = 0;
        } else {
            shard = dist::unpack_migrated_atoms_device<T>(
                migrated.data.data(), migrated.data.size(), scaled_inv, dev, stream);
        }
    });
    migrated.data.reset();
    const Count spatial_atoms = count(shard.count);

    // 4. Exchange per-rank actual shard bounds (6 doubles/rank) and build halos on GPU.
    const int local_spatial_nonempty = shard.count > 0 ? 1 : 0;
    auto rank_nonempty = rt.allgather(local_spatial_nonempty, MPI_INT);
    std::array<double, 6> my_bounds{shard.bounds.lower[0], shard.bounds.lower[1],
                                    shard.bounds.lower[2], shard.bounds.upper[0],
                                    shard.bounds.upper[1], shard.bounds.upper[2]};
    std::vector<double> all_rank_bounds_6;
    rt.prepare([&] { all_rank_bounds_6.resize(static_cast<std::size_t>(rt.size) * 6); });
    check(MPI_Allgather(my_bounds.data(), 6, MPI_DOUBLE, all_rank_bounds_6.data(), 6, MPI_DOUBLE,
                        rt.comm()),
          "MPI_Allgather(spatial shard bounds)");

    dist::DeviceBuckets<dist::TargetPacket<T>> halo_buckets;
    rt.prepare([&] {
        if (shard.count == 0) {
            halo_buckets.counts.assign(rt.size, 0);
        } else {
            halo_buckets = dist::build_halo_packets_device<T>(
                shard, rt.size, rank_nonempty, all_rank_bounds_6, scaled_inv, reach,
                plan.options.budget.images, dev, stream);
        }
    });
    const Count dev_node_limit = static_cast<Count>(std::min<std::uint64_t>(
        plan.options.budget.nodes, static_cast<std::uint64_t>(std::numeric_limits<Count>::max())));
    auto incoming_halos = exchange_device_packets<dist::TargetPacket<T>>(
        rt, halo_buckets.data.data(), halo_buckets.counts, dev, stream, dev_node_limit);
    halo_buckets.data.reset();
    const Count total_target_images = count(incoming_halos.data.size());
    const Count remote_target_images = total_target_images - incoming_halos.received[rt.rank];
    const Count remote_halo_sent =
        std::accumulate(incoming_halos.sent.begin(), incoming_halos.sent.end(), Count{0}) -
        incoming_halos.sent[rt.rank];
    const Count halo_transport_bytes = incoming_halos.transport_bytes;

    // 5. GPU-resident explicit-image exact neighbor search on spatial shard.
    DeviceNeighborList<T> local_edges;
    local_edges.device = dev;
    local_edges.stream = stream;
    rt.prepare([&] {
        dist::UnpackedTargets<T> targets;
        if (!incoming_halos.data.empty()) {
            targets = dist::unpack_target_packets_device<T>(
                incoming_halos.data.data(), incoming_halos.data.size(), dev, stream);
        }
        incoming_halos.data.reset();

        SearchOptions local_opts = plan.options;
        // Sort once after input-rank routing (or in the zero-remote fast path).
        local_opts.ordering = Ordering::unspecified;
        CudaExecution dev_exec = plan.execution;
        dev_exec.positions = PositionMemory::device;
        local_edges = tonari::search_explicit_images_device<T>(
            ExplicitImages<T>{
                std::span<const T>(shard.positions.data(), shard.positions.size()),
                std::span<const Count>(shard.ids.data(), shard.ids.size()),
                std::span<const Count>(shard.wraps.data(), shard.wraps.size()),
                std::span<const T>(targets.positions.data(), targets.positions.size()),
                std::span<const Count>(targets.ids.data(), targets.ids.size()),
                std::span<const Count>(targets.wraps.data(), targets.wraps.size()),
                std::span<const Count>(targets.images.data(), targets.images.size()),
                plan.geometry.cell},
            local_opts, dev_exec);
    });

    // 6. Route edges back to each source point's input rank on GPU.
    dist::EdgeRoutingPlan routing;
    rt.prepare([&] {
        if (local_edges.edge_count == 0) {
            routing.counts.assign(rt.size, 0);
            routing.has_remote_edges = false;
            routing.source_input_slot =
                DeviceArray<std::int64_t>(nullptr, 0, 0, dev, stream, false);
        } else {
            routing = dist::analyze_edge_destinations_device<T>(local_edges, shard, rt.rank,
                                                                rt.size, dev, stream);
        }
    });
    shard = {};

    int local_has_remote = routing.has_remote_edges ? 1 : 0;
    int any_remote = 0;
    check(MPI_Allreduce(&local_has_remote, &any_remote, 1, MPI_INT, MPI_MAX, rt.comm()),
          "MPI_Allreduce(device remote edge check)");

    DeviceResult<T> result;
    Count routed_sent = 0;
    Count routed_received = 0;
    Count routed_transport_bytes = 0;
    if (!any_remote) {
        // Fast path: all edges already reside on their source points' input ranks.
        rt.prepare([&] {
            if (plan.options.ordering != Ordering::unspecified && local_edges.edge_count > 1) {
                dist::sort_device_edges_with_slots<T>(local_edges, routing.source_input_slot,
                                                      plan.options.ordering, dev, stream);
            }
            const detail::DeviceScope scope(dev);
            detail::cuda_check(cudaStreamSynchronize(stream),
                               "cudaStreamSynchronize(search_device fast path)");
        });
        result.neighbors = std::move(local_edges);
        result.source_input_slot = std::move(routing.source_input_slot);
    } else {
        DeviceArray<dist::EdgePacket<T>> send_edges;
        const Diagnostics saved_diag = local_edges.diagnostics;
        rt.prepare([&] {
            if (local_edges.edge_count > 0) {
                send_edges =
                    dist::pack_routed_edges_device<T>(local_edges, routing, plan.options.vectors,
                                                      plan.options.distances, dev, stream);
            }
        });
        local_edges = {};
        routing.dest_rank.reset();
        routing.source_input_slot.reset();

        const Count dev_edge_limit = static_cast<Count>(
            std::min<std::uint64_t>(plan.options.budget.edges,
                                    static_cast<std::uint64_t>(std::numeric_limits<Count>::max())));
        auto incoming_edges = exchange_device_packets<dist::EdgePacket<T>>(
            rt, send_edges.data(), routing.counts, dev, stream, dev_edge_limit);
        send_edges.reset();
        routed_sent =
            std::accumulate(incoming_edges.sent.begin(), incoming_edges.sent.end(), Count{0}) -
            incoming_edges.sent[rt.rank];
        routed_received = std::accumulate(incoming_edges.received.begin(),
                                          incoming_edges.received.end(), Count{0}) -
                          incoming_edges.received[rt.rank];
        routed_transport_bytes = incoming_edges.transport_bytes;

        result.neighbors.device = dev;
        result.neighbors.stream = stream;
        result.neighbors.diagnostics = saved_diag;
        result.source_input_slot = DeviceArray<std::int64_t>(nullptr, 0, 0, dev, stream, false);
        rt.prepare([&] {
            if (!incoming_edges.data.empty()) {
                dist::unpack_and_sort_edge_packets_device<T>(
                    incoming_edges.data.data(), incoming_edges.data.size(), plan.options.vectors,
                    plan.options.distances, plan.options.ordering, dev, stream, result.neighbors,
                    result.source_input_slot);
            }
            const detail::DeviceScope scope(dev);
            detail::cuda_check(cudaStreamSynchronize(stream),
                               "cudaStreamSynchronize(search_device routed path)");
        });
        incoming_edges.data.reset();
    }

    auto& metrics = result.metrics;
    metrics.input_atoms = input_atoms;
    metrics.spatial_atoms = spatial_atoms;
    metrics.target_images = total_target_images;
    metrics.remote_target_images = remote_target_images;
    metrics.halo_bytes_sent = bytes(remote_halo_sent, sizeof(dist::TargetPacket<T>));
    metrics.halo_bytes_received = bytes(remote_target_images, sizeof(dist::TargetPacket<T>));
    metrics.routed_edges_sent = routed_sent;
    metrics.routed_edges_received = routed_received;
    metrics.routed_edge_bytes_sent = bytes(routed_sent, sizeof(dist::EdgePacket<T>));
    metrics.routed_edge_bytes_received = bytes(routed_received, sizeof(dist::EdgePacket<T>));
    metrics.host_storage_bytes = 0;
    metrics.transport_bytes = sum(sum(id_transport_bytes, migrated_transport_bytes),
                                  sum(halo_transport_bytes, routed_transport_bytes));
    metrics.wall_seconds = MPI_Wtime() - start;
    check(MPI_Allreduce(&metrics.wall_seconds, &metrics.max_rank_wall_seconds, 1, MPI_DOUBLE,
                        MPI_MAX, rt.comm()),
          "MPI_Allreduce(max rank wall time)");
    result.epoch = ++plan.epoch;
    result.plan_ = impl_;
    return result;
}

template <Coordinate T>
NeighborList<T> Plan<T>::gather(const Result<T>& result, int root, Count max_bytes) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    const auto& plan = *impl_;
    const auto& rt = plan.rt();
    rt.agree(std::array{std::uint64_t(Operation::gather), plan.epoch});
    rt.agree(std::array{std::uint64_t(root), std::uint64_t(max_bytes)});
    rt.prepare([&] {
        if (result.plan_.lock() != impl_ || result.epoch != plan.epoch)
            throw InputError("MPI result belongs to another plan or has a stale epoch");
    });
    return gather_edges(rt, result.neighbors, root, max_bytes, plan.options.vectors,
                        plan.options.distances);
}

template <Coordinate T>
DeviceNeighborList<T> Plan<T>::gather_device(const DeviceResult<T>& result, int root,
                                             Count max_bytes) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    const auto& plan = *impl_;
    const auto& rt = plan.rt();
    rt.agree(std::array{std::uint64_t(Operation::gather_device), plan.epoch});
    rt.agree(std::array{std::uint64_t(root), std::uint64_t(max_bytes)});
    rt.prepare([&] {
        if (result.plan_.lock() != impl_ || result.epoch != plan.epoch)
            throw InputError("MPI device result belongs to another plan or has a stale epoch");
    });
    return gather_device_edges(rt, result.neighbors, root, max_bytes, plan.options.vectors,
                               plan.options.distances, plan.execution.device,
                               plan.execution.stream);
}

namespace {

template <Coordinate T>
BatchResult<T> batch_search(MPI_Comm comm, int root, BatchView<T> batch, std::span<const Count> ids,
                            const SearchOptions& options, const CudaExecution& execution) {
    Runtime rt(comm);
    rt.agree(std::array{std::uint64_t(Operation::batch)});
    rt.agree(std::array{std::uint64_t(root)});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] { environment.emplace(); });
    agree_options<T>(rt, options, execution, /*allow_device_positions=*/false);
    using Atom = detail::Wire<T, 3, 0>;
    std::vector<std::vector<StructureWire<T>>> structures;
    std::vector<std::vector<Atom>> atoms;
    rt.prepare([&] {
        if (root < 0 || root >= rt.size)
            throw InputError("batch root is outside the communicator");
        structures.resize(rt.size);
        atoms.resize(rt.size);
        if (rt.rank != root) {
            if (!ids.empty() || !batch.positions.empty() || !batch.offsets.empty() ||
                !batch.cells.empty() || !batch.pbc.empty())
                throw InputError("only the root may supply a whole batch");
            return;
        }
        if (batch.offsets.empty() || batch.offsets.front() != 0 ||
            batch.offsets.size() - 1 != ids.size() || batch.positions.size() % 3 ||
            batch.offsets.back() != count(batch.positions.size() / 3) ||
            !std::ranges::is_sorted(batch.offsets) || batch.cells.size() % 9 ||
            batch.cells.size() / 9 != ids.size() || batch.pbc.size() % 3 ||
            batch.pbc.size() / 3 != ids.size())
            throw InputError(
                "invalid whole-batch positions, offsets, cell, PBC or identity extents");
        if (!std::ranges::all_of(batch.positions, [](T x) { return std::isfinite(x); }) ||
            !std::ranges::all_of(batch.cells, [](T x) { return std::isfinite(x); }) ||
            std::ranges::any_of(batch.pbc, [](auto p) { return p > 1; }))
            throw InputError("invalid positions, cell or PBC in whole batch");
        std::vector<std::size_t> order(ids.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::ranges::sort(order, {}, [&](std::size_t i) { return ids[i]; });
        Count previous_id = -1;
        for (std::size_t i : order) {
            if (ids[i] <= previous_id)
                throw InputError("batch structure IDs must be unique and nonnegative");
            previous_id = ids[i];
        }
        // Lexicographic local structure slots follow increasing public IDs,
        // so remapping preserves edge order and aligned geometry. Source
        // grouping follows original concatenated atom order instead.
        if (options.ordering != Ordering::lexicographic)
            std::iota(order.begin(), order.end(), std::size_t{0});
        for (std::size_t i : order) {
            const auto peer = i % rt.size;
            const Count start = batch.offsets[i], end = batch.offsets[i + 1];
            StructureWire<T> wire;
            wire.ints = {ids[i], start, end - start};
            std::copy_n(batch.cells.begin() + 9 * i, 9, wire.reals.begin());
            std::copy_n(batch.pbc.begin() + 3 * i, 3, wire.flags.begin());
            structures[peer].push_back(wire);
            for (Count p = start; p < end; ++p) {
                Atom atom;
                std::copy_n(batch.positions.begin() + 3 * p, 3, atom.reals.begin());
                atoms[peer].push_back(atom);
            }
        }
    });
    auto headers = exchange_payload(rt, structures);
    auto positions = exchange_payload(rt, atoms);
    BatchResult<T> result;
    rt.prepare([&] {
        std::vector<T> local_positions, local_cells;
        std::vector<std::uint8_t> local_pbc;
        std::vector<Count> offsets{0};
        local_positions.reserve(positions.data.size() * 3);
        for (const auto& atom : positions.data)
            local_positions.insert(local_positions.end(), atom.reals.begin(), atom.reals.end());
        for (const auto& wire : headers.data) {
            result.structure_ids.push_back(wire.ints[0]);
            result.first_atoms.push_back(wire.ints[1]);
            offsets.push_back(sum(offsets.back(), wire.ints[2]));
            local_cells.insert(local_cells.end(), wire.reals.begin(), wire.reals.end());
            local_pbc.insert(local_pbc.end(), wire.flags.begin(), wire.flags.end());
        }
        if (offsets.back() != count(positions.data.size()))
            throw SearchError("received inconsistent whole-batch structure and atom counts");
        CudaExecution host_exec = execution;
        host_exec.positions = PositionMemory::host;
        result.neighbors = tonari::neighbor_list<T>(
            BatchView<T>{local_positions, offsets, local_cells, local_pbc}, options, host_exec);
        for (auto& edge : result.neighbors.edges) {
            const auto structure = edge.structure;
            const Count first = result.first_atoms[structure];
            const Count local_first = offsets[structure];
            edge.structure = result.structure_ids[structure];
            edge.source = sum(first, edge.source - local_first);
            edge.target = sum(first, edge.target - local_first);
        }
    });
    return result;
}

template <Coordinate T>
DeviceBatchResult<T> batch_search_device(MPI_Comm comm, int root, BatchView<T> batch,
                                         std::span<const Count> ids, const SearchOptions& options,
                                         const CudaExecution& execution) {
    Runtime rt(comm);
    rt.agree(std::array{std::uint64_t(Operation::batch_device)});
    rt.agree(std::array{std::uint64_t(root)});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] {
        environment.emplace();
        if (rt.size > 1)
            detail::require_cuda_aware_mpi();
    });
    agree_options<T>(rt, options, execution, /*allow_device_positions=*/true);
    const int dev = execution.device;
    const cudaStream_t stream = execution.stream;

    std::vector<std::vector<StructureWire<T>>> structures;
    std::vector<Count> send_coord_counts;
    DeviceArray<T> send_positions;
    rt.prepare([&] {
        if (root < 0 || root >= rt.size)
            throw InputError("batch root is outside the communicator");
        structures.resize(rt.size);
        send_coord_counts.assign(rt.size, 0);
        if (rt.rank != root) {
            if (!ids.empty() || !batch.positions.empty() || !batch.offsets.empty() ||
                !batch.cells.empty() || !batch.pbc.empty())
                throw InputError("only the root may supply a whole batch");
            return;
        }
        if (batch.offsets.empty() || batch.offsets.front() != 0 ||
            batch.offsets.size() - 1 != ids.size() || batch.positions.size() % 3 ||
            batch.offsets.back() != count(batch.positions.size() / 3) ||
            !std::ranges::is_sorted(batch.offsets) || batch.cells.size() % 9 ||
            batch.cells.size() / 9 != ids.size() || batch.pbc.size() % 3 ||
            batch.pbc.size() / 3 != ids.size())
            throw InputError(
                "invalid whole-batch positions, offsets, cell, PBC or identity extents");
        detail::validate_device_pointer(batch.positions.data(), batch.positions.size(), dev);
        if (!std::ranges::all_of(batch.cells, [](T x) { return std::isfinite(x); }) ||
            std::ranges::any_of(batch.pbc, [](auto p) { return p > 1; }))
            throw InputError("invalid cell or PBC in whole batch");
        std::vector<std::size_t> order(ids.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::ranges::sort(order, {}, [&](std::size_t i) { return ids[i]; });
        Count previous_id = -1;
        for (std::size_t i : order) {
            if (ids[i] <= previous_id)
                throw InputError("batch structure IDs must be unique and nonnegative");
            previous_id = ids[i];
        }
        if (options.ordering != Ordering::lexicographic)
            std::iota(order.begin(), order.end(), std::size_t{0});

        std::vector<std::vector<std::pair<Count, Count>>> peer_ranges(rt.size);
        for (std::size_t i : order) {
            const auto peer = static_cast<int>(i % static_cast<std::size_t>(rt.size));
            const Count start = batch.offsets[i], end = batch.offsets[i + 1];
            const Count natoms = end - start;
            StructureWire<T> wire;
            wire.ints = {ids[i], start, natoms};
            std::copy_n(batch.cells.begin() + 9 * i, 9, wire.reals.begin());
            std::copy_n(batch.pbc.begin() + 3 * i, 3, wire.flags.begin());
            structures[peer].push_back(wire);
            send_coord_counts[peer] = sum(send_coord_counts[peer], bytes(natoms, 3));
            if (natoms > 0)
                peer_ranges[peer].emplace_back(start, natoms);
        }
        if (!batch.positions.empty()) {
            const detail::DeviceScope scope(dev);
            send_positions = detail::allocate_device_array<T>(batch.positions.size(), dev, stream);
            Count dst_coord = 0;
            for (int peer = 0; peer < rt.size; ++peer) {
                for (const auto& [start, natoms] : peer_ranges[peer]) {
                    const Count ncoords = bytes(natoms, 3);
                    const Count nbytes = bytes(ncoords, sizeof(T));
                    detail::cuda_check(cudaMemcpyAsync(send_positions.data() + dst_coord,
                                                       batch.positions.data() + bytes(start, 3),
                                                       static_cast<std::size_t>(nbytes),
                                                       cudaMemcpyDeviceToDevice, stream),
                                       "cudaMemcpyAsync(D2D batch pack)");
                    dst_coord = sum(dst_coord, ncoords);
                }
            }
        }
    });

    auto headers = exchange_payload(rt, structures);
    auto local_positions =
        exchange_device_packets<T>(rt, send_positions.data(), send_coord_counts, dev, stream);
    send_positions.reset();

    DeviceBatchResult<T> result;
    result.neighbors.device = dev;
    result.neighbors.stream = stream;
    rt.prepare([&] {
        std::vector<T> local_cells;
        std::vector<std::uint8_t> local_pbc;
        std::vector<Count> offsets{0};
        result.structure_ids.reserve(headers.data.size());
        result.first_atoms.reserve(headers.data.size());
        offsets.reserve(headers.data.size() + 1);
        local_cells.reserve(headers.data.size() * 9);
        local_pbc.reserve(headers.data.size() * 3);
        for (const auto& wire : headers.data) {
            result.structure_ids.push_back(wire.ints[0]);
            result.first_atoms.push_back(wire.ints[1]);
            offsets.push_back(sum(offsets.back(), wire.ints[2]));
            local_cells.insert(local_cells.end(), wire.reals.begin(), wire.reals.end());
            local_pbc.insert(local_pbc.end(), wire.flags.begin(), wire.flags.end());
        }
        if (bytes(offsets.back(), 3) != count(local_positions.data.size()))
            throw SearchError("received inconsistent whole-batch structure and atom counts");
        CudaExecution dev_exec = execution;
        dev_exec.positions = PositionMemory::device;
        result.neighbors = tonari::neighbor_list_device<T>(
            BatchView<T>{
                std::span<const T>(local_positions.data.data(), local_positions.data.size()),
                offsets, local_cells, local_pbc},
            options, dev_exec);
        if (result.neighbors.edge_count > 0) {
            dist::remap_batch_edges_device<T>(result.neighbors, result.structure_ids,
                                              result.first_atoms, offsets, dev, stream);
        }
        const detail::DeviceScope scope(dev);
        detail::cuda_check(cudaStreamSynchronize(stream),
                           "cudaStreamSynchronize(distribute_batch_device)");
    });
    return result;
}

} // namespace

template <Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm comm, int root, BatchView<T> batch,
                                std::span<const Count> ids, const SearchOptions& options,
                                CudaExecution execution) {
    return batch_search(comm, root, batch, ids, options, execution);
}

template <Coordinate T>
NeighborList<T> gather_batch(MPI_Comm comm, const BatchResult<T>& result, int root,
                             Count max_bytes) {
    Runtime rt(comm);
    rt.agree(std::array{std::uint64_t(Operation::gather_batch)});
    rt.agree(std::array{real_tag<T>, std::uint64_t(root), std::uint64_t(max_bytes)});
    int local =
        (result.neighbors.vectors.empty() ? 0 : 1) | (result.neighbors.distances.empty() ? 0 : 2);
    int fields = 0;
    check(MPI_Allreduce(&local, &fields, 1, MPI_INT, MPI_BOR, rt.comm()),
          "MPI_Allreduce(batch geometry fields)");
    return gather_edges(rt, result.neighbors, root, max_bytes, (fields & 1) != 0,
                        (fields & 2) != 0);
}

template <Coordinate T>
DeviceBatchResult<T>
distribute_batch_device(MPI_Comm comm, int root, BatchView<T> batch, std::span<const Count> ids,
                        const SearchOptions& options, CudaExecution execution) {
    return batch_search_device(comm, root, batch, ids, options, execution);
}

template <Coordinate T>
DeviceNeighborList<T> gather_batch_device(MPI_Comm comm, const DeviceBatchResult<T>& result,
                                          int root, Count max_bytes) {
    Runtime rt(comm);
    rt.agree(std::array{std::uint64_t(Operation::gather_batch_device)});
    rt.agree(std::array{real_tag<T>, std::uint64_t(root), std::uint64_t(max_bytes)});
    int local =
        (result.neighbors.vectors.empty() ? 0 : 1) | (result.neighbors.distances.empty() ? 0 : 2);
    int fields = 0;
    check(MPI_Allreduce(&local, &fields, 1, MPI_INT, MPI_BOR, rt.comm()),
          "MPI_Allreduce(device batch geometry fields)");
    return gather_device_edges(rt, result.neighbors, root, max_bytes, (fields & 1) != 0,
                               (fields & 2) != 0, result.neighbors.device, result.neighbors.stream);
}

template class Plan<float>;
template class Plan<double>;

template BatchResult<float> distribute_batch(MPI_Comm, int, BatchView<float>,
                                             std::span<const Count>, const SearchOptions&,
                                             CudaExecution);
template BatchResult<double> distribute_batch(MPI_Comm, int, BatchView<double>,
                                              std::span<const Count>, const SearchOptions&,
                                              CudaExecution);

template NeighborList<float> gather_batch(MPI_Comm, const BatchResult<float>&, int, Count);
template NeighborList<double> gather_batch(MPI_Comm, const BatchResult<double>&, int, Count);

template DeviceBatchResult<float> distribute_batch_device(MPI_Comm, int, BatchView<float>,
                                                          std::span<const Count>,
                                                          const SearchOptions&, CudaExecution);
template DeviceBatchResult<double> distribute_batch_device(MPI_Comm, int, BatchView<double>,
                                                           std::span<const Count>,
                                                           const SearchOptions&, CudaExecution);

template DeviceNeighborList<float> gather_batch_device(MPI_Comm, const DeviceBatchResult<float>&,
                                                       int, Count);
template DeviceNeighborList<double> gather_batch_device(MPI_Comm, const DeviceBatchResult<double>&,
                                                        int, Count);

} // namespace tonari::mpi
