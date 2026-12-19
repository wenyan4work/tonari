#include "partition.hpp"
#include "transport.hpp"
#include "validation.hpp"

#include <bit>
#include <cmath>
#include <optional>
#include <tuple>
#include <variant>

namespace tonari::mpi {
namespace {

using detail::bytes;
using detail::check;
using detail::Count;
using detail::count;
using detail::exchange_payload;
using detail::Runtime;
using detail::sum;
using tonari::detail::FloatingEnvironment;
using tonari::detail::Partition;
using tonari::detail::validate_options;

using Execution = std::variant<CpuExecution
#ifdef TONARI_MPI_WITH_CUDA
                               ,
                               CudaExecution
#endif
                               >;

enum class Operation : std::uint64_t { plan, distribute, build, gather, batch, gather_batch };

template <Coordinate T> constexpr std::uint64_t real_tag = sizeof(T);

std::uint64_t option_bits(double value) {
    return std::bit_cast<std::uint64_t>(value);
}

template <Coordinate T>
void agree_options(const Runtime& rt, const SearchOptions& options, const Execution& execution) {
    rt.agree(std::array<std::uint64_t, 9>{
        real_tag<T>, execution.index(), option_bits(options.cutoff),
        std::uint64_t(options.algorithm), std::uint64_t(options.ordering),
        options.half_list | (std::uint64_t(options.include_self) << 1) |
            (std::uint64_t(options.vectors) << 2) | (std::uint64_t(options.distances) << 3),
        std::uint64_t(options.budget.images), std::uint64_t(options.budget.nodes),
        std::uint64_t(options.budget.edges)});
    rt.prepare([&] {
        validate_options(options);
        if (const auto* cpu = std::get_if<CpuExecution>(&execution)) {
            if (cpu->threads < 1) {
                throw InputError("CPU thread count must be positive");
            }
            if (options.algorithm == Algorithm::experimental_tensor_core) {
                throw InputError("experimental_tensor_core requires the CUDA backend");
            }
        }
#ifdef TONARI_MPI_WITH_CUDA
        if (const auto* cuda = std::get_if<CudaExecution>(&execution)) {
            if (cuda->device < 0)
                throw InputError("CUDA execution requires a nonnegative device index");
            if (cuda->positions != PositionMemory::host)
                throw InputError("the MPI adapter requires host-resident position spans");
        }
#endif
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
    });
}

template <Coordinate T>
void validate_shard(std::span<const T> positions, std::span<const Count> ids) {
    if (positions.size() % 3 || positions.size() / 3 != ids.size())
        throw InputError("positions must contain one Cartesian triple per atom ID");
    if (!std::all_of(positions.begin(), positions.end(), [](T x) { return std::isfinite(x); }))
        throw InputError("positions must contain only finite values");
    if (std::any_of(ids.begin(), ids.end(), [](Count id) { return id < 0; }))
        throw InputError("global atom IDs must be nonnegative");
}

void validate_ids(const Runtime& rt, std::span<const Count> ids) {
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
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
            throw InputError("global atom IDs must be unique");
    });
}

struct Domain {
    std::optional<Partition> partition;
    int axis{};
    std::array<double, 3> lower{}, upper{};
    std::vector<double> cuts;
};

double outward_endpoint(long double bound, bool upper) {
    if (std::abs(bound) > std::numeric_limits<double>::max())
        throw SearchError(
            "geometry-certification failed: MPI chart endpoint exceeds binary64 range");
    double rounded = static_cast<double>(bound);
    if (upper ? rounded < bound : rounded > bound)
        rounded = std::nextafter(rounded, upper ? INFINITY : -INFINITY);
    return rounded;
}

template <Coordinate T> std::array<double, 3> point(std::span<const T> pos, std::size_t row) {
    return {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]};
}

template <Coordinate T>
Domain make_domain(const Runtime& rt, std::span<const T> pos, const Geometry<T>& geo, Mode mode) {
    Domain result;
    int local_nonempty = !pos.empty(), nonempty = 0;
    check(MPI_Allreduce(&local_nonempty, &nonempty, 1, MPI_INT, MPI_MAX, rt.comm()),
          "MPI_Allreduce(nonempty domain)");
    if (!nonempty)
        return result;
    std::array<double, 3> lower, upper;
    lower.fill(INFINITY);
    upper.fill(-INFINITY);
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
    rt.prepare([&] {
        long double longest = -1;
        for (int axis = 0; axis < 3; ++axis) {
            if (geo.pbc[axis]) {
                result.lower[axis] = 0;
                result.upper[axis] = 1;
            }
            const auto* row = result.partition->basis().data() + 3 * axis;
            const auto length =
                std::hypot(static_cast<long double>(row[0]), static_cast<long double>(row[1]),
                           static_cast<long double>(row[2])) *
                (static_cast<long double>(result.upper[axis]) - result.lower[axis]);
            if (length > longest) {
                result.axis = axis;
                longest = length;
            }
        }
        const int domains = mode == Mode::replicated ? 1 : rt.size;
        result.cuts.resize(std::size_t(domains) + 1);
        double start = result.lower[result.axis], end = result.upper[result.axis];
        for (std::size_t i = 0; i < result.cuts.size(); ++i)
            result.cuts[i] = std::lerp(start, end, double(i) / domains);
    });
    return result;
}

template <Coordinate T> using AtomWire = detail::Wire<T, 3, 5>;
template <Coordinate T> using TargetWire = detail::Wire<T, 3, 9>;
template <Coordinate T> using EdgeWire = detail::Wire<T, 4, 6>;
template <Coordinate T> using StructureWire = detail::Wire<T, 9, 3, 3>;

template <Coordinate T>
std::vector<AtomWire<T>> migrate(const Runtime& rt, std::span<const T> positions,
                                 std::span<const Count> ids, std::span<const Origin> origin,
                                 const Domain& domain, Mode mode) {
    std::vector<std::vector<AtomWire<T>>> outgoing;
    rt.prepare([&] {
        outgoing.resize(rt.size);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int destination = mode == Mode::replicated
                                        ? int(ids[i] % rt.size)
                                        : domain.partition->owner_with_cuts(
                                              point(positions, i), domain.axis, domain.cuts);
            const Origin caller = origin.empty() ? Origin{rt.rank, count(i)} : origin[i];
            AtomWire<T> wire;
            std::copy_n(positions.begin() + 3 * i, 3, wire.reals.begin());
            wire.ints = {ids[i], caller.rank, caller.slot, rt.rank, count(i)};
            outgoing[destination].push_back(wire);
        }
    });
    auto transfer = exchange_payload(rt, outgoing);
    std::ranges::sort(transfer.data, {}, [](const auto& wire) { return wire.ints[0]; });
    return std::move(transfer.data);
}

template <Coordinate T>
NeighborList<T> local_search(BatchView<T> view, const SearchOptions& options,
                             const Execution& execution) {
    return std::visit([&](const auto& exec) { return neighbor_list(view, options, exec); },
                      execution);
}

template <Coordinate T>
NeighborList<T> local_search(ExplicitImages<T> view, const SearchOptions& options,
                             const Execution& execution) {
    return std::visit([&](const auto& exec) { return search_explicit_images(view, options, exec); },
                      execution);
}

template <Coordinate T> Count result_bytes(Count n, bool vectors, bool distances) {
    return bytes(n, sizeof(Edge) + (vectors ? sizeof(std::array<T, 3>) : 0) +
                        (distances ? sizeof(T) : 0));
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

} // namespace

template <Coordinate T> struct Plan<T>::Impl {
    std::optional<Runtime> runtime;
    Geometry<T> geometry{};
    SearchOptions options{};
    Execution execution{};
    Mode mode{};
    std::uint64_t epoch{};

    static std::shared_ptr<Impl> make(MPI_Comm comm, Geometry<T> geometry,
                                      const SearchOptions& options, Execution exec, Mode mode) {
        Runtime rt(comm);
        rt.agree(std::array{std::uint64_t(Operation::plan)});
        std::optional<FloatingEnvironment> environment;
        rt.prepare([&] { environment.emplace(); });
        agree_options<T>(rt, options, exec);
        agree_geometry(rt, geometry, mode);
        std::shared_ptr<Impl> next;
        rt.prepare([&] { next = std::make_shared<Impl>(); });
        next->runtime.emplace(std::move(rt));
        next->geometry = geometry;
        next->options = options;
        // MPI results provide CSR offsets. Ordering source rows by ID yields
        // valid CSR under both grouping and complete lexicographic sorting.
        if (next->options.ordering == Ordering::unspecified)
            next->options.ordering = Ordering::source;
        next->execution = exec;
        next->mode = mode;
        return next;
    }

    void unpack(const std::vector<AtomWire<T>>& packets, OwnedAtoms<T>& owned) {
        owned.positions_.reserve(packets.size() * 3);
        owned.ids_.reserve(packets.size());
        owned.original_.reserve(packets.size());
        owned.previous_.reserve(packets.size());
        for (const auto& packet : packets) {
            const auto& meta = packet.ints;
            owned.positions_.insert(owned.positions_.end(), packet.reals.begin(),
                                    packet.reals.end());
            owned.ids_.push_back(meta[0]);
            owned.original_.push_back({int(meta[1]), meta[2]});
            owned.previous_.push_back({int(meta[3]), meta[4]});
        }
    }
};

template <Coordinate T>
Plan<T>::Plan(MPI_Comm comm, Geometry<T> geo, const SearchOptions& options, CpuExecution execution,
              Mode mode)
    : impl_(Impl::make(comm, geo, options, execution, mode)) {}

#ifdef TONARI_MPI_WITH_CUDA
template <Coordinate T>
Plan<T>::Plan(MPI_Comm comm, Geometry<T> geo, const SearchOptions& options, CudaExecution execution,
              Mode mode)
    : impl_(Impl::make(comm, geo, options, execution, mode)) {}
#endif

template <Coordinate T> Plan<T>::~Plan() = default;
template <Coordinate T> Plan<T>::Plan(Plan&&) noexcept = default;

template <Coordinate T>
OwnedAtoms<T> Plan<T>::distribute(std::span<const T> pos, std::span<const Count> ids) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    auto& plan = *impl_;
    const auto& rt = *plan.runtime;
    rt.agree(std::array{std::uint64_t(Operation::distribute), plan.epoch});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] {
        environment.emplace();
        validate_shard(pos, ids);
        if (plan.epoch == UINT64_MAX)
            throw SearchError("MPI plan epoch exhausted");
    });
    validate_ids(rt, ids);
    const auto domain = make_domain(rt, pos, plan.geometry, plan.mode);
    const auto packets = migrate(rt, pos, ids, {}, domain, plan.mode);
    OwnedAtoms<T> owned;
    rt.prepare([&] { plan.unpack(packets, owned); });
    owned.epoch_ = ++plan.epoch;
    owned.plan_ = impl_;
    return owned;
}

template <Coordinate T> Result<T> Plan<T>::build(OwnedAtoms<T>& layout) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    auto& plan = *impl_;
    const auto& rt = *plan.runtime;
    const double start = MPI_Wtime();
    rt.agree(std::array{std::uint64_t(Operation::build), plan.epoch});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] {
        environment.emplace();
        if (layout.plan_.lock() != impl_ || layout.epoch_ != plan.epoch)
            throw InputError("MPI layout belongs to another plan or has a stale epoch");
        if (plan.epoch == UINT64_MAX)
            throw SearchError("MPI plan epoch exhausted");
        validate_shard(std::as_const(layout).positions(), layout.ids());
    });
    const auto domain =
        make_domain(rt, std::as_const(layout).positions(), plan.geometry, plan.mode);
    OwnedAtoms<T> next;
    {
        const auto packets = migrate(rt, std::as_const(layout).positions(), layout.ids(),
                                     layout.original_, domain, plan.mode);
        rt.prepare([&] { plan.unpack(packets, next); });
    }
    auto active_ranks = rt.allgather(int(!next.ids_.empty()), MPI_INT);
    std::vector<Count> source_wraps;
    std::vector<std::vector<TargetWire<T>>> outgoing;
    rt.prepare([&] {
        outgoing.resize(rt.size);
        source_wraps.reserve(next.positions_.size());
        Count sent_images = 0;
        const auto append = [&](const auto& wraps, const auto& images, std::size_t source,
                                int peer) {
            sent_images = sum(sent_images, count(images.size()));
            const Count limit = plan.options.budget.images;
            if (sent_images > limit)
                throw SearchError("MPI halo image budget exceeded: demand at least " +
                                  std::to_string(sent_images) + ", limit " + std::to_string(limit));
            for (const auto& image : images) {
                TargetWire<T> packet;
                std::copy_n(next.positions_.begin() + 3 * source, 3, packet.reals.begin());
                packet.ints = {next.ids_[source], rt.rank,  count(source), wraps[0], wraps[1],
                               wraps[2],          image[0], image[1],      image[2]};
                outgoing[peer].push_back(packet);
            }
        };
        for (std::size_t source = 0; source < next.ids_.size(); ++source) {
            auto original = point(std::as_const(next).positions(), source);
            const auto wraps = domain.partition->transform(original).wraps;
            source_wraps.insert(source_wraps.end(), wraps.begin(), wraps.end());
            const auto images_for = [&](int destination) {
                return domain.partition->halo_images_with_cuts(
                    original, domain.axis, domain.lower, domain.upper, domain.cuts, destination,
                    plan.options.cutoff, plan.options.budget.images - sent_images);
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
    auto incoming = exchange_payload(rt, outgoing, plan.options.budget.nodes);
    outgoing.clear();
    Result<T> result;
    rt.prepare([&] {
        result.owned_ids = next.ids_;
        result.targets.reserve(incoming.data.size());
        result.target_positions.reserve(incoming.data.size());
        std::vector<T> target_positions;
        std::vector<Count> target_ids, target_wraps, target_images;
        const auto triples = bytes(count(incoming.data.size()), 3);
        target_positions.reserve(triples);
        target_ids.reserve(incoming.data.size());
        target_wraps.reserve(triples);
        target_images.reserve(triples);

        // Track each target by its ID and image-minus-target-wrap. A source's
        // wrap is added only when deriving that source's public shift.
        using GhostKey = std::array<Count, 4>;
        const auto key = [](Count id, const auto& shift, const auto& wraps) -> GhostKey {
            return {id, shift[0] - wraps[0], shift[1] - wraps[1], shift[2] - wraps[2]};
        };
        std::vector<std::pair<GhostKey, Count>> ghost_slots;
        ghost_slots.reserve(incoming.data.size());
        for (const auto& packet : incoming.data) {
            const auto& meta = packet.ints;
            const std::array<Count, 3> wrap{meta[3], meta[4], meta[5]},
                image{meta[6], meta[7], meta[8]};
            ghost_slots.emplace_back(key(meta[0], image, wrap), count(result.targets.size()));
            result.targets.push_back({meta[0], {int(meta[1]), meta[2]}, wrap, image});
            result.target_positions.push_back(packet.reals);
            target_positions.insert(target_positions.end(), packet.reals.begin(),
                                    packet.reals.end());
            target_ids.push_back(meta[0]);
            target_wraps.insert(target_wraps.end(), wrap.begin(), wrap.end());
            target_images.insert(target_images.end(), image.begin(), image.end());
        }
        std::ranges::sort(ghost_slots);
        result.neighbors = local_search(
            ExplicitImages<T>{next.positions_, next.ids_, source_wraps, target_positions,
                              target_ids, target_wraps, target_images, plan.geometry.cell},
            plan.options, plan.execution);
        result.row_offsets.resize(next.ids_.size() + 1);
        result.source_local.reserve(result.neighbors.edges.size());
        result.target_local.reserve(result.neighbors.edges.size());
        Count previous = -1;
        for (const auto& edge : result.neighbors.edges) {
            const auto source = std::ranges::lower_bound(next.ids_, edge.source);
            if (source == next.ids_.end() || *source != edge.source)
                throw SearchError("local search emitted an unowned source");
            Count slot = source - next.ids_.begin();
            if (slot < previous)
                throw SearchError("local search emitted ungrouped source rows");
            previous = slot;
            auto ghost_key = key(edge.target, edge.shift, source_wraps.data() + 3 * slot);
            const auto ghost =
                std::ranges::lower_bound(ghost_slots, std::pair<GhostKey, Count>{ghost_key, -1});
            if (ghost == ghost_slots.end() || ghost->first != ghost_key)
                throw SearchError("local search emitted an unknown target image");
            result.source_local.push_back(slot);
            result.target_local.push_back(ghost->second);
            ++result.row_offsets[slot + 1];
        }
        for (std::size_t i = 1; i < result.row_offsets.size(); ++i)
            result.row_offsets[i] = sum(result.row_offsets[i], result.row_offsets[i - 1]);

        auto& metrics = result.metrics;
        metrics.owned_atoms = count(next.ids_.size());
        metrics.target_images = count(result.targets.size());
        metrics.remote_target_images = metrics.target_images - incoming.received[rt.rank];
        const Count remote_sent =
            std::accumulate(incoming.sent.begin(), incoming.sent.end(), Count{0}) -
            incoming.sent[rt.rank];
        constexpr Count payload = 3 * sizeof(T) + 9 * sizeof(Count);
        metrics.halo_bytes_sent = bytes(remote_sent, payload);
        metrics.halo_bytes_received = bytes(metrics.remote_target_images, payload);
        metrics.host_halo_storage_bytes =
            bytes(metrics.target_images, sizeof(TargetImage) + sizeof(std::array<T, 3>));
        metrics.host_owned_storage_bytes =
            bytes(metrics.owned_atoms, sizeof(Count) + 3 * sizeof(T) + 2 * sizeof(Origin));
        metrics.host_result_storage_bytes =
            sum(result_bytes<T>(count(result.neighbors.edges.size()), plan.options.vectors,
                                plan.options.distances),
                bytes(sum(count(result.row_offsets.size()),
                          sum(metrics.owned_atoms, bytes(count(result.neighbors.edges.size()), 2))),
                      sizeof(Count)));
        metrics.host_halo_transport_bytes = incoming.transport_bytes;
    });
    result.metrics.wall_seconds = MPI_Wtime() - start;
    check(MPI_Allreduce(&result.metrics.wall_seconds, &result.metrics.max_rank_wall_seconds, 1,
                        MPI_DOUBLE, MPI_MAX, rt.comm()),
          "MPI_Allreduce(max rank wall time)");
    next.epoch_ = ++plan.epoch;
    next.plan_ = impl_;
    layout = std::move(next);
    result.epoch = plan.epoch;
    result.plan_ = impl_;
    return result;
}

template <Coordinate T>
NeighborList<T> Plan<T>::gather(const Result<T>& result, int root, Count max_bytes) {
    if (!impl_)
        throw InputError("cannot use a moved-from MPI plan");
    const auto& plan = *impl_;
    const auto& rt = *plan.runtime;
    rt.agree(std::array{std::uint64_t(Operation::gather), plan.epoch});
    rt.agree(std::array{std::uint64_t(root), std::uint64_t(max_bytes)});
    rt.prepare([&] {
        if (result.plan_.lock() != impl_ || result.epoch != plan.epoch)
            throw InputError("MPI result belongs to another plan or has a stale epoch");
    });
    return gather_edges(rt, result.neighbors, root, max_bytes, plan.options.vectors,
                        plan.options.distances);
}

namespace {

template <Coordinate T>
BatchResult<T> batch_search(MPI_Comm comm, int root, BatchView<T> batch, std::span<const Count> ids,
                            const SearchOptions& options, const Execution& execution) {
    Runtime rt(comm);
    rt.agree(std::array{std::uint64_t(Operation::batch)});
    rt.agree(std::array{std::uint64_t(root)});
    std::optional<FloatingEnvironment> environment;
    rt.prepare([&] { environment.emplace(); });
    agree_options<T>(rt, options, execution);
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
        result.neighbors = local_search(
            BatchView<T>{local_positions, offsets, local_cells, local_pbc}, options, execution);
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

} // namespace

template <Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm comm, int root, BatchView<T> view,
                                std::span<const Count> ids, const SearchOptions& options,
                                CpuExecution execution) {
    return batch_search(comm, root, view, ids, options, execution);
}

#ifdef TONARI_MPI_WITH_CUDA
template <Coordinate T>
BatchResult<T> distribute_batch(MPI_Comm comm, int root, BatchView<T> view,
                                std::span<const Count> ids, const SearchOptions& options,
                                CudaExecution execution) {
    return batch_search(comm, root, view, ids, options, execution);
}
#endif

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
    return gather_edges(rt, result.neighbors, root, max_bytes, fields & 1, fields & 2);
}

template class Plan<float>;
template class Plan<double>;

template BatchResult<float> distribute_batch(MPI_Comm, int, BatchView<float>,
                                             std::span<const Count>, const SearchOptions&,
                                             CpuExecution);
template BatchResult<double> distribute_batch(MPI_Comm, int, BatchView<double>,
                                              std::span<const Count>, const SearchOptions&,
                                              CpuExecution);
#ifdef TONARI_MPI_WITH_CUDA
template BatchResult<float> distribute_batch(MPI_Comm, int, BatchView<float>,
                                             std::span<const Count>, const SearchOptions&,
                                             CudaExecution);
template BatchResult<double> distribute_batch(MPI_Comm, int, BatchView<double>,
                                              std::span<const Count>, const SearchOptions&,
                                              CudaExecution);
#endif

template NeighborList<float> gather_batch(MPI_Comm, const BatchResult<float>&, int, Count);
template NeighborList<double> gather_batch(MPI_Comm, const BatchResult<double>&, int, Count);

} // namespace tonari::mpi
