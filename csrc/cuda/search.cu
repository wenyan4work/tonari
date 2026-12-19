#include <tonari/cuda.hpp>

#include "binning.hpp"
#include "exact.cuh"
#include "geometry.hpp"
#include "pair_policy.hpp"
#include "tensor_core.cuh"
#include "validation.hpp"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda/std/tuple>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

namespace tonari::cuda_detail {
namespace {

using detail::clamped_bin_floor;
using detail::ExplicitTargetKey;
using detail::FloatingEnvironment;
using detail::Interval;
using detail::kCoordinateLimit;
using detail::prepare_geometry;
using detail::require_input;
using detail::require_search;
using detail::require_unique_source_ids;
using detail::require_unique_target_keys;
using detail::validate_batch_view;
using detail::validate_explicit_extents;
using detail::validate_options;
using PositionBounds = std::array<Interval, 3>;

constexpr int threads = 128;
constexpr int tile_capacity = 1 << 18;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw SearchError(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class DeviceScope {
    int previous_{};
    bool restore_ = false;

public:
    explicit DeviceScope(int device) {
        require_input(device >= 0, "CUDA device must be nonnegative");
        check(cudaGetDevice(&previous_), "get current CUDA device");
        if (previous_ != device) {
            check(cudaSetDevice(device), "set CUDA execution device");
            restore_ = true;
        }
    }
    DeviceScope(const DeviceScope&) = delete;
    ~DeviceScope() {
        if (restore_)
            cudaSetDevice(previous_);
    }
};

struct DeviceStorage {
    uint64_t active = 0;
    uint64_t& peak;
};

template <class T> class DeviceBuffer {
    DeviceStorage& storage_;
    size_t bytes_ = 0;
    T* data_ = nullptr;

public:
    DeviceBuffer(DeviceStorage& storage, size_t count) : storage_(storage) {
        if (count == 0)
            return;
        require_search(count <= std::numeric_limits<size_t>::max() / sizeof(T),
                       "CUDA allocation byte count exceeds checked range");
        bytes_ = count * sizeof(T);
        require_search(bytes_ <= std::numeric_limits<uint64_t>::max() - storage_.active,
                       "CUDA aggregate allocation exceeds checked range");
        check(cudaMalloc(&data_, bytes_), "allocate CUDA search buffer");
        storage_.active += bytes_;
        storage_.peak = std::max(storage_.peak, storage_.active);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (data_ != nullptr)
            cudaFree(data_);
        storage_.active -= bytes_;
    }
    T* data() const { return data_; }
    size_t size_bytes() const { return bytes_; }
};

template <class T> void upload(T* destination, std::span<const T> source, cudaStream_t stream) {
    if (!source.empty())
        check(cudaMemcpyAsync(destination, source.data(), source.size_bytes(),
                              cudaMemcpyHostToDevice, stream),
              "stage CUDA search inputs");
}

template <class T> void download(std::span<T> destination, const T* source, cudaStream_t stream) {
    if (!destination.empty())
        check(cudaMemcpyAsync(destination.data(), source, destination.size_bytes(),
                              cudaMemcpyDeviceToHost, stream),
              "read CUDA search output");
}

void finish(cudaStream_t stream) {
    check(cudaStreamSynchronize(stream), "complete CUDA neighbor search");
}

// Keep asynchronous host copy buffers alive when a later operation fails.
class StreamOnError {
    cudaStream_t stream_;
    int exception_count_ = std::uncaught_exceptions();

public:
    explicit StreamOnError(cudaStream_t stream) : stream_(stream) {}
    StreamOnError(const StreamOnError&) = delete;
    ~StreamOnError() {
        if (std::uncaught_exceptions() > exception_count_)
            cudaStreamSynchronize(stream_);
    }
};

template <class T> void require_host(std::span<const T> input) {
    if (input.empty())
        return;
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, input.data()), "inspect CUDA host input");
    require_input(attributes.type == cudaMemoryTypeHost ||
                      attributes.type == cudaMemoryTypeUnregistered,
                  "host input must be in host memory");
}

void validate_execution(CudaExecution execution) {
    require_input(execution.positions == PositionMemory::host ||
                      execution.positions == PositionMemory::device,
                  "invalid CUDA position memory location");
    int stream_device = -1;
    check(cudaStreamGetDevice(execution.stream, &stream_device), "inspect CUDA execution stream");
    require_input(stream_device == execution.device,
                  "CUDA stream must belong to the execution device");
}

template <class T>
std::span<const T> stage_positions(std::span<const T> input, std::vector<T>& host,
                                   CudaExecution execution) {
    if (input.empty())
        return input;
    switch (execution.positions) {
    case PositionMemory::host:
        require_host(input);
        return input;
    case PositionMemory::device: {
        cudaPointerAttributes attributes{};
        check(cudaPointerGetAttributes(&attributes, input.data()), "inspect CUDA positions");
        require_input(attributes.type == cudaMemoryTypeDevice &&
                          attributes.device == execution.device,
                      "device positions must belong to the execution device");
        host.resize(input.size());
        const StreamOnError guard(execution.stream);
        download(std::span<T>(host), input.data(), execution.stream);
        finish(execution.stream);
        return host;
    }
    }
    throw InputError("invalid CUDA position memory location");
}

struct Atom {
    double position[3];
    int64_t id;
    int64_t wrap[3];
};

struct TargetImage {
    int64_t atom;
    int64_t image[3];
};

struct Bin {
    int64_t cell[3];
};

struct BinDecomposer {
    __host__ __device__ auto operator()(Bin& bin) const {
        return cuda::std::tie(bin.cell[0], bin.cell[1], bin.cell[2]);
    }
};

struct Query {
    Bin lo, hi;
};

struct Candidate {
    int64_t source, target;
};

struct PackedEdge {
    int64_t source, target;
    int32_t shift[3];
};

struct SearchView {
    const Atom* sources;
    const Atom* targets;
    const TargetImage* nodes;
    const Bin* sorted_bins;
    const int64_t* sorted_nodes;
    const Query* queries;
    int64_t node_count;
    double cell[9];
    double cutoff;
    bool half, self;
};

__device__ bool less(Bin a, Bin b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.cell[axis] != b.cell[axis])
            return a.cell[axis] < b.cell[axis];
    }
    return false;
}

__device__ int64_t lower_bound(SearchView search, Bin key) {
    int64_t low = 0;
    int64_t high = search.node_count;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (less(search.sorted_bins[middle], key))
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

__device__ bool contains(Query query, Bin key) {
    for (int axis = 0; axis < 3; ++axis)
        if (key.cell[axis] < query.lo.cell[axis] || key.cell[axis] > query.hi.cell[axis])
            return false;
    return true;
}

template <class Visit>
__device__ void visit_ranges(SearchView search, int64_t source, Visit visit) {
    if (search.sorted_bins == nullptr) {
        visit(0, search.node_count, false);
        return;
    }
    const Query query = search.queries[source];
    double volume = 1;
    for (int axis = 0; axis < 3; ++axis)
        volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
    if (volume > 128 || volume > search.node_count) {
        // A wide uncertainty range can cover many empty bins. Search the
        // occupied x slab, then prune y and z per node in the classifier.
        constexpr int64_t first = INT64_MIN;
        const int64_t begin = lower_bound(search, {{query.lo.cell[0], first, first}});
        const int64_t end = lower_bound(search, {{query.hi.cell[0] + 1, first, first}});
        visit(begin, end, true);
        return;
    }
    for (int64_t x = query.lo.cell[0]; x <= query.hi.cell[0]; ++x)
        for (int64_t y = query.lo.cell[1]; y <= query.hi.cell[1]; ++y)
            for (int64_t z = query.lo.cell[2]; z <= query.hi.cell[2]; ++z) {
                const int64_t begin = lower_bound(search, {{x, y, z}});
                const int64_t end = lower_bound(search, {{x, y, z + 1}});
                if (begin != end)
                    visit(begin, end, false);
            }
}

__global__ void count_slots(SearchView search, int64_t first, int64_t rows, int64_t* counts) {
    for (int64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int64_t total = 0;
        visit_ranges(search, first + row,
                     [&] __device__(int64_t begin, int64_t end, bool) { total += end - begin; });
        counts[row] = total;
    }
}

__device__ void public_shift(const Atom& source, const Atom& target, const TargetImage& image,
                             int64_t (&shift)[3]) {
    for (int axis = 0; axis < 3; ++axis)
        shift[axis] = image.image[axis] + source.wrap[axis] - target.wrap[axis];
}

__global__ void classify(SearchView search, int64_t first_source, const int* offsets,
                         int64_t row_slice, Candidate* slots, Decision* decisions,
                         int* candidate_count) {
    const int64_t source_index = first_source + blockIdx.x;
    const Atom& source = search.sources[source_index];
    const int output_start = offsets[blockIdx.x];
    const int output_end = offsets[blockIdx.x + 1];
    int64_t ordinal = 0;
    int visited = 0;
    visit_ranges(search, source_index, [&] __device__(int64_t begin, int64_t end, bool check_bin) {
        const int64_t start = max(int64_t{0}, row_slice - ordinal);
        const int64_t stop = min(end - begin, row_slice + output_end - output_start - ordinal);
        for (int64_t index = start + threadIdx.x; index < stop; index += blockDim.x) {
            const int slot = output_start + static_cast<int>(ordinal + index - row_slice);
            decisions[slot] = Decision::reject;
            if (check_bin &&
                !contains(search.queries[source_index], search.sorted_bins[begin + index]))
                continue;
            const int64_t node_index =
                search.sorted_nodes == nullptr ? begin + index : search.sorted_nodes[begin + index];
            const TargetImage& node = search.nodes[node_index];
            const Atom& target = search.targets[node.atom];
            int64_t shift[3];
            public_shift(source, target, node, shift);
            using namespace tonari::detail;
            if (is_zero_shift_self_pair(source.id, target.id, shift)) {
                if (!search.self)
                    continue;
            } else if (search.half && !is_canonical_half_pair(source.id, target.id, shift)) {
                continue;
            }
            ++visited;
            slots[slot] = {source_index, node_index};
            decisions[slot] =
                filter(source.position, target.position, search.cell, shift, search.cutoff);
        }
        ordinal += end - begin;
    });
    using BlockReduce = cub::BlockReduce<int, threads>;
    __shared__ BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0)
        atomicAdd(candidate_count, total);
}

struct Match {
    const Decision* decisions;
    Decision value;
    __device__ bool operator()(int slot) const { return decisions[slot] == value; }
};

__global__ void refine(SearchView search, const Candidate* slots, Decision* decisions,
                       const int* ambiguous, const int* ambiguous_count) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < *ambiguous_count;
         index += blockDim.x * gridDim.x) {
        const int slot = ambiguous[index];
        const Candidate work = slots[slot];
        const TargetImage& image = search.nodes[work.target];
        const Atom& source = search.sources[work.source];
        const Atom& target = search.targets[image.atom];
        int64_t shift[3];
        public_shift(source, target, image, shift);
        decisions[slot] =
            exact_inside(source.position, target.position, search.cell, shift, search.cutoff)
                ? Decision::accept
                : Decision::reject;
    }
}

__global__ void fill(SearchView search, const Candidate* slots, const int* accepted, int count,
                     PackedEdge* output, double* vectors, double* distances, int* bad_shift) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        const Candidate work = slots[accepted[index]];
        const TargetImage& image = search.nodes[work.target];
        const Atom& source = search.sources[work.source];
        const Atom& target = search.targets[image.atom];
        int64_t shift[3];
        public_shift(source, target, image, shift);
        PackedEdge edge{source.id, target.id, {}};
        bool valid = true;
        for (int axis = 0; axis < 3; ++axis) {
            if (shift[axis] < INT32_MIN || shift[axis] > INT32_MAX)
                valid = false;
            else
                edge.shift[axis] = static_cast<int32_t>(shift[axis]);
        }
        if (!valid)
            atomicExch(bad_shift, 1);
        output[index] = edge;
        if (vectors != nullptr || distances != nullptr) {
            double d[3];
            for (int axis = 0; axis < 3; ++axis) {
                d[axis] = as_double(
                    displacement(source.position, target.position, search.cell, shift, axis));
                if (vectors != nullptr)
                    vectors[3 * index + axis] = d[axis];
            }
            if (distances != nullptr)
                distances[index] = hypot(hypot(d[0], d[1]), d[2]);
        }
    }
}

struct PreparedSearch {
    std::vector<Atom> sources;
    std::vector<Atom> separate_targets;
    std::vector<TargetImage> images;
    std::vector<Bin> bins;
    std::vector<Query> queries;
    std::array<double, 9> cell{};
    bool shared_atoms = false;
};

class CellIndex {
    PreparedSearch& prepared_;
    std::vector<PositionBounds> wrapped_sources_;
    std::array<long double, 3> uncertainty_{};
    double cutoff_;

public:
    CellIndex(PreparedSearch& prepared, double cutoff, bool enabled)
        : prepared_(prepared), cutoff_(cutoff) {
        if (enabled) {
            prepared_.bins.reserve(prepared_.images.capacity());
            wrapped_sources_.reserve(prepared_.sources.capacity());
        }
    }

    void add_source(const PositionBounds& bounds) { wrapped_sources_.push_back(bounds); }

    void add_target(PositionBounds bounds, const int64_t* image) {
        Bin bin{};
        for (int axis = 0; axis < 3; ++axis) {
            for (int row = 0; row < 3; ++row) {
                if (image[row] != 0) {
                    bounds[axis] = bounds[axis] + Interval(static_cast<long double>(image[row])) *
                                                      Interval(prepared_.cell[3 * row + axis]);
                }
            }
            const Interval position = bounds[axis];
            uncertainty_[axis] =
                std::max(uncertainty_[axis], detail::up(position.hi - position.lo));
            bin.cell[axis] = clamped_bin_floor(position.lo, cutoff_);
        }
        prepared_.bins.push_back(bin);
    }

    void finish() {
        prepared_.queries.reserve(wrapped_sources_.size());
        for (const PositionBounds& bounds : wrapped_sources_) {
            Query query{};
            for (int axis = 0; axis < 3; ++axis) {
                // A target with |D_axis| < cutoff has a lower bound within
                // the source interval expanded by cutoff and its uncertainty.
                const Interval reach =
                    bounds[axis] + Interval(-cutoff_, cutoff_) + Interval(-uncertainty_[axis], 0);
                query.lo.cell[axis] = clamped_bin_floor(reach.lo, cutoff_) - 1;
                query.hi.cell[axis] = clamped_bin_floor(reach.hi, cutoff_) + 1;
            }
            prepared_.queries.push_back(query);
        }
    }
};

bool choose_cells(const SearchOptions& options, size_t sources, size_t nodes) {
    switch (options.algorithm) {
    case Algorithm::automatic:
        return sources != 0 && nodes > 16384 / sources;
    case Algorithm::brute_force:
    case Algorithm::experimental_tensor_core:
        return false;
    case Algorithm::cell_list:
        return true;
    }
    throw InputError("invalid search algorithm");
}

template <class T>
Atom make_atom(std::span<const T> positions, size_t index, int64_t id, const int64_t* wrap) {
    Atom atom{};
    atom.id = id;
    for (int axis = 0; axis < 3; ++axis) {
        atom.position[axis] = static_cast<double>(positions[3 * index + axis]);
        require_input(std::isfinite(atom.position[axis]),
                      "positions must contain only finite values");
        require_search(wrap[axis] > -kCoordinateLimit && wrap[axis] < kCoordinateLimit,
                       "geometry-certification failed: explicit wrap exceeds checked range");
        atom.wrap[axis] = wrap[axis];
    }
    return atom;
}

PositionBounds wrap_atom(const Atom& atom, const std::array<double, 9>& cell) {
    PositionBounds bounds{};
    for (int axis = 0; axis < 3; ++axis) {
        bounds[axis] = Interval(atom.position[axis]);
        for (int row = 0; row < 3; ++row) {
            if (atom.wrap[row] != 0) {
                bounds[axis] = bounds[axis] - Interval(static_cast<long double>(atom.wrap[row])) *
                                                  Interval(cell[3 * row + axis]);
            }
        }
    }
    return bounds;
}

template <Coordinate T>
PreparedSearch prepare_explicit(ExplicitImages<T> input, const SearchOptions& options) {
    validate_explicit_extents(input, options);
    require_unique_source_ids(input.source_ids);

    PreparedSearch prepared;
    std::copy(input.cell.begin(), input.cell.end(), prepared.cell.begin());
    prepared.sources.reserve(input.source_ids.size());
    prepared.separate_targets.reserve(input.target_ids.size());
    prepared.images.reserve(input.target_ids.size());
    const bool use_cells = choose_cells(options, input.source_ids.size(), input.target_ids.size());
    CellIndex index(prepared, options.cutoff, use_cells);
    for (size_t row = 0; row < input.source_ids.size(); ++row) {
        const int64_t id = input.source_ids[row];
        const Atom atom = make_atom(input.sources, row, id, input.source_wraps.data() + 3 * row);
        if (use_cells) {
            index.add_source(wrap_atom(atom, prepared.cell));
        }
        prepared.sources.push_back(atom);
    }
    std::vector<ExplicitTargetKey> target_keys;
    target_keys.reserve(input.target_ids.size());
    for (size_t row = 0; row < input.target_ids.size(); ++row) {
        const int64_t id = input.target_ids[row];
        require_input(id >= 0, "target global IDs must be nonnegative");
        const Atom atom = make_atom(input.targets, row, id, input.target_wraps.data() + 3 * row);
        TargetImage node{static_cast<int64_t>(row), {}};
        for (int axis = 0; axis < 3; ++axis) {
            const int64_t image = input.target_images[3 * row + axis];
            require_search(image > -kCoordinateLimit && image < kCoordinateLimit,
                           "geometry-certification failed: explicit image exceeds checked range");
            node.image[axis] = image;
        }
        target_keys.emplace_back(id, node.image[0] - atom.wrap[0], node.image[1] - atom.wrap[1],
                                 node.image[2] - atom.wrap[2]);
        if (use_cells) {
            index.add_target(wrap_atom(atom, prepared.cell), node.image);
        }
        prepared.separate_targets.push_back(atom);
        prepared.images.push_back(node);
    }
    require_unique_target_keys(target_keys);
    if (use_cells) {
        index.finish();
    }
    return prepared;
}

PreparedSearch prepare_local(std::span<const double> positions, const double* cell,
                             const uint8_t* pbc, int64_t offset, int64_t image_budget,
                             const SearchOptions& options, Diagnostics& diagnostics) {
    const auto geometry = prepare_geometry(positions, cell, pbc, options.cutoff, image_budget);
    PreparedSearch prepared;
    prepared.cell = geometry.cell;
    prepared.shared_atoms = true;
    const size_t count = positions.size() / 3;
    if (count == 0)
        return prepared;
    require_search(count <= static_cast<uint64_t>(options.budget.nodes / geometry.image_count),
                   "resource limit exceeded: target-image nodes");
    diagnostics.images += geometry.image_count;
    const size_t nodes = count * geometry.image_count;
    prepared.sources.reserve(count);
    prepared.images.reserve(nodes);
    const bool use_cells = choose_cells(options, count, nodes);
    CellIndex index(prepared, options.cutoff, use_cells);
    for (size_t row = 0; row < count; ++row) {
        prepared.sources.push_back(make_atom(positions, row, offset + static_cast<int64_t>(row),
                                             geometry.wraps[row].data()));
        if (use_cells)
            index.add_source(geometry.wrapped[row]);
    }
    for (int64_t x = geometry.lower[0]; x <= geometry.upper[0]; ++x)
        for (int64_t y = geometry.lower[1]; y <= geometry.upper[1]; ++y)
            for (int64_t z = geometry.lower[2]; z <= geometry.upper[2]; ++z)
                for (size_t row = 0; row < count; ++row) {
                    TargetImage node{static_cast<int64_t>(row), {x, y, z}};
                    if (use_cells)
                        index.add_target(geometry.wrapped[row], node.image);
                    prepared.images.push_back(node);
                }
    if (use_cells)
        index.finish();
    return prepared;
}

void sort_nodes(const PreparedSearch& prepared, Bin* sorted_bins, int64_t* sorted_nodes,
                cudaStream_t stream, DeviceStorage& storage) {
    const size_t count = prepared.images.size();
    DeviceBuffer<Bin> input_bins(storage, count);
    DeviceBuffer<int64_t> input_nodes(storage, count);
    std::vector<int64_t> order(count);
    std::iota(order.begin(), order.end(), int64_t{0});
    const StreamOnError guard(stream);
    upload(input_bins.data(), std::span<const Bin>(prepared.bins), stream);
    upload(input_nodes.data(), std::span<const int64_t>(order), stream);
    size_t bytes = 0;
    auto sort_pairs = [&](void* workspace) {
        return cub::DeviceRadixSort::SortPairs(
            workspace, bytes, input_bins.data(), sorted_bins, input_nodes.data(), sorted_nodes,
            static_cast<int64_t>(count), BinDecomposer{}, stream);
    };
    check(sort_pairs(nullptr), "size CUDA radix-sort workspace");
    DeviceBuffer<std::byte> workspace(storage, bytes);
    check(sort_pairs(workspace.data()), "sort CUDA target bins");
    finish(stream);
}

template <Coordinate T>
void append(NeighborList<T>& result, int64_t structure, std::span<const PackedEdge> edges,
            std::span<const double> vectors, std::span<const double> distances) {
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto& edge = edges[i];
        result.edges.push_back(
            {structure, edge.source, edge.target, {edge.shift[0], edge.shift[1], edge.shift[2]}});
        if (!vectors.empty())
            result.vectors.push_back({static_cast<T>(vectors[3 * i]),
                                      static_cast<T>(vectors[3 * i + 1]),
                                      static_cast<T>(vectors[3 * i + 2])});
        if (!distances.empty())
            result.distances.push_back(static_cast<T>(distances[i]));
    }
}

template <Coordinate T> void order_result(NeighborList<T>& result, Ordering ordering) {
    if (ordering == Ordering::unspecified)
        return;
    if (result.vectors.empty() && result.distances.empty() && ordering == Ordering::lexicographic) {
        std::sort(result.edges.begin(), result.edges.end());
        return;
    }
    std::vector<size_t> indices(result.edges.size());
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
        const auto& lhs = result.edges[a];
        const auto& rhs = result.edges[b];
        if (ordering == Ordering::lexicographic)
            return lhs < rhs;
        return std::tie(lhs.structure, lhs.source) < std::tie(rhs.structure, rhs.source);
    });
    NeighborList<T> ordered;
    ordered.diagnostics = result.diagnostics;
    ordered.edges.reserve(indices.size());
    ordered.vectors.reserve(result.vectors.size());
    ordered.distances.reserve(result.distances.size());
    for (size_t i : indices) {
        ordered.edges.push_back(result.edges[i]);
        if (!result.vectors.empty())
            ordered.vectors.push_back(result.vectors[i]);
        if (!result.distances.empty())
            ordered.distances.push_back(result.distances[i]);
    }
    result = std::move(ordered);
}

template <Coordinate T>
void run(NeighborList<T>& result, PreparedSearch& prepared, int64_t structure,
         const SearchOptions& options, cudaStream_t stream) {
    const size_t source_count = prepared.sources.size();
    const size_t node_count = prepared.images.size();
    result.diagnostics.target_nodes =
        std::max<uint64_t>(result.diagnostics.target_nodes, node_count);
    const bool tensor_core = options.algorithm == Algorithm::experimental_tensor_core;
    const bool cell_list = choose_cells(options, source_count, node_count);
    if (tensor_core) {
        result.diagnostics.tensor_core_sources += source_count;
    } else if (cell_list) {
        result.diagnostics.cell_list_sources += source_count;
    } else {
        result.diagnostics.brute_force_sources += source_count;
    }
    if (node_count == 0 || source_count == 0)
        return;
    const size_t sorted_count = cell_list ? node_count : 0;
    DeviceStorage storage{0, result.diagnostics.device_storage_bytes};
    DeviceBuffer<Atom> sources(storage, source_count);
    result.diagnostics.device_source_bytes =
        std::max<uint64_t>(result.diagnostics.device_source_bytes, sources.size_bytes());
    DeviceBuffer<Atom> other_targets(storage, prepared.separate_targets.size());
    DeviceBuffer<TargetImage> nodes(storage, node_count);
    DeviceBuffer<Bin> sorted_bins(storage, sorted_count);
    DeviceBuffer<int64_t> sorted_nodes(storage, sorted_count);
    DeviceBuffer<Query> queries(storage, prepared.queries.size());
    upload(sources.data(), std::span<const Atom>(prepared.sources), stream);
    upload(other_targets.data(), std::span<const Atom>(prepared.separate_targets), stream);
    upload(nodes.data(), std::span<const TargetImage>(prepared.images), stream);
    upload(queries.data(), std::span<const Query>(prepared.queries), stream);
    if (cell_list)
        sort_nodes(prepared, sorted_bins.data(), sorted_nodes.data(), stream, storage);

    SearchView search{sources.data(),
                      prepared.shared_atoms ? sources.data() : other_targets.data(),
                      nodes.data(),
                      sorted_bins.data(),
                      sorted_nodes.data(),
                      queries.data(),
                      static_cast<int64_t>(node_count),
                      {},
                      options.cutoff,
                      options.half_list,
                      options.include_self};
    std::copy(prepared.cell.begin(), prepared.cell.end(), search.cell);

    // Device work arrays are bounded even if one source interacts with many
    // target images. Counts schedule disjoint tiles of source/node work.
    constexpr int row_batch = 4096;
    const int capacity = static_cast<int>(std::min<uint64_t>(
        tile_capacity,
        source_count > tile_capacity / node_count ? tile_capacity : source_count * node_count));
    std::vector<int64_t> counts(std::min<size_t>(source_count, row_batch));
    std::vector<int> offsets;
    offsets.reserve(counts.size() + 1);
    std::vector<PackedEdge> edges;
    std::vector<double> vectors, distances;
    const StreamOnError guard(stream);
    DeviceBuffer<int64_t> device_counts(storage, counts.size());
    DeviceBuffer<int> device_offsets(storage, counts.size() + 1);
    DeviceBuffer<Candidate> slots(storage, capacity);
    DeviceBuffer<Decision> decisions(storage, capacity);
    DeviceBuffer<int> compacted(storage, capacity);
    DeviceBuffer<int> candidate_count(storage, 1), ambiguous_count(storage, 1),
        accepted_count(storage, 1), bad_shift(storage, 1);
    DeviceBuffer<PackedEdge> output(storage, capacity);
    DeviceBuffer<double> output_vectors(storage, options.vectors ? 3 * capacity : 0);
    DeviceBuffer<double> output_distances(storage, options.distances ? capacity : 0);
    size_t select_bytes = 0;
    auto select = [&](void* workspace, int n, int* count, Decision value) {
        return cub::DeviceSelect::If(workspace, select_bytes, cuda::counting_iterator<int>(0),
                                     compacted.data(), count, n, Match{decisions.data(), value},
                                     stream);
    };
    check(select(nullptr, capacity, ambiguous_count.data(), Decision::ambiguous),
          "size CUDA candidate compaction workspace");
    DeviceBuffer<std::byte> select_workspace(storage, select_bytes);

    auto finish_tile = [&](int n) {
        int counts_host[3]{};
        int shift_error = 0;
        const StreamOnError tile_guard(stream);
        check(select(select_workspace.data(), n, ambiguous_count.data(), Decision::ambiguous),
              "compact ambiguous CUDA candidates");
        const int blocks = (n + threads - 1) / threads;
        refine<<<blocks, threads, 0, stream>>>(search, slots.data(), decisions.data(),
                                               compacted.data(), ambiguous_count.data());
        check(cudaGetLastError(), "launch CUDA exact refinement");
        check(select(select_workspace.data(), n, accepted_count.data(), Decision::accept),
              "compact accepted CUDA candidates");

        download(std::span<int>(counts_host, 1), candidate_count.data(), stream);
        download(std::span<int>(counts_host + 1, 1), ambiguous_count.data(), stream);
        download(std::span<int>(counts_host + 2, 1), accepted_count.data(), stream);
        finish(stream);
        result.diagnostics.candidates += counts_host[0];
        result.diagnostics.exact_resolutions += counts_host[1];
        const int count = counts_host[2];
        if (count == 0) {
            return;
        }
        require_search(static_cast<uint64_t>(count) <=
                           static_cast<uint64_t>(options.budget.edges) - result.edges.size(),
                       "resource limit exceeded: output edges");
        check(cudaMemsetAsync(bad_shift.data(), 0, sizeof(int), stream),
              "initialize CUDA shift status");
        fill<<<(count + threads - 1) / threads, threads, 0, stream>>>(
            search, slots.data(), compacted.data(), count, output.data(), output_vectors.data(),
            output_distances.data(), bad_shift.data());
        check(cudaGetLastError(), "launch CUDA neighbor output");
        edges.resize(count);
        if (options.vectors) {
            vectors.resize(3 * count);
        }
        if (options.distances) {
            distances.resize(count);
        }
        download(std::span<PackedEdge>(edges), output.data(), stream);
        download(std::span<double>(vectors), output_vectors.data(), stream);
        download(std::span<double>(distances), output_distances.data(), stream);
        download(std::span<int>(&shift_error, 1), bad_shift.data(), stream);
        finish(stream);
        require_search(shift_error == 0,
                       "a cell shift required by the neighbor list exceeds the int32 output range");
        append(result, structure, edges, vectors, distances);
    };

    if (tensor_core) {
        const size_t node_step = std::min<size_t>(node_count, static_cast<size_t>(capacity));
        const size_t source_step = std::max<size_t>(
            1, std::min<size_t>(source_count, static_cast<size_t>(capacity) / node_step));
        for (size_t s0 = 0; s0 < source_count; s0 += source_step) {
            const size_t s_rows = std::min(source_step, source_count - s0);
            for (size_t n0 = 0; n0 < node_count; n0 += node_step) {
                const size_t n_cols = std::min(node_step, node_count - n0);
                const int n = static_cast<int>(s_rows * n_cols);
                check(cudaMemsetAsync(candidate_count.data(), 0, sizeof(int), stream),
                      "initialize CUDA candidate count");
                const dim3 grid(static_cast<unsigned>((n_cols + 15) / 16),
                                static_cast<unsigned>((s_rows + 15) / 16));
                classify_tensor_core<<<grid, 32, 0, stream>>>(
                    search, static_cast<int64_t>(s0), static_cast<int64_t>(s_rows),
                    static_cast<int64_t>(n0), static_cast<int64_t>(n_cols), slots.data(),
                    decisions.data(), candidate_count.data());
                check(cudaGetLastError(), "launch CUDA experimental Tensor Core screen");
                finish_tile(n);
            }
        }
        return;
    }

    auto tile = [&](int64_t first, int64_t slice) {
        const int n = offsets.back();
        if (n == 0) {
            return;
        }
        const StreamOnError tile_guard(stream);
        check(cudaMemsetAsync(candidate_count.data(), 0, sizeof(int), stream),
              "initialize CUDA candidate count");
        upload(device_offsets.data(), std::span<const int>(offsets), stream);
        classify<<<static_cast<unsigned>(offsets.size() - 1), threads, 0, stream>>>(
            search, first, device_offsets.data(), slice, slots.data(), decisions.data(),
            candidate_count.data());
        check(cudaGetLastError(), "launch CUDA cutoff filter");
        finish_tile(n);
    };

    for (size_t first = 0; first < source_count; first += row_batch) {
        const int rows = static_cast<int>(std::min<size_t>(row_batch, source_count - first));
        if (cell_list) {
            count_slots<<<(rows + threads - 1) / threads, threads, 0, stream>>>(
                search, static_cast<int64_t>(first), rows, device_counts.data());
            check(cudaGetLastError(), "launch CUDA cell-list counts");
            download(std::span<int64_t>(counts.data(), rows), device_counts.data(), stream);
            finish(stream);
        } else {
            std::fill_n(counts.begin(), rows, static_cast<int64_t>(node_count));
        }
        int row = 0;
        while (row < rows) {
            offsets.assign(1, 0);
            if (counts[row] > capacity) {
                for (int64_t slice = 0; slice < counts[row];) {
                    const int count =
                        static_cast<int>(std::min<int64_t>(capacity, counts[row] - slice));
                    offsets.resize(2);
                    offsets[1] = count;
                    tile(static_cast<int64_t>(first + row), slice);
                    slice += count;
                }
                ++row;
                continue;
            }
            const int start = row;
            while (row < rows && counts[row] <= capacity - offsets.back()) {
                offsets.push_back(offsets.back() + static_cast<int>(counts[row]));
                ++row;
            }
            tile(static_cast<int64_t>(first + start), 0);
        }
    }
}

} // namespace
} // namespace tonari::cuda_detail

namespace tonari {
using namespace cuda_detail;

template <Coordinate T>
NeighborList<T> neighbor_list(BatchView<T> input, const SearchOptions& options,
                              CudaExecution execution) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        const DeviceScope device(execution.device);
        validate_execution(execution);
        require_host(input.offsets);
        require_host(input.cells);
        require_host(input.pbc);
        const size_t count = validate_batch_view(input);
        std::vector<T> host;
        input.positions = stage_positions(input.positions, host, execution);
        NeighborList<T> result;
        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            const auto coordinates = input.positions.subspan(3 * first, 3 * (last - first));
            const std::vector<double> positions(coordinates.begin(), coordinates.end());
            std::array<double, 9> cell;
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            auto prepared = prepare_local(
                positions, cell.data(), input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                options.budget.images - static_cast<int64_t>(result.diagnostics.images), options,
                result.diagnostics);
            run(result, prepared, static_cast<int64_t>(batch), options, execution.stream);
        }
        order_result(result, options.ordering);
        return result;
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host staging allocation");
    }
}

template <Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> input, const SearchOptions& options,
                                       CudaExecution execution) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        const DeviceScope device(execution.device);
        validate_execution(execution);
        require_host(input.source_ids);
        require_host(input.source_wraps);
        require_host(input.target_ids);
        require_host(input.target_wraps);
        require_host(input.target_images);
        std::vector<T> sources, targets;
        input.sources = stage_positions(input.sources, sources, execution);
        input.targets = stage_positions(input.targets, targets, execution);
        auto prepared = prepare_explicit(input, options);
        NeighborList<T> result;
        run(result, prepared, 0, options, execution.stream);
        order_result(result, options.ordering);
        return result;
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host staging allocation");
    }
}

template NeighborList<float> neighbor_list(BatchView<float>, const SearchOptions&, CudaExecution);
template NeighborList<double> neighbor_list(BatchView<double>, const SearchOptions&, CudaExecution);
template NeighborList<float> search_explicit_images(ExplicitImages<float>, const SearchOptions&,
                                                    CudaExecution);
template NeighborList<double> search_explicit_images(ExplicitImages<double>, const SearchOptions&,
                                                     CudaExecution);

} // namespace tonari
