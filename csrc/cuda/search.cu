#include <tonari/cuda.hpp>

#include "binning.hpp"
#include "cuda_soa.hpp"
#include "exact.cuh"
#include "geometry.hpp"
#include "pair_policy.hpp"
#include "pinned_pool.hpp"
#include "tensor_core.cuh"
#include "validation.hpp"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/tuple>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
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

Interval fast_add_interval(Interval a, Interval b) noexcept {
    constexpr long double kSafe = 0x1p400L;
    if (std::isfinite(a.lo) && std::isfinite(a.hi) && std::isfinite(b.lo) && std::isfinite(b.hi) &&
        std::abs(a.lo) <= kSafe && std::abs(a.hi) <= kSafe && std::abs(b.lo) <= kSafe &&
        std::abs(b.hi) <= kSafe) {
        const long double lo = a.lo + b.lo;
        const long double hi = a.hi + b.hi;
        constexpr long double kEps = 0x1p-51L;
        constexpr long double kSub = 0x1p-1000L;
        return {lo - (kEps * std::abs(lo) + kSub), hi + (kEps * std::abs(hi) + kSub)};
    }
    return a + b;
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
        if (restore_) {
            cudaSetDevice(previous_);
        }
    }
};

struct DeviceStorage {
    uint64_t active = 0;
    uint64_t& peak;
    cudaStream_t stream = nullptr;
    bool use_async_pool = false;
};

bool device_supports_async_pool(int device) {
    constexpr int kMaxCachedDevices = 64;
    static std::array<std::atomic<int8_t>, kMaxCachedDevices> cache{};
    if (device >= 0 && device < kMaxCachedDevices) {
        const int8_t cached = cache[static_cast<size_t>(device)].load(std::memory_order_acquire);
        if (cached != 0) {
            return cached > 0;
        }
    }
    int mem_pools = 0;
    check(cudaDeviceGetAttribute(&mem_pools, cudaDevAttrMemoryPoolsSupported, device),
          "query CUDA stream-ordered memory pool support");
    if (mem_pools != 0) {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess && pool != nullptr) {
            // Retain up to 384 MiB in the default stream-ordered pool to avoid
            // repeated OS page-table unmap/remap stalls between search calls.
            uint64_t threshold = 384ULL * 1024ULL * 1024ULL;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        }
        cudaGetLastError();
    }
    if (device >= 0 && device < kMaxCachedDevices) {
        cache[static_cast<size_t>(device)].store(mem_pools != 0 ? int8_t{1} : int8_t{-1},
                                                 std::memory_order_release);
    }
    return mem_pools != 0;
}

void trim_default_device_pool() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int mem_pools = 0;
    if (cudaDeviceGetAttribute(&mem_pools, cudaDevAttrMemoryPoolsSupported, dev) == cudaSuccess &&
        mem_pools != 0) {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool != nullptr) {
            cudaMemPoolTrimTo(pool, 0);
        }
    }
    cudaGetLastError();
}

template <class T> class DeviceBuffer {
    DeviceStorage& storage_;
    size_t bytes_ = 0;
    T* data_ = nullptr;

public:
    DeviceBuffer(DeviceStorage& storage, size_t count) : storage_(storage) {
        if (count == 0) {
            return;
        }
        require_search(count <= std::numeric_limits<size_t>::max() / sizeof(T),
                       "CUDA allocation byte count exceeds checked range");
        bytes_ = count * sizeof(T);
        require_search(bytes_ <= std::numeric_limits<uint64_t>::max() - storage_.active,
                       "CUDA aggregate allocation exceeds checked range");
        if (storage_.use_async_pool) {
            check(cudaMallocAsync(&data_, bytes_, storage_.stream), "allocate CUDA search buffer");
        } else {
            check(cudaMalloc(&data_, bytes_), "allocate CUDA search buffer");
        }
        storage_.active += bytes_;
        storage_.peak = std::max(storage_.peak, storage_.active);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (data_ != nullptr) {
            if (storage_.use_async_pool) {
                cudaFreeAsync(data_, storage_.stream);
            } else {
                cudaFree(data_);
            }
        }
        storage_.active -= bytes_;
    }
    T* data() const { return data_; }
    size_t size_bytes() const { return bytes_; }
    void swap(DeviceBuffer& other) noexcept {
        std::swap(bytes_, other.bytes_);
        std::swap(data_, other.data_);
    }
};

template <class T> void upload(T* destination, std::span<const T> source, cudaStream_t stream) {
    if (!source.empty()) {
        check(cudaMemcpyAsync(destination, source.data(), source.size_bytes(),
                              cudaMemcpyHostToDevice, stream),
              "stage CUDA search inputs");
    }
}

template <class T> void download(std::span<T> destination, const T* source, cudaStream_t stream) {
    if (!destination.empty()) {
        check(cudaMemcpyAsync(destination.data(), source, destination.size_bytes(),
                              cudaMemcpyDeviceToHost, stream),
              "read CUDA search output");
    }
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
        if (std::uncaught_exceptions() > exception_count_) {
            cudaStreamSynchronize(stream_);
        }
    }
};

// Measures Step 3 (GPU neighbor search on device, excluding H2D input upload
// and D2H output copy) using CUDA stream events with zero extra sync.
class GpuStep3Timer {
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
    bool active_ = false;
    bool stopped_ = false;

public:
    GpuStep3Timer() {
        check(cudaEventCreate(&start_), "create CUDA Step 3 start event");
        check(cudaEventCreate(&stop_), "create CUDA Step 3 stop event");
    }
    GpuStep3Timer(const GpuStep3Timer&) = delete;
    GpuStep3Timer& operator=(const GpuStep3Timer&) = delete;
    ~GpuStep3Timer() {
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
    }

    void begin(cudaStream_t stream) {
        if (!active_) {
            check(cudaEventRecord(start_, stream), "record CUDA Step 3 start");
            active_ = true;
            stopped_ = false;
        }
    }

    void end_before_d2h(cudaStream_t stream) {
        if (active_ && !stopped_) {
            check(cudaEventRecord(stop_, stream), "record CUDA Step 3 stop");
            stopped_ = true;
        }
    }

    void commit(uint64_t& target_ns, bool sync_if_needed = false) {
        if (!active_ || !stopped_) {
            return;
        }
        if (sync_if_needed) {
            check(cudaEventSynchronize(stop_), "sync CUDA Step 3 stop event");
        }
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start_, stop_), "measure CUDA Step 3 elapsed time");
        if (ms > 0.0f) {
            target_ns += static_cast<uint64_t>(std::llround(static_cast<double>(ms) * 1.0e6));
        }
        active_ = false;
        stopped_ = false;
    }
};

template <class T> void require_host(std::span<const T> input) {
    if (input.empty()) {
        return;
    }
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
    if (input.empty()) {
        return input;
    }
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

struct Float3 {
    float x, y, z;
};

struct Bin {
    int64_t cell[3];
    __host__ __device__ bool operator==(const Bin& other) const {
        return cell[0] == other.cell[0] && cell[1] == other.cell[1] && cell[2] == other.cell[2];
    }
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
    const Float3* source_fmid;
    const Float3* node_fmid;
    const Bin* sorted_bins;
    const int64_t* sorted_nodes;
    const Bin* unique_bins;
    const int* run_offsets;
    const int* run_lengths;
    const int* hash_table;
    uint32_t hash_mask;
    const Query* queries;
    int64_t node_count;
    double cell[9];
    double cutoff;
    float fast_reject_r2;
    float fast_accept_r2;
    bool fast_fp32;
    bool half, self;
};

__device__ __forceinline__ uint32_t hash_bin_u32(int64_t x, int64_t y, int64_t z) {
    uint64_t h = static_cast<uint64_t>(x) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(y) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>(z) * 0x94d049bb133111ebULL;
    h ^= h >> 30U;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27U;
    return static_cast<uint32_t>(h);
}

__global__ void iota_nodes(int64_t* out, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        out[i] = i;
    }
}

__global__ void insert_hash_table(const Bin* unique_bins, const int* num_runs_ptr, int* table,
                                  uint32_t mask) {
    const int num_runs = *num_runs_ptr;
    for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_runs;
         idx += static_cast<int>(blockDim.x * gridDim.x)) {
        const Bin b = unique_bins[idx];
        uint32_t slot = hash_bin_u32(b.cell[0], b.cell[1], b.cell[2]) & mask;
        while (atomicCAS(&table[slot], -1, idx) != -1) {
            slot = (slot + 1U) & mask;
        }
    }
}

__device__ bool less(Bin a, Bin b) {
    for (int axis = 0; axis < 3; ++axis) {
        if (a.cell[axis] != b.cell[axis]) {
            return a.cell[axis] < b.cell[axis];
        }
    }
    return false;
}

__device__ int64_t lower_bound(SearchView search, Bin key) {
    int64_t low = 0;
    int64_t high = search.node_count;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (less(search.sorted_bins[middle], key)) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

__device__ bool contains(Query query, Bin key) {
    for (int axis = 0; axis < 3; ++axis) {
        if (key.cell[axis] < query.lo.cell[axis] || key.cell[axis] > query.hi.cell[axis]) {
            return false;
        }
    }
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
    for (int axis = 0; axis < 3; ++axis) {
        volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
    }
    if (volume > 128 || volume > search.node_count) {
        // A wide uncertainty range can cover many empty bins. Search the
        // occupied x slab, then prune y and z per node in the classifier.
        constexpr int64_t first = INT64_MIN;
        const int64_t begin = lower_bound(search, {{query.lo.cell[0], first, first}});
        const int64_t end = lower_bound(search, {{query.hi.cell[0] + 1, first, first}});
        visit(begin, end, true);
        return;
    }
    for (int64_t x = query.lo.cell[0]; x <= query.hi.cell[0]; ++x) {
        for (int64_t y = query.lo.cell[1]; y <= query.hi.cell[1]; ++y) {
            for (int64_t z = query.lo.cell[2]; z <= query.hi.cell[2]; ++z) {
                uint32_t slot = hash_bin_u32(x, y, z) & search.hash_mask;
                while (true) {
                    const int run = search.hash_table[slot];
                    if (run < 0) {
                        break;
                    }
                    const Bin b = search.unique_bins[run];
                    if (b.cell[0] == x && b.cell[1] == y && b.cell[2] == z) {
                        const int64_t begin = search.run_offsets[run];
                        visit(begin, begin + search.run_lengths[run], false);
                        break;
                    }
                    slot = (slot + 1U) & search.hash_mask;
                }
            }
        }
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
    for (int axis = 0; axis < 3; ++axis) {
        shift[axis] = image.image[axis] + source.wrap[axis] - target.wrap[axis];
    }
}

__global__ void classify(SearchView search, int64_t first_source, const int* offsets,
                         int64_t row_slice, Candidate* slots, Decision* decisions,
                         int* candidate_count) {
    const int64_t source_index = first_source + blockIdx.x;
    const Atom& source = search.sources[source_index];
    const Float3 sm =
        search.fast_fp32 ? search.source_fmid[source_index] : Float3{0.0f, 0.0f, 0.0f};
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
                !contains(search.queries[source_index], search.sorted_bins[begin + index])) {
                continue;
            }
            const int64_t node_index =
                search.sorted_nodes == nullptr ? begin + index : search.sorted_nodes[begin + index];
            const TargetImage& node = search.nodes[node_index];
            const Atom& target = search.targets[node.atom];
            int64_t shift[3];
            public_shift(source, target, node, shift);
            using namespace tonari::detail;
            if (is_zero_shift_self_pair(source.id, target.id, shift)) {
                if (!search.self) {
                    continue;
                }
            } else if (search.half && !is_canonical_half_pair(source.id, target.id, shift)) {
                continue;
            }
            ++visited;
            slots[slot] = {source_index, node_index};
            if (search.fast_fp32) {
                const Float3 tm = search.node_fmid[node_index];
                const float dx = tm.x - sm.x;
                const float dy = tm.y - sm.y;
                const float dz = tm.z - sm.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > search.fast_reject_r2) {
                    continue;
                }
                if (d2 < search.fast_accept_r2) {
                    decisions[slot] = Decision::accept;
                    continue;
                }
            }
            decisions[slot] =
                filter(source.position, target.position, search.cell, shift, search.cutoff);
        }
        ordinal += end - begin;
    });
    using BlockReduce = cub::BlockReduce<int, threads>;
    __shared__ BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0) {
        atomicAdd(candidate_count, total);
    }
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

__device__ __forceinline__ double fast_or_exact_displacement(const double* source,
                                                             const double* target,
                                                             const double* cell,
                                                             const int64_t (&shift)[3], int axis) {
    double lo = __dsub_rd(target[axis], source[axis]);
    double hi = __dsub_ru(target[axis], source[axis]);
    for (int row = 0; row < 3; ++row) {
        if (shift[row] != 0) {
            const double factor = static_cast<double>(shift[row]);
            lo = __fma_rd(factor, cell[3 * row + axis], lo);
            hi = __fma_ru(factor, cell[3 * row + axis], hi);
        }
    }
    if (isfinite(lo) && isfinite(hi)) {
        const double mag = fmax(fabs(lo), fabs(hi));
        if (lo == hi || fabs(hi - lo) <= 0x1p-46 * mag) {
            return 0.5 * (lo + hi);
        }
    }
    return as_double(displacement(source, target, cell, shift, axis));
}

__device__ __forceinline__ void emit_edge_output(SearchView search, Candidate work, int index,
                                                 PackedEdge* output, double* vectors,
                                                 double* distances, int* bad_shift) {
    const TargetImage& image = search.nodes[work.target];
    const Atom& source = search.sources[work.source];
    const Atom& target = search.targets[image.atom];
    int64_t shift[3];
    public_shift(source, target, image, shift);
    PackedEdge edge{source.id, target.id, {}};
    bool valid = true;
    for (int axis = 0; axis < 3; ++axis) {
        if (shift[axis] < INT32_MIN || shift[axis] > INT32_MAX) {
            valid = false;
        } else {
            edge.shift[axis] = static_cast<int32_t>(shift[axis]);
        }
    }
    if (!valid) {
        atomicExch(bad_shift, 1);
    }
    output[index] = edge;
    if (vectors != nullptr || distances != nullptr) {
        double d[3];
        for (int axis = 0; axis < 3; ++axis) {
            d[axis] = fast_or_exact_displacement(source.position, target.position, search.cell,
                                                 shift, axis);
            if (vectors != nullptr) {
                vectors[3 * index + axis] = d[axis];
            }
        }
        if (distances != nullptr) {
            const double max_abs = fmax(fabs(d[0]), fmax(fabs(d[1]), fabs(d[2])));
            if (max_abs == 0.0) {
                distances[index] = 0.0;
            } else if (max_abs >= 0x1p-400 && max_abs <= 0x1p400) {
                distances[index] = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            } else {
                distances[index] = hypot(hypot(d[0], d[1]), d[2]);
            }
        }
    }
}

__global__ void fill(SearchView search, const Candidate* slots, const int* accepted, int count,
                     PackedEdge* output, double* vectors, double* distances, int* bad_shift) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        emit_edge_output(search, slots[accepted[index]], index, output, vectors, distances,
                         bad_shift);
    }
}

__global__ void fill_direct(SearchView search, const Candidate* accepted, int count,
                            PackedEdge* output, double* vectors, double* distances,
                            int* bad_shift) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += blockDim.x * gridDim.x) {
        emit_edge_output(search, accepted[index], index, output, vectors, distances, bad_shift);
    }
}

// One thread per source atom probes its exact 3x3x3 bin neighborhood via the
// GPU hash table, evaluates fast FP32 + directed FP64 screens in registers,
// and directly appends accepted/ambiguous pairs without materializing rejected
// candidates. Overflow sets status[3] so the caller retries via the tiled path.
__global__ void classify_cell_direct(SearchView search, int64_t first_source, int64_t batch_sources,
                                     Candidate* accepted_out, int accepted_cap,
                                     Candidate* ambiguous_out, int ambiguous_cap,
                                     unsigned long long* status) {
    int visited = 0;
    const int64_t local_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_idx < batch_sources) {
        const int64_t source_index = first_source + local_idx;
        const Query query = search.queries[source_index];
        double volume = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
            volume *= static_cast<double>(query.hi.cell[axis] - query.lo.cell[axis] + 1);
        }
        if (volume > 128.0 || volume > static_cast<double>(search.node_count)) {
            atomicExch(&status[3], 1ULL);
        } else {
            const Atom source = search.sources[source_index];
            const Float3 sm =
                search.fast_fp32 ? search.source_fmid[source_index] : Float3{0.0f, 0.0f, 0.0f};
            bool aborted = false;
            for (int64_t x = query.lo.cell[0]; x <= query.hi.cell[0] && !aborted; ++x) {
                for (int64_t y = query.lo.cell[1]; y <= query.hi.cell[1] && !aborted; ++y) {
                    for (int64_t z = query.lo.cell[2]; z <= query.hi.cell[2] && !aborted; ++z) {
                        uint32_t slot = hash_bin_u32(x, y, z) & search.hash_mask;
                        while (true) {
                            const int run = search.hash_table[slot];
                            if (run < 0) {
                                break;
                            }
                            const Bin b = search.unique_bins[run];
                            if (b.cell[0] == x && b.cell[1] == y && b.cell[2] == z) {
                                const int64_t begin = search.run_offsets[run];
                                const int64_t end = begin + search.run_lengths[run];
                                for (int64_t idx = begin; idx < end; ++idx) {
                                    const int64_t node_index = search.sorted_nodes[idx];
                                    const TargetImage node = search.nodes[node_index];
                                    const Atom target = search.targets[node.atom];
                                    int64_t shift[3];
                                    public_shift(source, target, node, shift);
                                    using namespace tonari::detail;
                                    if (is_zero_shift_self_pair(source.id, target.id, shift)) {
                                        if (!search.self) {
                                            continue;
                                        }
                                    } else if (search.half && !is_canonical_half_pair(
                                                                  source.id, target.id, shift)) {
                                        continue;
                                    }
                                    ++visited;
                                    Decision dec = Decision::reject;
                                    if (search.fast_fp32) {
                                        const Float3 tm = search.node_fmid[node_index];
                                        const float dx = tm.x - sm.x;
                                        const float dy = tm.y - sm.y;
                                        const float dz = tm.z - sm.z;
                                        const float d2 = dx * dx + dy * dy + dz * dz;
                                        if (d2 > search.fast_reject_r2) {
                                            continue;
                                        }
                                        if (d2 < search.fast_accept_r2) {
                                            dec = Decision::accept;
                                        } else {
                                            dec = filter(source.position, target.position,
                                                         search.cell, shift, search.cutoff);
                                        }
                                    } else {
                                        dec = filter(source.position, target.position, search.cell,
                                                     shift, search.cutoff);
                                    }
                                    if (dec == Decision::accept) {
                                        const unsigned long long pos = atomicAdd(&status[2], 1ULL);
                                        if (pos < static_cast<unsigned long long>(accepted_cap)) {
                                            accepted_out[pos] = {source_index, node_index};
                                        } else {
                                            atomicExch(&status[3], 1ULL);
                                            aborted = true;
                                            break;
                                        }
                                    } else if (dec == Decision::ambiguous) {
                                        const unsigned long long pos = atomicAdd(&status[1], 1ULL);
                                        if (pos < static_cast<unsigned long long>(ambiguous_cap)) {
                                            ambiguous_out[pos] = {source_index, node_index};
                                        } else {
                                            atomicExch(&status[3], 1ULL);
                                            aborted = true;
                                            break;
                                        }
                                    }
                                }
                                break;
                            }
                            slot = (slot + 1U) & search.hash_mask;
                        }
                    }
                }
            }
        }
    }
    using BlockReduce = cub::BlockReduce<int, threads>;
    __shared__ BlockReduce::TempStorage workspace;
    const int total = BlockReduce(workspace).Sum(visited);
    if (threadIdx.x == 0 && total > 0) {
        atomicAdd(&status[0], static_cast<unsigned long long>(total));
    }
}

__global__ void refine_direct(SearchView search, const Candidate* ambiguous, int count,
                              Candidate* accepted_out, int accepted_cap,
                              unsigned long long* status) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count;
         idx += blockDim.x * gridDim.x) {
        const Candidate work = ambiguous[idx];
        const TargetImage& image = search.nodes[work.target];
        const Atom& source = search.sources[work.source];
        const Atom& target = search.targets[image.atom];
        int64_t shift[3];
        public_shift(source, target, image, shift);
        if (exact_inside(source.position, target.position, search.cell, shift, search.cutoff)) {
            const unsigned long long pos = atomicAdd(&status[2], 1ULL);
            if (pos < static_cast<unsigned long long>(accepted_cap)) {
                accepted_out[pos] = work;
            } else {
                atomicExch(&status[3], 1ULL);
            }
        }
    }
}

struct PreparedSearch {
    std::vector<Atom> sources;
    std::vector<Atom> separate_targets;
    std::vector<TargetImage> images;
    std::vector<Float3> source_fmid;
    std::vector<Float3> node_fmid;
    std::vector<Bin> bins;
    std::vector<Query> queries;
    std::array<double, 9> cell{};
    float fast_reject_r2 = 0.0f;
    float fast_accept_r2 = -1.0f;
    bool fast_fp32 = false;
    bool shared_atoms = false;
};

bool choose_cells(const SearchOptions& options, size_t sources, size_t nodes) {
    switch (options.algorithm) {
    case Algorithm::automatic:
        return sources != 0 && nodes > 131072 / sources;
    case Algorithm::brute_force:
    case Algorithm::experimental_tensor_core:
        return false;
    case Algorithm::cell_list:
        return true;
    }
    throw InputError("invalid search algorithm");
}

void build_fast_fp32(PreparedSearch& prepared, const std::vector<PositionBounds>& src_bounds,
                     const std::vector<PositionBounds>& node_bounds, double cutoff) {
    if (src_bounds.empty() || node_bounds.empty()) {
        return;
    }
    constexpr long double kSafe = 0x1p38L;
    if (!std::isfinite(cutoff) || cutoff < 0x1p-38 || cutoff > 0x1p38) {
        return;
    }
    std::array<double, 3> origin{};
    for (int c = 0; c < 3; ++c) {
        const Interval iv = src_bounds[0][c];
        if (!detail::finite(iv) || std::abs(iv.lo) > kSafe || std::abs(iv.hi) > kSafe) {
            return;
        }
        origin[c] = static_cast<double>(0.5L * (iv.lo + iv.hi));
    }
    prepared.source_fmid.resize(src_bounds.size());
    prepared.node_fmid.resize(node_bounds.size());
    double max_err = 0.0;
    double max_mag = cutoff;
    auto encode = [&](const std::vector<PositionBounds>& bounds, std::vector<Float3>& out) -> bool {
        for (size_t i = 0; i < bounds.size(); ++i) {
            float coords[3];
            for (int c = 0; c < 3; ++c) {
                const Interval iv = bounds[i][c];
                if (!detail::finite(iv)) {
                    return false;
                }
                const Interval shifted = fast_add_interval(iv, Interval(-origin[c]));
                if (!detail::finite(shifted) || std::abs(shifted.lo) > kSafe ||
                    std::abs(shifted.hi) > kSafe) {
                    return false;
                }
                const float f = static_cast<float>(0.5L * (shifted.lo + shifted.hi));
                if (!std::isfinite(f)) {
                    return false;
                }
                coords[c] = f;
                const auto fd = static_cast<long double>(f);
                const double span = static_cast<double>(
                    std::max(std::abs(shifted.hi - fd), std::abs(fd - shifted.lo)));
                const double scale = std::abs(static_cast<double>(shifted.lo)) +
                                     std::abs(static_cast<double>(shifted.hi));
                const double err = span * (1.0 + 0x1p-48) + 0x1p-48 * scale + 0x1p-120;
                max_err = std::max(max_err, err);
                max_mag = std::max(max_mag, std::abs(static_cast<double>(f)));
            }
            out[i] = Float3{coords[0], coords[1], coords[2]};
        }
        return true;
    };
    if (!encode(src_bounds, prepared.source_fmid) || !encode(node_bounds, prepared.node_fmid)) {
        prepared.source_fmid.clear();
        prepared.node_fmid.clear();
        return;
    }
    const double err = 4.0 * max_err + 64.0 * 0x1p-23 * (max_mag + cutoff) + 0x1p-110;
    if (!std::isfinite(err) || err >= 0.25 * cutoff) {
        prepared.source_fmid.clear();
        prepared.node_fmid.clear();
        return;
    }
    const double r_hi = cutoff + err;
    const double r_lo = cutoff - err;
    const double rej = r_hi * r_hi * (1.0 + 0x1p-18) + 0x1p-110;
    const double acc = std::max(0.0, r_lo * r_lo * (1.0 - 0x1p-18) - 0x1p-110);
    if (!std::isfinite(rej) || !std::isfinite(acc) || rej > 1e35) {
        prepared.source_fmid.clear();
        prepared.node_fmid.clear();
        return;
    }
    const float f_rej =
        std::nextafter(static_cast<float>(rej), std::numeric_limits<float>::infinity());
    const float f_acc =
        std::nextafter(static_cast<float>(acc), -std::numeric_limits<float>::infinity());
    if (!std::isfinite(f_rej) || !std::isfinite(f_acc)) {
        prepared.source_fmid.clear();
        prepared.node_fmid.clear();
        return;
    }
    prepared.fast_reject_r2 = f_rej;
    prepared.fast_accept_r2 = f_acc;
    prepared.fast_fp32 = true;
}

void build_cell_index(PreparedSearch& prepared, const std::vector<PositionBounds>& src_bounds,
                      const std::vector<PositionBounds>& node_bounds, double cutoff) {
    std::array<long double, 3> uncertainty{};
    prepared.bins.resize(node_bounds.size());
    for (size_t i = 0; i < node_bounds.size(); ++i) {
        Bin bin{};
        for (int axis = 0; axis < 3; ++axis) {
            const Interval pos = node_bounds[i][axis];
            uncertainty[axis] = std::max(uncertainty[axis], detail::up(pos.hi - pos.lo));
            bin.cell[axis] = clamped_bin_floor(pos.lo, cutoff);
        }
        prepared.bins[i] = bin;
    }
    prepared.queries.resize(src_bounds.size());
    for (size_t i = 0; i < src_bounds.size(); ++i) {
        Query query{};
        for (int axis = 0; axis < 3; ++axis) {
            const Interval reach =
                fast_add_interval(fast_add_interval(src_bounds[i][axis], Interval(-cutoff, cutoff)),
                                  Interval(-uncertainty[axis], 0));
            query.lo.cell[axis] = clamped_bin_floor(reach.lo, cutoff);
            query.hi.cell[axis] = clamped_bin_floor(reach.hi, cutoff);
        }
        prepared.queries[i] = query;
    }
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
    const bool need_bounds = use_cells || options.algorithm != Algorithm::experimental_tensor_core;
    std::vector<PositionBounds> src_bounds;
    std::vector<PositionBounds> node_bounds;
    if (need_bounds) {
        src_bounds.reserve(input.source_ids.size());
        node_bounds.reserve(input.target_ids.size());
    }
    for (size_t row = 0; row < input.source_ids.size(); ++row) {
        const int64_t id = input.source_ids[row];
        const Atom atom = make_atom(input.sources, row, id, input.source_wraps.data() + 3 * row);
        if (need_bounds) {
            src_bounds.push_back(wrap_atom(atom, prepared.cell));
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
        if (need_bounds) {
            PositionBounds bounds = wrap_atom(atom, prepared.cell);
            for (int axis = 0; axis < 3; ++axis) {
                for (int r = 0; r < 3; ++r) {
                    if (node.image[r] != 0) {
                        bounds[axis] =
                            bounds[axis] + Interval(static_cast<long double>(node.image[r])) *
                                               Interval(prepared.cell[3 * r + axis]);
                    }
                }
            }
            node_bounds.push_back(bounds);
        }
        prepared.separate_targets.push_back(atom);
        prepared.images.push_back(node);
    }
    require_unique_target_keys(target_keys);
    if (use_cells) {
        build_cell_index(prepared, src_bounds, node_bounds, options.cutoff);
    }
    if (need_bounds && options.algorithm != Algorithm::experimental_tensor_core) {
        build_fast_fp32(prepared, src_bounds, node_bounds, options.cutoff);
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
    if (count == 0) {
        return prepared;
    }
    diagnostics.images += geometry.image_count;
    prepared.sources.reserve(count);

    // Compute certified global source bounding box expanded by cutoff so
    // periodic images provably outside every source's cutoff sphere are pruned.
    std::array<long double, 3> src_min{};
    std::array<long double, 3> src_max{};
    src_min.fill(std::numeric_limits<long double>::infinity());
    src_max.fill(-std::numeric_limits<long double>::infinity());
    bool box_valid = true;
    for (size_t row = 0; row < count; ++row) {
        prepared.sources.push_back(make_atom(positions, row, offset + static_cast<int64_t>(row),
                                             geometry.wraps[row].data()));
        for (int c = 0; c < 3; ++c) {
            const Interval iv = geometry.wrapped[row][c];
            if (!detail::finite(iv)) {
                box_valid = false;
            } else {
                src_min[c] = std::min(src_min[c], iv.lo);
                src_max[c] = std::max(src_max[c], iv.hi);
            }
        }
    }
    std::array<long double, 3> box_lo{};
    std::array<long double, 3> box_hi{};
    if (box_valid) {
        for (int c = 0; c < 3; ++c) {
            box_lo[c] = (Interval(src_min[c]) - Interval(options.cutoff)).lo;
            box_hi[c] = (Interval(src_max[c]) + Interval(options.cutoff)).hi;
            if (!std::isfinite(box_lo[c]) || !std::isfinite(box_hi[c])) {
                box_valid = false;
            }
        }
    }
    constexpr long double kSafeBox = 0x1p400L;
    bool fast_box = box_valid;
    std::array<double, 3> d_box_lo{};
    std::array<double, 3> d_box_hi{};
    if (fast_box) {
        for (int c = 0; c < 3; ++c) {
            if (std::abs(box_lo[c]) > kSafeBox || std::abs(box_hi[c]) > kSafeBox ||
                std::abs(src_min[c]) > kSafeBox || std::abs(src_max[c]) > kSafeBox) {
                fast_box = false;
            } else {
                const auto lo_d = static_cast<double>(box_lo[c]);
                const auto hi_d = static_cast<double>(box_hi[c]);
                d_box_lo[c] = lo_d - (0x1p-48 * std::abs(lo_d) + 0x1p-900);
                d_box_hi[c] = hi_d + (0x1p-48 * std::abs(hi_d) + 0x1p-900);
            }
        }
    }
    std::vector<std::array<double, 6>> atom_dbox;
    if (fast_box) {
        atom_dbox.resize(count);
        for (size_t row = 0; row < count; ++row) {
            for (int c = 0; c < 3; ++c) {
                const auto lo_d = static_cast<double>(geometry.wrapped[row][c].lo);
                const auto hi_d = static_cast<double>(geometry.wrapped[row][c].hi);
                atom_dbox[row][2 * c] = lo_d - (0x1p-50 * std::abs(lo_d) + 0x1p-950);
                atom_dbox[row][2 * c + 1] = hi_d + (0x1p-50 * std::abs(hi_d) + 0x1p-950);
            }
        }
    }

    const size_t reserve_hint = static_cast<size_t>(std::min<int64_t>(
        options.budget.nodes, std::min<int64_t>(static_cast<int64_t>(count) * geometry.image_count,
                                                static_cast<int64_t>(count) * 2 + 64)));
    prepared.images.reserve(reserve_hint);
    std::vector<PositionBounds> node_bounds;
    node_bounds.reserve(reserve_hint);

    for (int64_t x = geometry.lower[0]; x <= geometry.upper[0]; ++x) {
        for (int64_t y = geometry.lower[1]; y <= geometry.upper[1]; ++y) {
            for (int64_t z = geometry.lower[2]; z <= geometry.upper[2]; ++z) {
                const int64_t img[3] = {x, y, z};
                PositionBounds shift_pos{};
                for (int c = 0; c < 3; ++c) {
                    for (int a = 0; a < 3; ++a) {
                        if (geometry.active[a] && img[a] != 0) {
                            shift_pos[c] =
                                shift_pos[c] + Interval(static_cast<long double>(img[a])) *
                                                   Interval(geometry.cell[3 * a + c]);
                        }
                    }
                }
                if (box_valid) {
                    bool image_possible = true;
                    for (int c = 0; c < 3; ++c) {
                        if (!detail::finite(shift_pos[c])) {
                            continue;
                        }
                        const Interval img_range =
                            fast_add_interval(Interval(src_min[c], src_max[c]), shift_pos[c]);
                        if (detail::finite(img_range) &&
                            (img_range.hi < box_lo[c] || img_range.lo > box_hi[c])) {
                            image_possible = false;
                            break;
                        }
                    }
                    if (!image_possible) {
                        continue;
                    }
                }

                const bool is_zero_img = x == 0 && y == 0 && z == 0;
                bool use_fast_shift = fast_box && !is_zero_img;
                std::array<double, 3> sh_lo{};
                std::array<double, 3> sh_hi{};
                if (use_fast_shift) {
                    for (int c = 0; c < 3; ++c) {
                        if (!detail::finite(shift_pos[c]) || std::abs(shift_pos[c].lo) > kSafeBox ||
                            std::abs(shift_pos[c].hi) > kSafeBox) {
                            use_fast_shift = false;
                            break;
                        }
                        const auto lo_d = static_cast<double>(shift_pos[c].lo);
                        const auto hi_d = static_cast<double>(shift_pos[c].hi);
                        sh_lo[c] = lo_d - (0x1p-50 * std::abs(lo_d) + 0x1p-950);
                        sh_hi[c] = hi_d + (0x1p-50 * std::abs(hi_d) + 0x1p-950);
                    }
                }

                if (use_fast_shift) {
                    const auto widen_lo = [](double a, double b) {
                        const double diff = a - b;
                        return diff - (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
                    };
                    const auto widen_hi = [](double a, double b) {
                        const double diff = a - b;
                        return diff + (0x1p-48 * (std::abs(a) + std::abs(b)) + 0x1p-900);
                    };
                    const double cut_lo0 = widen_lo(d_box_lo[0], sh_hi[0]);
                    const double cut_hi0 = widen_hi(d_box_hi[0], sh_lo[0]);
                    const double cut_lo1 = widen_lo(d_box_lo[1], sh_hi[1]);
                    const double cut_hi1 = widen_hi(d_box_hi[1], sh_lo[1]);
                    const double cut_lo2 = widen_lo(d_box_lo[2], sh_hi[2]);
                    const double cut_hi2 = widen_hi(d_box_hi[2], sh_lo[2]);
                    for (size_t row = 0; row < count; ++row) {
                        const auto& ab = atom_dbox[row];
                        if (ab[1] < cut_lo0 || ab[0] > cut_hi0 || ab[3] < cut_lo1 ||
                            ab[2] > cut_hi1 || ab[5] < cut_lo2 || ab[4] > cut_hi2) {
                            continue;
                        }
                        require_search(prepared.images.size() <
                                           static_cast<uint64_t>(options.budget.nodes),
                                       "resource limit exceeded: target-image nodes");
                        PositionBounds pos{};
                        for (int c = 0; c < 3; ++c) {
                            pos[c] = fast_add_interval(geometry.wrapped[row][c], shift_pos[c]);
                        }
                        prepared.images.push_back(
                            TargetImage{static_cast<int64_t>(row), {x, y, z}});
                        node_bounds.push_back(pos);
                    }
                    continue;
                }

                for (size_t row = 0; row < count; ++row) {
                    PositionBounds pos{};
                    bool inside_box = true;
                    for (int c = 0; c < 3; ++c) {
                        pos[c] = is_zero_img
                                     ? geometry.wrapped[row][c]
                                     : fast_add_interval(geometry.wrapped[row][c], shift_pos[c]);
                        if (box_valid && !is_zero_img && detail::finite(pos[c]) &&
                            (pos[c].hi < box_lo[c] || pos[c].lo > box_hi[c])) {
                            inside_box = false;
                            break;
                        }
                    }
                    if (!inside_box) {
                        continue;
                    }
                    require_search(prepared.images.size() <
                                       static_cast<uint64_t>(options.budget.nodes),
                                   "resource limit exceeded: target-image nodes");
                    prepared.images.push_back(TargetImage{static_cast<int64_t>(row), {x, y, z}});
                    node_bounds.push_back(pos);
                }
            }
        }
    }

    const bool use_cells = choose_cells(options, count, prepared.images.size());
    if (use_cells) {
        build_cell_index(prepared, geometry.wrapped, node_bounds, options.cutoff);
    }
    if (options.algorithm != Algorithm::experimental_tensor_core) {
        build_fast_fp32(prepared, geometry.wrapped, node_bounds, options.cutoff);
    }
    return prepared;
}

void build_device_spatial_index(const PreparedSearch& prepared, Bin* sorted_bins,
                                int64_t* sorted_nodes, Bin* unique_bins, int* run_offsets,
                                int* run_lengths, int* hash_table, uint32_t hash_mask,
                                cudaStream_t stream, DeviceStorage& storage) {
    const size_t count = prepared.images.size();
    DeviceBuffer<Bin> input_bins(storage, count);
    DeviceBuffer<int64_t> input_nodes(storage, count);
    DeviceBuffer<int> num_runs(storage, 1);
    const StreamOnError guard(stream);
    upload(input_bins.data(), std::span<const Bin>(prepared.bins), stream);
    iota_nodes<<<static_cast<unsigned>((count + threads - 1) / threads), threads, 0, stream>>>(
        input_nodes.data(), static_cast<int64_t>(count));
    check(cudaGetLastError(), "initialize CUDA target indices");

    size_t sort_bytes = 0;
    auto sort_pairs = [&](void* workspace) {
        return cub::DeviceRadixSort::SortPairs(
            workspace, sort_bytes, input_bins.data(), sorted_bins, input_nodes.data(), sorted_nodes,
            static_cast<int64_t>(count), BinDecomposer{}, stream);
    };
    check(sort_pairs(nullptr), "size CUDA radix-sort workspace");
    size_t rle_bytes = 0;
    auto rle_encode = [&](void* workspace) {
        return cub::DeviceRunLengthEncode::Encode(workspace, rle_bytes, sorted_bins, unique_bins,
                                                  run_lengths, num_runs.data(),
                                                  static_cast<int64_t>(count), stream);
    };
    check(rle_encode(nullptr), "size CUDA bin run-length encode workspace");
    size_t scan_bytes = 0;
    auto scan_offsets = [&](void* workspace) {
        return cub::DeviceScan::ExclusiveSum(workspace, scan_bytes, run_lengths, run_offsets,
                                             static_cast<int64_t>(count), stream);
    };
    check(scan_offsets(nullptr), "size CUDA bin offset scan workspace");

    DeviceBuffer<std::byte> workspace(storage, std::max({sort_bytes, rle_bytes, scan_bytes}));
    check(sort_pairs(workspace.data()), "sort CUDA target bins");
    check(rle_encode(workspace.data()), "encode CUDA unique bins");
    check(scan_offsets(workspace.data()), "scan CUDA bin offsets");
    check(cudaMemsetAsync(hash_table, 0xff, (static_cast<size_t>(hash_mask) + 1U) * sizeof(int),
                          stream),
          "clear CUDA spatial hash table");
    insert_hash_table<<<static_cast<unsigned>((count + threads - 1) / threads), threads, 0,
                        stream>>>(unique_bins, num_runs.data(), hash_table, hash_mask);
    check(cudaGetLastError(), "build CUDA spatial hash table");
}

template <Coordinate T>
void append(NeighborList<T>& result, int64_t structure, std::span<const PackedEdge> edges,
            std::span<const double> vectors, std::span<const double> distances) {
    result.edges.reserve(result.edges.size() + edges.size());
    if (!vectors.empty()) {
        result.vectors.reserve(result.vectors.size() + edges.size());
    }
    if (!distances.empty()) {
        result.distances.reserve(result.distances.size() + edges.size());
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        const auto& edge = edges[i];
        result.edges.push_back(
            {structure, edge.source, edge.target, {edge.shift[0], edge.shift[1], edge.shift[2]}});
        if (!vectors.empty()) {
            result.vectors.push_back({static_cast<T>(vectors[3 * i]),
                                      static_cast<T>(vectors[3 * i + 1]),
                                      static_cast<T>(vectors[3 * i + 2])});
        }
        if (!distances.empty()) {
            result.distances.push_back(static_cast<T>(distances[i]));
        }
    }
}

template <Coordinate T> void order_result(NeighborList<T>& result, Ordering ordering) {
    if (ordering == Ordering::unspecified) {
        return;
    }
    if (result.vectors.empty() && result.distances.empty() && ordering == Ordering::lexicographic) {
        std::sort(result.edges.begin(), result.edges.end());
        return;
    }
    std::vector<size_t> indices(result.edges.size());
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
        const auto& lhs = result.edges[a];
        const auto& rhs = result.edges[b];
        if (ordering == Ordering::lexicographic) {
            return lhs < rhs;
        }
        return std::tie(lhs.structure, lhs.source) < std::tie(rhs.structure, rhs.source);
    });
    NeighborList<T> ordered;
    ordered.diagnostics = result.diagnostics;
    ordered.edges.reserve(indices.size());
    ordered.vectors.reserve(result.vectors.size());
    ordered.distances.reserve(result.distances.size());
    for (size_t i : indices) {
        ordered.edges.push_back(result.edges[i]);
        if (!result.vectors.empty()) {
            ordered.vectors.push_back(result.vectors[i]);
        }
        if (!result.distances.empty()) {
            ordered.distances.push_back(result.distances[i]);
        }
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
    if (node_count == 0 || source_count == 0) {
        return;
    }
    const size_t sorted_count = cell_list ? node_count : 0;
    const size_t hash_size = cell_list ? std::max<size_t>(16U, std::bit_ceil(2U * node_count)) : 0;
    const uint32_t hash_mask = cell_list ? static_cast<uint32_t>(hash_size - 1U) : 0U;

    int current_device = 0;
    check(cudaGetDevice(&current_device), "get active CUDA device");
    DeviceStorage storage{0, result.diagnostics.device_storage_bytes, stream,
                          device_supports_async_pool(current_device)};
    DeviceBuffer<Atom> sources(storage, source_count);
    result.diagnostics.device_source_bytes =
        std::max<uint64_t>(result.diagnostics.device_source_bytes, sources.size_bytes());
    DeviceBuffer<Atom> other_targets(storage, prepared.separate_targets.size());
    DeviceBuffer<TargetImage> nodes(storage, node_count);
    DeviceBuffer<Float3> source_fmid(storage, prepared.source_fmid.size());
    DeviceBuffer<Float3> node_fmid(storage, prepared.node_fmid.size());
    DeviceBuffer<Bin> sorted_bins(storage, sorted_count);
    DeviceBuffer<int64_t> sorted_nodes(storage, sorted_count);
    DeviceBuffer<Bin> unique_bins(storage, sorted_count);
    DeviceBuffer<int> run_offsets(storage, sorted_count);
    DeviceBuffer<int> run_lengths(storage, sorted_count);
    DeviceBuffer<int> hash_table(storage, hash_size);
    DeviceBuffer<Query> queries(storage, prepared.queries.size());
    const StreamOnError guard(stream);
    upload(sources.data(), std::span<const Atom>(prepared.sources), stream);
    upload(other_targets.data(), std::span<const Atom>(prepared.separate_targets), stream);
    upload(nodes.data(), std::span<const TargetImage>(prepared.images), stream);
    upload(source_fmid.data(), std::span<const Float3>(prepared.source_fmid), stream);
    upload(node_fmid.data(), std::span<const Float3>(prepared.node_fmid), stream);
    upload(queries.data(), std::span<const Query>(prepared.queries), stream);
    GpuStep3Timer step3_timer;
    step3_timer.begin(stream);
    if (cell_list) {
        build_device_spatial_index(prepared, sorted_bins.data(), sorted_nodes.data(),
                                   unique_bins.data(), run_offsets.data(), run_lengths.data(),
                                   hash_table.data(), hash_mask, stream, storage);
    }
    if (source_count >= 131072U) {
        // Release large host staging buffers once uploads have finished so host
        // memory is available for output edges on multi-million-atom inputs.
        step3_timer.end_before_d2h(stream);
        finish(stream);
        step3_timer.commit(result.diagnostics.gpu_search_ns);
        prepared.sources.clear();
        prepared.sources.shrink_to_fit();
        prepared.separate_targets.clear();
        prepared.separate_targets.shrink_to_fit();
        prepared.images.clear();
        prepared.images.shrink_to_fit();
        prepared.source_fmid.clear();
        prepared.source_fmid.shrink_to_fit();
        prepared.node_fmid.clear();
        prepared.node_fmid.shrink_to_fit();
        prepared.bins.clear();
        prepared.bins.shrink_to_fit();
        prepared.queries.clear();
        prepared.queries.shrink_to_fit();
    }

    SearchView search{sources.data(),
                      prepared.shared_atoms ? sources.data() : other_targets.data(),
                      nodes.data(),
                      source_fmid.data(),
                      node_fmid.data(),
                      sorted_bins.data(),
                      sorted_nodes.data(),
                      unique_bins.data(),
                      run_offsets.data(),
                      run_lengths.data(),
                      hash_table.data(),
                      hash_mask,
                      queries.data(),
                      static_cast<int64_t>(node_count),
                      {},
                      options.cutoff,
                      prepared.fast_reject_r2,
                      prepared.fast_accept_r2,
                      prepared.fast_fp32,
                      options.half_list,
                      options.include_self};
    std::copy(prepared.cell.begin(), prepared.cell.end(), search.cell);

    // Direct 1-thread-per-source cell-list pass processes sources in bounded
    // batches, avoiding rejected-candidate writes and DeviceSelect compaction.
    // Any batch that overflows falls through to the exact bounded tiled path.
    size_t first_unprocessed = 0;
    if (cell_list && !tensor_core) {
        constexpr size_t kDirectSourceBatch = 262144U;
        const uint64_t initial_remaining =
            static_cast<uint64_t>(options.budget.edges) - result.edges.size();
        const int direct_cap = static_cast<int>(std::min<uint64_t>(
            std::max<uint64_t>(initial_remaining, 1ULL),
            std::max<uint64_t>(uint64_t{1} << 19,
                               std::min(source_count, kDirectSourceBatch) * 16ULL)));
        const int capped_direct = std::min(direct_cap, 1 << 21);
        const int ambig_cap = std::min(capped_direct, 1 << 16);
        DeviceBuffer<Candidate> accepted_buf(storage, capped_direct);
        DeviceBuffer<Candidate> ambiguous_buf(storage, ambig_cap);
        DeviceBuffer<unsigned long long> status_dev(storage, 4);
        DeviceBuffer<int> bad_shift(storage, 1);
        std::vector<PackedEdge> batch_edges;
        std::vector<double> batch_vectors, batch_distances;

        for (; first_unprocessed < source_count;) {
            step3_timer.begin(stream);
            const size_t batch_n = std::min(kDirectSourceBatch, source_count - first_unprocessed);
            const uint64_t remaining_budget =
                static_cast<uint64_t>(options.budget.edges) - result.edges.size();
            check(cudaMemsetAsync(status_dev.data(), 0, 4 * sizeof(unsigned long long), stream),
                  "initialize CUDA direct-search status");
            const unsigned blocks = static_cast<unsigned>((batch_n + threads - 1) / threads);
            classify_cell_direct<<<blocks, threads, 0, stream>>>(
                search, static_cast<int64_t>(first_unprocessed), static_cast<int64_t>(batch_n),
                accepted_buf.data(), capped_direct, ambiguous_buf.data(), ambig_cap,
                status_dev.data());
            check(cudaGetLastError(), "launch CUDA direct cell-list search");
            unsigned long long status_host[4]{};
            download(std::span<unsigned long long>(status_host, 4), status_dev.data(), stream);
            finish(stream);
            if (status_host[3] != 0ULL) {
                break;
            }
            if (status_host[1] > 0ULL) {
                const int ambig_n = static_cast<int>(status_host[1]);
                refine_direct<<<static_cast<unsigned>((ambig_n + threads - 1) / threads), threads,
                                0, stream>>>(search, ambiguous_buf.data(), ambig_n,
                                             accepted_buf.data(), capped_direct, status_dev.data());
                check(cudaGetLastError(), "launch CUDA direct exact refinement");
                download(std::span<unsigned long long>(status_host, 4), status_dev.data(), stream);
                finish(stream);
                if (status_host[3] != 0ULL) {
                    break;
                }
            }
            result.diagnostics.candidates += status_host[0];
            result.diagnostics.exact_resolutions += status_host[1];
            const uint64_t count = status_host[2];
            require_search(count <= remaining_budget, "resource limit exceeded: output edges");
            if (count > 0) {
                const int count_i = static_cast<int>(count);
                DeviceBuffer<PackedEdge> out_edges(storage, count);
                DeviceBuffer<double> out_vec(storage, options.vectors ? 3 * count : 0);
                DeviceBuffer<double> out_dist(storage, options.distances ? count : 0);
                check(cudaMemsetAsync(bad_shift.data(), 0, sizeof(int), stream),
                      "initialize CUDA shift status");
                fill_direct<<<static_cast<unsigned>((count_i + threads - 1) / threads), threads, 0,
                              stream>>>(search, accepted_buf.data(), count_i, out_edges.data(),
                                        out_vec.data(), out_dist.data(), bad_shift.data());
                check(cudaGetLastError(), "launch CUDA direct neighbor output");
                step3_timer.end_before_d2h(stream);
                batch_edges.resize(count);
                if (options.vectors) {
                    batch_vectors.resize(3 * count);
                }
                if (options.distances) {
                    batch_distances.resize(count);
                }
                int shift_error = 0;
                download(std::span<PackedEdge>(batch_edges), out_edges.data(), stream);
                download(std::span<double>(batch_vectors), out_vec.data(), stream);
                download(std::span<double>(batch_distances), out_dist.data(), stream);
                download(std::span<int>(&shift_error, 1), bad_shift.data(), stream);
                finish(stream);
                step3_timer.commit(result.diagnostics.gpu_search_ns);
                require_search(shift_error == 0,
                               "a cell shift required by the neighbor list exceeds the int32 "
                               "output range");
                append(result, structure, batch_edges, batch_vectors, batch_distances);
            } else {
                step3_timer.end_before_d2h(stream);
                step3_timer.commit(result.diagnostics.gpu_search_ns, true);
            }
            first_unprocessed += batch_n;
        }
        if (first_unprocessed == source_count) {
            return;
        }
    }

    // Device work arrays are bounded even if one source interacts with many
    // target images. Counts schedule disjoint tiles of source/node work.
    constexpr int row_batch = 32768;
    const int capacity = static_cast<int>(std::min<uint64_t>(
        tile_capacity,
        source_count > tile_capacity / node_count ? tile_capacity : source_count * node_count));
    std::vector<int64_t> counts(std::min<size_t>(source_count, row_batch));
    std::vector<int> offsets;
    offsets.reserve(counts.size() + 1);
    std::vector<PackedEdge> edges;
    std::vector<double> vectors, distances;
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
            step3_timer.end_before_d2h(stream);
            step3_timer.commit(result.diagnostics.gpu_search_ns, true);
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
        step3_timer.end_before_d2h(stream);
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
        step3_timer.commit(result.diagnostics.gpu_search_ns);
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
                step3_timer.begin(stream);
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
        step3_timer.begin(stream);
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

    for (size_t first = first_unprocessed; first < source_count; first += row_batch) {
        const int rows = static_cast<int>(std::min<size_t>(row_batch, source_count - first));
        if (cell_list) {
            step3_timer.begin(stream);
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

#include "gpu_native.cuh"

template <Coordinate T>
void validate_positions_pointer(std::span<const T> input, CudaExecution execution) {
    if (input.empty()) {
        return;
    }
    if (execution.positions == PositionMemory::host) {
        require_host(input);
        return;
    }
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, input.data()), "inspect CUDA positions");
    require_input(attributes.type == cudaMemoryTypeDevice && attributes.device == execution.device,
                  "device positions must belong to the execution device");
}

template <Coordinate T>
void append_aos_to_soa(SoaNeighborList<T>& dst, const NeighborList<T>& src) {
    const size_t old_n = dst.source.size();
    const size_t n = src.edges.size();
    const size_t total = old_n + n;
    gpu_native::ensure_host_buffer_capacity(dst.structure, total);
    gpu_native::ensure_host_buffer_capacity(dst.source, total);
    gpu_native::ensure_host_buffer_capacity(dst.target, total);
    gpu_native::ensure_host_buffer_capacity(dst.shifts, 3 * total);
    for (size_t i = 0; i < n; ++i) {
        const auto& e = src.edges[i];
        dst.structure[old_n + i] = e.structure;
        dst.source[old_n + i] = e.source;
        dst.target[old_n + i] = e.target;
        dst.shifts[3 * (old_n + i)] = e.shift[0];
        dst.shifts[3 * (old_n + i) + 1] = e.shift[1];
        dst.shifts[3 * (old_n + i) + 2] = e.shift[2];
    }
    dst.structure.set_size(total);
    dst.source.set_size(total);
    dst.target.set_size(total);
    dst.shifts.set_size(3 * total);
    if (!src.vectors.empty()) {
        gpu_native::ensure_host_buffer_capacity(dst.vectors, 3 * total);
        for (size_t i = 0; i < n; ++i) {
            dst.vectors[3 * (old_n + i)] = src.vectors[i][0];
            dst.vectors[3 * (old_n + i) + 1] = src.vectors[i][1];
            dst.vectors[3 * (old_n + i) + 2] = src.vectors[i][2];
        }
        dst.vectors.set_size(3 * total);
    }
    if (!src.distances.empty()) {
        gpu_native::ensure_host_buffer_capacity(dst.distances, total);
        std::copy(src.distances.begin(), src.distances.end(), dst.distances.data() + old_n);
        dst.distances.set_size(total);
    }
}

template <Coordinate T> void order_soa_result(SoaNeighborList<T>& result, Ordering ordering) {
    if (ordering == Ordering::unspecified || result.source.size() <= 1U) {
        return;
    }
    const size_t n = result.source.size();
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), size_t{0});
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
        if (ordering == Ordering::lexicographic) {
            return std::tie(result.structure[a], result.source[a], result.target[a],
                            result.shifts[3 * a], result.shifts[3 * a + 1],
                            result.shifts[3 * a + 2]) <
                   std::tie(result.structure[b], result.source[b], result.target[b],
                            result.shifts[3 * b], result.shifts[3 * b + 1],
                            result.shifts[3 * b + 2]);
        }
        return std::tie(result.structure[a], result.source[a]) <
               std::tie(result.structure[b], result.source[b]);
    });
    SoaNeighborList<T> ordered;
    ordered.diagnostics = result.diagnostics;
    gpu_native::ensure_host_buffer_capacity(ordered.structure, n);
    gpu_native::ensure_host_buffer_capacity(ordered.source, n);
    gpu_native::ensure_host_buffer_capacity(ordered.target, n);
    gpu_native::ensure_host_buffer_capacity(ordered.shifts, 3 * n);
    ordered.structure.set_size(n);
    ordered.source.set_size(n);
    ordered.target.set_size(n);
    ordered.shifts.set_size(3 * n);
    if (!result.vectors.empty()) {
        gpu_native::ensure_host_buffer_capacity(ordered.vectors, 3 * n);
        ordered.vectors.set_size(3 * n);
    }
    if (!result.distances.empty()) {
        gpu_native::ensure_host_buffer_capacity(ordered.distances, n);
        ordered.distances.set_size(n);
    }
    for (size_t out = 0; out < n; ++out) {
        const size_t i = indices[out];
        ordered.structure[out] = result.structure[i];
        ordered.source[out] = result.source[i];
        ordered.target[out] = result.target[i];
        ordered.shifts[3 * out] = result.shifts[3 * i];
        ordered.shifts[3 * out + 1] = result.shifts[3 * i + 1];
        ordered.shifts[3 * out + 2] = result.shifts[3 * i + 2];
        if (!result.vectors.empty()) {
            ordered.vectors[3 * out] = result.vectors[3 * i];
            ordered.vectors[3 * out + 1] = result.vectors[3 * i + 1];
            ordered.vectors[3 * out + 2] = result.vectors[3 * i + 2];
        }
        if (!result.distances.empty()) {
            ordered.distances[out] = result.distances[i];
        }
    }
    result = std::move(ordered);
}

} // namespace

std::atomic<bool> g_cuda_shutting_down{false};

void release_host_slab(void* ptr, std::size_t bytes, bool pinned) noexcept {
    PinnedHostPool::instance().release(PinnedHostPool::Slab{ptr, bytes, pinned});
}

void clear_pinned_host_pool() noexcept {
    PinnedHostPool::instance().clear();
    trim_default_device_pool();
}

void shutdown_pinned_host_pool() noexcept {
    g_cuda_shutting_down.store(true, std::memory_order_relaxed);
    PinnedHostPool::instance().mark_shutdown();
    trim_default_device_pool();
}

void* allocate_device_bytes(std::size_t bytes, int device, cudaStream_t stream, bool& async_pool) {
    if (bytes == 0) {
        async_pool = false;
        return nullptr;
    }
    const DeviceScope scope(device);
    int stream_device = -1;
    check(cudaStreamGetDevice(stream, &stream_device), "inspect CUDA allocation stream");
    require_input(stream_device == device, "CUDA stream must belong to the execution device");
    void* ptr = nullptr;
    async_pool = device_supports_async_pool(device);
    if (async_pool) {
        check(cudaMallocAsync(&ptr, bytes, stream), "allocate CUDA device array");
    } else {
        check(cudaMalloc(&ptr, bytes), "allocate CUDA device array");
    }
    return ptr;
}

void free_device_bytes(void* ptr, int device, cudaStream_t stream, bool async_pool) noexcept {
    if (ptr == nullptr || g_cuda_shutting_down.load(std::memory_order_relaxed)) {
        return;
    }
    int previous = -1;
    const bool have_prev = cudaGetDevice(&previous) == cudaSuccess;
    if (!have_prev) {
        cudaGetLastError();
        return;
    }
    if (previous != device && cudaSetDevice(device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (async_pool) {
        cudaFreeAsync(ptr, stream);
    } else {
        cudaFree(ptr);
    }
    if (previous != device) {
        cudaSetDevice(previous);
    }
    cudaGetLastError();
}

void copy_host_to_device_bytes(void* dst, const void* src, std::size_t bytes, int device,
                               cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    const DeviceScope scope(device);
    int stream_device = -1;
    check(cudaStreamGetDevice(stream, &stream_device), "inspect CUDA H2D stream");
    require_input(stream_device == device, "CUDA stream must belong to the execution device");
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr, src), "inspect host source pointer for H2D copy");
    require_input(attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered,
                  "to_device source must reside in host memory");
    const StreamOnError guard(stream);
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream),
          "copy host array to CUDA device");
    finish(stream);
}

void copy_device_to_host_bytes(void* dst, const void* src, std::size_t bytes, int device,
                               cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    const DeviceScope scope(device);
    int stream_device = -1;
    check(cudaStreamGetDevice(stream, &stream_device), "inspect CUDA D2H stream");
    require_input(stream_device == device, "CUDA stream must belong to the execution device");
    gpu_native::LocalCopyTeam team(bytes >= 32ULL * 1024ULL * 1024ULL ? 4 : 1);
    const StreamOnError guard(stream);
    gpu_native::download_fast_bytes(dst, false, src, bytes, stream, &team);
    finish(stream);
}

template <class U> HostBuffer<U> copy_device_array_to_host_buffer(const DeviceArray<U>& src) {
    HostBuffer<U> out;
    if (src.empty()) {
        return out;
    }
    const DeviceScope scope(src.device());
    gpu_native::ensure_host_buffer_capacity(out, src.size());
    const bool large_pageable = !out.is_pinned() && src.size_bytes() >= 16ULL * 1024ULL * 1024ULL;
    gpu_native::LocalCopyTeam team(large_pageable ? 4 : 1);
    const StreamOnError guard(src.stream());
    gpu_native::download_fast_bytes(out.data(), out.is_pinned(), src.data(), src.size_bytes(),
                                    src.stream(), &team);
    out.set_size(src.size());
    finish(src.stream());
    return out;
}

template HostBuffer<float> copy_device_array_to_host_buffer(const DeviceArray<float>&);
template HostBuffer<double> copy_device_array_to_host_buffer(const DeviceArray<double>&);
template HostBuffer<std::int64_t>
copy_device_array_to_host_buffer(const DeviceArray<std::int64_t>&);
template HostBuffer<std::int32_t>
copy_device_array_to_host_buffer(const DeviceArray<std::int32_t>&);

template <Coordinate T>
SoaNeighborList<T> neighbor_list_soa(BatchView<T> input, const SearchOptions& options,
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
        validate_positions_pointer(input.positions, execution);

        SoaNeighborList<T> result;
        std::vector<T> staged_host;
        std::span<const T> host_positions;
        bool host_ready = false;
        bool all_gpu_sorted = count == 1U;

        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            std::array<double, 9> cell{};
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
            gpu_native::SoaSink<T> sink{result, static_cast<int64_t>(batch)};
            bool gpu_sorted = false;
            if (gpu_native::try_run_gpu_native<T>(
                    raw_coords, cell, input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                    options.budget.images - static_cast<int64_t>(result.diagnostics.images),
                    options, execution, count == 1U, sink, gpu_sorted)) {
                all_gpu_sorted = all_gpu_sorted && gpu_sorted;
                continue;
            }
            all_gpu_sorted = false;
            if (!host_ready) {
                host_positions = stage_positions(input.positions, staged_host, execution);
                host_ready = true;
            }
            const auto coordinates = host_positions.subspan(3 * first, 3 * (last - first));
            const std::vector<double> positions(coordinates.begin(), coordinates.end());
            SearchOptions local_options = options;
            local_options.budget.edges =
                options.budget.edges - static_cast<int64_t>(result.source.size());
            auto prepared = prepare_local(
                positions, cell.data(), input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                options.budget.images - static_cast<int64_t>(result.diagnostics.images),
                local_options, result.diagnostics);
            NeighborList<T> fallback_edges;
            fallback_edges.diagnostics = result.diagnostics;
            run(fallback_edges, prepared, static_cast<int64_t>(batch), local_options,
                execution.stream);
            result.diagnostics = fallback_edges.diagnostics;
            append_aos_to_soa(result, fallback_edges);
        }
        if (!all_gpu_sorted) {
            order_soa_result(result, options.ordering);
        }
        return result;
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host staging allocation");
    }
}

template SoaNeighborList<float> neighbor_list_soa(BatchView<float>, const SearchOptions&,
                                                  CudaExecution);
template SoaNeighborList<double> neighbor_list_soa(BatchView<double>, const SearchOptions&,
                                                   CudaExecution);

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
        validate_positions_pointer(input.positions, execution);

        NeighborList<T> result;
        std::vector<T> staged_host;
        std::span<const T> host_positions;
        bool host_ready = false;
        bool all_gpu_sorted = count == 1U;

        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            std::array<double, 9> cell{};
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
            gpu_native::AosSink<T> sink{result, static_cast<int64_t>(batch)};
            bool gpu_sorted = false;
            if (gpu_native::try_run_gpu_native<T>(
                    raw_coords, cell, input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                    options.budget.images - static_cast<int64_t>(result.diagnostics.images),
                    options, execution, count == 1U, sink, gpu_sorted)) {
                all_gpu_sorted = all_gpu_sorted && gpu_sorted;
                continue;
            }
            all_gpu_sorted = false;
            if (!host_ready) {
                host_positions = stage_positions(input.positions, staged_host, execution);
                host_ready = true;
            }
            const auto coordinates = host_positions.subspan(3 * first, 3 * (last - first));
            const std::vector<double> positions(coordinates.begin(), coordinates.end());
            auto prepared = prepare_local(
                positions, cell.data(), input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                options.budget.images - static_cast<int64_t>(result.diagnostics.images), options,
                result.diagnostics);
            run(result, prepared, static_cast<int64_t>(batch), options, execution.stream);
        }
        if (!all_gpu_sorted) {
            order_result(result, options.ordering);
        }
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

template <Coordinate T>
DeviceNeighborList<T> neighbor_list_device(BatchView<T> input, const SearchOptions& options,
                                           CudaExecution execution) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        execution.positions = PositionMemory::device;
        const DeviceScope device(execution.device);
        validate_execution(execution);
        require_host(input.offsets);
        require_host(input.cells);
        require_host(input.pbc);
        const size_t count = validate_batch_view(input);
        validate_positions_pointer(input.positions, execution);

        DeviceNeighborList<T> result;
        result.device = execution.device;
        result.stream = execution.stream;
        bool all_gpu_sorted = count == 1U;

        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            std::array<double, 9> cell{};
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
            gpu_native::DeviceSink<T> sink{result, static_cast<int64_t>(batch), execution.device,
                                           execution.stream};
            bool gpu_sorted = false;
            if (!gpu_native::try_run_gpu_native<T>(
                    raw_coords, cell, input.pbc.data() + 3 * batch, static_cast<int64_t>(first),
                    options.budget.images - static_cast<int64_t>(result.diagnostics.images),
                    options, execution, count == 1U, sink, gpu_sorted)) {
                throw SearchError(
                    "GPU-resident search does not support host fallback for this input");
            }
            all_gpu_sorted = all_gpu_sorted && gpu_sorted;
        }
        if (!all_gpu_sorted && options.ordering != Ordering::unspecified && result.edge_count > 1) {
            GpuStep3Timer sort_timer;
            sort_timer.begin(execution.stream);
            gpu_native::sort_device_neighbor_list<T>(result, options.ordering, execution.device,
                                                     execution.stream);
            sort_timer.end_before_d2h(execution.stream);
            finish(execution.stream);
            sort_timer.commit(result.diagnostics.gpu_search_ns);
        }
        return result;
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host metadata allocation");
    }
}

template NeighborList<float> neighbor_list(BatchView<float>, const SearchOptions&, CudaExecution);
template NeighborList<double> neighbor_list(BatchView<double>, const SearchOptions&, CudaExecution);
template DeviceNeighborList<float> neighbor_list_device(BatchView<float>, const SearchOptions&,
                                                        CudaExecution);
template DeviceNeighborList<double> neighbor_list_device(BatchView<double>, const SearchOptions&,
                                                         CudaExecution);
template NeighborList<float> search_explicit_images(ExplicitImages<float>, const SearchOptions&,
                                                    CudaExecution);
template NeighborList<double> search_explicit_images(ExplicitImages<double>, const SearchOptions&,
                                                     CudaExecution);

} // namespace tonari
