#include <tonari/cuda.hpp>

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
#include <cstring>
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

using detail::FloatingEnvironment;
using detail::Interval;
using detail::kCoordinateLimit;
using detail::require_input;
using detail::require_search;
using detail::validate_batch_view;
using detail::validate_explicit_extents;
using detail::validate_options;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw SearchError(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

bool choose_cells(const SearchOptions& options, size_t sources, size_t nodes) {
    switch (options.algorithm) {
    case Algorithm::automatic:
        return sources != 0 && nodes > 131072 / sources;
    case Algorithm::brute_force:
        return false;
    case Algorithm::cell_list:
        return true;
    }
    throw InputError("invalid search algorithm");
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
            // Retain up to 2 GiB in the default stream-ordered pool to avoid
            // repeated OS page-table unmap/remap stalls between search calls.
            uint64_t threshold = 2ULL * 1024ULL * 1024ULL * 1024ULL;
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
    size_t capacity_elements() const noexcept { return bytes_ / sizeof(T); }
    DeviceArray<T> release_to_device_array(size_t logical_size, int device) noexcept {
        T* ptr = std::exchange(data_, nullptr);
        const size_t cap = bytes_ / sizeof(T);
        storage_.active -= bytes_;
        bytes_ = 0;
        return DeviceArray<T>(ptr, logical_size, cap, device, storage_.stream,
                              storage_.use_async_pool);
    }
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

template <class T> void require_device(std::span<const T> input, int device) {
    if (input.empty()) {
        return;
    }
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, input.data()), "inspect CUDA device input");
    require_input(attributes.type == cudaMemoryTypeDevice && attributes.device == device,
                  "device input must belong to the execution device");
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

template <Coordinate T>
void validate_positions_pointer(std::span<const T> input, CudaExecution execution) {
    if (execution.positions == PositionMemory::host) {
        require_host(input);
    } else {
        require_device(input, execution.device);
    }
}

// clang-format off
#include "gpu_sinks.cuh"
#include "gpu_native.cuh"
#include "gpu_general.cuh"
// clang-format on

template <Coordinate T, class Sink>
void run_structure_on_gpu(std::span<const T> raw_coords, const std::array<double, 9>& cell,
                          const uint8_t* pbc, int64_t offset, uint64_t remaining_image_budget,
                          const SearchOptions& options, CudaExecution execution, bool single_batch,
                          Sink& sink, bool& gpu_sorted) {
    gpu_sorted = false;
    for (int i = 0; i < 9; ++i) {
        require_input(std::isfinite(cell[i]), "cell must contain only finite values");
    }
    std::array<bool, 3> active{pbc[0] != 0, pbc[1] != 0, pbc[2] != 0};
    const auto dual = detail::certify_dual(cell, active);

    const size_t count = raw_coords.size() / 3;
    if (count == 0) {
        gpu_sorted = true;
        return;
    }

    cudaStream_t stream = execution.stream;
    DeviceStorage storage{0, sink.diagnostics().device_storage_bytes, stream,
                          device_supports_async_pool(execution.device)};
    const T* d_pos_ptr = nullptr;
    const T* host_first_point = nullptr;
    DeviceBuffer<T> d_pos_owned(
        storage, execution.positions == PositionMemory::host ? raw_coords.size() : 0);
    const StreamOnError guard(stream);
    if (execution.positions == PositionMemory::device) {
        d_pos_ptr = raw_coords.data();
    } else {
        host_first_point = raw_coords.data();
        upload(d_pos_owned.data(), raw_coords, stream);
        d_pos_ptr = d_pos_owned.data();
    }
    sink.diagnostics().device_source_bytes =
        std::max<uint64_t>(sink.diagnostics().device_source_bytes, raw_coords.size_bytes());

    if (gpu_native::try_run_gpu_native<T>(d_pos_ptr, host_first_point, count, cell, pbc, dual,
                                          offset, remaining_image_budget, options, execution,
                                          single_batch, storage, sink, gpu_sorted)) {
        return;
    }

    gpu_general::run_gpu_general<T>(d_pos_ptr, count, cell, pbc, dual, offset,
                                    remaining_image_budget, options, execution, single_batch,
                                    storage, sink, gpu_sorted);
}

template <Coordinate T>
void init_empty_device_arrays(DeviceNeighborList<T>& res, int device, cudaStream_t stream) {
    auto fix = [device, stream]<class U>(DeviceArray<U>& arr) {
        if (arr.data() == nullptr && arr.empty()) {
            arr = DeviceArray<U>(nullptr, 0, 0, device, stream, false);
        }
    };
    fix(res.structure);
    fix(res.source);
    fix(res.target);
    fix(res.shifts);
    fix(res.vectors);
    fix(res.distances);
}

template <Coordinate T>
SoaNeighborList<T> download_device_to_soa(const DeviceNeighborList<T>& dev, bool need_vectors,
                                          bool need_distances) {
    SoaNeighborList<T> out;
    out.diagnostics = dev.diagnostics;
    const size_t n = dev.edge_count;
    if (n == 0) {
        return out;
    }
    gpu_native::ensure_host_buffer_capacity(out.structure, n);
    gpu_native::ensure_host_buffer_capacity(out.source, n);
    gpu_native::ensure_host_buffer_capacity(out.target, n);
    gpu_native::ensure_host_buffer_capacity(out.shifts, 3 * n);
    if (need_vectors) {
        gpu_native::ensure_host_buffer_capacity(out.vectors, 3 * n);
    }
    if (need_distances) {
        gpu_native::ensure_host_buffer_capacity(out.distances, n);
    }
    const bool any_large_pageable =
        (!out.structure.is_pinned() && n * sizeof(int64_t) >= 16ULL * 1024ULL * 1024ULL) ||
        (!out.shifts.is_pinned() && 3 * n * sizeof(int32_t) >= 16ULL * 1024ULL * 1024ULL) ||
        (need_vectors && !out.vectors.is_pinned() &&
         3 * n * sizeof(T) >= 16ULL * 1024ULL * 1024ULL);
    gpu_native::LocalCopyTeam team(any_large_pageable ? 4 : 1);
    const StreamOnError guard(dev.stream);
    gpu_native::download_fast_bytes(out.structure.data(), out.structure.is_pinned(),
                                    dev.structure.data(), n * sizeof(int64_t), dev.stream, &team);
    gpu_native::download_fast_bytes(out.source.data(), out.source.is_pinned(), dev.source.data(),
                                    n * sizeof(int64_t), dev.stream, &team);
    gpu_native::download_fast_bytes(out.target.data(), out.target.is_pinned(), dev.target.data(),
                                    n * sizeof(int64_t), dev.stream, &team);
    gpu_native::download_fast_bytes(out.shifts.data(), out.shifts.is_pinned(), dev.shifts.data(),
                                    3 * n * sizeof(int32_t), dev.stream, &team);
    if (need_vectors) {
        gpu_native::download_fast_bytes(out.vectors.data(), out.vectors.is_pinned(),
                                        dev.vectors.data(), 3 * n * sizeof(T), dev.stream, &team);
        out.vectors.set_size(3 * n);
    }
    if (need_distances) {
        gpu_native::download_fast_bytes(out.distances.data(), out.distances.is_pinned(),
                                        dev.distances.data(), n * sizeof(T), dev.stream, &team);
        out.distances.set_size(n);
    }
    out.structure.set_size(n);
    out.source.set_size(n);
    out.target.set_size(n);
    out.shifts.set_size(3 * n);
    finish(dev.stream);
    return out;
}

template <Coordinate T>
NeighborList<T> download_device_to_aos(const DeviceNeighborList<T>& dev, bool need_vectors,
                                       bool need_distances) {
    NeighborList<T> out;
    out.diagnostics = dev.diagnostics;
    const size_t n = dev.edge_count;
    if (n == 0) {
        return out;
    }
    const bool async_pool = device_supports_async_pool(dev.device);
    DeviceStorage storage{0, out.diagnostics.device_storage_bytes, dev.stream, async_pool};
    const StreamOnError guard(dev.stream);
    DeviceBuffer<Edge> d_edges(storage, n);
    const unsigned blocks = static_cast<unsigned>(std::min<uint64_t>(
        (static_cast<uint64_t>(n) + gpu_native::kBlock - 1) / gpu_native::kBlock, 1'048'576ULL));
    gpu_native::pack_edges_aos_multi_kernel<<<blocks, gpu_native::kBlock, 0, dev.stream>>>(
        dev.structure.data(), dev.source.data(), dev.target.data(), dev.shifts.data(),
        static_cast<uint64_t>(n), d_edges.data());
    check(cudaGetLastError(), "pack CUDA sorted AoS edges");

    out.edges.resize(n);
    if (need_vectors) {
        out.vectors.resize(n);
    }
    if (need_distances) {
        out.distances.resize(n);
    }
    const bool large = n * sizeof(Edge) >= 16ULL * 1024ULL * 1024ULL;
    gpu_native::LocalCopyTeam team(large ? 4 : 1);
    gpu_native::download_fast_bytes(out.edges.data(), false, d_edges.data(), n * sizeof(Edge),
                                    dev.stream, &team);
    if (need_vectors) {
        gpu_native::download_fast_bytes(out.vectors.data(), false, dev.vectors.data(),
                                        3 * n * sizeof(T), dev.stream, &team);
    }
    if (need_distances) {
        gpu_native::download_fast_bytes(out.distances.data(), false, dev.distances.data(),
                                        n * sizeof(T), dev.stream, &team);
    }
    finish(dev.stream);
    return out;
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
    const bool src_pinned = (attr.type == cudaMemoryTypeHost);
    gpu_native::LocalCopyTeam team(!src_pinned && bytes >= 16ULL * 1024ULL * 1024ULL ? 4 : 1);
    const StreamOnError guard(stream);
    gpu_native::upload_fast_bytes(dst, src, src_pinned, bytes, stream, &team);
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

template <class U> HostBuffer<U> allocate_host_buffer(std::size_t count) {
    HostBuffer<U> out;
    if (count == 0) {
        return out;
    }
    gpu_native::ensure_host_buffer_capacity(out, count);
    out.set_size(count);
    return out;
}

template HostBuffer<float> allocate_host_buffer(std::size_t);
template HostBuffer<double> allocate_host_buffer(std::size_t);
template HostBuffer<std::int64_t> allocate_host_buffer(std::size_t);
template HostBuffer<std::int32_t> allocate_host_buffer(std::size_t);

void download_device_batch(std::span<const BatchDownloadItem> items, int device, void* stream_ptr) {
    if (items.empty()) {
        return;
    }
    auto* stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const DeviceScope scope(device);
    bool any_large_pageable = false;
    for (const auto& item : items) {
        if (!item.host_pinned && item.bytes >= 16ULL * 1024ULL * 1024ULL) {
            any_large_pageable = true;
            break;
        }
    }
    gpu_native::LocalCopyTeam team(any_large_pageable ? 4 : 1);
    const StreamOnError guard(stream);
    for (const auto& item : items) {
        if (item.bytes == 0) {
            continue;
        }
        gpu_native::download_fast_bytes(item.host_ptr, item.host_pinned, item.dev_ptr, item.bytes,
                                        stream, &team);
    }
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

        if (options.ordering == Ordering::unspecified) {
            SoaNeighborList<T> result;
            for (size_t batch = 0; batch < count; ++batch) {
                const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
                std::array<double, 9> cell{};
                std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
                const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
                gpu_native::SoaSink<T> sink{result, static_cast<int64_t>(batch)};
                bool gpu_sorted = false;
                run_structure_on_gpu<T>(raw_coords, cell, input.pbc.data() + 3 * batch,
                                        static_cast<int64_t>(first),
                                        options.budget.images - result.diagnostics.images, options,
                                        execution, count == 1U, sink, gpu_sorted);
            }
            return result;
        }
        DeviceNeighborList<T> dev_res;
        dev_res.device = execution.device;
        dev_res.stream = execution.stream;
        bool all_gpu_sorted = count == 1U;
        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            std::array<double, 9> cell{};
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
            gpu_native::DeviceSink<T> sink{dev_res, static_cast<int64_t>(batch), execution.device,
                                           execution.stream};
            bool gpu_sorted = false;
            run_structure_on_gpu<T>(raw_coords, cell, input.pbc.data() + 3 * batch,
                                    static_cast<int64_t>(first),
                                    options.budget.images - dev_res.diagnostics.images, options,
                                    execution, count == 1U, sink, gpu_sorted);
            all_gpu_sorted = all_gpu_sorted && gpu_sorted;
        }
        if (!all_gpu_sorted && dev_res.edge_count > 1) {
            GpuStep3Timer sort_timer;
            sort_timer.begin(execution.stream);
            gpu_native::sort_device_neighbor_list<T>(dev_res, options.ordering, execution.device,
                                                     execution.stream);
            sort_timer.end_before_d2h(execution.stream);
            finish(execution.stream);
            sort_timer.commit(dev_res.diagnostics.gpu_search_ns);
        }
        return download_device_to_soa<T>(dev_res, options.vectors, options.distances);
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host output allocation");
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

        if (options.ordering == Ordering::unspecified) {
            NeighborList<T> result;
            for (size_t batch = 0; batch < count; ++batch) {
                const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
                std::array<double, 9> cell{};
                std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
                const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
                gpu_native::AosSink<T> sink{result, static_cast<int64_t>(batch)};
                bool gpu_sorted = false;
                run_structure_on_gpu<T>(raw_coords, cell, input.pbc.data() + 3 * batch,
                                        static_cast<int64_t>(first),
                                        options.budget.images - result.diagnostics.images, options,
                                        execution, count == 1U, sink, gpu_sorted);
            }
            return result;
        }
        DeviceNeighborList<T> dev_res;
        dev_res.device = execution.device;
        dev_res.stream = execution.stream;
        bool all_gpu_sorted = count == 1U;
        for (size_t batch = 0; batch < count; ++batch) {
            const size_t first = input.offsets[batch], last = input.offsets[batch + 1];
            std::array<double, 9> cell{};
            std::copy_n(input.cells.data() + 9 * batch, 9, cell.begin());
            const auto raw_coords = input.positions.subspan(3 * first, 3 * (last - first));
            gpu_native::DeviceSink<T> sink{dev_res, static_cast<int64_t>(batch), execution.device,
                                           execution.stream};
            bool gpu_sorted = false;
            run_structure_on_gpu<T>(raw_coords, cell, input.pbc.data() + 3 * batch,
                                    static_cast<int64_t>(first),
                                    options.budget.images - dev_res.diagnostics.images, options,
                                    execution, count == 1U, sink, gpu_sorted);
            all_gpu_sorted = all_gpu_sorted && gpu_sorted;
        }
        if (!all_gpu_sorted && dev_res.edge_count > 1) {
            GpuStep3Timer sort_timer;
            sort_timer.begin(execution.stream);
            gpu_native::sort_device_neighbor_list<T>(dev_res, options.ordering, execution.device,
                                                     execution.stream);
            sort_timer.end_before_d2h(execution.stream);
            finish(execution.stream);
            sort_timer.commit(dev_res.diagnostics.gpu_search_ns);
        }
        return download_device_to_aos<T>(dev_res, options.vectors, options.distances);
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host output allocation");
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
            run_structure_on_gpu<T>(raw_coords, cell, input.pbc.data() + 3 * batch,
                                    static_cast<int64_t>(first),
                                    options.budget.images - result.diagnostics.images, options,
                                    execution, count == 1U, sink, gpu_sorted);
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
        init_empty_device_arrays(result, execution.device, execution.stream);
        return result;
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host metadata allocation");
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
        validate_explicit_extents(input, options);
        require_host(input.source_ids);
        require_host(input.source_wraps);
        require_host(input.target_ids);
        require_host(input.target_wraps);
        require_host(input.target_images);
        validate_positions_pointer(input.sources, execution);
        validate_positions_pointer(input.targets, execution);

        std::array<double, 9> cell{};
        std::copy(input.cell.begin(), input.cell.end(), cell.begin());

        NeighborList<T> result;
        const size_t n_sources = input.source_ids.size();
        const size_t n_targets = input.target_ids.size();
        cudaStream_t stream = execution.stream;
        DeviceStorage storage{0, result.diagnostics.device_storage_bytes, stream,
                              device_supports_async_pool(execution.device)};
        const StreamOnError guard(stream);

        const bool dev_pos = execution.positions == PositionMemory::device;
        DeviceBuffer<T> d_src_pos_owned(storage, dev_pos ? 0 : input.sources.size());
        DeviceBuffer<T> d_tgt_pos_owned(storage, dev_pos ? 0 : input.targets.size());
        DeviceBuffer<int64_t> d_src_ids(storage, input.source_ids.size());
        DeviceBuffer<int64_t> d_src_wraps(storage, input.source_wraps.size());
        DeviceBuffer<int64_t> d_tgt_ids(storage, input.target_ids.size());
        DeviceBuffer<int64_t> d_tgt_wraps(storage, input.target_wraps.size());
        DeviceBuffer<int64_t> d_tgt_images(storage, input.target_images.size());
        if (!dev_pos) {
            upload(d_src_pos_owned.data(), input.sources, stream);
            upload(d_tgt_pos_owned.data(), input.targets, stream);
        }
        upload(d_src_ids.data(), input.source_ids, stream);
        upload(d_src_wraps.data(), input.source_wraps, stream);
        upload(d_tgt_ids.data(), input.target_ids, stream);
        upload(d_tgt_wraps.data(), input.target_wraps, stream);
        upload(d_tgt_images.data(), input.target_images, stream);

        result.diagnostics.device_source_bytes =
            std::max<uint64_t>(result.diagnostics.device_source_bytes,
                               input.sources.size_bytes() + input.source_ids.size_bytes() +
                                   input.source_wraps.size_bytes());

        if (options.ordering == Ordering::unspecified) {
            gpu_native::AosSink<T> sink{result, 0};
            bool gpu_sorted = false;
            gpu_general::run_gpu_explicit<T>(
                dev_pos ? input.sources.data() : d_src_pos_owned.data(), d_src_ids.data(),
                d_src_wraps.data(), n_sources,
                dev_pos ? input.targets.data() : d_tgt_pos_owned.data(), d_tgt_ids.data(),
                d_tgt_wraps.data(), d_tgt_images.data(), n_targets, cell, options, storage, stream,
                sink, gpu_sorted);
            return result;
        }
        DeviceNeighborList<T> dev_res;
        dev_res.device = execution.device;
        dev_res.stream = stream;
        dev_res.diagnostics = result.diagnostics;
        gpu_native::DeviceSink<T> sink{dev_res, 0, execution.device, stream};
        bool gpu_sorted = false;
        gpu_general::run_gpu_explicit<T>(
            dev_pos ? input.sources.data() : d_src_pos_owned.data(), d_src_ids.data(),
            d_src_wraps.data(), n_sources, dev_pos ? input.targets.data() : d_tgt_pos_owned.data(),
            d_tgt_ids.data(), d_tgt_wraps.data(), d_tgt_images.data(), n_targets, cell, options,
            storage, stream, sink, gpu_sorted);
        if (!gpu_sorted && dev_res.edge_count > 1) {
            GpuStep3Timer sort_timer;
            sort_timer.begin(stream);
            gpu_native::sort_device_neighbor_list<T>(dev_res, options.ordering, execution.device,
                                                     stream);
            sort_timer.end_before_d2h(stream);
            finish(stream);
            sort_timer.commit(dev_res.diagnostics.gpu_search_ns);
        }
        return download_device_to_aos<T>(dev_res, options.vectors, options.distances);
    } catch (const std::bad_alloc&) {
        throw SearchError("resource limit exceeded: CUDA host output allocation");
    }
}

template <Coordinate T>
DeviceNeighborList<T> search_explicit_images_device(ExplicitImages<T> input,
                                                    const SearchOptions& options,
                                                    CudaExecution execution) {
    try {
        const FloatingEnvironment environment;
        validate_options(options);
        execution.positions = PositionMemory::device;
        const DeviceScope device(execution.device);
        validate_execution(execution);
        validate_explicit_extents(input, options);
        require_device(input.sources, execution.device);
        require_device(input.source_ids, execution.device);
        require_device(input.source_wraps, execution.device);
        require_device(input.targets, execution.device);
        require_device(input.target_ids, execution.device);
        require_device(input.target_wraps, execution.device);
        require_device(input.target_images, execution.device);

        std::array<double, 9> cell{};
        std::copy(input.cell.begin(), input.cell.end(), cell.begin());

        DeviceNeighborList<T> result;
        result.device = execution.device;
        result.stream = execution.stream;
        const size_t n_sources = input.source_ids.size();
        const size_t n_targets = input.target_ids.size();
        cudaStream_t stream = execution.stream;
        DeviceStorage storage{0, result.diagnostics.device_storage_bytes, stream,
                              device_supports_async_pool(execution.device)};

        result.diagnostics.device_source_bytes =
            std::max<uint64_t>(result.diagnostics.device_source_bytes,
                               input.sources.size_bytes() + input.source_ids.size_bytes() +
                                   input.source_wraps.size_bytes());

        gpu_native::DeviceSink<T> sink{result, 0, execution.device, stream};
        bool gpu_sorted = false;
        gpu_general::run_gpu_explicit<T>(input.sources.data(), input.source_ids.data(),
                                         input.source_wraps.data(), n_sources, input.targets.data(),
                                         input.target_ids.data(), input.target_wraps.data(),
                                         input.target_images.data(), n_targets, cell, options,
                                         storage, stream, sink, gpu_sorted);
        if (!gpu_sorted && options.ordering != Ordering::unspecified && result.edge_count > 1) {
            GpuStep3Timer sort_timer;
            sort_timer.begin(stream);
            gpu_native::sort_device_neighbor_list<T>(result, options.ordering, execution.device,
                                                     stream);
            sort_timer.end_before_d2h(stream);
            finish(stream);
            sort_timer.commit(result.diagnostics.gpu_search_ns);
        }
        init_empty_device_arrays(result, execution.device, execution.stream);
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
template DeviceNeighborList<float>
search_explicit_images_device(ExplicitImages<float>, const SearchOptions&, CudaExecution);
template DeviceNeighborList<double>
search_explicit_images_device(ExplicitImages<double>, const SearchOptions&, CudaExecution);

} // namespace tonari
