#pragma once

#include <tonari/neighbor_list.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tonari {

enum class PositionMemory : std::uint8_t { host, device };

// The caller owns the stream and sets the named device when creating it.
// Metadata (offsets, cells, pbc) is borrowed host memory.
// Input spans must remain valid through completion of the call.
struct CudaExecution {
    int device = 0;
    cudaStream_t stream{};
    PositionMemory positions = PositionMemory::host;
};

namespace cuda_detail {
void* allocate_device_bytes(std::size_t bytes, int device, cudaStream_t stream, bool& async_pool);
void free_device_bytes(void* ptr, int device, cudaStream_t stream, bool async_pool) noexcept;
void copy_host_to_device_bytes(void* dst, const void* src, std::size_t bytes, int device,
                               cudaStream_t stream);
void copy_device_to_host_bytes(void* dst, const void* src, std::size_t bytes, int device,
                               cudaStream_t stream);
} // namespace cuda_detail

// Owns a contiguous CUDA device array allocated on (device, stream).
// Borrows `stream`: callers must keep a non-default stream alive until this
// array is destroyed, or call detach_stream() after synchronizing `stream`.
template <class T> class DeviceArray {
public:
    DeviceArray() = default;
    DeviceArray(T* data, std::size_t size, std::size_t capacity, int device, cudaStream_t stream,
                bool async_pool) noexcept
        : data_(data), size_(size), capacity_(capacity), device_(device), stream_(stream),
          async_pool_(async_pool) {}

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    DeviceArray(DeviceArray&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)), device_(other.device_),
          stream_(other.stream_), async_pool_(std::exchange(other.async_pool_, false)) {}

    DeviceArray& operator=(DeviceArray&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
            device_ = other.device_;
            stream_ = other.stream_;
            async_pool_ = std::exchange(other.async_pool_, false);
        }
        return *this;
    }

    ~DeviceArray() { reset(); }

    void reset() noexcept {
        if (data_ != nullptr) {
            cuda_detail::free_device_bytes(data_, device_, stream_, async_pool_);
            data_ = nullptr;
            size_ = 0;
            capacity_ = 0;
            async_pool_ = false;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size_bytes() const noexcept { return size_ * sizeof(T); }
    std::size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }
    bool empty() const noexcept { return size_ == 0; }
    int device() const noexcept { return device_; }
    cudaStream_t stream() const noexcept { return stream_; }
    bool is_async_pool() const noexcept { return async_pool_; }
    void set_size(std::size_t count) noexcept { size_ = count; }
    // Detaches this array from a caller-owned stream after synchronization so
    // later copies and deallocation safely use the default stream.
    void detach_stream() noexcept { stream_ = nullptr; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    int device_ = 0;
    cudaStream_t stream_{};
    bool async_pool_ = false;
};

template <class T>
DeviceArray<T> to_device(std::span<const T> host, int device = 0, cudaStream_t stream = nullptr) {
    if (host.empty()) {
        return DeviceArray<T>(nullptr, 0, 0, device, stream, false);
    }
    bool async_pool = false;
    void* raw = cuda_detail::allocate_device_bytes(host.size_bytes(), device, stream, async_pool);
    DeviceArray<T> out(static_cast<T*>(raw), host.size(), host.size(), device, stream, async_pool);
    cuda_detail::copy_host_to_device_bytes(out.data(), host.data(), host.size_bytes(), device,
                                           stream);
    return out;
}

template <class T> std::vector<T> to_host(const DeviceArray<T>& device_array) {
    std::vector<T> host(device_array.size());
    if (!host.empty()) {
        cuda_detail::copy_device_to_host_bytes(host.data(), device_array.data(),
                                               device_array.size_bytes(), device_array.device(),
                                               device_array.stream());
    }
    return host;
}

// GPU-resident SoA neighbor list. Every non-empty array resides in CUDA device
// memory on (device, stream) with length edge_count (or 3*edge_count for shifts
// and vectors).
template <Coordinate T> struct DeviceNeighborList {
    int device = 0;
    cudaStream_t stream{};
    std::size_t edge_count = 0;
    DeviceArray<std::int64_t> structure;
    DeviceArray<std::int64_t> source;
    DeviceArray<std::int64_t> target;
    DeviceArray<std::int32_t> shifts;
    DeviceArray<T> vectors;
    DeviceArray<T> distances;
    Diagnostics diagnostics;
};

// Non-resident (host output) CUDA search (positions may be host or device per
// execution.positions).
template <Coordinate T>
NeighborList<T> neighbor_list(BatchView<T> batch, const SearchOptions& options,
                              CudaExecution execution = {});

// GPU-resident CUDA search: batch.positions must point to CUDA device memory on
// (execution.device, execution.stream); small per-structure metadata (offsets,
// cells, pbc) resides on host. Returned neighbor arrays reside in CUDA device
// memory on the same (device, stream) with no H2D coordinate transfers and no
// D2H neighbor result array transfers.
template <Coordinate T>
DeviceNeighborList<T> neighbor_list_device(BatchView<T> batch, const SearchOptions& options,
                                           CudaExecution execution = {});

template <Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> view, const SearchOptions& options,
                                       CudaExecution execution = {});

// GPU-resident explicit-image search: every non-empty span in view (sources,
// source_ids, source_wraps, targets, target_ids, target_wraps, target_images)
// must reside in CUDA device memory on (execution.device, execution.stream).
// Returned neighbor arrays reside in CUDA device memory on the same
// (device, stream) with no host coordinate/result round-trips.
template <Coordinate T>
DeviceNeighborList<T> search_explicit_images_device(ExplicitImages<T> view,
                                                    const SearchOptions& options,
                                                    CudaExecution execution = {});

} // namespace tonari
