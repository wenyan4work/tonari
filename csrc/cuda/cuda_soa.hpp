#pragma once

#include <tonari/cuda.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace tonari::cuda_detail {

// Type-erased deleter function so cuda_soa.hpp has zero CUDA header dependency
// when included by pure-C++ translation units like csrc/python/bindings.cpp.
void release_host_slab(void* ptr, std::size_t bytes, bool pinned) noexcept;
void clear_pinned_host_pool() noexcept;
void shutdown_pinned_host_pool() noexcept;

template <class T> class HostBuffer {
public:
    HostBuffer() = default;
    HostBuffer(T* data, std::size_t count, std::size_t cap_bytes, bool pinned) noexcept
        : data_(data), size_(count), cap_bytes_(cap_bytes), pinned_(pinned) {}

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    HostBuffer(HostBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
          cap_bytes_(std::exchange(other.cap_bytes_, 0)),
          pinned_(std::exchange(other.pinned_, false)) {}

    HostBuffer& operator=(HostBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
            cap_bytes_ = std::exchange(other.cap_bytes_, 0);
            pinned_ = std::exchange(other.pinned_, false);
        }
        return *this;
    }

    ~HostBuffer() { reset(); }

    void reset() noexcept {
        if (data_ != nullptr) {
            release_host_slab(data_, cap_bytes_, pinned_);
            data_ = nullptr;
            size_ = 0;
            cap_bytes_ = 0;
            pinned_ = false;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity_elements() const noexcept { return cap_bytes_ / sizeof(T); }
    std::size_t capacity_bytes() const noexcept { return cap_bytes_; }
    bool empty() const noexcept { return size_ == 0; }
    bool is_pinned() const noexcept { return pinned_; }
    void set_size(std::size_t count) noexcept { size_ = count; }

    T& operator[](std::size_t idx) noexcept { return data_[idx]; }
    const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_bytes_ = 0;
    bool pinned_ = false;
};

template <Coordinate T> struct SoaNeighborList {
    HostBuffer<std::int64_t> structure;
    HostBuffer<std::int64_t> source;
    HostBuffer<std::int64_t> target;
    HostBuffer<std::int32_t> shifts;
    HostBuffer<T> vectors;
    HostBuffer<T> distances;
    Diagnostics diagnostics;
};

template <Coordinate T>
SoaNeighborList<T> neighbor_list_soa(BatchView<T> input, const SearchOptions& options,
                                     CudaExecution execution = {});

template <class U> HostBuffer<U> allocate_host_buffer(std::size_t count);

struct BatchDownloadItem {
    const void* dev_ptr = nullptr;
    void* host_ptr = nullptr;
    std::size_t bytes = 0;
    bool host_pinned = false;
};

void download_device_batch(std::span<const BatchDownloadItem> items, int device, void* stream_ptr);

template <class U> HostBuffer<U> copy_device_array_to_host_buffer(const DeviceArray<U>& src);

} // namespace tonari::cuda_detail
