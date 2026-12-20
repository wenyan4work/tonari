#pragma once

#include <tonari/cuda.hpp>

#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace tonari::cuda_detail {

// Allocator whose default construction leaves trivial elements uninitialized so
// GPU D2H transfers do not pay for a redundant CPU zero-fill pass first.
template <class T> struct DefaultInitAllocator : std::allocator<T> {
    using std::allocator<T>::allocator;

    template <class U> struct rebind {
        using other = DefaultInitAllocator<U>;
    };

    template <class U> void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(ptr)) U;
    }

    template <class U, class... Args> void construct(U* ptr, Args&&... args) {
        ::new (static_cast<void*>(ptr)) U(std::forward<Args>(args)...);
    }
};

template <class T> using FastHostVector = std::vector<T, DefaultInitAllocator<T>>;

template <Coordinate T> struct SoaNeighborList {
    FastHostVector<std::int64_t> structure;
    FastHostVector<std::int64_t> source;
    FastHostVector<std::int64_t> target;
    FastHostVector<std::int32_t> shifts;
    FastHostVector<T> vectors;
    FastHostVector<T> distances;
    Diagnostics diagnostics;
};

template <Coordinate T>
SoaNeighborList<T> neighbor_list_soa(BatchView<T> input, const SearchOptions& options,
                                     CudaExecution execution = {});

} // namespace tonari::cuda_detail
