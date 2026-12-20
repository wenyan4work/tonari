#pragma once

#include <cuda_runtime.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace tonari::cuda_detail {

// Thread-safe bounded cache of page-locked host slabs (cudaHostAlloc) so
// GPU D2H downloads run at full PCIe bandwidth without 4 KiB page-fault stalls.
class PinnedHostPool {
public:
    static constexpr size_t kMinSlabBytes = 64ULL * 1024ULL;
    static constexpr size_t kLinearGranularityStart = 64ULL * 1024ULL * 1024ULL;
    static constexpr size_t kLinearStepBytes = 32ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxSlabBytes = 512ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxCachedBytes = 1024ULL * 1024ULL * 1024ULL;

    struct Slab {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool pinned = false;
    };

    static PinnedHostPool& instance() {
        static auto* pool = new PinnedHostPool();
        return *pool;
    }

    static size_t bucket_size(size_t needed_bytes) {
        if (needed_bytes <= kLinearGranularityStart) {
            return std::max<size_t>(kMinSlabBytes, std::bit_ceil(needed_bytes));
        }
        return ((needed_bytes + kLinearStepBytes - 1U) / kLinearStepBytes) * kLinearStepBytes;
    }

    Slab acquire(size_t needed_bytes) {
        if (needed_bytes == 0) {
            return {};
        }
        if (needed_bytes <= kMaxSlabBytes) {
            const size_t bucket = bucket_size(needed_bytes);
            {
                std::lock_guard<std::mutex> lock(mu_);
                auto best = free_list_.end();
                for (auto it = free_list_.begin(); it != free_list_.end(); ++it) {
                    if (it->bytes >= needed_bytes && it->bytes <= bucket + kLinearStepBytes) {
                        if (best == free_list_.end() || it->bytes < best->bytes) {
                            best = it;
                        }
                    }
                }
                if (best != free_list_.end()) {
                    Slab s = *best;
                    free_list_.erase(best);
                    cached_bytes_ -= s.bytes;
                    return s;
                }
            }
            void* ptr = nullptr;
            if (cudaHostAlloc(&ptr, bucket, cudaHostAllocDefault) == cudaSuccess) {
                return Slab{ptr, bucket, true};
            }
            // Clear sticky CUDA error if host pinning failed; fall back to pageable.
            cudaGetLastError();
        }
        return allocate_pageable(needed_bytes);
    }

    void release(Slab slab) noexcept {
        if (slab.ptr == nullptr) {
            return;
        }
        if (!slab.pinned) {
            std::free(slab.ptr);
            return;
        }
        if (slab.bytes <= kMaxSlabBytes && !shutdown_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu_);
            if (!shutdown_.load(std::memory_order_relaxed)) {
                while (cached_bytes_ + slab.bytes > kMaxCachedBytes && !free_list_.empty()) {
                    Slab victim = free_list_.front();
                    free_list_.erase(free_list_.begin());
                    cached_bytes_ -= victim.bytes;
                    cudaFreeHost(victim.ptr);
                }
                if (cached_bytes_ + slab.bytes <= kMaxCachedBytes) {
                    free_list_.push_back(slab);
                    cached_bytes_ += slab.bytes;
                    return;
                }
            }
        }
        cudaFreeHost(slab.ptr);
    }

    // Two reusable 16 MiB pinned staging buffers for pipelined transfers of
    // large pageable host arrays (>256 MiB D2H or large H2D uploads).
    struct StagingPair {
        void* buf[2] = {nullptr, nullptr};
        static constexpr size_t kChunkBytes = 16ULL * 1024ULL * 1024ULL;
    };

    StagingPair acquire_staging() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!staging_free_.empty()) {
            StagingPair pair = staging_free_.back();
            staging_free_.pop_back();
            return pair;
        }
        StagingPair pair{};
        if (cudaHostAlloc(&pair.buf[0], StagingPair::kChunkBytes, cudaHostAllocDefault) !=
            cudaSuccess) {
            cudaGetLastError();
            return {};
        }
        if (cudaHostAlloc(&pair.buf[1], StagingPair::kChunkBytes, cudaHostAllocDefault) !=
            cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(pair.buf[0]);
            return {};
        }
        return pair;
    }

    void release_staging(StagingPair pair) noexcept {
        if (pair.buf[0] == nullptr) {
            return;
        }
        if (!shutdown_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu_);
            if (!shutdown_.load(std::memory_order_relaxed) && staging_free_.size() < 2U) {
                staging_free_.push_back(pair);
                return;
            }
        }
        cudaFreeHost(pair.buf[0]);
        cudaFreeHost(pair.buf[1]);
    }

    void* acquire_ctrl() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ctrl_free_.empty()) {
            void* p = ctrl_free_.back();
            ctrl_free_.pop_back();
            return p;
        }
        void* p = nullptr;
        if (cudaHostAlloc(&p, 4096U, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return p;
    }

    void release_ctrl(void* p) noexcept {
        if (p == nullptr) {
            return;
        }
        if (!shutdown_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu_);
            if (!shutdown_.load(std::memory_order_relaxed) && ctrl_free_.size() < 8U) {
                ctrl_free_.push_back(p);
                return;
            }
        }
        cudaFreeHost(p);
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        for (const Slab& s : free_list_) {
            cudaFreeHost(s.ptr);
        }
        free_list_.clear();
        cached_bytes_ = 0;
        for (const StagingPair& p : staging_free_) {
            cudaFreeHost(p.buf[0]);
            cudaFreeHost(p.buf[1]);
        }
        staging_free_.clear();
        for (void* p : ctrl_free_) {
            cudaFreeHost(p);
        }
        ctrl_free_.clear();
    }

    void mark_shutdown() noexcept {
        shutdown_.store(true, std::memory_order_release);
        clear();
    }

private:
    static Slab allocate_pageable(size_t needed_bytes) {
        constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
        constexpr size_t kAlign = 64ULL;
        const size_t align = needed_bytes >= kHugeAlign ? kHugeAlign : kAlign;
        const size_t alloc_bytes = ((needed_bytes + align - 1U) / align) * align;
        void* ptr = std::aligned_alloc(align, alloc_bytes);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
#if defined(__linux__)
        if (alloc_bytes >= kHugeAlign) {
            madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
        }
#endif
        return Slab{ptr, alloc_bytes, false};
    }

    std::mutex mu_;
    std::vector<Slab> free_list_;
    std::vector<StagingPair> staging_free_;
    std::vector<void*> ctrl_free_;
    size_t cached_bytes_ = 0;
    std::atomic<bool> shutdown_{false};
};

} // namespace tonari::cuda_detail
