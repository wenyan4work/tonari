#pragma once

// Shared GPU output sinks (AoS host, SoA host, and GPU-resident DeviceArray),
// GPU CUB radix sorting, warp atomic helpers, and pipelined D2H downloads.
// Included inside tonari::cuda_detail anonymous namespace in csrc/cuda/search.cu.

namespace gpu_native {

constexpr int kBlock = 256;

struct LexKey {
    int64_t source;
    int64_t target;
    int32_t sx;
    int32_t sy;
    int32_t sz;
};

struct LexKeyDecomposer {
    __host__ __device__ auto operator()(LexKey& k) const {
        return cuda::std::tie(k.source, k.target, k.sx, k.sy, k.sz);
    }
};

__host__ __device__ __forceinline__ uint64_t double_to_ordered(double v) {
#ifdef __CUDA_ARCH__
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
#else
    const uint64_t bits = std::bit_cast<uint64_t>(v);
#endif
    return (bits & 0x8000000000000000ULL) ? ~bits : (bits ^ 0x8000000000000000ULL);
}

__host__ __device__ __forceinline__ double ordered_to_double(uint64_t ord) {
    const uint64_t bits = (ord & 0x8000000000000000ULL) ? (ord ^ 0x8000000000000000ULL) : ~ord;
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return std::bit_cast<double>(bits);
#endif
}

__device__ __forceinline__ int32_t warp_atomic_add_i32(int32_t* counter) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    const int count = __popc(mask);
    const int rank = __popc(mask & ((1U << lane) - 1U));
    int32_t base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, count);
    }
    return __shfl_sync(mask, base, leader) + rank;
}

__device__ __forceinline__ unsigned long long warp_atomic_add(unsigned long long* counter,
                                                              unsigned long long delta) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    const unsigned int count = __popc(mask);
    const unsigned int rank = __popc(mask & ((1U << lane) - 1U));
    unsigned long long base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, static_cast<unsigned long long>(count) * delta);
    }
    return __shfl_sync(mask, base, leader) + static_cast<unsigned long long>(rank) * delta;
}

// Warp-level variable-count reservation (called by all 32 lanes of a warp):
// performs at most 1 global atomicAdd per warp.
__device__ __forceinline__ unsigned long long warp_reserve_full(unsigned long long* counter,
                                                                unsigned int my_count) {
    const int lane = threadIdx.x & 31;
    unsigned int val = my_count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned int n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= offset) {
            val += n;
        }
    }
    const unsigned int excl = val - my_count;
    const unsigned int total = __shfl_sync(0xffffffffu, val, 31);
    unsigned long long base = 0;
    if (lane == 31 && total > 0U) {
        base = atomicAdd(counter, static_cast<unsigned long long>(total));
    }
    base = __shfl_sync(0xffffffffu, base, 31);
    return base + static_cast<unsigned long long>(excl);
}

template <class PermT>
__global__ void build_lex_keys_kernel(const int64_t* __restrict__ source,
                                      const int64_t* __restrict__ target,
                                      const int32_t* __restrict__ shifts, uint64_t count,
                                      LexKey* __restrict__ keys, PermT* __restrict__ indices) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const int32_t sx = shifts != nullptr ? shifts[3 * i] : 0;
        const int32_t sy = shifts != nullptr ? shifts[3 * i + 1] : 0;
        const int32_t sz = shifts != nullptr ? shifts[3 * i + 2] : 0;
        keys[i] = LexKey{source[i], target[i], sx, sy, sz};
        indices[i] = static_cast<PermT>(i);
    }
}

template <class PermT>
__global__ void build_packed64_lex_keys_kernel(const int64_t* __restrict__ source,
                                               const int64_t* __restrict__ target,
                                               const int32_t* __restrict__ shifts, uint64_t count,
                                               uint64_t* __restrict__ keys,
                                               PermT* __restrict__ indices,
                                               int* __restrict__ overflow) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint64_t s = static_cast<uint64_t>(source[i]);
        const uint64_t t = static_cast<uint64_t>(target[i]);
        const int32_t sx = (shifts != nullptr ? shifts[3 * i] : 0) + 128;
        const int32_t sy = (shifts != nullptr ? shifts[3 * i + 1] : 0) + 128;
        const int32_t sz = (shifts != nullptr ? shifts[3 * i + 2] : 0) + 128;
        if (overflow != nullptr && (s >= (1ULL << 20) || t >= (1ULL << 20) || sx < 0 || sx > 255 ||
                                    sy < 0 || sy > 255 || sz < 0 || sz > 255)) {
            atomicExch(overflow, 1);
        }
        keys[i] = (s << 44U) | (t << 24U) | (static_cast<uint64_t>(sx & 255) << 16U) |
                  (static_cast<uint64_t>(sy & 255) << 8U) | static_cast<uint64_t>(sz & 255);
        indices[i] = static_cast<PermT>(i);
    }
}

template <class PermT> __global__ void iota_kernel(PermT* __restrict__ out, uint64_t count) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        out[i] = static_cast<PermT>(i);
    }
}

template <class T, class PermT>
__global__ void
gather_soa_kernel(const PermT* __restrict__ perm, uint64_t count,
                  const int64_t* __restrict__ in_source, const int64_t* __restrict__ in_target,
                  const int32_t* __restrict__ in_shifts, const T* __restrict__ in_vectors,
                  const T* __restrict__ in_distances, int64_t* __restrict__ out_source,
                  int64_t* __restrict__ out_target, int32_t* __restrict__ out_shifts,
                  T* __restrict__ out_vectors, T* __restrict__ out_distances) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint64_t src = static_cast<uint64_t>(perm[i]);
        out_source[i] = in_source[src];
        out_target[i] = in_target[src];
        if (out_shifts != nullptr) {
            out_shifts[3 * i] = in_shifts[3 * src];
            out_shifts[3 * i + 1] = in_shifts[3 * src + 1];
            out_shifts[3 * i + 2] = in_shifts[3 * src + 2];
        }
        if (out_vectors != nullptr) {
            out_vectors[3 * i] = in_vectors[3 * src];
            out_vectors[3 * i + 1] = in_vectors[3 * src + 1];
            out_vectors[3 * i + 2] = in_vectors[3 * src + 2];
        }
        if (out_distances != nullptr) {
            out_distances[i] = in_distances[src];
        }
    }
}

template <class T, class PermT>
bool sort_soa_on_device_impl(uint64_t count, Ordering ordering, int64_t max_atom_id,
                             bool known_small_shifts, DeviceBuffer<int64_t>& d_source,
                             DeviceBuffer<int64_t>& d_target, DeviceBuffer<int32_t>& d_shifts,
                             DeviceBuffer<T>& d_vectors, DeviceBuffer<T>& d_distances,
                             bool need_vectors, bool need_distances, DeviceStorage& storage,
                             cudaStream_t stream) {
    require_search(count <= static_cast<uint64_t>(INT64_MAX),
                   "CUDA device sort edge count exceeds CUB int64 range");
    const size_t n = static_cast<size_t>(count);
    const int64_t cub_count = static_cast<int64_t>(count);
    const bool has_shifts = d_shifts.data() != nullptr;
    const unsigned blocks =
        static_cast<unsigned>(std::min<uint64_t>((count + kBlock - 1) / kBlock, 1'048'576ULL));
    DeviceBuffer<PermT> d_perm_in(storage, n);
    DeviceBuffer<PermT> d_perm_out(storage, n);

    if (ordering == Ordering::source) {
        iota_kernel<PermT><<<blocks, kBlock, 0, stream>>>(d_perm_in.data(), count);
        check(cudaGetLastError(), "iota CUDA source sort indices");
        DeviceBuffer<int64_t> d_key_out(storage, n);
        const int end_bit =
            max_atom_id >= 0 ? std::min(64, std::max(1, static_cast<int>(std::bit_width(
                                                            static_cast<uint64_t>(max_atom_id)))))
                             : 64;
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_source.data(),
                                              d_key_out.data(), d_perm_in.data(), d_perm_out.data(),
                                              cub_count, 0, end_bit, stream),
              "size CUDA source radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_source.data(),
                                              d_key_out.data(), d_perm_in.data(), d_perm_out.data(),
                                              cub_count, 0, end_bit, stream),
              "run CUDA source radix sort");
    } else {
        bool used_fast64 = false;
        if (max_atom_id < (1LL << 20)) {
            DeviceBuffer<uint64_t> d_k_in(storage, n);
            DeviceBuffer<uint64_t> d_k_out(storage, n);
            const bool skip_ovf = known_small_shifts || !has_shifts;
            DeviceBuffer<int> d_ovf(storage, skip_ovf ? 0 : 1);
            int ovf = 0;
            if (!skip_ovf) {
                check(cudaMemsetAsync(d_ovf.data(), 0, sizeof(int), stream),
                      "clear CUDA lex overflow");
            }
            build_packed64_lex_keys_kernel<PermT><<<blocks, kBlock, 0, stream>>>(
                d_source.data(), d_target.data(), d_shifts.data(), count, d_k_in.data(),
                d_perm_in.data(), skip_ovf ? nullptr : d_ovf.data());
            check(cudaGetLastError(), "build CUDA packed 64-bit lex keys");
            if (!skip_ovf) {
                download(std::span<int>(&ovf, 1), d_ovf.data(), stream);
                finish(stream);
            }
            if (ovf == 0) {
                const int end_bit = std::min(
                    64, 44 + std::max(1, static_cast<int>(std::bit_width(static_cast<uint64_t>(
                                             std::max<int64_t>(max_atom_id, 1))))));
                size_t sort_bytes = 0;
                check(cub::DeviceRadixSort::SortPairs(
                          nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                          d_perm_out.data(), cub_count, 0, end_bit, stream),
                      "size CUDA 64-bit lex radix sort");
                DeviceBuffer<std::byte> ws(storage, sort_bytes);
                check(cub::DeviceRadixSort::SortPairs(
                          ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                          d_perm_out.data(), cub_count, 0, end_bit, stream),
                      "run CUDA 64-bit lex radix sort");
                used_fast64 = true;
            }
        }
        if (!used_fast64) {
            DeviceBuffer<LexKey> d_k_in(storage, n);
            DeviceBuffer<LexKey> d_k_out(storage, n);
            build_lex_keys_kernel<PermT>
                <<<blocks, kBlock, 0, stream>>>(d_source.data(), d_target.data(), d_shifts.data(),
                                                count, d_k_in.data(), d_perm_in.data());
            check(cudaGetLastError(), "build CUDA full lex keys");
            size_t sort_bytes = 0;
            check(cub::DeviceRadixSort::SortPairs(
                      nullptr, sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), cub_count, LexKeyDecomposer{}, stream),
                  "size CUDA full lex radix sort");
            DeviceBuffer<std::byte> ws(storage, sort_bytes);
            check(cub::DeviceRadixSort::SortPairs(
                      ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(), d_perm_in.data(),
                      d_perm_out.data(), cub_count, LexKeyDecomposer{}, stream),
                  "run CUDA full lex radix sort");
        }
    }

    DeviceBuffer<int64_t> s_out(storage, n);
    DeviceBuffer<int64_t> t_out(storage, n);
    DeviceBuffer<int32_t> sh_out(storage, has_shifts ? 3 * n : 0);
    DeviceBuffer<T> v_out(storage, need_vectors ? 3 * n : 0);
    DeviceBuffer<T> d_out(storage, need_distances ? n : 0);
    gather_soa_kernel<T, PermT><<<blocks, kBlock, 0, stream>>>(
        d_perm_out.data(), count, d_source.data(), d_target.data(), d_shifts.data(),
        need_vectors ? d_vectors.data() : nullptr, need_distances ? d_distances.data() : nullptr,
        s_out.data(), t_out.data(), sh_out.data(), need_vectors ? v_out.data() : nullptr,
        need_distances ? d_out.data() : nullptr);
    check(cudaGetLastError(), "gather CUDA sorted SoA edges");
    d_source.swap(s_out);
    d_target.swap(t_out);
    if (has_shifts) {
        d_shifts.swap(sh_out);
    }
    if (need_vectors) {
        d_vectors.swap(v_out);
    }
    if (need_distances) {
        d_distances.swap(d_out);
    }
    return true;
}

template <class T>
bool sort_soa_on_device(uint64_t count, Ordering ordering, int64_t max_atom_id,
                        bool known_small_shifts, DeviceBuffer<int64_t>& d_source,
                        DeviceBuffer<int64_t>& d_target, DeviceBuffer<int32_t>& d_shifts,
                        DeviceBuffer<T>& d_vectors, DeviceBuffer<T>& d_distances, bool need_vectors,
                        bool need_distances, DeviceStorage& storage, cudaStream_t stream) {
    if (ordering == Ordering::unspecified || count <= 1U) {
        return true;
    }
    if (count <= UINT32_MAX) {
        return sort_soa_on_device_impl<T, uint32_t>(
            count, ordering, max_atom_id, known_small_shifts, d_source, d_target, d_shifts,
            d_vectors, d_distances, need_vectors, need_distances, storage, stream);
    }
    return sort_soa_on_device_impl<T, uint64_t>(
        count, ordering, max_atom_id, known_small_shifts, d_source, d_target, d_shifts, d_vectors,
        d_distances, need_vectors, need_distances, storage, stream);
}

__global__ void fill_i64_kernel(int64_t* __restrict__ dst, int64_t n, int64_t val) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        dst[i] = val;
    }
}

struct MultiLexKey {
    int64_t structure;
    int64_t source;
    int64_t target;
    int32_t sx;
    int32_t sy;
    int32_t sz;
};

struct MultiLexKeyDecomposer {
    __host__ __device__ auto operator()(MultiLexKey& k) const {
        return cuda::std::tie(k.structure, k.source, k.target, k.sx, k.sy, k.sz);
    }
};

struct MultiSrcKey {
    int64_t structure;
    int64_t source;
};

struct MultiSrcKeyDecomposer {
    __host__ __device__ auto operator()(MultiSrcKey& k) const {
        return cuda::std::tie(k.structure, k.source);
    }
};

template <class PermT>
__global__ void
build_multi_lex_keys_kernel(const int64_t* __restrict__ structure,
                            const int64_t* __restrict__ source, const int64_t* __restrict__ target,
                            const int32_t* __restrict__ shifts, uint64_t count,
                            MultiLexKey* __restrict__ keys, PermT* __restrict__ perm) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        keys[i] = MultiLexKey{structure[i],      source[i],         target[i],
                              shifts[3 * i + 0], shifts[3 * i + 1], shifts[3 * i + 2]};
        perm[i] = static_cast<PermT>(i);
    }
}

template <class PermT>
__global__ void build_multi_src_keys_kernel(const int64_t* __restrict__ structure,
                                            const int64_t* __restrict__ source, uint64_t count,
                                            MultiSrcKey* __restrict__ keys,
                                            PermT* __restrict__ perm) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        keys[i] = MultiSrcKey{structure[i], source[i]};
        perm[i] = static_cast<PermT>(i);
    }
}

template <class T, class PermT>
__global__ void gather_device_list_kernel(
    const PermT* __restrict__ perm, uint64_t count, const int64_t* __restrict__ in_structure,
    const int64_t* __restrict__ in_source, const int64_t* __restrict__ in_target,
    const int32_t* __restrict__ in_shifts, const T* __restrict__ in_vectors,
    const T* __restrict__ in_distances, int64_t* __restrict__ out_structure,
    int64_t* __restrict__ out_source, int64_t* __restrict__ out_target,
    int32_t* __restrict__ out_shifts, T* __restrict__ out_vectors, T* __restrict__ out_distances) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint64_t src = static_cast<uint64_t>(perm[i]);
        out_structure[i] = in_structure[src];
        out_source[i] = in_source[src];
        out_target[i] = in_target[src];
        out_shifts[3 * i + 0] = in_shifts[3 * src + 0];
        out_shifts[3 * i + 1] = in_shifts[3 * src + 1];
        out_shifts[3 * i + 2] = in_shifts[3 * src + 2];
        if (out_vectors != nullptr) {
            out_vectors[3 * i + 0] = in_vectors[3 * src + 0];
            out_vectors[3 * i + 1] = in_vectors[3 * src + 1];
            out_vectors[3 * i + 2] = in_vectors[3 * src + 2];
        }
        if (out_distances != nullptr) {
            out_distances[i] = in_distances[src];
        }
    }
}

template <Coordinate T, class PermT>
void sort_device_neighbor_list_impl(DeviceNeighborList<T>& result, Ordering ordering, int device,
                                    cudaStream_t stream) {
    const uint64_t n = static_cast<uint64_t>(result.edge_count);
    require_search(n <= static_cast<uint64_t>(INT64_MAX),
                   "CUDA device sort edge count exceeds CUB int64 range");
    const int64_t cub_count = static_cast<int64_t>(n);
    const unsigned blocks =
        static_cast<unsigned>(std::min<uint64_t>((n + kBlock - 1) / kBlock, 1'048'576ULL));
    const bool async_pool = device_supports_async_pool(device);
    DeviceStorage storage{0, result.diagnostics.device_storage_bytes, stream, async_pool};
    DeviceBuffer<PermT> d_perm_in(storage, static_cast<size_t>(n));
    DeviceBuffer<PermT> d_perm_out(storage, static_cast<size_t>(n));
    if (ordering == Ordering::source) {
        DeviceBuffer<MultiSrcKey> d_k_in(storage, static_cast<size_t>(n));
        DeviceBuffer<MultiSrcKey> d_k_out(storage, static_cast<size_t>(n));
        build_multi_src_keys_kernel<PermT><<<blocks, kBlock, 0, stream>>>(
            result.structure.data(), result.source.data(), n, d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "build CUDA device source sort keys");
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), cub_count,
                                              MultiSrcKeyDecomposer{}, stream),
              "size CUDA device source radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), cub_count,
                                              MultiSrcKeyDecomposer{}, stream),
              "run CUDA device source radix sort");
    } else {
        DeviceBuffer<MultiLexKey> d_k_in(storage, static_cast<size_t>(n));
        DeviceBuffer<MultiLexKey> d_k_out(storage, static_cast<size_t>(n));
        build_multi_lex_keys_kernel<PermT><<<blocks, kBlock, 0, stream>>>(
            result.structure.data(), result.source.data(), result.target.data(),
            result.shifts.data(), n, d_k_in.data(), d_perm_in.data());
        check(cudaGetLastError(), "build CUDA device lex sort keys");
        size_t sort_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), cub_count,
                                              MultiLexKeyDecomposer{}, stream),
              "size CUDA device lex radix sort");
        DeviceBuffer<std::byte> ws(storage, sort_bytes);
        check(cub::DeviceRadixSort::SortPairs(ws.data(), sort_bytes, d_k_in.data(), d_k_out.data(),
                                              d_perm_in.data(), d_perm_out.data(), cub_count,
                                              MultiLexKeyDecomposer{}, stream),
              "run CUDA device lex radix sort");
    }

    auto alloc_exact = [&]<class U>(size_t elems) {
        if (elems == 0) {
            return DeviceArray<U>(nullptr, 0, 0, device, stream, false);
        }
        bool ap = false;
        void* raw = allocate_device_bytes(elems * sizeof(U), device, stream, ap);
        return DeviceArray<U>(static_cast<U*>(raw), elems, elems, device, stream, ap);
    };
    const bool has_vec = !result.vectors.empty();
    const bool has_dist = !result.distances.empty();
    auto out_structure = alloc_exact.template operator()<int64_t>(static_cast<size_t>(n));
    auto out_source = alloc_exact.template operator()<int64_t>(static_cast<size_t>(n));
    auto out_target = alloc_exact.template operator()<int64_t>(static_cast<size_t>(n));
    auto out_shifts = alloc_exact.template operator()<int32_t>(3 * static_cast<size_t>(n));
    auto out_vectors = alloc_exact.template operator()<T>(has_vec ? 3 * static_cast<size_t>(n) : 0);
    auto out_distances = alloc_exact.template operator()<T>(has_dist ? static_cast<size_t>(n) : 0);
    gather_device_list_kernel<T, PermT><<<blocks, kBlock, 0, stream>>>(
        d_perm_out.data(), n, result.structure.data(), result.source.data(), result.target.data(),
        result.shifts.data(), has_vec ? result.vectors.data() : nullptr,
        has_dist ? result.distances.data() : nullptr, out_structure.data(), out_source.data(),
        out_target.data(), out_shifts.data(), has_vec ? out_vectors.data() : nullptr,
        has_dist ? out_distances.data() : nullptr);
    check(cudaGetLastError(), "gather CUDA sorted device neighbor list");
    result.structure = std::move(out_structure);
    result.source = std::move(out_source);
    result.target = std::move(out_target);
    result.shifts = std::move(out_shifts);
    if (has_vec) {
        result.vectors = std::move(out_vectors);
    }
    if (has_dist) {
        result.distances = std::move(out_distances);
    }
}

template <Coordinate T>
void sort_device_neighbor_list(DeviceNeighborList<T>& result, Ordering ordering, int device,
                               cudaStream_t stream) {
    if (ordering == Ordering::unspecified || result.edge_count <= 1U) {
        return;
    }
    if (result.edge_count <= UINT32_MAX) {
        sort_device_neighbor_list_impl<T, uint32_t>(result, ordering, device, stream);
    } else {
        sort_device_neighbor_list_impl<T, uint64_t>(result, ordering, device, stream);
    }
}

__global__ void pack_edges_aos_multi_kernel(const int64_t* __restrict__ structure,
                                            const int64_t* __restrict__ source,
                                            const int64_t* __restrict__ target,
                                            const int32_t* __restrict__ shifts, uint64_t count,
                                            Edge* __restrict__ out_edges) {
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        if (shifts != nullptr) {
            out_edges[i] = Edge{structure[i],
                                source[i],
                                target[i],
                                {shifts[3 * i], shifts[3 * i + 1], shifts[3 * i + 2]}};
        } else {
            out_edges[i] = Edge{structure[i], source[i], target[i], {0, 0, 0}};
        }
    }
}

template <class T>
__global__ void pack_edges_aos_kernel(int64_t structure, const int64_t* __restrict__ source,
                                      const int64_t* __restrict__ target,
                                      const int32_t* __restrict__ shifts, int64_t count,
                                      Edge* __restrict__ out_edges) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if (shifts != nullptr) {
            out_edges[i] = Edge{structure,
                                source[i],
                                target[i],
                                {shifts[3 * i], shifts[3 * i + 1], shifts[3 * i + 2]}};
        } else {
            out_edges[i] = Edge{structure, source[i], target[i], {0, 0, 0}};
        }
    }
}

class LocalCopyTeam {
public:
    explicit LocalCopyTeam(int num_threads) : n_(std::max(1, num_threads)) {
        if (n_ <= 1) {
            return;
        }
        workers_.reserve(static_cast<size_t>(n_ - 1));
        try {
            for (int t = 1; t < n_; ++t) {
                workers_.emplace_back([this, t] { worker_loop(t); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    LocalCopyTeam(const LocalCopyTeam&) = delete;
    ~LocalCopyTeam() { shutdown(); }

    void copy(void* dst, const void* src, size_t bytes) {
        if (n_ <= 1 || bytes < 2ULL * 1024ULL * 1024ULL) {
            std::memcpy(dst, src, bytes);
            return;
        }
        dispatch(0, static_cast<std::byte*>(dst), static_cast<const std::byte*>(src), bytes,
                 nullptr, 0);
    }

    void zero_two(void* p1, size_t b1, void* p2, size_t b2) {
        if (n_ <= 1 || b1 + b2 < 8ULL * 1024ULL * 1024ULL) {
            if (b1 > 0) {
                std::memset(p1, 0, b1);
            }
            if (b2 > 0) {
                std::memset(p2, 0, b2);
            }
            return;
        }
        dispatch(1, static_cast<std::byte*>(p1), nullptr, b1, static_cast<std::byte*>(p2), b2);
    }

private:
    void shutdown() noexcept {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            workers_.clear();
        }
    }

    void dispatch(int mode, std::byte* d1, const std::byte* s1, size_t b1, std::byte* d2,
                  size_t b2) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            mode_ = mode;
            dst_ = d1;
            src_ = s1;
            bytes_ = b1;
            dst2_ = d2;
            bytes2_ = b2;
            remaining_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        run_slice(0);
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [&] { return remaining_ == 0; });
    }

    void run_slice(int tid) {
        if (mode_ == 0) {
            const size_t chunk = (bytes_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes_) {
                std::memcpy(dst_ + off, src_ + off, std::min(chunk, bytes_ - off));
            }
            return;
        }
        if (bytes_ > 0) {
            const size_t chunk = (bytes_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes_) {
                std::memset(dst_ + off, 0, std::min(chunk, bytes_ - off));
            }
        }
        if (bytes2_ > 0) {
            const size_t chunk = (bytes2_ + static_cast<size_t>(n_) - 1U) / static_cast<size_t>(n_);
            const size_t off = static_cast<size_t>(tid) * chunk;
            if (off < bytes2_) {
                std::memset(dst2_ + off, 0, std::min(chunk, bytes2_ - off));
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return gen_ != seen; });
                if (stop_) {
                    return;
                }
                seen = gen_;
            }
            run_slice(tid);
            std::lock_guard<std::mutex> lock(mu_);
            if (--remaining_ == 0) {
                done_cv_.notify_one();
            }
        }
    }

    int n_ = 1;
    int mode_ = 0;
    std::byte* dst_ = nullptr;
    const std::byte* src_ = nullptr;
    size_t bytes_ = 0;
    std::byte* dst2_ = nullptr;
    size_t bytes2_ = 0;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::jthread> workers_;
};

inline void upload_fast_bytes(void* dev_dst, const void* host_src, bool src_pinned, size_t bytes,
                              cudaStream_t stream, LocalCopyTeam* team = nullptr) {
    if (bytes == 0) {
        return;
    }
    if (src_pinned || bytes < 16ULL * 1024ULL * 1024ULL) {
        check(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream),
              "upload CUDA input buffer");
        return;
    }
    auto staging = PinnedHostPool::instance().acquire_staging();
    if (staging.buf[0] == nullptr) {
        check(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream),
              "upload CUDA input buffer");
        return;
    }
    struct StagingGuard {
        PinnedHostPool::StagingPair pair;
        cudaStream_t stream;
        int uncaught = std::uncaught_exceptions();
        ~StagingGuard() {
            if (std::uncaught_exceptions() > uncaught) {
                cudaStreamSynchronize(stream);
                cudaGetLastError();
            }
            PinnedHostPool::instance().release_staging(pair);
        }
    } sg{staging, stream};

    cudaEvent_t ev[2]{};
    check(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "create H2D event 0");
    check(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "create H2D event 1");
    struct EventGuard {
        cudaEvent_t e[2];
        ~EventGuard() {
            cudaEventDestroy(e[0]);
            cudaEventDestroy(e[1]);
        }
    } eg{{ev[0], ev[1]}};

    auto* dst = static_cast<std::byte*>(dev_dst);
    const auto* src = static_cast<const std::byte*>(host_src);
    constexpr size_t kChunk = PinnedHostPool::StagingPair::kChunkBytes;
    bool in_flight[2] = {false, false};
    int cur = 0;
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t len = std::min(kChunk, bytes - off);
        if (in_flight[cur]) {
            check(cudaEventSynchronize(ev[cur]), "sync CUDA H2D chunk event");
            in_flight[cur] = false;
        }
        if (team != nullptr) {
            team->copy(staging.buf[cur], src + off, len);
        } else {
            std::memcpy(staging.buf[cur], src + off, len);
        }
        check(cudaMemcpyAsync(dst + off, staging.buf[cur], len, cudaMemcpyHostToDevice, stream),
              "pipeline CUDA pinned H2D chunk");
        check(cudaEventRecord(ev[cur], stream), "record CUDA H2D chunk event");
        in_flight[cur] = true;
        cur = 1 - cur;
    }
    for (int i = 0; i < 2; ++i) {
        if (in_flight[i]) {
            check(cudaEventSynchronize(ev[i]), "sync final CUDA H2D chunk event");
        }
    }
}

inline void download_fast_bytes(void* dst, bool dst_pinned, const void* dev_src, size_t bytes,
                                cudaStream_t stream, LocalCopyTeam* team = nullptr) {
    if (bytes == 0) {
        return;
    }
    if (dst_pinned || bytes < 16ULL * 1024ULL * 1024ULL) {
        check(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream),
              "download CUDA output buffer");
        return;
    }
    auto staging = PinnedHostPool::instance().acquire_staging();
    if (staging.buf[0] == nullptr) {
        check(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream),
              "download CUDA output buffer");
        return;
    }
    struct StagingGuard {
        PinnedHostPool::StagingPair pair;
        cudaStream_t stream;
        int uncaught = std::uncaught_exceptions();
        ~StagingGuard() {
            if (std::uncaught_exceptions() > uncaught) {
                cudaStreamSynchronize(stream);
                cudaGetLastError();
            }
            PinnedHostPool::instance().release_staging(pair);
        }
    } sg{staging, stream};

    cudaEvent_t ev[2]{};
    check(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming), "create D2H event 0");
    check(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming), "create D2H event 1");
    struct EventGuard {
        cudaEvent_t e[2];
        ~EventGuard() {
            cudaEventDestroy(e[0]);
            cudaEventDestroy(e[1]);
        }
    } eg{{ev[0], ev[1]}};

    auto* out = static_cast<std::byte*>(dst);
    const auto* src = static_cast<const std::byte*>(dev_src);
    constexpr size_t kChunk = PinnedHostPool::StagingPair::kChunkBytes;
    int cur = 0;
    size_t prev_off = 0;
    size_t prev_len = 0;
    auto do_copy = [&](void* d, const void* s, size_t len) {
        if (team != nullptr) {
            team->copy(d, s, len);
        } else {
            std::memcpy(d, s, len);
        }
    };
    for (size_t off = 0; off < bytes; off += kChunk) {
        const size_t len = std::min(kChunk, bytes - off);
        check(cudaMemcpyAsync(staging.buf[cur], src + off, len, cudaMemcpyDeviceToHost, stream),
              "pipeline CUDA pinned D2H chunk");
        check(cudaEventRecord(ev[cur], stream), "record CUDA D2H chunk event");
        if (prev_len > 0) {
            check(cudaEventSynchronize(ev[1 - cur]), "sync CUDA D2H chunk event");
            do_copy(out + prev_off, staging.buf[1 - cur], prev_len);
        }
        prev_off = off;
        prev_len = len;
        cur = 1 - cur;
    }
    if (prev_len > 0) {
        check(cudaEventSynchronize(ev[1 - cur]), "sync final CUDA D2H chunk event");
        do_copy(out + prev_off, staging.buf[1 - cur], prev_len);
    }
}

template <class U> void ensure_host_buffer_capacity(HostBuffer<U>& buf, size_t needed_elements) {
    if (needed_elements <= buf.capacity_elements()) {
        return;
    }
    const size_t needed_bytes = needed_elements * sizeof(U);
    auto slab = PinnedHostPool::instance().acquire(needed_bytes);
    HostBuffer<U> fresh(static_cast<U*>(slab.ptr), buf.size(), slab.bytes, slab.pinned);
    if (buf.size() > 0) {
        std::memcpy(fresh.data(), buf.data(), buf.size() * sizeof(U));
    }
    buf = std::move(fresh);
}

template <Coordinate T> struct AosSink {
    static constexpr bool kIsDeviceSink = false;
    NeighborList<T>& result;
    int64_t structure;

    uint64_t current_edges() const { return result.edges.size(); }
    Diagnostics& diagnostics() { return result.diagnostics; }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        if (total_edges > result.edges.capacity()) {
            result.edges.reserve(static_cast<size_t>(total_edges));
            if (need_vectors) {
                result.vectors.reserve(static_cast<size_t>(total_edges));
            }
            if (need_distances) {
                result.distances.reserve(static_cast<size_t>(total_edges));
            }
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances,
                 DeviceStorage& storage, cudaStream_t stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.edges.size();
        const size_t n = static_cast<size_t>(count);
        DeviceBuffer<Edge> d_edges(storage, n);
        const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
        pack_edges_aos_kernel<T><<<blocks, kBlock, 0, stream>>>(structure, d_source, d_target,
                                                                d_shifts, count, d_edges.data());
        check(cudaGetLastError(), "pack CUDA AoS edges");
        result.edges.resize(old_n + n);
        LocalCopyTeam team(n * sizeof(Edge) >= 32ULL * 1024ULL * 1024ULL ? 4 : 1);
        const StreamOnError guard(stream);
        download_fast_bytes(result.edges.data() + old_n, false, d_edges.data(), n * sizeof(Edge),
                            stream, &team);
        if (d_vectors != nullptr) {
            result.vectors.resize(old_n + n);
            download_fast_bytes(result.vectors.data() + old_n, false, d_vectors, 3 * n * sizeof(T),
                                stream, &team);
        }
        if (d_distances != nullptr) {
            result.distances.resize(old_n + n);
            download_fast_bytes(result.distances.data() + old_n, false, d_distances, n * sizeof(T),
                                stream, &team);
        }
        finish(stream);
    }
};

template <Coordinate T> struct SoaSink {
    static constexpr bool kIsDeviceSink = false;
    SoaNeighborList<T>& result;
    int64_t structure;

    uint64_t current_edges() const { return result.source.size(); }
    Diagnostics& diagnostics() { return result.diagnostics; }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        const auto cap = static_cast<size_t>(total_edges);
        ensure_host_buffer_capacity(result.structure, cap);
        ensure_host_buffer_capacity(result.source, cap);
        ensure_host_buffer_capacity(result.target, cap);
        ensure_host_buffer_capacity(result.shifts, 3 * cap);
        if (need_vectors) {
            ensure_host_buffer_capacity(result.vectors, 3 * cap);
        }
        if (need_distances) {
            ensure_host_buffer_capacity(result.distances, cap);
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances, DeviceStorage&,
                 cudaStream_t stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.source.size();
        const size_t n = static_cast<size_t>(count);
        const size_t total = old_n + n;
        ensure_host_buffer_capacity(result.source, total);
        ensure_host_buffer_capacity(result.target, total);
        ensure_host_buffer_capacity(result.shifts, 3 * total);
        ensure_host_buffer_capacity(result.structure, total);
        if (d_vectors != nullptr) {
            ensure_host_buffer_capacity(result.vectors, 3 * total);
        }
        if (d_distances != nullptr) {
            ensure_host_buffer_capacity(result.distances, total);
        }

        const bool any_large_pageable =
            (!result.source.is_pinned() && n * sizeof(int64_t) >= 16ULL * 1024ULL * 1024ULL) ||
            (!result.shifts.is_pinned() && 3 * n * sizeof(int32_t) >= 16ULL * 1024ULL * 1024ULL) ||
            (d_vectors != nullptr && !result.vectors.is_pinned() &&
             3 * n * sizeof(T) >= 16ULL * 1024ULL * 1024ULL);
        LocalCopyTeam team(any_large_pageable ? 4 : 1);

        const StreamOnError guard(stream);
        download_fast_bytes(result.source.data() + old_n, result.source.is_pinned(), d_source,
                            n * sizeof(int64_t), stream, &team);
        download_fast_bytes(result.target.data() + old_n, result.target.is_pinned(), d_target,
                            n * sizeof(int64_t), stream, &team);
        if (d_shifts != nullptr) {
            download_fast_bytes(result.shifts.data() + 3 * old_n, result.shifts.is_pinned(),
                                d_shifts, 3 * n * sizeof(int32_t), stream, &team);
        }
        if (d_vectors != nullptr) {
            download_fast_bytes(result.vectors.data() + 3 * old_n, result.vectors.is_pinned(),
                                d_vectors, 3 * n * sizeof(T), stream, &team);
            result.vectors.set_size(3 * total);
        }
        if (d_distances != nullptr) {
            download_fast_bytes(result.distances.data() + old_n, result.distances.is_pinned(),
                                d_distances, n * sizeof(T), stream, &team);
            result.distances.set_size(total);
        }
        // Zero all-zero shifts and structure IDs concurrently with async D2H.
        // Keep per-thread memset chunks above glibc's non-temporal threshold
        // (~24 MiB) so warm pinned slabs avoid read-for-ownership traffic.
        void* z1 =
            d_shifts == nullptr ? static_cast<void*>(result.shifts.data() + 3 * old_n) : nullptr;
        const size_t b1 = d_shifts == nullptr ? 3 * n * sizeof(int32_t) : 0U;
        void* z2 = structure == 0 ? static_cast<void*>(result.structure.data() + old_n) : nullptr;
        const size_t b2 = structure == 0 ? n * sizeof(int64_t) : 0U;
        if (b1 > 0 || b2 > 0) {
            if (any_large_pageable) {
                team.zero_two(z1, b1, z2, b2);
            } else if (b1 >= 48ULL * 1024ULL * 1024ULL && b2 >= 32ULL * 1024ULL * 1024ULL) {
                std::jthread zero_worker([z2, b2] { std::memset(z2, 0, b2); });
                std::memset(z1, 0, b1);
            } else {
                if (b1 > 0) {
                    std::memset(z1, 0, b1);
                }
                if (b2 > 0) {
                    std::memset(z2, 0, b2);
                }
            }
        }
        if (structure != 0) {
            std::fill_n(result.structure.data() + old_n, n, structure);
        }
        result.structure.set_size(total);
        result.source.set_size(total);
        result.target.set_size(total);
        result.shifts.set_size(3 * total);
        finish(stream);
    }
};

template <class U>
void ensure_device_array_capacity(DeviceArray<U>& buf, size_t needed_elements, int device,
                                  cudaStream_t stream) {
    if (needed_elements <= buf.capacity()) {
        return;
    }
    const size_t new_cap = buf.capacity() == 0
                               ? needed_elements
                               : std::max(needed_elements, buf.capacity() + buf.capacity() / 2U);
    require_search(new_cap <= std::numeric_limits<size_t>::max() / sizeof(U),
                   "CUDA device result allocation exceeds checked range");
    bool async_pool = false;
    void* raw = allocate_device_bytes(new_cap * sizeof(U), device, stream, async_pool);
    DeviceArray<U> fresh(static_cast<U*>(raw), buf.size(), new_cap, device, stream, async_pool);
    if (buf.size() > 0) {
        check(cudaMemcpyAsync(fresh.data(), buf.data(), buf.size_bytes(), cudaMemcpyDeviceToDevice,
                              stream),
              "grow CUDA device result array");
    }
    buf = std::move(fresh);
}

template <Coordinate T> struct DeviceSink {
    static constexpr bool kIsDeviceSink = true;
    DeviceNeighborList<T>& result;
    int64_t structure;
    int device;
    cudaStream_t stream;

    uint64_t current_edges() const { return result.edge_count; }
    Diagnostics& diagnostics() { return result.diagnostics; }

    uint64_t resident_bytes() const {
        return result.structure.capacity_bytes() + result.source.capacity_bytes() +
               result.target.capacity_bytes() + result.shifts.capacity_bytes() +
               result.vectors.capacity_bytes() + result.distances.capacity_bytes();
    }

    void reserve_hint(uint64_t total_edges, bool need_vectors, bool need_distances) {
        const auto cap = static_cast<size_t>(total_edges);
        ensure_device_array_capacity(result.structure, cap, device, stream);
        ensure_device_array_capacity(result.source, cap, device, stream);
        ensure_device_array_capacity(result.target, cap, device, stream);
        ensure_device_array_capacity(result.shifts, 3 * cap, device, stream);
        if (need_vectors) {
            ensure_device_array_capacity(result.vectors, 3 * cap, device, stream);
        }
        if (need_distances) {
            ensure_device_array_capacity(result.distances, cap, device, stream);
        }
    }

    void receive(int64_t count, const int64_t* d_source, const int64_t* d_target,
                 const int32_t* d_shifts, const T* d_vectors, const T* d_distances,
                 DeviceStorage& storage, cudaStream_t active_stream) {
        if (count == 0) {
            return;
        }
        const size_t old_n = result.edge_count;
        const size_t n = static_cast<size_t>(count);
        const size_t total = old_n + n;
        ensure_device_array_capacity(result.structure, total, device, active_stream);
        ensure_device_array_capacity(result.source, total, device, active_stream);
        ensure_device_array_capacity(result.target, total, device, active_stream);
        ensure_device_array_capacity(result.shifts, 3 * total, device, active_stream);
        if (d_vectors != nullptr) {
            ensure_device_array_capacity(result.vectors, 3 * total, device, active_stream);
        }
        if (d_distances != nullptr) {
            ensure_device_array_capacity(result.distances, total, device, active_stream);
        }

        storage.peak = std::max(storage.peak, storage.active + resident_bytes());

        if (structure == 0) {
            check(cudaMemsetAsync(result.structure.data() + old_n, 0, n * sizeof(int64_t),
                                  active_stream),
                  "zero CUDA device structure IDs");
        } else {
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            fill_i64_kernel<<<blocks, kBlock, 0, active_stream>>>(result.structure.data() + old_n,
                                                                  count, structure);
            check(cudaGetLastError(), "fill CUDA device structure IDs");
        }
        check(cudaMemcpyAsync(result.source.data() + old_n, d_source, n * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, active_stream),
              "copy CUDA device source IDs");
        check(cudaMemcpyAsync(result.target.data() + old_n, d_target, n * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, active_stream),
              "copy CUDA device target IDs");
        if (d_shifts != nullptr) {
            check(cudaMemcpyAsync(result.shifts.data() + 3 * old_n, d_shifts,
                                  3 * n * sizeof(int32_t), cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device shifts");
        } else {
            check(cudaMemsetAsync(result.shifts.data() + 3 * old_n, 0, 3 * n * sizeof(int32_t),
                                  active_stream),
                  "zero CUDA device shifts");
        }
        if (d_vectors != nullptr) {
            check(cudaMemcpyAsync(result.vectors.data() + 3 * old_n, d_vectors, 3 * n * sizeof(T),
                                  cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device vectors");
            result.vectors.set_size(3 * total);
        }
        if (d_distances != nullptr) {
            check(cudaMemcpyAsync(result.distances.data() + old_n, d_distances, n * sizeof(T),
                                  cudaMemcpyDeviceToDevice, active_stream),
                  "copy CUDA device distances");
            result.distances.set_size(total);
        }
        result.structure.set_size(total);
        result.source.set_size(total);
        result.target.set_size(total);
        result.shifts.set_size(3 * total);
        result.edge_count = total;
    }

    // Zero-copy adoption of single-batch output buffers directly into
    // DeviceNeighborList, avoiding redundant D2D memcpys when buffer capacity
    // is reasonably sized relative to edge_count.
    bool try_adopt(int64_t count, DeviceBuffer<int64_t>& d_source, DeviceBuffer<int64_t>& d_target,
                   DeviceBuffer<int32_t>& d_shifts, bool has_shifts, DeviceBuffer<T>& d_vectors,
                   DeviceBuffer<T>& d_distances, bool need_vectors, bool need_distances,
                   DeviceStorage& storage, cudaStream_t active_stream) {
        if (result.edge_count != 0 || count <= 0) {
            return false;
        }
        const size_t n = static_cast<size_t>(count);
        const size_t cap = d_source.capacity_elements();
        if (cap < n || (cap > 4U * std::max<size_t>(n, 65536U) && cap > (1U << 20))) {
            return false;
        }
        if (has_shifts && d_shifts.capacity_elements() < 3 * n) {
            return false;
        }
        if (need_vectors && d_vectors.capacity_elements() < 3 * n) {
            return false;
        }
        if (need_distances && d_distances.capacity_elements() < n) {
            return false;
        }
        result.source = d_source.release_to_device_array(n, device);
        result.target = d_target.release_to_device_array(n, device);
        if (has_shifts) {
            result.shifts = d_shifts.release_to_device_array(3 * n, device);
        } else {
            ensure_device_array_capacity(result.shifts, 3 * n, device, active_stream);
            check(cudaMemsetAsync(result.shifts.data(), 0, 3 * n * sizeof(int32_t), active_stream),
                  "zero CUDA device shifts");
            result.shifts.set_size(3 * n);
        }
        if (need_vectors) {
            result.vectors = d_vectors.release_to_device_array(3 * n, device);
        }
        if (need_distances) {
            result.distances = d_distances.release_to_device_array(n, device);
        }
        ensure_device_array_capacity(result.structure, n, device, active_stream);
        if (structure == 0) {
            check(cudaMemsetAsync(result.structure.data(), 0, n * sizeof(int64_t), active_stream),
                  "zero CUDA device structure IDs");
        } else {
            const unsigned blocks = static_cast<unsigned>((n + kBlock - 1) / kBlock);
            fill_i64_kernel<<<blocks, kBlock, 0, active_stream>>>(result.structure.data(), count,
                                                                  structure);
            check(cudaGetLastError(), "fill CUDA device structure IDs");
        }
        result.structure.set_size(n);
        result.edge_count = n;
        storage.peak = std::max(storage.peak, storage.active + resident_bytes());
        return true;
    }
};

} // namespace gpu_native
