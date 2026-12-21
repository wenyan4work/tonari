#pragma once

#include <tonari/mpi.hpp>

#if defined(OPEN_MPI) && defined(__has_include)
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tonari::mpi::detail {

using Count = std::int64_t;

inline void check(int code, const char* operation) {
    if (code == MPI_SUCCESS)
        return;
    char buffer[MPI_MAX_ERROR_STRING]{};
    int length = 0;
    MPI_Error_string(code, buffer, &length);
    throw MpiError(std::string(operation) + ": " + std::string(buffer, length));
}

inline void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw SearchError(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void require_cuda_aware_mpi() {
#ifdef MPIX_CUDA_AWARE_SUPPORT
#if MPIX_CUDA_AWARE_SUPPORT
    if (MPIX_Query_cuda_support() != 1)
        throw MpiError("GPU-resident MPI requires a CUDA-aware MPI runtime "
                       "(MPIX_Query_cuda_support() == 0)");
#else
    throw MpiError("GPU-resident MPI requires a CUDA-aware MPI build "
                   "(MPIX_CUDA_AWARE_SUPPORT == 0)");
#endif
#elif defined(MPIX_GPU_SUPPORT_CUDA)
    int flag = 0;
    if (MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &flag) != MPI_SUCCESS || flag != 1)
        throw MpiError("GPU-resident MPI requires a CUDA-aware MPI runtime "
                       "(MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA) != 1)");
#elif defined(OPEN_MPI)
    throw MpiError("GPU-resident MPI requires a CUDA-aware OpenMPI build "
                   "(MPIX_CUDA_AWARE_SUPPORT is not defined)");
#elif !defined(TONARI_ASSUME_CUDA_AWARE_MPI)
    const char* assume = std::getenv("TONARI_ASSUME_CUDA_AWARE_MPI");
    if (assume == nullptr || std::string_view(assume) != "1")
        throw MpiError("GPU-resident MPI could not verify CUDA-aware MPI support on this MPI "
                       "implementation; set TONARI_ASSUME_CUDA_AWARE_MPI=1 to override");
#endif
}

class DeviceScope {
    int previous_{};
    bool restore_ = false;

public:
    explicit DeviceScope(int device) {
        if (device < 0)
            throw InputError("CUDA execution requires a nonnegative device index");
        cuda_check(cudaGetDevice(&previous_), "cudaGetDevice");
        if (previous_ != device) {
            cuda_check(cudaSetDevice(device), "cudaSetDevice");
            restore_ = true;
        }
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    ~DeviceScope() {
        if (restore_)
            cudaSetDevice(previous_);
    }
};

inline void validate_cuda_stream(int device, cudaStream_t stream) {
    const DeviceScope scope(device);
    int stream_device = -1;
    cuda_check(cudaStreamGetDevice(stream, &stream_device), "cudaStreamGetDevice");
    if (stream_device != device)
        throw InputError("CUDA stream must belong to the execution device");
}

inline void validate_device_pointer(const void* ptr, std::size_t size, int device) {
    if (size == 0)
        return;
    if (ptr == nullptr)
        throw InputError("device span is null with nonzero length");
    const DeviceScope scope(device);
    cudaPointerAttributes attr{};
    const cudaError_t status = cudaPointerGetAttributes(&attr, ptr);
    if (status == cudaErrorInvalidValue) {
        cudaGetLastError();
        throw InputError("expected CUDA device memory pointer");
    }
    cuda_check(status, "cudaPointerGetAttributes");
    if (attr.type != cudaMemoryTypeDevice || attr.device != device)
        throw InputError("expected CUDA device memory pointer on the execution device");
}

template <class T>
DeviceArray<T> allocate_device_array(std::size_t n, int device, cudaStream_t stream) {
    if (n == 0)
        return DeviceArray<T>(nullptr, 0, 0, device, stream, false);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw SearchError("CUDA device buffer byte size exceeds addressable size");
    bool async_pool = false;
    void* raw =
        tonari::cuda_detail::allocate_device_bytes(n * sizeof(T), device, stream, async_pool);
    return DeviceArray<T>(static_cast<T*>(raw), n, n, device, stream, async_pool);
}

inline Count count(std::size_t n) {
    if (!std::in_range<Count>(n))
        throw SearchError("MPI count exceeds int64 range");
    return static_cast<Count>(n);
}

inline Count sum(Count a, Count b) {
    if (b < 0 || a > std::numeric_limits<Count>::max() - b)
        throw SearchError("MPI count or displacement exceeds int64 range");
    return a + b;
}

inline Count bytes(Count n, Count width) {
    if (n < 0 || (width && n > std::numeric_limits<Count>::max() / width))
        throw SearchError("MPI payload byte count exceeds int64 range");
    return n * width;
}

template <class T> void resize(std::vector<T>& buffer, Count size) {
    if (!std::in_range<std::size_t>(size) || static_cast<std::size_t>(size) > buffer.max_size())
        throw SearchError("MPI buffer exceeds addressable size");
    buffer.resize(static_cast<std::size_t>(size));
}

class Runtime {
    MPI_Comm comm_ = MPI_COMM_NULL;

public:
    int rank{}, size{};

    explicit Runtime(MPI_Comm comm) {
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (!initialized || finalized || comm == MPI_COMM_NULL)
            throw InputError("an active MPI intracommunicator is required");
        int inter = 0;
        check(MPI_Comm_test_inter(comm, &inter), "MPI_Comm_test_inter");
        if (inter)
            throw InputError("an MPI intracommunicator is required");
        check(MPI_Comm_dup(comm, &comm_), "MPI_Comm_dup");
        try {
            check(MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
            check(MPI_Comm_rank(comm_, &rank), "MPI_Comm_rank");
            check(MPI_Comm_size(comm_, &size), "MPI_Comm_size");
        } catch (...) {
            MPI_Comm_free(&comm_);
            throw;
        }
    }

    Runtime(Runtime&& other) noexcept
        : comm_(std::exchange(other.comm_, MPI_COMM_NULL)), rank(other.rank), size(other.size) {}

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    ~Runtime() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized && comm_ != MPI_COMM_NULL)
            MPI_Comm_free(&comm_);
    }

    MPI_Comm comm() const { return comm_; }

    template <class F> void prepare(F&& action) const {
        std::array<char, 512> message{};
        int kind = 0;
        try {
            std::forward<F>(action)();
        } catch (const MpiError& e) {
            kind = 3;
            std::snprintf(message.data(), message.size(), "%s", e.what());
        } catch (const std::invalid_argument& e) {
            kind = 1;
            std::snprintf(message.data(), message.size(), "%s", e.what());
        } catch (const std::exception& e) {
            kind = 2;
            std::snprintf(message.data(), message.size(), "%s", e.what());
        } catch (...) {
            kind = 2;
            std::snprintf(message.data(), message.size(), "unknown preparation error");
        }
        const int local = kind ? rank : size;
        int first = size;
        check(MPI_Allreduce(&local, &first, 1, MPI_INT, MPI_MIN, comm_),
              "MPI_Allreduce(error rank)");
        if (first == size)
            return;
        check(MPI_Bcast(&kind, 1, MPI_INT, first, comm_), "MPI_Bcast(error kind)");
        check(MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_CHAR, first, comm_),
              "MPI_Bcast(error message)");
        const auto what = "rank " + std::to_string(first) + ": " + message.data();
        if (kind == 1)
            throw InputError(what);
        if (kind == 3)
            throw MpiError(what);
        throw SearchError(what);
    }

    template <std::size_t N> void agree(const std::array<std::uint64_t, N>& values) const {
        // The envelope length is independent of the caller's method and
        // metadata shape, so incompatible collective requests can be rejected.
        std::array<std::uint64_t, 16> request{};
        static_assert(N < request.size());
        request[0] = N;
        std::copy(values.begin(), values.end(), request.begin() + 1);
        auto root_request = request;
        check(MPI_Bcast(root_request.data(), static_cast<int>(request.size()), MPI_UINT64_T, 0,
                        comm_),
              "MPI_Bcast(collective arguments)");
        prepare([&] {
            if (request != root_request)
                throw InputError("MPI ranks disagree on collective operation or parameters");
        });
    }

    template <class T> std::vector<T> allgather(T value, MPI_Datatype type) const {
        std::vector<T> values;
        prepare([&] { values.resize(size); });
        check(MPI_Allgather(&value, 1, type, values.data(), 1, type, comm_), "MPI_Allgather");
        return values;
    }
};

template <Coordinate T> MPI_Datatype real_type() {
    if constexpr (std::same_as<T, float>)
        return MPI_FLOAT;
    return MPI_DOUBLE;
}

// Transfer only represented scalar values and integers. Resizing the MPI
// datatype to the object's stride skips any C++ padding between records.
template <Coordinate T, int Reals, int Integers, int Flags = 0> struct Wire {
    std::array<T, Reals> reals{};
    std::array<Count, Integers> ints{};
    std::array<std::uint8_t, Flags> flags{};

    static MPI_Datatype make_type() {
        int blocks[]{Reals, Integers, Flags};
        MPI_Aint offsets[]{offsetof(Wire, reals), offsetof(Wire, ints), offsetof(Wire, flags)};
        MPI_Datatype types[]{real_type<T>(), MPI_INT64_T, MPI_UINT8_T};
        MPI_Datatype fields = MPI_DATATYPE_NULL, result = MPI_DATATYPE_NULL;
        check(MPI_Type_create_struct(Flags ? 3 : 2, blocks, offsets, types, &fields),
              "MPI_Type_create_struct");
        int status = MPI_Type_create_resized(fields, 0, sizeof(Wire), &result);
        MPI_Type_free(&fields);
        check(status, "MPI_Type_create_resized");
        status = MPI_Type_commit(&result);
        if (status != MPI_SUCCESS)
            MPI_Type_free(&result);
        check(status, "MPI_Type_commit");
        return result;
    }
};

class Datatype {
public:
    MPI_Datatype value = MPI_DATATYPE_NULL;
    Datatype() = default;
    Datatype(const Datatype&) = delete;
    Datatype& operator=(const Datatype&) = delete;
    ~Datatype() {
        if (value != MPI_DATATYPE_NULL)
            MPI_Type_free(&value);
    }
};

template <class T> struct Transfer {
    std::vector<T> data;
    std::vector<Count> received, sent;
    Count transport_bytes{};
};

template <class T>
Transfer<T> exchange_payload(const Runtime& rt, std::vector<std::vector<T>>& outgoing,
                             Count receive_limit = std::numeric_limits<Count>::max()) {
    Transfer<T> result;
    std::vector<Count> send_offsets, recv_offsets;
    Datatype datatype;
    rt.prepare([&] {
        result.received.resize(rt.size);
        result.sent.resize(rt.size);
        send_offsets.resize(std::size_t(rt.size) + 1);
        recv_offsets.resize(std::size_t(rt.size) + 1);
        for (int peer = 0; peer < rt.size; ++peer) {
            result.sent[peer] = count(outgoing[peer].size());
            send_offsets[peer + std::size_t{1}] = sum(send_offsets[peer], result.sent[peer]);
        }
        if constexpr (std::same_as<T, Count>)
            datatype.value = MPI_DATATYPE_NULL;
        else
            datatype.value = T::make_type();
    });
    const MPI_Datatype type = datatype.value == MPI_DATATYPE_NULL ? MPI_INT64_T : datatype.value;
    check(MPI_Alltoall(result.sent.data(), 1, MPI_INT64_T, result.received.data(), 1, MPI_INT64_T,
                       rt.comm()),
          "MPI_Alltoall(payload counts)");
    std::vector<T> send_buffer;
#if MPI_VERSION >= 4
    std::vector<MPI_Count> sends, recvs;
    std::vector<MPI_Aint> send_displacements, recv_displacements;
#else
    std::vector<int> sends, recvs, send_displacements, recv_displacements;
#endif
    rt.prepare([&] {
        for (int peer = 0; peer < rt.size; ++peer)
            recv_offsets[peer + std::size_t{1}] = sum(recv_offsets[peer], result.received[peer]);
        if (recv_offsets.back() > receive_limit)
            throw SearchError("MPI receive resource limit exceeded: demand " +
                              std::to_string(recv_offsets.back()) + ", limit " +
                              std::to_string(receive_limit));
        result.transport_bytes = bytes(
            sum(sum(send_offsets.back(), send_offsets.back()), recv_offsets.back()), sizeof(T));
        resize(send_buffer, send_offsets.back());
        resize(result.data, recv_offsets.back());
        for (int peer = 0; peer < rt.size; ++peer)
            std::copy(outgoing[peer].begin(), outgoing[peer].end(),
                      send_buffer.begin() + send_offsets[peer]);
        sends.resize(rt.size);
        recvs.resize(rt.size);
        send_displacements.resize(rt.size);
        recv_displacements.resize(rt.size);
        for (int peer = 0; peer < rt.size; ++peer) {
#if MPI_VERSION >= 4
            if (!std::in_range<MPI_Count>(result.sent[peer]) ||
                !std::in_range<MPI_Count>(result.received[peer]) ||
                !std::in_range<MPI_Aint>(send_offsets[peer]) ||
                !std::in_range<MPI_Aint>(recv_offsets[peer]))
                throw SearchError("MPI payload exceeds the implementation's large-count range");
#else
            if (!std::in_range<int>(send_offsets.back()) ||
                !std::in_range<int>(recv_offsets.back()))
                break; // The chunked path uses the original 64-bit vectors.
#endif
            sends[peer] = static_cast<decltype(sends)::value_type>(result.sent[peer]);
            recvs[peer] = static_cast<decltype(recvs)::value_type>(result.received[peer]);
            send_displacements[peer] =
                static_cast<decltype(send_displacements)::value_type>(send_offsets[peer]);
            recv_displacements[peer] =
                static_cast<decltype(recv_displacements)::value_type>(recv_offsets[peer]);
        }
    });
    // Supply live storage even for implementations that dislike nullptr in
    // zero-count calls. Datatypes describe fewer bytes than this object at most.
    T dummy{};
    const auto* send = send_buffer.empty() ? &dummy : send_buffer.data();
    auto* recv = result.data.empty() ? &dummy : result.data.data();
#if MPI_VERSION >= 4
    check(MPI_Alltoallv_c(send, sends.data(), send_displacements.data(), type, recv, recvs.data(),
                          recv_displacements.data(), type, rt.comm()),
          "MPI_Alltoallv_c");
#else
    constexpr Count chunk = std::numeric_limits<int>::max();
    const Count local_extent = std::max(send_offsets.back(), recv_offsets.back());
    Count extent = 0;
    check(MPI_Allreduce(&local_extent, &extent, 1, MPI_INT64_T, MPI_MAX, rt.comm()),
          "MPI_Allreduce(payload extent)");
    if (extent <= chunk) {
        check(MPI_Alltoallv(send, sends.data(), send_displacements.data(), type, recv, recvs.data(),
                            recv_displacements.data(), type, rt.comm()),
              "MPI_Alltoallv");
        return result;
    }
    // Give every process the same number of rounds. MPI send/recv matching
    // then holds even when a rank has neither a send nor a receive in a round.
    const Count local_largest = std::max(*std::ranges::max_element(result.sent),
                                         *std::ranges::max_element(result.received));
    Count largest = 0;
    check(MPI_Allreduce(&local_largest, &largest, 1, MPI_INT64_T, MPI_MAX, rt.comm()),
          "MPI_Allreduce(peer payload)");
    for (Count offset = 0; offset < largest; offset += std::min(chunk, largest - offset)) {
        for (int delta = 0; delta < rt.size; ++delta) {
            const auto to = static_cast<int>((static_cast<Count>(rt.rank) + delta) % rt.size);
            const auto from =
                static_cast<int>((static_cast<Count>(rt.rank) + rt.size - delta) % rt.size);
            const auto nsend =
                static_cast<int>(std::clamp(result.sent[to] - offset, Count{0}, chunk));
            const auto nrecv =
                static_cast<int>(std::clamp(result.received[from] - offset, Count{0}, chunk));
            check(MPI_Sendrecv(nsend ? send + send_offsets[to] + offset : &dummy, nsend, type, to,
                               0, nrecv ? recv + recv_offsets[from] + offset : &dummy, nrecv, type,
                               from, 0, rt.comm(), MPI_STATUS_IGNORE),
                  "MPI_Sendrecv(payload chunk)");
        }
    }
#endif
    return result;
}

template <class T> struct DeviceTransfer {
    DeviceArray<T> data;
    std::vector<Count> received, sent;
    Count transport_bytes{};
};

// Collective CUDA-aware MPI all-to-all exchange of contiguous device packet
// buckets. Packet must be trivially copyable (no host staging or PCIe copies).
// When rt.size == 1, executes a pure cudaMemcpyAsync D2D transfer on stream.
// When rt.size > 1, synchronizes stream and transfers directly between CUDA
// device buffers using MPI_BYTE over CUDA-aware MPI.
template <class Packet>
DeviceTransfer<Packet>
exchange_device_packets(const Runtime& rt, const Packet* send_ptr,
                        const std::vector<Count>& send_counts, int device, cudaStream_t stream,
                        Count receive_limit = std::numeric_limits<Count>::max()) {
    static_assert(std::is_trivially_copyable_v<Packet>);
    DeviceTransfer<Packet> result;
    constexpr auto width = static_cast<Count>(sizeof(Packet));
    if (rt.size == 1) {
        rt.prepare([&] {
            if (send_counts.size() != 1 || send_counts[0] < 0)
                throw InputError("invalid single-rank device send count");
            if (send_counts[0] > receive_limit)
                throw SearchError("MPI receive resource limit exceeded: demand " +
                                  std::to_string(send_counts[0]) + ", limit " +
                                  std::to_string(receive_limit));
            const Count total_bytes = bytes(send_counts[0], width);
            if (total_bytes > 0 && send_ptr == nullptr)
                throw InputError("null device send buffer for nonzero transfer");
            if (!std::in_range<std::size_t>(send_counts[0]))
                throw SearchError("MPI device receive buffer exceeds addressable size");
            result.sent = send_counts;
            result.received = send_counts;
            result.transport_bytes = sum(total_bytes, total_bytes);
            const DeviceScope scope(device);
            result.data = allocate_device_array<Packet>(static_cast<std::size_t>(send_counts[0]),
                                                        device, stream);
            if (total_bytes > 0) {
                cuda_check(cudaMemcpyAsync(result.data.data(), send_ptr,
                                           static_cast<std::size_t>(total_bytes),
                                           cudaMemcpyDeviceToDevice, stream),
                           "cudaMemcpyAsync(single-rank device exchange)");
            }
        });
        return result;
    }

    std::vector<Count> send_byte_counts, recv_byte_counts;
    std::vector<Count> send_byte_offsets, recv_byte_offsets;
    rt.prepare([&] {
        require_cuda_aware_mpi();
        if (std::cmp_not_equal(send_counts.size(), rt.size))
            throw InputError("MPI device send counts do not match communicator size");
        result.sent = send_counts;
        result.received.resize(rt.size);
        send_byte_counts.resize(rt.size);
        recv_byte_counts.resize(rt.size);
        send_byte_offsets.resize(static_cast<std::size_t>(rt.size) + 1);
        recv_byte_offsets.resize(static_cast<std::size_t>(rt.size) + 1);
        for (int peer = 0; peer < rt.size; ++peer) {
            if (result.sent[peer] < 0)
                throw InputError("negative MPI device send count");
            send_byte_counts[peer] = bytes(result.sent[peer], width);
            send_byte_offsets[static_cast<std::size_t>(peer) + 1] =
                sum(send_byte_offsets[peer], send_byte_counts[peer]);
        }
        if (send_byte_offsets.back() > 0 && send_ptr == nullptr)
            throw InputError("null device send buffer for nonzero MPI transfer");
    });

    check(MPI_Alltoall(result.sent.data(), 1, MPI_INT64_T, result.received.data(), 1, MPI_INT64_T,
                       rt.comm()),
          "MPI_Alltoall(device packet counts)");

    DeviceArray<std::byte> dummy_dev;
#if MPI_VERSION >= 4
    std::vector<MPI_Count> sends, recvs;
    std::vector<MPI_Aint> send_displacements, recv_displacements;
#else
    std::vector<int> sends, recvs, send_displacements, recv_displacements;
#endif
    rt.prepare([&] {
        Count recv_total_packets = 0;
        for (int peer = 0; peer < rt.size; ++peer) {
            recv_total_packets = sum(recv_total_packets, result.received[peer]);
            recv_byte_counts[peer] = bytes(result.received[peer], width);
            recv_byte_offsets[static_cast<std::size_t>(peer) + 1] =
                sum(recv_byte_offsets[peer], recv_byte_counts[peer]);
        }
        if (recv_total_packets > receive_limit)
            throw SearchError("MPI receive resource limit exceeded: demand " +
                              std::to_string(recv_total_packets) + ", limit " +
                              std::to_string(receive_limit));
        if (!std::in_range<std::size_t>(recv_total_packets))
            throw SearchError("MPI device receive buffer exceeds addressable size");
        result.transport_bytes = sum(send_byte_offsets.back(), recv_byte_offsets.back());
        const DeviceScope scope(device);
        result.data = allocate_device_array<Packet>(static_cast<std::size_t>(recv_total_packets),
                                                    device, stream);
#if MPI_VERSION >= 4
        if (send_byte_offsets.back() == 0 || recv_byte_offsets.back() == 0)
            dummy_dev = allocate_device_array<std::byte>(2, device, stream);
#else
        // Always keep a live 2-byte device dummy under MPI-3 so both zero-byte
        // Alltoallv buffers and empty chunks in Sendrecv never form a null pointer.
        dummy_dev = allocate_device_array<std::byte>(2, device, stream);
#endif
        // Complete all prior producer kernels and stream-ordered allocations
        // before CUDA-aware MPI accesses device pointers.
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(before CUDA-aware MPI)");
        sends.resize(rt.size);
        recvs.resize(rt.size);
        send_displacements.resize(rt.size);
        recv_displacements.resize(rt.size);
        for (int peer = 0; peer < rt.size; ++peer) {
#if MPI_VERSION >= 4
            if (!std::in_range<MPI_Count>(send_byte_counts[peer]) ||
                !std::in_range<MPI_Count>(recv_byte_counts[peer]) ||
                !std::in_range<MPI_Aint>(send_byte_offsets[peer]) ||
                !std::in_range<MPI_Aint>(recv_byte_offsets[peer]))
                throw SearchError(
                    "MPI device payload exceeds the implementation's large-count range");
#else
            if (!std::in_range<int>(send_byte_offsets.back()) ||
                !std::in_range<int>(recv_byte_offsets.back()))
                break; // Chunked Sendrecv path uses the 64-bit byte vectors.
#endif
            sends[peer] = static_cast<decltype(sends)::value_type>(send_byte_counts[peer]);
            recvs[peer] = static_cast<decltype(recvs)::value_type>(recv_byte_counts[peer]);
            send_displacements[peer] =
                static_cast<decltype(send_displacements)::value_type>(send_byte_offsets[peer]);
            recv_displacements[peer] =
                static_cast<decltype(recv_displacements)::value_type>(recv_byte_offsets[peer]);
        }
    });

    const auto* send_bytes = send_byte_offsets.back() == 0
                                 ? static_cast<const std::byte*>(dummy_dev.data())
                                 : reinterpret_cast<const std::byte*>(send_ptr);
    auto* recv_bytes = recv_byte_offsets.back() == 0
                           ? dummy_dev.data() + 1
                           : reinterpret_cast<std::byte*>(result.data.data());
    {
        const DeviceScope mpi_scope(device);
#if MPI_VERSION >= 4
        check(MPI_Alltoallv_c(send_bytes, sends.data(), send_displacements.data(), MPI_BYTE,
                              recv_bytes, recvs.data(), recv_displacements.data(), MPI_BYTE,
                              rt.comm()),
              "MPI_Alltoallv_c(device bytes)");
#else
        constexpr Count chunk = std::numeric_limits<int>::max();
        const Count local_extent = std::max(send_byte_offsets.back(), recv_byte_offsets.back());
        Count extent = 0;
        check(MPI_Allreduce(&local_extent, &extent, 1, MPI_INT64_T, MPI_MAX, rt.comm()),
              "MPI_Allreduce(device payload extent)");
        if (extent <= chunk) {
            check(MPI_Alltoallv(send_bytes, sends.data(), send_displacements.data(), MPI_BYTE,
                                recv_bytes, recvs.data(), recv_displacements.data(), MPI_BYTE,
                                rt.comm()),
                  "MPI_Alltoallv(device bytes)");
        } else {
            const Count local_largest = std::max(*std::ranges::max_element(send_byte_counts),
                                                 *std::ranges::max_element(recv_byte_counts));
            Count largest = 0;
            check(MPI_Allreduce(&local_largest, &largest, 1, MPI_INT64_T, MPI_MAX, rt.comm()),
                  "MPI_Allreduce(device peer payload)");
            for (Count offset = 0; offset < largest; offset += std::min(chunk, largest - offset)) {
                for (int delta = 0; delta < rt.size; ++delta) {
                    const auto to =
                        static_cast<int>((static_cast<Count>(rt.rank) + delta) % rt.size);
                    const auto from =
                        static_cast<int>((static_cast<Count>(rt.rank) + rt.size - delta) % rt.size);
                    const auto nsend = static_cast<int>(
                        std::clamp(send_byte_counts[to] - offset, Count{0}, chunk));
                    const auto nrecv = static_cast<int>(
                        std::clamp(recv_byte_counts[from] - offset, Count{0}, chunk));
                    const auto* s_ptr = nsend ? send_bytes + send_byte_offsets[to] + offset
                                              : static_cast<const std::byte*>(dummy_dev.data());
                    auto* r_ptr = nrecv ? recv_bytes + recv_byte_offsets[from] + offset
                                        : dummy_dev.data() + 1;
                    check(MPI_Sendrecv(s_ptr, nsend, MPI_BYTE, to, 0, r_ptr, nrecv, MPI_BYTE, from,
                                       0, rt.comm(), MPI_STATUS_IGNORE),
                          "MPI_Sendrecv(device payload chunk)");
                }
            }
        }
#endif
    }
    return result;
}

inline DeviceTransfer<std::byte>
exchange_device_bytes(const Runtime& rt, const void* send_ptr,
                      const std::vector<Count>& send_byte_counts, int device, cudaStream_t stream,
                      Count receive_byte_limit = std::numeric_limits<Count>::max()) {
    return exchange_device_packets<std::byte>(rt, static_cast<const std::byte*>(send_ptr),
                                              send_byte_counts, device, stream, receive_byte_limit);
}

} // namespace tonari::mpi::detail
