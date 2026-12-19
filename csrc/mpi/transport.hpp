#pragma once

#include <tonari/mpi.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <numeric>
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
    const Count local_largest =
        std::max(*std::max_element(result.sent.begin(), result.sent.end()),
                 *std::max_element(result.received.begin(), result.received.end()));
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

} // namespace tonari::mpi::detail
