#pragma once

#include <array>
#include <cstdio>
#include <mpi.h>
#include <vector>

namespace qualification {
using RankRecord = std::array<char, 2048>;

// MPI launchers may split a process's stdout mid-line. Emit complete rank
// records from a single process so the qualification log can be parsed.
inline void print_records(MPI_Comm comm, int root, const RankRecord& record, int length) {
    if (length < 0 || static_cast<std::size_t>(length) >= record.size())
        MPI_Abort(comm, 1);
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    std::vector<RankRecord> records(rank == root ? size : 0);
    MPI_Gather(record.data(), static_cast<int>(record.size()), MPI_CHAR, records.data(),
               static_cast<int>(record.size()), MPI_CHAR, root, comm);
    if (rank == root)
        for (const auto& row : records)
            std::fputs(row.data(), stdout);
}
} // namespace qualification
