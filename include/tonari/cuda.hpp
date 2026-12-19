#pragma once

#include <tonari/neighbor_list.hpp>

#include <cuda_runtime_api.h>

namespace tonari {

enum class PositionMemory : std::uint8_t { host, device };

// The caller owns the stream and sets the named device when creating it.
// Search is synchronous and returns owned host output. Metadata is always
// borrowed host memory. With device positions, certified image preparation
// stages the original coordinates to host on the supplied stream.
// Input spans must remain valid through completion of the call.
struct CudaExecution {
    int device = 0;
    cudaStream_t stream{};
    PositionMemory positions = PositionMemory::host;
};

template <Coordinate T>
NeighborList<T> neighbor_list(BatchView<T> batch, const SearchOptions& options,
                              CudaExecution execution);

template <Coordinate T>
NeighborList<T> search_explicit_images(ExplicitImages<T> view, const SearchOptions& options,
                                       CudaExecution execution);

} // namespace tonari
