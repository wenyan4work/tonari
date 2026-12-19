#include <tonari/cuda.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace tonari;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check(cudaError_t status, const char* message) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
}

template <Coordinate T>
void compare(const NeighborList<T>& result, const std::vector<Edge>& expected,
             bool expected_exact) {
    check(result.edges == expected, "CUDA full edge keys differ");
    check(result.diagnostics.device_storage_bytes > 0 && result.diagnostics.device_source_bytes > 0,
          "CUDA device allocation was not recorded");
    if (expected_exact)
        check(result.diagnostics.exact_resolutions > 0, "CUDA device refinement did not run");
}

template <Coordinate T> void test(cudaStream_t stream, Algorithm algorithm) {
    const std::array<int64_t, 2> offsets{0, 2};
    const std::array<T, 9> empty_cell{};
    const std::array<uint8_t, 3> nonperiodic{};
    const std::vector<Edge> zero_shift{{0, 0, 1, {}}, {0, 1, 0, {}}};
    SearchOptions options;
    options.algorithm = algorithm;
    options.ordering = Ordering::lexicographic;

    const std::array<T, 6> point{0, 0, 0, 1, 0, 0};
    const BatchView<T> batch{point, offsets, empty_cell, nonperiodic};
    options.cutoff = 1;
    const std::array<int64_t, 2> single_offset{0, 1};
    const auto single = neighbor_list(
        BatchView<T>{std::span<const T>(point.data(), 3), single_offset, empty_cell, nonperiodic},
        options, CudaExecution{0, stream});
    check(single.diagnostics.candidates == 0,
          "CUDA counted excluded zero-shift self as a cutoff test");
    compare(neighbor_list(batch, options, CudaExecution{0, stream}), {}, true);
    options.cutoff = std::nextafter(1.0, 0.0);
    compare(neighbor_list(batch, options, CudaExecution{0, stream}), {}, false);
    options.cutoff = std::nextafter(1.0, 2.0);
    compare(neighbor_list(batch, options, CudaExecution{0, stream}), zero_shift, false);

    const std::array<T, 6> almost{0, 0, 0, 1, T{3} * std::ldexp(T{1}, -27), 0};
    compare(neighbor_list(BatchView<T>{almost, offsets, empty_cell, nonperiodic}, options,
                          CudaExecution{0, stream}),
            {}, true);

    const T width = std::ldexp(T{1}, 62);
    const std::array<T, 6> unwrapped{T{0.25}, 0, 0, width, 0, 0};
    const std::array<T, 9> cell{width, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::array<uint8_t, 3> wire{1, 0, 0};
    options.cutoff = 0.25;
    const BatchView<T> cancellation{unwrapped, offsets, cell, wire};
    compare(neighbor_list(cancellation, options, CudaExecution{0, stream}), {}, true);
    options.cutoff = 0.5;
    options.vectors = true;
    options.distances = true;
    auto result = neighbor_list(cancellation, options, CudaExecution{0, stream});
    compare(result, {{0, 0, 1, {-1, 0, 0}}, {0, 1, 0, {1, 0, 0}}},
            algorithm != Algorithm::experimental_tensor_core);
    check(result.vectors == std::vector<std::array<T, 3>>{{-T{0.25}, 0, 0}, {T{0.25}, 0, 0}},
          "incorrect reconstruction after CUDA cancellation");
    check(result.distances == std::vector<T>(2, T{0.25}), "incorrect CUDA distances");

    for (const T extreme : {std::numeric_limits<T>::denorm_min(), std::numeric_limits<T>::max()}) {
        const std::array<T, 6> pair{0, 0, 0, extreme, 0, 0};
        const BatchView<T> extreme_batch{pair, offsets, empty_cell, nonperiodic};
        options.cutoff = static_cast<double>(extreme);
        compare(neighbor_list(extreme_batch, options, CudaExecution{0, stream}), {}, true);
        const std::array<T, 6> inside{0, 0, 0, std::nextafter(extreme, T{0}), 0, 0};
        compare(neighbor_list(BatchView<T>{inside, offsets, empty_cell, nonperiodic}, options,
                              CudaExecution{0, stream}),
                zero_shift, std::same_as<T, double>);
    }

    options.cutoff = 1.25;
    compare(neighbor_list(batch, options, CudaExecution{}), zero_shift, false);
    const std::array<int64_t, 1> source_ids{42};
    const std::array<int64_t, 2> target_ids{11, 11};
    const std::array<int64_t, 3> source_wrap{};
    const std::array<int64_t, 6> target_wrap{};
    const std::array<int64_t, 6> target_shifts{-1, 0, 0, 1, 0, 0};
    const std::array<T, 6> targets{};
    const std::array<T, 9> unit_cell{1, 0, 0, 0, 0, 0, 0, 0, 0};
    const ExplicitImages<T> explicit_images{std::span<const T>(point.data(), 3),
                                            source_ids,
                                            source_wrap,
                                            targets,
                                            target_ids,
                                            target_wrap,
                                            target_shifts,
                                            unit_cell};
    result = search_explicit_images(explicit_images, options, CudaExecution{0, stream});
    compare(result, {{0, 42, 11, {-1, 0, 0}}, {0, 42, 11, {1, 0, 0}}}, false);

    T* device_positions = nullptr;
    check(cudaMalloc(&device_positions, sizeof(point)), "allocate device input");
    try {
        check(cudaMemcpyAsync(device_positions, point.data(), sizeof(point), cudaMemcpyHostToDevice,
                              stream),
              "write device positions in caller stream");
        const BatchView<T> device_batch{std::span<const T>(device_positions, point.size()), offsets,
                                        empty_cell, nonperiodic};
        bool host_memory_required = false;
        try {
            static_cast<void>(neighbor_list(device_batch, options, CudaExecution{0, stream}));
        } catch (const InputError&) {
            host_memory_required = true;
        }
        check(host_memory_required, "CUDA accepted a device pointer as host memory");
        result =
            neighbor_list(device_batch, options, CudaExecution{0, stream, PositionMemory::device});
        compare(result, zero_shift, false);
    } catch (...) {
        cudaFree(device_positions);
        throw;
    }
    check(cudaFree(device_positions), "free test device input");
}

void test_tiling(cudaStream_t stream) {
    constexpr size_t count = (1 << 18) + 3;
    const std::array<double, 3> source{};
    const std::array<int64_t, 1> source_id{0};
    const std::array<int64_t, 3> source_wrap{};
    std::vector<int64_t> target_ids(count);
    std::iota(target_ids.begin(), target_ids.end(), int64_t{1});
    std::vector<int64_t> zeros(3 * count);
    std::vector<double> targets(3 * count);
    for (size_t i = 1; i + 1 < count; ++i)
        targets[3 * i] = 2;
    const ExplicitImages<double> input{source,     source_id, source_wrap, targets,
                                       target_ids, zeros,     zeros,       {}};
    SearchOptions options;
    options.cutoff = 0.5;
    options.ordering = Ordering::lexicographic;
    const std::vector<Edge> expected{{0, 0, 1, {}}, {0, 0, int64_t{count}, {}}};
    for (const auto algorithm :
         {Algorithm::brute_force, Algorithm::cell_list, Algorithm::experimental_tensor_core}) {
        options.algorithm = algorithm;
        const auto result = search_explicit_images(input, options, CudaExecution{0, stream});
        compare(result, expected, false);
        check(result.diagnostics.target_nodes == count, "CUDA image-node count differs");
    }
}
} // namespace

int main() {
    cudaStream_t stream{};
    try {
        check(cudaSetDevice(0), "select CUDA test device");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create caller stream");
        for (const auto algorithm :
             {Algorithm::brute_force, Algorithm::cell_list, Algorithm::experimental_tensor_core}) {
            test<float>(stream, algorithm);
            test<double>(stream, algorithm);
        }
        test_tiling(stream);
        check(cudaStreamDestroy(stream), "destroy caller stream");
    } catch (const std::exception& error) {
        if (stream != nullptr)
            cudaStreamDestroy(stream);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
