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

template <Coordinate T> void test(cudaStream_t stream, Algorithm algorithm, bool tensor_core) {
    const std::array<int64_t, 2> offsets{0, 2};
    const std::array<T, 9> empty_cell{};
    const std::array<uint8_t, 3> nonperiodic{};
    const std::vector<Edge> zero_shift{{0, 0, 1, {}}, {0, 1, 0, {}}};
    SearchOptions options;
    options.algorithm = algorithm;
    options.tensor_core = tensor_core;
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
    compare(result, {{0, 0, 1, {-1, 0, 0}}, {0, 1, 0, {1, 0, 0}}}, !tensor_core);
    check(result.diagnostics.tensor_core_sources == (tensor_core ? 2U : 0U),
          "unexpected tensor_core_sources count");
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

template <Coordinate T> void test_device_resident(cudaStream_t stream) {
    const std::array<T, 12> host_pos{0, 0, 0, T{0.4}, 0, 0, T{0.9}, 0, 0, T{2.5}, 0, 0};
    const std::array<int64_t, 2> offsets{0, 4};
    const std::array<T, 9> skew_cell{3, 0, 0, T{0.5}, 3, 0, 0, 0, 3};
    const std::array<uint8_t, 3> pbc3{1, 1, 1};

    auto dev_pos = to_device<T>(host_pos, 0, stream);
    check(dev_pos.size() == host_pos.size() && dev_pos.device() == 0, "to_device size mismatch");
    const auto roundtrip = to_host(dev_pos);
    check(roundtrip.size() == host_pos.size(), "to_host size mismatch");
    for (size_t i = 0; i < host_pos.size(); ++i) {
        check(roundtrip[i] == host_pos[i], "to_device/to_host roundtrip mismatch");
    }

    // Passing host positions to neighbor_list_device must raise InputError.
    bool rejected_host = false;
    try {
        const BatchView<T> host_batch{host_pos, offsets, skew_cell, pbc3};
        SearchOptions opt;
        opt.cutoff = 1.0;
        static_cast<void>(neighbor_list_device(host_batch, opt, CudaExecution{0, stream}));
    } catch (const InputError&) {
        rejected_host = true;
    }
    check(rejected_host, "neighbor_list_device accepted host positions");

    for (const bool half : {false, true}) {
        SearchOptions opt;
        opt.cutoff = 1.0;
        opt.half_list = half;
        opt.include_self = half;
        opt.vectors = true;
        opt.distances = true;
        opt.ordering = Ordering::lexicographic;

        const BatchView<T> host_batch{host_pos, offsets, skew_cell, pbc3};
        const auto host_ref = neighbor_list(host_batch, opt, CudaExecution{0, stream});

        const BatchView<T> dev_batch{std::span<const T>(dev_pos.data(), dev_pos.size()), offsets,
                                     skew_cell, pbc3};
        const auto dev_res =
            neighbor_list_device(dev_batch, opt, CudaExecution{0, stream, PositionMemory::device});
        check(dev_res.edge_count == host_ref.edges.size(), "device-resident edge count mismatch");
        check(dev_res.diagnostics.gpu_search_ns > 0, "device-resident gpu_search_ns not recorded");

        const auto h_struct = to_host(dev_res.structure);
        const auto h_src = to_host(dev_res.source);
        const auto h_dst = to_host(dev_res.target);
        const auto h_sh = to_host(dev_res.shifts);
        const auto h_vec = to_host(dev_res.vectors);
        const auto h_dist = to_host(dev_res.distances);
        for (size_t i = 0; i < host_ref.edges.size(); ++i) {
            const auto& e = host_ref.edges[i];
            check(h_struct[i] == e.structure && h_src[i] == e.source && h_dst[i] == e.target &&
                      h_sh[3 * i] == e.shift[0] && h_sh[3 * i + 1] == e.shift[1] &&
                      h_sh[3 * i + 2] == e.shift[2],
                  "device-resident edge key mismatch");
            for (int c = 0; c < 3; ++c) {
                check(std::abs(h_vec[3 * i + c] - host_ref.vectors[i][c]) <=
                          T{16} * std::numeric_limits<T>::epsilon(),
                      "device-resident vector mismatch");
            }
            check(std::abs(h_dist[i] - host_ref.distances[i]) <=
                      T{16} * std::numeric_limits<T>::epsilon(),
                  "device-resident distance mismatch");
        }
    }

    // Multi-structure batch sorting completely on GPU.
    const std::array<int64_t, 3> b_off{0, 2, 4};
    const std::array<T, 18> b_cells{};
    const std::array<uint8_t, 6> b_pbc{};
    SearchOptions b_opt;
    b_opt.cutoff = 0.6;
    b_opt.vectors = true;
    b_opt.ordering = Ordering::lexicographic;
    const auto b_ref = neighbor_list(BatchView<T>{host_pos, b_off, b_cells, b_pbc}, b_opt,
                                     CudaExecution{0, stream});
    const auto b_dev = neighbor_list_device(
        BatchView<T>{std::span<const T>(dev_pos.data(), dev_pos.size()), b_off, b_cells, b_pbc},
        b_opt, CudaExecution{0, stream, PositionMemory::device});
    check(b_dev.edge_count == b_ref.edges.size(), "device-resident batch edge count mismatch");
    const auto bh_struct = to_host(b_dev.structure);
    const auto bh_src = to_host(b_dev.source);
    const auto bh_dst = to_host(b_dev.target);
    for (size_t i = 0; i < b_ref.edges.size(); ++i) {
        check(bh_struct[i] == b_ref.edges[i].structure && bh_src[i] == b_ref.edges[i].source &&
                  bh_dst[i] == b_ref.edges[i].target,
              "device-resident batch key mismatch");
    }

    // Extreme exponents, cancellation, and periodic Tensor Core all execute 100% on GPU
    // in GPU-resident mode without host fallback.
    for (const T extreme : {std::numeric_limits<T>::denorm_min(), std::numeric_limits<T>::max()}) {
        const std::array<T, 6> extreme_host{0, 0, 0, std::nextafter(extreme, T{0}), 0, 0};
        auto extreme_dev = to_device<T>(extreme_host, 0, stream);
        const std::array<int64_t, 2> e_off{0, 2};
        const std::array<T, 9> zero_cell{};
        const std::array<uint8_t, 3> zero_pbc{};
        SearchOptions e_opt;
        e_opt.cutoff = static_cast<double>(extreme);
        e_opt.ordering = Ordering::lexicographic;
        const auto e_res = neighbor_list_device(
            BatchView<T>{std::span<const T>(extreme_dev.data(), extreme_dev.size()), e_off,
                         zero_cell, zero_pbc},
            e_opt, CudaExecution{0, stream, PositionMemory::device});
        check(e_res.edge_count == 2, "neighbor_list_device extreme-exponent edge count mismatch");
    }

    // Periodic Tensor Core runs completely on GPU in GPU-resident mode across algorithms.
    for (const auto tc_algo :
         {Algorithm::automatic, Algorithm::cell_list, Algorithm::brute_force}) {
        SearchOptions ref_opt;
        ref_opt.cutoff = 1.0;
        ref_opt.algorithm = tc_algo;
        ref_opt.vectors = true;
        ref_opt.ordering = Ordering::lexicographic;
        const auto host_ref = neighbor_list(BatchView<T>{host_pos, offsets, skew_cell, pbc3},
                                            ref_opt, CudaExecution{0, stream});

        SearchOptions tc_opt = ref_opt;
        tc_opt.tensor_core = true;
        const auto tc_host = neighbor_list(BatchView<T>{host_pos, offsets, skew_cell, pbc3}, tc_opt,
                                           CudaExecution{0, stream});
        check(tc_host.edges == host_ref.edges, "host periodic tensor_core edge mismatch");
        check(tc_host.diagnostics.tensor_core_sources == 4U,
              "host periodic tensor_core_sources mismatch");

        const auto tc_dev =
            neighbor_list_device(BatchView<T>{std::span<const T>(dev_pos.data(), dev_pos.size()),
                                              offsets, skew_cell, pbc3},
                                 tc_opt, CudaExecution{0, stream, PositionMemory::device});
        check(tc_dev.edge_count == host_ref.edges.size(),
              "neighbor_list_device periodic tensor_core edge count mismatch");
        check(tc_dev.diagnostics.tensor_core_sources == 4U,
              "neighbor_list_device periodic tensor_core_sources mismatch");
    }

    // GPU-resident explicit-image search matches host explicit-image search.
    {
        const std::array<T, 3> src_pos{0, 0, 0};
        const std::array<int64_t, 1> src_ids{42};
        const std::array<int64_t, 3> src_wraps{0, 0, 0};
        const std::array<T, 6> tgt_pos{0, 0, 0, 0, 0, 0};
        const std::array<int64_t, 2> tgt_ids{11, 11};
        const std::array<int64_t, 6> tgt_wraps{0, 0, 0, 0, 0, 0};
        const std::array<int64_t, 6> tgt_imgs{-1, 0, 0, 1, 0, 0};
        const std::array<T, 9> unit_cell{1, 0, 0, 0, 0, 0, 0, 0, 0};
        auto d_sp = to_device<T>(src_pos, 0, stream);
        auto d_si = to_device<int64_t>(src_ids, 0, stream);
        auto d_sw = to_device<int64_t>(src_wraps, 0, stream);
        auto d_tp = to_device<T>(tgt_pos, 0, stream);
        auto d_ti = to_device<int64_t>(tgt_ids, 0, stream);
        auto d_tw = to_device<int64_t>(tgt_wraps, 0, stream);
        auto d_tm = to_device<int64_t>(tgt_imgs, 0, stream);
        SearchOptions ex_opt;
        ex_opt.cutoff = 1.25;
        ex_opt.vectors = true;
        ex_opt.distances = true;
        ex_opt.ordering = Ordering::lexicographic;
        const ExplicitImages<T> dev_ex{std::span<const T>(d_sp.data(), d_sp.size()),
                                       std::span<const int64_t>(d_si.data(), d_si.size()),
                                       std::span<const int64_t>(d_sw.data(), d_sw.size()),
                                       std::span<const T>(d_tp.data(), d_tp.size()),
                                       std::span<const int64_t>(d_ti.data(), d_ti.size()),
                                       std::span<const int64_t>(d_tw.data(), d_tw.size()),
                                       std::span<const int64_t>(d_tm.data(), d_tm.size()),
                                       unit_cell};
        const auto ex_res = search_explicit_images_device(
            dev_ex, ex_opt, CudaExecution{0, stream, PositionMemory::device});
        check(ex_res.edge_count == 2, "search_explicit_images_device edge count mismatch");
        const auto ex_src = to_host(ex_res.source);
        const auto ex_dst = to_host(ex_res.target);
        const auto ex_sh = to_host(ex_res.shifts);
        check(ex_src[0] == 42 && ex_dst[0] == 11 && ex_sh[0] == -1 && ex_src[1] == 42 &&
                  ex_dst[1] == 11 && ex_sh[3] == 1,
              "search_explicit_images_device key mismatch");
    }

    // Exceeding a search budget in GPU-resident mode must throw SearchError.
    {
        SearchOptions lim_opt;
        lim_opt.cutoff = 1.0;
        lim_opt.budget.edges = 1;
        bool rejected_budget = false;
        try {
            static_cast<void>(neighbor_list_device(
                BatchView<T>{std::span<const T>(dev_pos.data(), dev_pos.size()), offsets, skew_cell,
                             pbc3},
                lim_opt, CudaExecution{0, stream, PositionMemory::device}));
        } catch (const SearchError&) {
            rejected_budget = true;
        }
        check(rejected_budget, "neighbor_list_device did not enforce edge budget");
    }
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
    for (const auto algorithm : {Algorithm::brute_force, Algorithm::cell_list}) {
        for (const bool tensor_core : {false, true}) {
            options.algorithm = algorithm;
            options.tensor_core = tensor_core;
            const auto result = search_explicit_images(input, options, CudaExecution{0, stream});
            compare(result, expected, false);
            check(result.diagnostics.target_nodes == count, "CUDA image-node count differs");
            check(result.diagnostics.tensor_core_sources == (tensor_core ? 1U : 0U),
                  "CUDA explicit-images tensor_core_sources differs");
        }
    }
}
} // namespace

int main() {
    cudaStream_t stream{};
    try {
        check(cudaSetDevice(0), "select CUDA test device");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create caller stream");
        for (const auto algorithm : {Algorithm::brute_force, Algorithm::cell_list}) {
            for (const bool tensor_core : {false, true}) {
                test<float>(stream, algorithm, tensor_core);
                test<double>(stream, algorithm, tensor_core);
            }
        }
        test_device_resident<float>(stream);
        test_device_resident<double>(stream);
        test_tiling(stream);
        check(cudaStreamDestroy(stream), "destroy caller stream");
    } catch (const std::exception& error) {
        if (stream != nullptr)
            cudaStreamDestroy(stream);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
