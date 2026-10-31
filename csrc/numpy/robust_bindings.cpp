#include "../core/robust_neighbors_cpu.h"
#include "../core/robust_arithmetic.h"
#include "../core/robust_partition.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

template <typename T>
std::span<const T> checked_span(const py::array& array, const char* name) {
    neighbor_search::require_input(array.dtype().is(py::dtype::of<T>()),
                                  (std::string(name) + " has invalid dtype").c_str());
    neighbor_search::require_input((array.flags() & py::array::c_style) != 0,
                                  (std::string(name) + " must be C-contiguous").c_str());
    return {static_cast<const T*>(array.data()), static_cast<size_t>(array.size())};
}

std::vector<double> floating_values(const py::array& array) {
    neighbor_search::require_input(array.ndim() == 2 && array.shape(1) == 3,
                                  "coordinates must have shape (N, 3)");
    if (array.dtype().is(py::dtype::of<float>())) {
        const auto values = checked_span<float>(array, "coordinates");
        return {values.begin(), values.end()};
    }
    const auto values = checked_span<double>(array, "coordinates");
    return {values.begin(), values.end()};
}

double outward_double(long double value, bool upper) {
    double result = static_cast<double>(value);
    if ((upper && static_cast<long double>(result) < value) ||
        (!upper && static_cast<long double>(result) > value))
        result = std::nextafter(result, upper ? std::numeric_limits<double>::infinity()
                                             : -std::numeric_limits<double>::infinity());
    return result;
}

py::tuple transform(const neighbor_search::robust::Partition& partition, const py::array& positions) {
    const neighbor_search::robust::FloatingEnvironment environment;
    const auto values = floating_values(positions);
    const py::ssize_t count = positions.shape(0);
    py::array_t<int64_t> wraps(std::vector<py::ssize_t>{count, 3});
    py::array_t<double> lower(std::vector<py::ssize_t>{count, 3});
    py::array_t<double> upper(std::vector<py::ssize_t>{count, 3});
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < count; ++i) {
            const auto point = partition.transform({values[3 * i], values[3 * i + 1], values[3 * i + 2]});
            for (int a = 0; a < 3; ++a) {
                wraps.mutable_data()[3 * i + a] = point.wraps[a];
                lower.mutable_data()[3 * i + a] = outward_double(point.coordinates[a].lo, false);
                upper.mutable_data()[3 * i + a] = outward_double(point.coordinates[a].hi, true);
            }
        }
    }
    return py::make_tuple(std::move(wraps), std::move(lower), std::move(upper));
}

py::array_t<int64_t> owners(const neighbor_search::robust::Partition& partition,
                            const py::array& positions, int axis, int64_t lower,
                            int64_t width, int ranks) {
    const neighbor_search::robust::FloatingEnvironment environment;
    const auto values = floating_values(positions);
    py::array_t<int64_t> output(positions.shape(0));
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < positions.shape(0); ++i)
            output.mutable_data()[i] = partition.owner({values[3 * i], values[3 * i + 1], values[3 * i + 2]},
                                                       axis, lower, width, ranks);
    }
    return output;
}

py::tuple halo_schedule(const neighbor_search::robust::Partition& partition,
    const py::array& positions, int axis, const std::array<int64_t, 3>& lower,
    const std::array<int64_t, 3>& width, int ranks, double cutoff,
    int64_t max_images, int64_t max_nodes) {
    const neighbor_search::robust::FloatingEnvironment environment;
    const auto values = floating_values(positions);
    neighbor_search::require_input(max_nodes >= 0, "halo node budget must be nonnegative");
    std::vector<int64_t> rows, destinations, images;
    {
        py::gil_scoped_release release;
        for (int destination = 0; destination < ranks; ++destination)
            for (py::ssize_t i = 0; i < positions.shape(0); ++i) {
                const auto shifts = partition.halo_images(
                    {values[3 * i], values[3 * i + 1], values[3 * i + 2]},
                    axis, lower, width, ranks, destination, cutoff,
                    std::min(max_images, max_nodes - static_cast<int64_t>(rows.size())));
                neighbor_search::require_search(shifts.size() <= static_cast<size_t>(max_nodes) - rows.size(),
                                                "resource limit exceeded: halo target-image nodes");
                for (const auto& shift : shifts) {
                    rows.push_back(i);
                    destinations.push_back(destination);
                    images.insert(images.end(), shift.begin(), shift.end());
                }
            }
    }
    py::array_t<int64_t> row_array(static_cast<py::ssize_t>(rows.size()));
    py::array_t<int64_t> destination_array(static_cast<py::ssize_t>(destinations.size()));
    py::array_t<int64_t> image_array(std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows.size()), 3});
    std::copy(rows.begin(), rows.end(), row_array.mutable_data());
    std::copy(destinations.begin(), destinations.end(), destination_array.mutable_data());
    std::copy(images.begin(), images.end(), image_array.mutable_data());
    return py::make_tuple(std::move(row_array), std::move(destination_array), std::move(image_array));
}

py::array_t<int64_t> owners_with_cuts(const neighbor_search::robust::Partition& partition,
                            const py::array& positions, int axis, const std::vector<double>& cuts) {
    const neighbor_search::robust::FloatingEnvironment environment;
    const auto values = floating_values(positions);
    py::array_t<int64_t> output(positions.shape(0));
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < positions.shape(0); ++i)
            output.mutable_data()[i] = partition.owner_with_cuts({values[3 * i], values[3 * i + 1], values[3 * i + 2]},
                                                       axis, cuts);
    }
    return output;
}

py::tuple halo_schedule_with_cuts(const neighbor_search::robust::Partition& partition,
    const py::array& positions, int axis, const std::array<double, 3>& lower,
    const std::array<double, 3>& upper, const std::vector<double>& cuts, double cutoff,
    int64_t max_images, int64_t max_nodes) {
    const neighbor_search::robust::FloatingEnvironment environment;
    const auto values = floating_values(positions);
    neighbor_search::require_input(max_nodes >= 0, "halo node budget must be nonnegative");
    neighbor_search::require_input(cuts.size() >= 2 && cuts.size() <= static_cast<size_t>(std::numeric_limits<int>::max()), "invalid partition cut count");
    const int ranks = static_cast<int>(cuts.size() - 1);
    std::vector<int64_t> rows, destinations, images;
    {
        py::gil_scoped_release release;
        for (int destination = 0; destination < ranks; ++destination)
            for (py::ssize_t i = 0; i < positions.shape(0); ++i) {
                const auto shifts = partition.halo_images_with_cuts(
                    {values[3 * i], values[3 * i + 1], values[3 * i + 2]},
                    axis, lower, upper, cuts, destination, cutoff,
                    std::min(max_images, max_nodes - static_cast<int64_t>(rows.size())));
                neighbor_search::require_search(shifts.size() <= static_cast<size_t>(max_nodes) - rows.size(),
                                                "resource limit exceeded: halo target-image nodes");
                for (const auto& shift : shifts) {
                    rows.push_back(i);
                    destinations.push_back(destination);
                    images.insert(images.end(), shift.begin(), shift.end());
                }
            }
    }
    py::array_t<int64_t> row_array(static_cast<py::ssize_t>(rows.size()));
    py::array_t<int64_t> destination_array(static_cast<py::ssize_t>(destinations.size()));
    py::array_t<int64_t> image_array(std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows.size()), 3});
    std::copy(rows.begin(), rows.end(), row_array.mutable_data());
    std::copy(destinations.begin(), destinations.end(), destination_array.mutable_data());
    std::copy(images.begin(), images.end(), image_array.mutable_data());
    return py::make_tuple(std::move(row_array), std::move(destination_array), std::move(image_array));
}

py::tuple pair_outputs(const neighbor_search::PairBuffers& pairs, int64_t threads) {
    const py::ssize_t count = static_cast<py::ssize_t>(pairs.pair_count);
    py::array_t<int64_t> indices(std::vector<py::ssize_t>{count, 2});
    py::array_t<int32_t> shifts(std::vector<py::ssize_t>{count, 3});
    {
        py::gil_scoped_release release;
        neighbor_search::copy_pair_buffers(pairs,
            {indices.mutable_data(), static_cast<size_t>(2 * count)},
            {shifts.mutable_data(), static_cast<size_t>(3 * count)}, threads);
    }
    py::dict diagnostics;
    diagnostics["candidates"] = pairs.candidates;
    diagnostics["exact_resolutions"] = pairs.exact_resolutions;
    diagnostics["brute_force_sources"] = pairs.brute_force_sources;
    diagnostics["cell_list_sources"] = pairs.cell_list_sources;
    diagnostics["target_nodes"] = pairs.target_nodes;
    diagnostics["edges"] = pairs.pair_count;
    return py::make_tuple(std::move(indices), std::move(shifts), std::move(diagnostics));
}

py::tuple search_images(
    const py::array& sources, const py::array& source_ids, const py::array& source_wraps,
    const py::array& targets, const py::array& target_ids, const py::array& target_wraps,
    const py::array& target_images, const py::array& cell,
    double cutoff, bool half_list, bool include_self, const std::string& algorithm,
    int64_t threads, int64_t max_nodes, int64_t max_edges) {
    const neighbor_search::robust::FloatingEnvironment environment;
    neighbor_search::require_input(sources.dtype().is(targets.dtype()) && sources.dtype().is(cell.dtype()),
                                  "source, target and cell floating dtypes must agree");
    neighbor_search::require_input(source_ids.ndim() == 1 && target_ids.ndim() == 1,
                                  "global IDs must have shape (N,)");
    for (const py::array* array : {&source_wraps, &target_wraps, &target_images})
        neighbor_search::require_input(array->ndim() == 2 && array->shape(1) == 3,
                                      "wraps and images must have shape (N, 3)");
    neighbor_search::require_input(cell.ndim() == 2 && cell.shape(0) == 3 && cell.shape(1) == 3,
                                  "cell must have shape (3, 3)");
    const auto source_values = floating_values(sources);
    const auto target_values = floating_values(targets);
    const auto cell_values = floating_values(cell);
    std::array<double, 9> cell_data;
    std::copy(cell_values.begin(), cell_values.end(), cell_data.begin());
    const auto source_id_values = checked_span<int64_t>(source_ids, "source_ids");
    const auto target_id_values = checked_span<int64_t>(target_ids, "target_ids");
    const auto source_wrap_values = checked_span<int64_t>(source_wraps, "source_wraps");
    const auto target_wrap_values = checked_span<int64_t>(target_wraps, "target_wraps");
    const auto image_values = checked_span<int64_t>(target_images, "target_images");
    neighbor_search::PairBuffers output;
    {
        py::gil_scoped_release release;
        output = neighbor_search::search_explicit_images_cpu(
            source_values, source_id_values, source_wrap_values,
            target_values, target_id_values, target_wrap_values, image_values,
            cell_data, cutoff, neighbor_search::pair_mode(half_list, include_self),
            neighbor_search::parse_algorithm(algorithm), threads,
            {0, max_nodes, max_edges});
    }
    return pair_outputs(output, threads);
}

}  // namespace

void bind_robust(py::module_& module) {
    using neighbor_search::robust::Partition;
    py::class_<Partition>(module, "_Partition")
        .def(py::init([](const py::array& cell, const py::array& pbc) {
            const neighbor_search::robust::FloatingEnvironment environment;
            neighbor_search::require_input(cell.ndim() == 2 && cell.shape(0) == 3 && cell.shape(1) == 3,
                                          "cell must have shape (3, 3)");
            neighbor_search::require_input(pbc.ndim() == 1 && pbc.size() == 3,
                                          "pbc must have shape (3,)");
            const auto values = floating_values(cell);
            checked_span<bool>(pbc, "pbc");
            // NumPy bool arrays can contain noncanonical nonzero bytes. Read
            // their logical truth without loading an invalid C++ bool object.
            const auto* flags = static_cast<const uint8_t*>(pbc.data());
            std::array<double, 9> matrix;
            std::copy(values.begin(), values.end(), matrix.begin());
            return Partition(matrix, {flags[0] != 0, flags[1] != 0, flags[2] != 0});
        }))
        .def("transform", &transform)
        .def("owners", &owners)
        .def("owners_with_cuts", &owners_with_cuts)
        .def("halo_schedule", &halo_schedule)
        .def("halo_schedule_with_cuts", &halo_schedule_with_cuts)
        .def_property_readonly("basis", [](const Partition& partition) { return partition.basis(); })
        .def_property_readonly("inverse_bounds", [](const Partition& partition) {
            const neighbor_search::robust::FloatingEnvironment environment;
            std::array<std::array<std::array<double, 2>, 3>, 3> result;
            for (int c = 0; c < 3; ++c) for (int a = 0; a < 3; ++a) {
                const auto value = partition.inverse_bounds()[c][a];
                result[c][a] = {outward_double(value.lo, false), outward_double(value.hi, true)};
            }
            return result;
        });
    module.def("_search_images", &search_images,
        py::arg("sources"), py::arg("source_ids"), py::arg("source_wraps"),
        py::arg("targets"), py::arg("target_ids"), py::arg("target_wraps"),
        py::arg("target_images"), py::arg("cell"), py::arg("cutoff"),
        py::arg("half_list") = false, py::arg("include_self") = false,
        py::arg("algorithm") = "auto", py::arg("cpu_threads") = 1,
        py::arg("max_nodes") = neighbor_search::SearchBudget{}.nodes,
        py::arg("max_edges") = neighbor_search::SearchBudget{}.edges);
}
