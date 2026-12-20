#include <tonari/neighbor_list.hpp>
#ifdef TONARI_PYTHON_CUDA
#include <cuda_soa.hpp>
#include <tonari/cuda.hpp>
#endif

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {

template <class T> using Array = py::array_t<T, py::array::c_style>;

template <class T> std::span<const T> view(const Array<T>& array) {
    return {array.data(), static_cast<std::size_t>(array.size())};
}

#ifdef TONARI_PYTHON_CUDA
template <class U>
py::array_t<U> wrap_host_buffer(tonari::cuda_detail::HostBuffer<U>&& buf,
                                std::vector<py::ssize_t> shape) {
    if (buf.empty()) {
        return py::array_t<U>(std::move(shape));
    }
    using Buf = tonari::cuda_detail::HostBuffer<U>;
    auto owned = std::make_unique<Buf>(std::move(buf));
    U* data = owned->data();
    py::capsule owner(owned.get(), [](void* ptr) { delete static_cast<Buf*>(ptr); });
    owned.release();
    return py::array_t<U>(std::move(shape), data, owner);
}
#endif

template <tonari::Coordinate T>
py::tuple search(const Array<T>& positions, const Array<std::int64_t>& offsets,
                 const Array<T>& cells, const Array<std::uint8_t>& pbc, double cutoff,
                 tonari::Algorithm algorithm, bool half_list, bool include_self, bool vectors,
                 bool distances, tonari::Ordering ordering, tonari::SearchBudget budget,
                 std::int64_t threads, int cuda_device) {
    const tonari::BatchView<T> batch{view(positions), view(offsets), view(cells), view(pbc)};
    const tonari::SearchOptions options{cutoff,  algorithm, half_list, include_self,
                                        vectors, distances, ordering,  budget};
    if (cuda_device >= 0) {
#ifdef TONARI_PYTHON_CUDA
        tonari::cuda_detail::SoaNeighborList<T> soa;
        {
            py::gil_scoped_release release;
            soa = tonari::cuda_detail::neighbor_list_soa(batch, options,
                                                         tonari::CudaExecution{cuda_device});
        }
        const auto count = static_cast<py::ssize_t>(soa.source.size());
        auto structures = wrap_host_buffer(std::move(soa.structure), {count});
        auto sources = wrap_host_buffer(std::move(soa.source), {count});
        auto targets = wrap_host_buffer(std::move(soa.target), {count});
        auto shifts = wrap_host_buffer(std::move(soa.shifts), {count, py::ssize_t{3}});
        py::object output_vectors = py::none();
        if (vectors) {
            output_vectors = wrap_host_buffer(std::move(soa.vectors), {count, py::ssize_t{3}});
        }
        py::object output_distances = py::none();
        if (distances) {
            output_distances = wrap_host_buffer(std::move(soa.distances), {count});
        }
        return py::make_tuple(std::move(structures), std::move(sources), std::move(targets),
                              std::move(shifts), std::move(output_vectors),
                              std::move(output_distances), soa.diagnostics);
#else
        throw tonari::SearchError("this installation has no CUDA backend");
#endif
    }

    tonari::NeighborList<T> result;
    {
        py::gil_scoped_release release;
        result = tonari::neighbor_list(batch, options, tonari::CpuExecution{threads});
    }

    const auto count = static_cast<py::ssize_t>(result.edges.size());
    py::array_t<std::int64_t> structures(count), sources(count), targets(count);
    py::array_t<std::int32_t> shifts({count, py::ssize_t{3}});
    auto* structure_data = structures.mutable_data();
    auto* source_data = sources.mutable_data();
    auto* target_data = targets.mutable_data();
    auto* shift_data = shifts.mutable_data();
    for (py::ssize_t row = 0; row < count; ++row) {
        const auto& edge = result.edges[row];
        structure_data[row] = edge.structure;
        source_data[row] = edge.source;
        target_data[row] = edge.target;
        std::ranges::copy(edge.shift, shift_data + 3 * row);
    }
    py::object output_vectors = py::none();
    if (vectors) {
        py::array_t<T> array({count, py::ssize_t{3}});
        auto* data = array.mutable_data();
        for (py::ssize_t row = 0; row < count; ++row)
            std::ranges::copy(result.vectors[row], data + 3 * row);
        output_vectors = std::move(array);
    }
    py::object output_distances = py::none();
    if (distances) {
        py::array_t<T> array(count);
        std::ranges::copy(result.distances, array.mutable_data());
        output_distances = std::move(array);
    }
    return py::make_tuple(structures, sources, targets, shifts, output_vectors, output_distances,
                          result.diagnostics);
}

template <tonari::Coordinate T> void bind_search(py::module_& module) {
    module.def("search", &search<T>, py::arg("positions").noconvert(),
               py::arg("offsets").noconvert(), py::arg("cells").noconvert(),
               py::arg("pbc").noconvert(), py::arg("cutoff"), py::arg("algorithm"),
               py::arg("half_list"), py::arg("include_self"), py::arg("vectors"),
               py::arg("distances"), py::arg("ordering"), py::arg("budget"), py::arg("threads"),
               py::arg("cuda_device"));
}

} // namespace

PYBIND11_MODULE(_native, module) {
#ifdef TONARI_PYTHON_CUDA
    module.attr("cuda_enabled") = true;
    Py_AtExit([]() { tonari::cuda_detail::shutdown_pinned_host_pool(); });
    module.def("clear_pinned_pool", &tonari::cuda_detail::clear_pinned_host_pool);
#else
    module.attr("cuda_enabled") = false;
#endif
    py::register_exception<tonari::InputError>(module, "InputError", PyExc_ValueError);
    py::register_exception<tonari::SearchError>(module, "SearchError", PyExc_RuntimeError);

    py::enum_<tonari::Algorithm>(module, "Algorithm")
        .value("auto", tonari::Algorithm::automatic)
        .value("brute_force", tonari::Algorithm::brute_force)
        .value("cell_list", tonari::Algorithm::cell_list)
        .value("experimental_tensor_core", tonari::Algorithm::experimental_tensor_core);
    py::enum_<tonari::Ordering>(module, "Ordering")
        .value("unspecified", tonari::Ordering::unspecified)
        .value("source", tonari::Ordering::source)
        .value("lexicographic", tonari::Ordering::lexicographic);

    const tonari::SearchBudget defaults;
    py::class_<tonari::SearchBudget>(module, "SearchBudget")
        .def(py::init<std::int64_t, std::int64_t, std::int64_t>(),
             py::arg("images") = defaults.images, py::arg("nodes") = defaults.nodes,
             py::arg("edges") = defaults.edges)
        .def_readonly("images", &tonari::SearchBudget::images)
        .def_readonly("nodes", &tonari::SearchBudget::nodes)
        .def_readonly("edges", &tonari::SearchBudget::edges);
    py::class_<tonari::Diagnostics>(module, "Diagnostics")
        .def_readonly("candidates", &tonari::Diagnostics::candidates)
        .def_readonly("exact_resolutions", &tonari::Diagnostics::exact_resolutions)
        .def_readonly("brute_force_sources", &tonari::Diagnostics::brute_force_sources)
        .def_readonly("cell_list_sources", &tonari::Diagnostics::cell_list_sources)
        .def_readonly("tensor_core_sources", &tonari::Diagnostics::tensor_core_sources)
        .def_readonly("images", &tonari::Diagnostics::images)
        .def_readonly("target_nodes", &tonari::Diagnostics::target_nodes)
        .def_readonly("device_storage_bytes", &tonari::Diagnostics::device_storage_bytes)
        .def_readonly("device_source_bytes", &tonari::Diagnostics::device_source_bytes)
        .def_readonly("gpu_search_ns", &tonari::Diagnostics::gpu_search_ns);

    bind_search<float>(module);
    bind_search<double>(module);
}
