#include <cuda_soa.hpp>
#include <tonari/cuda.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;
namespace {

template <class T> using Array = py::array_t<T, py::array::c_style>;

template <class T> std::span<const T> view(const Array<T>& array) {
    return {array.data(), static_cast<std::size_t>(array.size())};
}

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

struct PyDeviceArray {
    using Storage =
        std::variant<tonari::DeviceArray<float>, tonari::DeviceArray<double>,
                     tonari::DeviceArray<std::int64_t>, tonari::DeviceArray<std::int32_t>>;
    Storage storage;
    std::vector<py::ssize_t> shape;

    template <class U>
    PyDeviceArray(tonari::DeviceArray<U>&& arr, std::vector<py::ssize_t> dims)
        : storage(std::move(arr)), shape(std::move(dims)) {}

    PyDeviceArray(const PyDeviceArray&) = delete;
    PyDeviceArray& operator=(const PyDeviceArray&) = delete;
    PyDeviceArray(PyDeviceArray&&) noexcept = default;
    PyDeviceArray& operator=(PyDeviceArray&&) noexcept = default;

    std::size_t size() const {
        return std::visit([](const auto& a) { return a.size(); }, storage);
    }
    std::size_t nbytes() const {
        return std::visit([](const auto& a) { return a.size_bytes(); }, storage);
    }
    int device() const {
        return std::visit([](const auto& a) { return a.device(); }, storage);
    }
    void* stream_ptr() const {
        return std::visit([](const auto& a) -> void* { return static_cast<void*>(a.stream()); },
                          storage);
    }
    std::uintptr_t data_ptr() const {
        return std::visit([](const auto& a) { return reinterpret_cast<std::uintptr_t>(a.data()); },
                          storage);
    }
    const char* typestr() const {
        return std::visit(
            []<class U>(const tonari::DeviceArray<U>&) -> const char* {
                if constexpr (std::is_same_v<U, float>) {
                    return "<f4";
                } else if constexpr (std::is_same_v<U, double>) {
                    return "<f8";
                } else if constexpr (std::is_same_v<U, std::int64_t>) {
                    return "<i8";
                } else {
                    return "<i4";
                }
            },
            storage);
    }
    py::tuple py_shape() const {
        py::tuple out(shape.size());
        for (std::size_t i = 0; i < shape.size(); ++i) {
            out[i] = shape[i];
        }
        return out;
    }
    py::dtype py_dtype() const { return py::dtype::from_args(py::str(typestr())); }
    py::array to_numpy() const {
        return std::visit(
            [&]<class U>(const tonari::DeviceArray<U>& a) -> py::array {
                if (a.empty()) {
                    return py::array_t<U>(shape);
                }
                tonari::cuda_detail::HostBuffer<U> buf;
                {
                    py::gil_scoped_release release;
                    buf = tonari::cuda_detail::copy_device_array_to_host_buffer(a);
                }
                return wrap_host_buffer(std::move(buf), shape);
            },
            storage);
    }
    py::dict cuda_array_interface() const {
        py::dict d;
        d["shape"] = py_shape();
        d["typestr"] = py::str(typestr());
        d["data"] = py::make_tuple(size() == 0 ? std::uintptr_t{0} : data_ptr(), false);
        d["version"] = 3;
        return d;
    }
};

template <class U> PyDeviceArray upload_to_device(const Array<U>& array, int device) {
    std::vector<py::ssize_t> dims(static_cast<std::size_t>(array.ndim()));
    for (py::ssize_t i = 0; i < array.ndim(); ++i) {
        dims[static_cast<std::size_t>(i)] = array.shape(i);
    }
    const auto span = view(array);
    tonari::DeviceArray<U> dev;
    {
        py::gil_scoped_release release;
        dev = tonari::to_device<U>(span, device);
    }
    return PyDeviceArray(std::move(dev), std::move(dims));
}

py::tuple download_device_arrays(const py::sequence& arrays) {
    const std::size_t n = py::len(arrays);
    if (n == 0) {
        return py::tuple(0);
    }
    using HostVariant = std::variant<std::monostate, tonari::cuda_detail::HostBuffer<float>,
                                     tonari::cuda_detail::HostBuffer<double>,
                                     tonari::cuda_detail::HostBuffer<std::int64_t>,
                                     tonari::cuda_detail::HostBuffer<std::int32_t>>;
    std::vector<const PyDeviceArray*> refs(n);
    std::vector<HostVariant> bufs(n);
    std::vector<tonari::cuda_detail::BatchDownloadItem> items;
    items.reserve(n);

    int common_device = -1;
    void* common_stream = nullptr;
    bool same_stream = true;
    for (std::size_t i = 0; i < n; ++i) {
        refs[i] = &arrays[i].cast<const PyDeviceArray&>();
        if (refs[i]->size() > 0) {
            if (common_device < 0) {
                common_device = refs[i]->device();
                common_stream = refs[i]->stream_ptr();
            } else if (refs[i]->device() != common_device ||
                       refs[i]->stream_ptr() != common_stream) {
                same_stream = false;
            }
        }
    }
    if (!same_stream) {
        py::tuple out(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = refs[i]->to_numpy();
        }
        return out;
    }
    if (common_device >= 0) {
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < n; ++i) {
            std::visit(
                [&]<class U>(const tonari::DeviceArray<U>& a) {
                    if (a.empty()) {
                        return;
                    }
                    auto buf = tonari::cuda_detail::allocate_host_buffer<U>(a.size());
                    items.push_back(tonari::cuda_detail::BatchDownloadItem{
                        a.data(), buf.data(), a.size_bytes(), buf.is_pinned()});
                    bufs[i] = std::move(buf);
                },
                refs[i]->storage);
        }
        tonari::cuda_detail::download_device_batch(items, common_device, common_stream);
    }
    py::tuple out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::visit(
            [&]<class U>(const tonari::DeviceArray<U>& a) -> py::array {
                if (a.empty()) {
                    return py::array_t<U>(refs[i]->shape);
                }
                auto& h = std::get<tonari::cuda_detail::HostBuffer<U>>(bufs[i]);
                return wrap_host_buffer(std::move(h), refs[i]->shape);
            },
            refs[i]->storage);
    }
    return out;
}

template <tonari::Coordinate T>
py::tuple search_host(const Array<T>& positions, const Array<std::int64_t>& offsets,
                      const Array<T>& cells, const Array<std::uint8_t>& pbc, double cutoff,
                      tonari::Algorithm algorithm, bool tensor_core, bool half_list,
                      bool include_self, bool vectors, bool distances, tonari::Ordering ordering,
                      tonari::SearchBudget budget, int cuda_device) {
    const tonari::BatchView<T> batch{view(positions), view(offsets), view(cells), view(pbc)};
    const tonari::SearchOptions options{cutoff,  algorithm, tensor_core, half_list, include_self,
                                        vectors, distances, ordering,    budget};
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
                          std::move(shifts), std::move(output_vectors), std::move(output_distances),
                          soa.diagnostics);
}

template <tonari::Coordinate T>
py::tuple search_device(std::uintptr_t pos_ptr, std::size_t n_atoms,
                        const Array<std::int64_t>& offsets, const Array<T>& cells,
                        const Array<std::uint8_t>& pbc, double cutoff, tonari::Algorithm algorithm,
                        bool tensor_core, bool half_list, bool include_self, bool vectors,
                        bool distances, tonari::Ordering ordering, tonari::SearchBudget budget,
                        int cuda_device, std::uintptr_t stream_ptr) {
    const auto* dev_pos = reinterpret_cast<const T*>(pos_ptr);
    const tonari::BatchView<T> batch{std::span<const T>(dev_pos, 3U * n_atoms), view(offsets),
                                     view(cells), view(pbc)};
    const tonari::SearchOptions options{cutoff,  algorithm, tensor_core, half_list, include_self,
                                        vectors, distances, ordering,    budget};
    auto* stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    tonari::DeviceNeighborList<T> res;
    {
        py::gil_scoped_release release;
        res = tonari::neighbor_list_device<T>(
            batch, options,
            tonari::CudaExecution{cuda_device, stream, tonari::PositionMemory::device});
    }
    const auto count = static_cast<py::ssize_t>(res.edge_count);
    res.structure.detach_stream();
    res.source.detach_stream();
    res.target.detach_stream();
    res.shifts.detach_stream();
    res.vectors.detach_stream();
    res.distances.detach_stream();
    auto structures = PyDeviceArray(std::move(res.structure), {count});
    auto sources = PyDeviceArray(std::move(res.source), {count});
    auto targets = PyDeviceArray(std::move(res.target), {count});
    auto shifts = PyDeviceArray(std::move(res.shifts), {count, py::ssize_t{3}});
    py::object out_vectors = py::none();
    if (vectors) {
        out_vectors = py::cast(PyDeviceArray(std::move(res.vectors), {count, py::ssize_t{3}}));
    }
    py::object out_distances = py::none();
    if (distances) {
        out_distances = py::cast(PyDeviceArray(std::move(res.distances), {count}));
    }
    return py::make_tuple(std::move(structures), std::move(sources), std::move(targets),
                          std::move(shifts), std::move(out_vectors), std::move(out_distances),
                          res.diagnostics);
}

template <tonari::Coordinate T> void bind_search(py::module_& module) {
    module.def("search", &search_host<T>, py::arg("positions").noconvert(),
               py::arg("offsets").noconvert(), py::arg("cells").noconvert(),
               py::arg("pbc").noconvert(), py::arg("cutoff"), py::arg("algorithm"),
               py::arg("tensor_core"), py::arg("half_list"), py::arg("include_self"),
               py::arg("vectors"), py::arg("distances"), py::arg("ordering"), py::arg("budget"),
               py::arg("cuda_device"));
    module.def("search_device", &search_device<T>, py::arg("pos_ptr"), py::arg("n_atoms"),
               py::arg("offsets").noconvert(), py::arg("cells").noconvert(),
               py::arg("pbc").noconvert(), py::arg("cutoff"), py::arg("algorithm"),
               py::arg("tensor_core"), py::arg("half_list"), py::arg("include_self"),
               py::arg("vectors"), py::arg("distances"), py::arg("ordering"), py::arg("budget"),
               py::arg("cuda_device"), py::arg("stream_ptr") = std::uintptr_t{0});
}

} // namespace

PYBIND11_MODULE(_native, module) {
    Py_AtExit([]() { tonari::cuda_detail::shutdown_pinned_host_pool(); });
    module.def("clear_pinned_pool", &tonari::cuda_detail::clear_pinned_host_pool);
    module.def("download_device_arrays", &download_device_arrays, py::arg("arrays"));
    module.def(
        "pointer_device",
        [](std::uintptr_t ptr) -> int {
            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(ptr));
            if (err != cudaSuccess) {
                cudaGetLastError();
                throw tonari::InputError(
                    "GPU-resident positions pointer is not a valid CUDA pointer");
            }
            if (attr.type != cudaMemoryTypeDevice) {
                throw tonari::InputError(
                    "GPU-resident positions must reside in CUDA device memory");
            }
            return attr.device;
        },
        py::arg("ptr"));
    py::class_<PyDeviceArray>(module, "DeviceArray")
        .def_property_readonly("shape", &PyDeviceArray::py_shape)
        .def_property_readonly("ndim", [](const PyDeviceArray& a) { return a.shape.size(); })
        .def_property_readonly("size", &PyDeviceArray::size)
        .def_property_readonly("nbytes", &PyDeviceArray::nbytes)
        .def_property_readonly("device", &PyDeviceArray::device)
        .def_property_readonly("data_ptr", &PyDeviceArray::data_ptr)
        .def_property_readonly("dtype", &PyDeviceArray::py_dtype)
        .def_property_readonly("__cuda_array_interface__", &PyDeviceArray::cuda_array_interface)
        .def("__len__",
             [](const PyDeviceArray& a) { return a.shape.empty() ? py::ssize_t{0} : a.shape[0]; })
        .def("to_numpy", &PyDeviceArray::to_numpy);
    module.def("to_device", &upload_to_device<float>, py::arg("array").noconvert(),
               py::arg("device") = 0);
    module.def("to_device", &upload_to_device<double>, py::arg("array").noconvert(),
               py::arg("device") = 0);
    module.def("to_device", &upload_to_device<std::int64_t>, py::arg("array").noconvert(),
               py::arg("device") = 0);
    module.def("to_device", &upload_to_device<std::int32_t>, py::arg("array").noconvert(),
               py::arg("device") = 0);

    py::register_exception<tonari::InputError>(module, "InputError", PyExc_ValueError);
    py::register_exception<tonari::SearchError>(module, "SearchError", PyExc_RuntimeError);

    py::enum_<tonari::Algorithm>(module, "Algorithm")
        .value("auto", tonari::Algorithm::automatic)
        .value("brute_force", tonari::Algorithm::brute_force)
        .value("cell_list", tonari::Algorithm::cell_list);
    py::enum_<tonari::Ordering>(module, "Ordering")
        .value("unspecified", tonari::Ordering::unspecified)
        .value("source", tonari::Ordering::source)
        .value("lexicographic", tonari::Ordering::lexicographic);

    const tonari::SearchBudget defaults;
    auto parse_budget_u64 = [](const py::handle& obj, const char* name) -> std::uint64_t {
        if (PyBool_Check(obj.ptr()) || !PyLong_Check(obj.ptr())) {
            throw tonari::InputError(std::string("SearchBudget.") + name +
                                     " must be a nonnegative integer");
        }
        int overflow = 0;
        const unsigned long long val = PyLong_AsUnsignedLongLong(obj.ptr());
        if (val == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            PyErr_Clear();
            throw tonari::InputError(std::string("SearchBudget.") + name +
                                     " must be in [0, 2^64 - 1]");
        }
        (void)overflow;
        return static_cast<std::uint64_t>(val);
    };
    py::class_<tonari::SearchBudget>(module, "SearchBudget")
        .def(py::init([parse_budget_u64](py::object images, py::object nodes, py::object edges) {
                 return tonari::SearchBudget{parse_budget_u64(images, "images"),
                                             parse_budget_u64(nodes, "nodes"),
                                             parse_budget_u64(edges, "edges")};
             }),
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
