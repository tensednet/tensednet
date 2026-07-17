#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <cstdlib>
#include "tensednet/tensor.h"

namespace py = pybind11;
using tensednet::Tensor;

// forcecast = give me anything (lists, float64, ints) n i'll make it float32
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

static std::vector<py::ssize_t> np_shape(const Tensor& t) {
    return std::vector<py::ssize_t>(t.shape().begin(), t.shape().end());
}

// copies the data out, so messing with the numpy array won't mess with the tensor
static FloatArray to_numpy(const Tensor& t, const std::vector<float>& values) {
    return FloatArray(np_shape(t), values.data());
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "tensednet c++ core";

    m.def("manual_seed", [](unsigned int seed) { std::srand(seed); });

    py::class_<Tensor>(m, "Tensor")
        .def(py::init([](FloatArray arr, bool requires_grad) {
            std::vector<int64_t> shape(arr.shape(), arr.shape() + arr.ndim());
            std::vector<float> data(arr.data(), arr.data() + arr.size());
            return Tensor(std::move(data), std::move(shape), requires_grad);
        }), py::arg("data"), py::arg("requires_grad") = false)

        .def_static("zeros", &Tensor::zeros, py::arg("shape"), py::arg("requires_grad") = false)
        .def_static("ones", &Tensor::ones, py::arg("shape"), py::arg("requires_grad") = false)
        .def_static("rand", &Tensor::rand, py::arg("shape"), py::arg("requires_grad") = false)

        .def_property_readonly("shape", [](const Tensor& t) { return py::tuple(py::cast(t.shape())); })
        .def_property_readonly("ndim", &Tensor::ndim)
        .def_property("requires_grad", &Tensor::requires_grad, &Tensor::set_requires_grad)
        .def_property_readonly("data", [](const Tensor& t) { return to_numpy(t, t.data()); })
        .def_property_readonly("grad", [](const Tensor& t) -> py::object {
            if (!t.has_grad()) return py::none();
            return to_numpy(t, t.grad());
        })

        .def("numel", &Tensor::numel)
        .def("item", [](const Tensor& t) {
            if (t.numel() != 1) throw std::runtime_error("item() only works on 1 element, got " + t.shape_str());
            return t.data_ptr()[0];
        })

        .def(py::self + py::self)
        .def(py::self - py::self)
        .def(py::self * py::self)
        .def("__matmul__", &Tensor::matmul, py::is_operator())
        .def("matmul", &Tensor::matmul)
        .def("relu", &Tensor::relu)
        .def("sum", &Tensor::sum)
        .def("mean", &Tensor::mean)

        .def("add_", [](Tensor& t, FloatArray delta, float alpha) {
            t.add_(std::vector<float>(delta.data(), delta.data() + delta.size()), alpha);
        }, py::arg("delta"), py::arg("alpha") = 1.0f)
        .def("backward", &Tensor::backward)
        .def("zero_grad", &Tensor::zero_grad)

        .def("__repr__", [](const Tensor& t) {
            return "Tensor(shape=" + t.shape_str() + ", requires_grad=" + (t.requires_grad() ? "True" : "False") + ")";
        });
}
