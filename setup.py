from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# metadata lives in pyproject.toml, this file only compiles the c++ part
ext = Pybind11Extension(
    "tensednet._core",
    ["core/src/tensor.cpp", "core/bindings/bindings.cpp"],
    include_dirs=["core/include"],
    depends=["core/include/tensednet/tensor.h", "core/include/tensednet/tensor_impl.h"],
    cxx_std=17,
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
