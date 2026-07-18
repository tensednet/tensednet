# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-18

First release.

### Added
- `Tensor` (float32, CPU) with creation helpers and NumPy interop
- `+`, `-`, `*` with broadcasting, `@` / `matmul` with batch dims, `relu`, `sum`, `mean`
- Reverse mode autograd with `backward()` and `zero_grad()`
- `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Sequential`, `nn.mse_loss`
- `optim.SGD`
- pybind11 bindings and `pip install .` support
- Tests, XOR and regression examples, README and usage guide

[0.1.0]: https://github.com/tensednet/tensednet/releases/tag/v0.1.0
