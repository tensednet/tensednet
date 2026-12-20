# TensedNet

[![PyPI](https://img.shields.io/pypi/v/tensednet.svg)](https://pypi.org/project/tensednet/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://pypi.org/project/tensednet/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A deep learning framework written from scratch in C++, usable from Python through pybind11.

It's tiny (v0.1.0), but it can train a neural network end to end, autograd and all, and it doesn't segfault (on a good day).

## Install

```bash
pip install tensednet
```

Prebuilt wheels are available for Python 3.9 to 3.15 on Linux (x86_64), macOS (Intel and Apple Silicon) and Windows (64 bit). Anything else gets built from source, so you'll need a C++17 compiler. More in the [installation guide](https://github.com/tensednet/tensednet/wiki/Installation).

## Quick start

The hello world of neural nets, learning XOR:

```python
import tensednet as tn
from tensednet import nn, optim

x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = tn.Tensor([[0], [1], [1], [0]])

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(2000):
    loss = nn.mse_loss(model(x), y)   # forward
    opt.zero_grad()                   # clear old gradients
    loss.backward()                   # backward
    opt.step()                        # go downhill

print(model(x).data.round(2).ravel())   # [0. 1. 1. 0.]
```

### Another one: learn y = x²

A slightly bigger network fits a curve and is then tested on points it never saw (full script in [`examples/regression.py`](examples/regression.py)):

```python
import numpy as np
import tensednet as tn
from tensednet import nn, optim

tn.manual_seed(0)

xs = np.linspace(-1, 1, 64, dtype=np.float32).reshape(-1, 1)
x, y = tn.Tensor(xs), tn.Tensor(xs ** 2)

model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.05)

for epoch in range(3001):
    loss = nn.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

test = np.array([[-0.9], [0.3], [0.8]], dtype=np.float32)
print(model(tn.Tensor(test)).data.ravel())   # close to [0.81, 0.09, 0.64]
```

## What's in here

- `Tensor` (float32, CPU) with reverse mode autograd
- `+ - *` with broadcasting, `@` / `matmul` with batch dims
- `relu`, `sum`, `mean`
- `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Sequential`, `nn.mse_loss`
- `optim.SGD`

## Docs

- [Usage guide](docs/usage.md): a quick tour of everything above
- [Wiki](https://github.com/tensednet/tensednet/wiki): getting started, API reference, how it works inside, FAQ
- [Changelog](CHANGELOG.md)

## Read the blogs

I write about building this thing, math included:

- [Chain Rule Goes Brrr: How Autograd Works in TensedNet](https://vintellx.com/blog/autograd-math): the chain rule to the C++ code
- [My Tensors Never Died: Hunting a shared_ptr Cycle in TensedNet](https://vintellx.com/blog/shared-ptr-leak): the memory leak that ate 6 MB per iteration

## Project layout

```text
core/
  include/tensednet/   tensor.h, tensor_impl.h
  src/tensor.cpp       the tensor, ops and autograd
  bindings/            pybind11 glue
tensednet/             the python side: nn, optim
tests/                 pytest, gradients checked numerically
examples/              xor.py, regression.py
docs/                  usage guide
```

## Not yet

No GPU, no other dtypes, no views/reshape, no conv. One thing at a time. The plan lives on the [roadmap](https://github.com/tensednet/tensednet/wiki/Roadmap).

## Development

```bash
git clone https://github.com/tensednet/tensednet.git
cd tensednet
pip install -e ".[test]"
pytest
```

After changing any C++ file, run the `pip install -e` line again to recompile. More in the [contributing guide](https://github.com/tensednet/tensednet/wiki/Contributing).

## License

MIT, see [LICENSE](LICENSE).
