<h3 align="center">
<pre>
  _____                       _ _   _      _   
 |_   _|__ _ __  ___  ___  __| | \ | | ___| |_ 
   | |/ _ \ '_ \/ __|/ _ \/ _` |  \| |/ _ \ __|
   | |  __/ | | \__ \  __/ (_| | |\  |  __/ |_ 
   |_|\___|_| |_|___/\___|\__,_|_| \_|\___|\__|
</pre>
</h3>

<p align="center">A deep learning framework written from scratch in C++, usable from Python through pybind11.</p>

<p align="center">
  <a href="https://pypi.org/project/tensednet/">
    <img src="https://img.shields.io/pypi/v/tensednet.svg" alt="PyPI">
  </a>
  <a href="https://pypi.org/project/tensednet/">
    <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python">
  </a>
  <a href="https://github.com/tensednet/tensednet/blob/master/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
  </a>
</p>

<h3 align="center">
  Quick Links:
  [<a href="https://github.com/tensednet/tensednet/wiki/Installation">Installation</a>]
  [<a href="docs/usage.md">Usage Guide</a>]
  [<a href="https://github.com/tensednet/tensednet/wiki">Wiki</a>]
  [<a href="https://github.com/tensednet/tensednet/wiki/Roadmap">Roadmap</a>]
</h3>

> "Tiny (v0.1.0), end to end autograd, and doesn't segfault (on a good day)."

**TensedNet** is a compact deep learning engine built from scratch in C++17 and exposed to Python via `pybind11`. It trains neural networks end to end with reverse mode autograd, broadcasting arithmetic, batched matrix multiplication, and familiar `nn` / `optim` modules without pulling in a heavy runtime.

## Install

```bash
pip install tensednet
```

Prebuilt wheels cover **Python 3.9 to 3.15** on Linux (`x86_64`), macOS (Intel and Apple Silicon), and Windows (64 bit). Anything else builds from source and needs a C++17 compiler. See the [installation guide](https://github.com/tensednet/tensednet/wiki/Installation).

## Quick Start

<details>
<summary><strong>Example 1: Learning XOR</strong></summary>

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

</details>

<details open>
<summary><strong>Example 2: Fitting <code>y = x²</code></strong></summary>

A slightly deeper network trained on `[-1, 1]` and checked on unseen inputs (full script in [`examples/regression.py`](examples/regression.py)):

```python
import numpy as np
import tensednet as tn
from tensednet import nn, optim

tn.manual_seed(0)

xs = np.linspace(-1, 1, 64, dtype=np.float32).reshape(-1, 1)
x, y = tn.Tensor(xs), tn.Tensor(xs ** 2)

model = nn.Sequential(
    nn.Linear(1, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 1),
)
opt = optim.SGD(model.parameters(), lr=0.05)

for epoch in range(3001):
    loss = nn.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

test = np.array([[-0.9], [0.3], [0.8]], dtype=np.float32)
print(model(tn.Tensor(test)).data.ravel())   # close to [0.81, 0.09, 0.64]
```

</details>

## What's Inside

| Layer | Status | Details |
| :--- | :--- | :--- |
| Tensor & autograd | Ready | `float32` CPU `Tensor` with reverse mode autograd |
| Math ops | Ready | `+`, `-`, `*` with broadcasting; `@` / `matmul` with batch dims; `relu`, `sum`, `mean` |
| Neural net API | Ready | `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Sequential`, `nn.mse_loss` |
| Optimizer | Ready | `optim.SGD` |
| GPU & extra dtypes | Planned | No CUDA/Metal yet, no `float16`/`bfloat16`/`float64` |
| Layout & convs | Planned | No views/reshape, no convolutions |

Track priorities on the [roadmap](https://github.com/tensednet/tensednet/wiki/Roadmap).

## Docs and Writeups

- **Reference:** [Usage guide](docs/usage.md), [Wiki](https://github.com/tensednet/tensednet/wiki), [Changelog](CHANGELOG.md)
- **Autograd math:** [Chain Rule Goes Brrr: How Autograd Works in TensedNet](https://vintellx.com/blog/autograd-math)
- **Memory debugging:** [My Tensors Never Died: Hunting a shared_ptr Cycle in TensedNet](https://vintellx.com/blog/shared-ptr-leak) (the 6 MB/iter leak)

## Project Layout

```text
core/
  include/tensednet/   tensor.h, tensor_impl.h
  src/tensor.cpp       tensor, ops, and autograd
  bindings/            pybind11 glue
tensednet/             python layer: nn, optim
tests/                 pytest suite with numerical gradient checks
examples/              xor.py, regression.py
docs/                  usage guide
```

## Development

```bash
git clone [https://github.com/tensednet/tensednet.git](https://github.com/tensednet/tensednet.git)
cd tensednet
pip install -e ".[test]"
pytest
```

After editing C++ files, rerun `pip install -e ".[test]"` to rebuild. More in the [contributing guide](https://github.com/tensednet/tensednet/wiki/Contributing).

## License

MIT, see [LICENSE](LICENSE).
