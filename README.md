# tensednet

A deep learning framework written from scratch in C++, usable from Python through pybind11.

v0.1.0, so it's tiny. It can train a small neural net and it doesn't segfault (on a good day).

## Install

You need Python 3.8+ and a C++17 compiler.

```bash
git clone https://github.com/tensednet/tensednet.git
cd tensednet
pip install .
```

## Usage

```python
import tensednet as tn
from tensednet import nn, optim

x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = tn.Tensor([[0], [1], [1], [0]])

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(2000):
    loss = nn.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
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

More in the [usage guide](docs/usage.md).

## What's in here

- `Tensor` (float32, CPU) with reverse mode autograd
- `+ - *` with broadcasting, `@` / `matmul` with batch dims
- `relu`, `sum`, `mean`
- `nn.Module`, `nn.Linear`, `nn.ReLU`, `nn.Sequential`, `nn.mse_loss`
- `optim.SGD`

## How autograd works

Curious how the gradients get computed? I wrote a blog on it, from the chain rule to the C++ code in here: [Chain Rule Goes Brrr: How Autograd Works in TensedNet](https://vintellx.com/blog/autograd-math)

## Not yet

No GPU, no other dtypes, no views/reshape, no conv. One thing at a time.

## Tests

```bash
pip install ".[test]"
pytest
```
