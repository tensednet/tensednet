# Usage

A quick tour of what tensednet can do right now. Everything here is float32 and runs on the CPU.

```python
import tensednet as tn
from tensednet import nn, optim
```

## Tensors

### Creating them

```python
a = tn.Tensor([[1, 2, 3], [4, 5, 6]])         # from a list (or a numpy array)
b = tn.Tensor([1, 2, 3], requires_grad=True)  # track gradients for this one

z = tn.Tensor.zeros([2, 3])
o = tn.Tensor.ones([2, 3])
r = tn.Tensor.rand([2, 3])                    # uniform in [0, 1)

tn.manual_seed(42)                            # same random numbers every run
```

Anything you pass in gets converted to float32.

### Looking at them

```python
a = tn.Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

a.shape          # (2, 3)
a.ndim           # 2
a.numel()        # 6
a.requires_grad  # True
a.data           # numpy array (a copy, so editing it won't touch the tensor)
a.grad           # None until you call backward()
```

`.item()` turns a one element tensor into a python float, handy for printing the loss.

## Math

```python
x = tn.Tensor([[1.0, 2.0], [3.0, 4.0]])
y = tn.Tensor([[10.0, 20.0], [30.0, 40.0]])

x + y            # element wise add
x - y            # subtract
x * y            # element wise multiply (not matmul!)
x @ y            # matrix multiplication, same as x.matmul(y)

x.relu()         # max(0, x)
x.sum()          # one element tensor
x.mean()
```

### Broadcasting

`+`, `-` and `*` follow numpy's broadcasting rules, so adding a bias to a batch just works:

```python
batch = tn.Tensor.ones([4, 3])
bias = tn.Tensor([1.0, 2.0, 3.0])
(batch + bias).shape   # (4, 3)
```

Shapes that can't be broadcasted raise a `RuntimeError`.

### Batched matmul

`@` works on tensors with 2 or more dims. Everything before the last two dims is treated as a batch, and batch dims are broadcasted too:

```python
a = tn.Tensor.ones([8, 2, 3])
b = tn.Tensor.ones([3, 4])
(a @ b).shape          # (8, 2, 4)
```

## Autograd

Mark the tensors you want gradients for with `requires_grad=True`, do some math, and call `backward()` on the final scalar:

```python
w = tn.Tensor([[0.5], [1.0]], requires_grad=True)
x = tn.Tensor([[1.0, 2.0]])

loss = ((x @ w) - tn.Tensor([[1.0]])).sum()
loss.backward()

w.grad    # [[1.], [2.]]

w.zero_grad()
w.grad    # None again
```

A few things worth knowing:

- `backward()` only works on a **scalar** (one element) tensor, so call `.sum()` or `.mean()` first.
- Gradients **accumulate** on tensors you created yourself (like weights). Call `zero_grad()` between steps (like in the snippet above), otherwise they pile up.
- Intermediate results are reset on every `backward()`, so calling it twice doesn't double count them.
- Want to know how this works inside? Read [Chain Rule Goes Brrr: How Autograd Works in TensedNet](https://vintellx.com/blog/autograd-math).

## Building models

### Layers

| Layer | What it does |
|---|---|
| `nn.Linear(in, out)` | `x @ weight + bias`, input shape `(N, in)` |
| `nn.ReLU()` | `max(0, x)` |
| `nn.Sequential(*layers)` | runs layers one after another |

```python
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)

out = model(tn.Tensor.rand([5, 2]))   # shape (5, 1)
len(model.parameters())               # 4 -> weight + bias for each Linear
```

`nn.Linear(in, out, bias=False)` skips the bias. Weights start as small random numbers in `[-1/sqrt(in), 1/sqrt(in)]`.

### Your own module

Subclass `nn.Module`, put layers on `self` and write `forward`. `parameters()` finds every layer you stored, even inside lists:

```python
class TwoLayer(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(2, 8)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

model = TwoLayer()
len(model.parameters())   # 4
```

### Loss

```python
pred = tn.Tensor([[1.0], [2.0]])
target = tn.Tensor([[0.0], [2.0]])

loss = nn.mse_loss(pred, target)   # mean of (pred - target)^2
loss.item()                        # 0.5
```

`pred` and `target` must have the same shape.

## Training

`optim.SGD` takes the parameters and a learning rate. The loop is always the same four steps:

```python
x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = tn.Tensor([[0], [1], [1], [0]])
model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))

opt = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(1000):
    loss = nn.mse_loss(model(x), y)   # 1. forward
    opt.zero_grad()                   # 2. clear old gradients
    loss.backward()                   # 3. backward
    opt.step()                        # 4. w = w - lr * grad
```

## Examples

Both live in the [`examples/`](../examples) folder:

- `examples/xor.py`: the hello world of neural nets, learns XOR.
- `examples/regression.py`: a small network learns `y = x^2` and is tested on points it hasn't seen.

```bash
python examples/regression.py
```

```
epoch    0  loss 0.182424
epoch 3000  loss 0.000158
x = -0.90   pred =  0.813   true =  0.810
x =  0.80   pred =  0.659   true =  0.640
```

The random numbers come from C's `rand()`, which differs between operating systems, so your exact values will be a bit different. The loss should still drop by around two orders of magnitude.

## Good to know

- No GPU, no other dtypes, no `reshape`/views, no `no_grad` yet.
- `p.add_(delta, alpha)` updates a tensor in place (that's what SGD uses). Don't do it between a forward pass and its `backward()`, the gradients will be wrong.
- `.data` and `.grad` give you numpy copies, so changing them does nothing to the tensor.
