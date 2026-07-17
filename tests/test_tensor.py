import numpy as np
import pytest

import tensednet as tn
from tensednet import nn, optim

rng = np.random.default_rng(0)


def numeric_grad(f, x, eps=1e-2):
    # the slow but honest way to get gradients
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        hi = f(x)
        x[i] = old - eps
        lo = f(x)
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


@pytest.mark.parametrize("op, sa, sb", [
    (lambda a, b: a + b, (2, 3), (3,)),
    (lambda a, b: a - b, (2, 1), (1, 3)),
    (lambda a, b: a * b, (2, 3), (2, 3)),
    (lambda a, b: a @ b, (2, 3), (3, 4)),
    (lambda a, b: a @ b, (2, 2, 3), (3, 2)),
    (lambda a, b: a @ b, (2, 1, 2, 3), (3, 3, 2)),
])
def test_binary_ops(op, sa, sb):
    a = rng.uniform(-1, 1, sa).astype(np.float32)
    b = rng.uniform(-1, 1, sb).astype(np.float32)
    ta, tb = tn.Tensor(a, True), tn.Tensor(b, True)

    out = op(ta, tb)
    np.testing.assert_allclose(out.data, op(a, b), rtol=1e-5)

    out.sum().backward()
    f = lambda _: float(op(a.astype(np.float64), b.astype(np.float64)).sum())
    np.testing.assert_allclose(ta.grad, numeric_grad(f, a), atol=1e-3)
    np.testing.assert_allclose(tb.grad, numeric_grad(f, b), atol=1e-3)


def test_relu_and_mean():
    x = tn.Tensor([-1.0, 2.0, 3.0, -4.0], requires_grad=True)
    y = x.relu().mean()
    assert y.item() == pytest.approx(1.25)
    y.backward()
    np.testing.assert_allclose(x.grad, [0, 0.25, 0.25, 0])


def test_backward_twice_accumulates_only_leafs():
    x = tn.Tensor([3.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    y.backward()
    np.testing.assert_allclose(x.grad, [12.0])


def test_errors():
    with pytest.raises(RuntimeError):
        tn.Tensor.ones([2, 3]) + tn.Tensor.ones([3, 2])
    with pytest.raises(RuntimeError):
        tn.Tensor.ones([2, 3]) @ tn.Tensor.ones([2, 3])
    with pytest.raises(RuntimeError):
        tn.Tensor.ones([2], requires_grad=True).backward()


def test_xor_learns():
    tn.manual_seed(42)
    x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = tn.Tensor([[0], [1], [1], [0]])
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    assert len(model.parameters()) == 4
    opt = optim.SGD(model.parameters(), lr=0.1)

    for _ in range(2000):
        loss = nn.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert loss.item() < 0.01
