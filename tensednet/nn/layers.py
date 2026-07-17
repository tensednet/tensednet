import math

from tensednet._core import Tensor
from tensednet.nn.module import Module


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        # small random weights in [-k, k], big ones make the loss go to the moon
        k = 1.0 / math.sqrt(in_features)
        w = Tensor.rand([in_features, out_features]).data
        self.weight = Tensor((w * 2 - 1) * k, requires_grad=True)
        self.bias = Tensor.zeros([out_features], requires_grad=True) if bias else None

    def forward(self, x):
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
