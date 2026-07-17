class SGD:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            grad = p.grad
            if grad is not None:
                p.add_(grad, -self.lr)  # go downhill

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()
