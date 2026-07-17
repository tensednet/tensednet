from tensednet._core import Tensor


class Module:
    def forward(self, *args):
        raise NotImplementedError("you forgot to write forward() lol")

    def __call__(self, *args):
        return self.forward(*args)

    def parameters(self):
        params, seen = [], set()

        # dig through everything on self n grab whatever wants a grad
        def dig(obj):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, Tensor):
                if obj.requires_grad:
                    params.append(obj)
            elif isinstance(obj, Module):
                for value in vars(obj).values():
                    dig(value)
            elif isinstance(obj, (list, tuple)):
                for value in obj:
                    dig(value)

        dig(self)
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()
