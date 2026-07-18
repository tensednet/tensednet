# can a small net learn y = x^2 on [-1, 1]? lets find out
import numpy as np
import tensednet as tn
from tensednet import nn, optim

tn.manual_seed(0)

xs = np.linspace(-1, 1, 64, dtype=np.float32).reshape(-1, 1)
ys = xs ** 2
x, y = tn.Tensor(xs), tn.Tensor(ys)

model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.05)

for epoch in range(3001):
    loss = nn.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

    if epoch % 500 == 0:
        print(f"epoch {epoch:4d}  loss {loss.item():.6f}")

# now try it on points it has not seen
test = np.array([[-0.9], [-0.5], [0.0], [0.3], [0.8]], dtype=np.float32)
pred = model(tn.Tensor(test)).data
for t, p in zip(test.ravel(), pred.ravel()):
    print(f"x = {t:5.2f}   pred = {p:6.3f}   true = {t * t:6.3f}")
