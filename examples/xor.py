# the hello world of neural nets, if this doesn't learn we have problems
import tensednet as tn
from tensednet import nn, optim

tn.manual_seed(42)

x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = tn.Tensor([[0], [1], [1], [0]])

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(2000):
    loss = nn.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

    if epoch % 200 == 0:
        print(f"epoch {epoch:4d}  loss {loss.item():.6f}")

print("predictions:", model(x).data.round(2).ravel())
