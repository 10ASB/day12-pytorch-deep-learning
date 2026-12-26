# PyTorch regression training loop
# Install: pip install torch
import torch
torch.manual_seed(42)
x = torch.linspace(-1,1,100).reshape(-1,1)
y = 3*x+2
model = torch.nn.Linear(1,1)
opt = torch.optim.SGD(model.parameters(),lr=.1)
for _ in range(200):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x[:80]),y[:80])
    loss.backward()
    opt.step()
with torch.no_grad():
    error = torch.nn.functional.mse_loss(model(x[80:]),y[80:]).item()
print("Test MSE:",error)
assert error < .01
