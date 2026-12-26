"""CPU mini-batch training with validation checkpointing. Install torch."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy

torch.manual_seed(42)
torch.set_num_threads(1)
x = torch.randn(1000,2)
y = (x.square().sum(1)>1).long()
loader = DataLoader(TensorDataset(x[:700],y[:700]),batch_size=32,shuffle=True)
model = nn.Sequential(nn.Linear(2,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,2))
opt = torch.optim.AdamW(model.parameters(),lr=.01)
best = float('inf')
for epoch in range(25):
    model.train()
    for batch,labels in loader:
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(batch),labels)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val = nn.functional.cross_entropy(model(x[700:850]),y[700:850]).item()
    print(epoch,'validation loss',val)
    if val < best:
        best,state = val,deepcopy(model.state_dict())
model.load_state_dict(state)
with torch.no_grad():
    accuracy = (model(x[850:]).argmax(1)==y[850:]).float().mean().item()
print('Holdout accuracy',accuracy)
assert accuracy > .85
