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
patience = 5
best_epoch = -1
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
        best, state, best_epoch = val, deepcopy(model.state_dict()), epoch
    elif epoch - best_epoch >= patience:
        print('Early stopping after', patience, 'epochs without improvement')
        break
model.load_state_dict(state)
model.eval()
with torch.no_grad():
    restored = nn.functional.cross_entropy(model(x[700:850]), y[700:850]).item()
    torch.testing.assert_close(restored, best)
print('Restored epoch', best_epoch, 'validation loss', restored)
with torch.no_grad():
    accuracy = (model(x[850:]).argmax(1)==y[850:]).float().mean().item()
print('Holdout accuracy',accuracy)
assert accuracy > .85

# Verify that a portable weights-only checkpoint reproduces validation logits.
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', metavar='PATH', help='Export the best validation weights')
    args = parser.parse_args()
    if args.save:
        with open(args.save, 'xb') as output:
            torch.save(state, output)
        clone = deepcopy(model)
        clone.apply(lambda layer: layer.reset_parameters() if isinstance(layer, nn.Linear) else None)
        clone.load_state_dict(torch.load(args.save, map_location='cpu', weights_only=True))
        with torch.inference_mode():
            torch.testing.assert_close(clone(x[700:850]), model(x[700:850]))
        print('Verified checkpoint', args.save)
