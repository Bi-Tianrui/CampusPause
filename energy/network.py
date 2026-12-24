"""Small neural models. Choose epochs without using outer validation people."""
import numpy as np
import torch
from torch import nn


class DiaryMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 16), nn.ReLU(), nn.Linear(16, 8),
                                    nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        return self.layers(x).squeeze(1)


class DiaryGRU(nn.Module):
    """Masked seven-day history with an explicit gap; yesterday enters separately."""
    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRUCell(width, 16)
        self.head = nn.Sequential(nn.Linear(16 + 17, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x, observed, last):
        h = x.new_zeros(len(x), 16)
        for t in range(x.shape[1]):
            h = torch.where(observed[:, t, None], self.cell(x[:, t], h), h)
        return self.head(torch.cat([h, last], dim=1)).squeeze(1)


def init(width, seq, seed, lr, decay):
    torch.manual_seed(seed)
    net = DiaryGRU(width) if seq else DiaryMLP(width)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    return net, optimizer, torch.Generator().manual_seed(seed)


def train_epoch(net, opt, generator, data, batch):
    x, y = data
    net.train()
    for j in torch.randperm(len(y), generator=generator).split(batch):
        opt.zero_grad(set_to_none=True)
        value = nn.functional.binary_cross_entropy_with_logits(net(*(a[j] for a in x)), y[j])
        value.backward()
        opt.step()


def pack(tensors, y, indices):
    return tuple(a[indices] for a in tensors), y[indices]


def fit_predict(seed, xy, val, *, epochs, lr, decay, batch, stop=None, patience=8):
    """stop=(validation tensors, targets, person weights) or None for refit."""
    model, optimizer, gen = init(xy[0][0].shape[-1], len(xy[0]) == 3, seed, lr, decay)
    best_at, best, curve = 0, float('inf'), []
    for epoch in range(1, epochs+1):
        train_epoch(model, optimizer, gen, xy, batch)
        if stop is None:
            continue
        x, y, w = stop
        model.eval()
        with torch.inference_mode():
            score = ((model(*x).sigmoid() - y).square() @ w).item()
        if not np.isfinite(score):
            raise ValueError('Nonfinite stopping score')
        curve.append(score)
        if score < best:
            best, best_at = score, epoch
        elif epoch - best_at >= patience:
            break
    if stop is not None:
        return best_at, curve
    model.eval()
    with torch.inference_mode():
        proba = model(*val).sigmoid().numpy()
    return proba, model.state_dict()
