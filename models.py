"""Data and fixed classifiers shared by both versions."""

from pathlib import Path

import numpy as np

# Estimated logit coefficients for the Gaussian experiments.
FIG23 = [-1.1148074865341187, -0.8093817234039307, 0.8026460409164429]
FIG4 = [-1.2840315760597147, -1.295717870267312, 0.6698191280096344]


def gaussian():
    """Generate the second Gaussian sample for Figures 2–4."""
    rng = np.random.RandomState(1234)
    for _ in range(2):
        x = np.vstack([rng.multivariate_normal([m, m], np.eye(2), 100) for m in (2, -1)])
    return x.astype(np.float32).astype(float), np.repeat([0, 1], 100)


def frozen_lr(coef):
    import torch

    model = torch.nn.Linear(2, 2).requires_grad_(False)
    model.weight.copy_(torch.tensor(np.outer([-0.5, 0.5], coef[:2])))
    model.bias.copy_(torch.tensor([-0.5 * coef[2], 0.5 * coef[2]]))
    return model.eval()


def train(kind, epochs):
    """Fit the classifier on the first ACS block and return both blocks."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, random_split

    with np.load(Path(__file__).parent / "data" / "ca2018.npz", allow_pickle=False) as data:
        x, y = torch.from_numpy(data["x"]) + 1e-10, torch.from_numpy(data["y"])
    if x.shape != (4000, 76) or y.shape != (4000,) or (y[:2000].sum(), y[2000:].sum()) != (81, 86):
        raise ValueError("Expected the 4,000-row California ACS sample")
    torch.manual_seed(1234)
    if kind == "lr":
        model = nn.Sequential(nn.Linear(76, 2))
    elif kind == "mlp":
        model = nn.Sequential(
            nn.Linear(76, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 2)
        )
    else:
        raise ValueError(kind)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    train_set, _ = random_split(TensorDataset(x[:2000], y[:2000]), [1600, 400])
    loader = DataLoader(train_set, batch_size=256, shuffle=True)
    for _ in range(epochs):
        for inputs, labels in loader:
            opt.zero_grad()
            nn.functional.cross_entropy(model(inputs.float()), labels).backward()
            opt.step()
    return model.eval().requires_grad_(False), x, y
