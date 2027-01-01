"""Original PyTorch solvers for binary classifiers."""

import torch
from torch.nn.functional import cross_entropy


def _distance(z, x):
    return torch.norm(z - x, dim=1, p=2) ** 2 / x.shape[1]


def _search(values, b):
    """Find the chi-square threshold by scanning sorted scores."""
    n = len(values)
    values = values.detach()[torch.argsort(values.detach(), descending=True)]
    total = 0
    for i in range(n):
        total = total + values[i]
        if total > 2 * n * b:
            alpha = (total - 2 * n * b) / (i + 1)
            if i < n - 1 and alpha >= values[i + 1]:
                return alpha
    return (values.sum() - 2 * n * b) / n


def _step(h, optimizer, scores, b, r, div):
    alpha = None
    if div == "kl":
        objective = h * r - b * torch.log(torch.exp(scores / b).mean())
    elif div == "chi2":
        values = scores + 2 * b
        alpha = _search(values, b)
        density = torch.clamp((values - alpha) / (2 * b), min=0)
        objective = h * r - b * (density**2).mean() + b - alpha
    else:
        raise ValueError("div must be 'kl' or 'chi2'")
    optimizer.zero_grad()
    (-objective).backward()
    optimizer.step()
    with torch.no_grad():
        h.clamp_min_(0)
    return alpha


def _weights(scores, b, alpha):
    if alpha is None:
        w = torch.exp(scores / b)
        return w / w.sum()
    return torch.clamp(scores + 2 * b - alpha, min=0) / (2 * b * len(scores))


def ce(net, x, y, a, b, r, div, steps):
    """Cross-entropy with ten warm-started Adam steps per outer update."""
    h = torch.tensor([1.0], requires_grad=True)
    z = x.detach().clone().requires_grad_()
    inner = torch.optim.Adam([z], lr=1e-3)
    outer = torch.optim.Adam([h], lr=3e-3 if div == "kl" else 1e-3)
    curve = []
    for _ in range(steps):
        for _ in range(10):
            loss = cross_entropy(net(z), y, reduction="none")
            obj = h.detach() * loss - a * _distance(z, x)
            z.grad = torch.autograd.grad(-obj.mean(), z)[0]
            inner.step()
        with torch.no_grad():
            loss = cross_entropy(net(z), y, reduction="none")
            penalty = a * _distance(z, x)
        alpha = _step(h, outer, h * loss - penalty, b, r, div)
        # Use the updated h with the previous threshold.
        p = _weights(h.detach() * loss - penalty, b, alpha)
        curve.append(torch.dot(p.float(), loss.float()).item())
    return curve, z.detach(), p


def attack(net, x, y, lam):
    """Return first-flip costs and final Adam positions."""
    net.eval()
    y = y.reshape(-1)
    cost = torch.zeros(len(x))
    active = (net(x).argmax(1) == y).float()
    z = x.detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([z], lr=1e-2)
    for _ in range(10000):
        obj = cross_entropy(net(z), y, reduction="none") - lam * _distance(z, x)
        avg = torch.dot(active, obj.float()) / active.sum()
        z.grad = torch.autograd.grad(-avg, z)[0]
        optimizer.step()
        with torch.no_grad():
            flipped = (active == 1) & (1 - net(z).argmax(1) == y)
            cost[flipped] = _distance(z, x)[flipped].float()
            active[flipped] = 0
            if active.sum() == 0:
                break
    # Failed flips use the squared distance to the origin.
    failed = active == 1
    cost[failed] = (torch.norm(x.detach(), dim=1, p=2) ** 2 / x.shape[1])[failed].float()
    return cost, z.detach()


def binary(net, x, y, a, b, r, div, cost, attacked):
    """Evaluate 0/1 risk before updating the multiplier."""
    h = torch.tensor([1.0], requires_grad=True)
    optimizer = torch.optim.Adam([h], lr=1e-3)
    curve = []
    for _ in range(5000):
        margin = h - a * cost
        move = margin > 0
        scores = torch.clamp(margin, min=0)
        alpha = _step(h, optimizer, scores, b, r, div)
        with torch.no_grad():
            z = x.detach().clone()
            z[move] = attacked[move]
            p = _weights(scores, b, alpha)
            error = (net(z).argmax(1) != y).float()
            curve.append(torch.dot(p.float(), error).item())
    return curve, z, p


@torch.no_grad()
def sort_plan(x, a, b, r, cost, attacked, count=None):
    """Original KL breakpoint scan. Optional count overrides the plotted moves only."""
    order = torch.argsort(cost)
    costs = cost[order]
    curve = []
    for k in range(1, len(x)):
        h = a * costs[k]
        w = torch.ones(len(x))
        w[:k] = torch.exp((h - a * costs[:k]) / b)
        w = w / w.sum()
        mass = w[:k].sum()
        curve.append(mass.item())
        if mass > r:
            break
    p = torch.zeros_like(w)
    p[order] = w
    z = x.detach().clone()
    moved = order[: len(curve) if count is None else count]
    z[moved] = attacked[moved]
    return curve, z, p
