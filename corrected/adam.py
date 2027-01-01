"""Stable source weights, verified flips and Adam risk traces for Figure 5."""

import torch
from torch.nn import functional as F

from .stability import solve, solve_candidates


def tilt(s, theta, div):
    """Optimal source probabilities for fixed scores, including negative scores."""
    v = (s - s.max()) / theta
    if div == "kl":
        return torch.softmax(v, 0)
    if div != "chi2":
        raise ValueError(div)
    v = v / 2
    ordered = v.sort(descending=True).values
    tau = ((ordered.cumsum(0) - s.numel()) / torch.arange(1, s.numel() + 1, device=s.device)).max()
    p = (v - tau).clamp_min(0)
    return p / p.sum()


def flips(net, x, y, steps=400, lam=0.1):
    """Return verified misclassifications only. A failed search leaves a source unchanged."""
    base_wrong = net(x).argmax(1) != y
    pending = ~base_wrong
    candidate = x.clone()
    z = x.clone().requires_grad_()
    adv = torch.optim.Adam([z], lr=0.01)
    for _ in range(steps):
        if not pending.any():
            break
        e = F.cross_entropy(net(z), y, reduction="none")
        objective = e - lam * (z - x).square().mean(1)
        adv.zero_grad()
        z.grad = torch.autograd.grad(-objective[pending].mean(), z)[0]
        adv.step()
        with torch.no_grad():
            hit = pending & (net(z).argmax(1) != y)
            candidate[hit] = z[hit]
            pending = pending & ~hit
    # Maintain an actual wrong endpoint. ReLU networks can cross a line multiple times.
    ok = ~(base_wrong | pending)
    lo, hi = x[ok].clone(), candidate[ok].clone()
    for _ in range(24):
        mid = (lo + hi) / 2
        wrong = (net(mid).argmax(1) != y[ok])[:, None]
        lo, hi = torch.where(wrong, lo, mid), torch.where(wrong, mid, hi)
    candidate[ok] = hi
    valid = net(candidate).argmax(1) != y
    candidate[~valid] = x[~valid]
    return candidate


def ce_path(net, x, y, a, b, div, steps=5000, inner=10, lr=0.001, target=0.5):
    """Warm-started inner search. Always retain the option to stay at the original point."""
    z = x.clone().requires_grad_()
    baseline = F.cross_entropy(net(x), y, reduction="none")
    adv = torch.optim.Adam([z], lr=0.001)
    h = x.new_tensor(1.0, requires_grad=True)
    dual = torch.optim.Adam([h], lr=lr)
    trace = []
    support = [x]
    for i in range(steps):
        for _ in range(inner):
            adv.zero_grad()
            e = F.cross_entropy(net(z), y, reduction="none")
            obj = h.detach() * e - a * (z - x).square().mean(1)
            z.grad = torch.autograd.grad(-obj.mean(), z)[0]
            adv.step()
        with torch.no_grad():
            e = F.cross_entropy(net(z), y, reduction="none")
            shifted = h * e - a * (z - x).square().mean(1)
            stay = h * baseline
            p = tilt(torch.maximum(shifted, stay), b, div)
            risk = p @ torch.where(shifted > stay, e, baseline)
            trace.append(risk.item())
            # Envelope derivative at the current multiplier.
            dual.zero_grad()
            h.grad = risk - target
            dual.step()
            h.clamp_min_(0.0)
            if i % 250 == 0 or i == steps - 1:
                support.append(z.detach().clone())
    return trace, support


def binary_path(net, x, y, point, a, b, div, steps=5000, target=0.3):
    base = (net(x).argmax(1) != y).double()
    err = (net(point).argmax(1) != y).double()
    cost = a * (point - x).square().mean(1)
    h = x.new_tensor(1.0, requires_grad=True)
    dual = torch.optim.Adam([h], lr=0.001)
    trace = []
    for _ in range(steps):
        with torch.no_grad():
            stay = h * base
            move = h * err - cost
            p = tilt(torch.maximum(stay, move), b, div)
            risk = p @ torch.where(move > stay, err, base)
            trace.append(risk.item())
            dual.zero_grad()
            h.grad = risk - target
            dual.step()
            h.clamp_min_(0.0)
    return trace


def evaluate(net, x, y, kind, loss, div, a, b, target, steps, lam, search_steps):
    """Return the raw Adam trace and a separately verified plan. a multiplies mean squared travel."""
    args = dict(r=target, theta1=a / x.shape[1], theta2=b, divergence=div)
    if kind == "lr":
        beta = net[0].weight[1] - net[0].weight[0]
        bias = (net[0].bias[1] - net[0].bias[0]).item()
    if loss == "ce":
        trace, points = ce_path(
            net, x, y, a, b, div, steps=steps, lr=0.003 if steps == 3000 else 0.001, target=target
        )
    else:
        if kind == "lr":
            margin = (2 * y - 1) * (x @ beta + bias)
            delta = torch.where(margin >= 0, margin + 1e-10, 0.0)
            norm_sq = beta.numpy().dot(beta.numpy())
            # A constant classifier cannot be flipped by moving its input.
            z = x if norm_sq == 0 else x - ((2 * y - 1) * delta)[:, None] * beta / norm_sq
        else:
            z = flips(net, x, y, steps=search_steps, lam=lam)
        trace = binary_path(net, x, y, z, a, b, div, steps=steps, target=target)
        points = [x, z]

    def error(z, labels):
        logits = net(z)
        if loss == "ce":
            return F.cross_entropy(logits, labels, reduction="none")
        return (logits.argmax(1) != labels).double()

    if kind == "lr":
        plan = solve(x.numpy(), y.numpy(), beta.numpy(), bias, loss=loss, **args)
    else:
        losses = torch.stack([error(z, y) for z in points], 1)
        plan = solve_candidates(torch.stack(points, 1).numpy(), losses.numpy(), **args)
    actual = plan.mass.dot(error(torch.from_numpy(plan.points), y[plan.source]).numpy())
    # The constraint is a lower bound. A feasible baseline needs no perturbation.
    if not (
        abs(actual - plan.risk) <= 1e-8
        and abs(actual - max(target, plan.baseline)) <= 1e-8
        and abs(plan.score - plan.dual) <= 1e-8
    ):
        raise ArithmeticError("Unverified terminal distribution")
    return trace, plan
