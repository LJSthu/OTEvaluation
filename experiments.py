"""Experiment settings for Figures 2–5."""

import numpy as np

from models import FIG4, FIG23, gaussian, train

CURVES = [
    f"{loss}_{div}_{model}" for loss in ("ce", "01") for div in ("kl", "chi") for model in ("lr", "mlp")
]

# (theta1, theta2, target). The original solver uses mean squared distance.
HISTORY = {
    "2b": (1e4, 0.25, 0.4),
    "2c": (0.25, 1e3, 0.4),
    "2d": (0.5, 0.5, 0.4),
    "3b": (0.5, 0.25, 0.3),
    "3c": (0.2, 1e5, 0.3),
    "3d": (1e5, 0.2, 0.3),
    **{f"4{k}": (1.0, 0.25, t) for k, t in zip("abcd", (0.2, 0.4, 0.6, 0.8))},
}
# The captions use squared Euclidean distance. Infinity freezes one type of shift.
CAPTIONS = {
    **HISTORY,
    "2b": (np.inf, 0.2, 0.5),
    "2c": (0.2, np.inf, 0.5),
    "2d": (0.4, 0.4, 0.5),
    "3b": (1.0, 0.25, 0.3),
    "3c": (0.2, np.inf, 0.3),
    "3d": (np.inf, 0.2, 0.3),
}


def gaussian_figure(version, fig):
    """Compute all panels and reevaluate risk on the actual output atoms."""
    x, y = gaussian()
    coef = FIG4 if fig == 4 else FIG23
    loss = "ce" if fig == 2 else "01"
    plans, rows = {}, []
    if version == "original":
        import torch

        from models import frozen_lr
        from original import core

        torch.set_num_threads(1)
        net = frozen_lr(coef)
        inputs, labels = torch.from_numpy(x).float(), torch.from_numpy(y)
        if fig != 2:
            attack = core.attack(net, inputs, labels, 0.2 if fig == 4 else 0.1)
    else:
        from corrected import solve
    settings = CAPTIONS if version == "corrected" else HISTORY
    for key, (a, b, r) in settings.items():
        if key[0] != str(fig):
            continue
        theta = a if version == "corrected" else a / x.shape[1]
        if version == "original":
            if fig == 2:
                _, z, p = core.ce(net, inputs, labels, a, b, r, "kl", 3000)
            elif key == "3d":
                _, z, p = core.binary(net, inputs, labels, a, b, r, "kl", *attack)
            else:
                _, z, p = core.sort_plan(inputs, a, b, r, *attack, count={"3b": 30, "3c": 60}.get(key))
            z, p, src = z.double().numpy(), p.double().numpy(), np.arange(len(x))
            p /= p.sum()
            distance = p @ ((z - x) ** 2).sum(1)
            pos = p[p > 0]
            cost = theta * distance + b * (pos @ np.log(len(x) * pos))
        else:
            q = solve(x, y, coef[:2], coef[2], r=r, loss=loss, theta1=theta, theta2=b)
            z, p, src, cost = q.points, q.mass, q.source, q.score
        logits = z @ coef[:2] + coef[2]
        risk = p @ (np.logaddexp(0, (1 - 2 * y[src]) * logits) if fig == 2 else (logits > 0) != y[src])
        if version != "original":
            np.testing.assert_allclose([risk, p.sum(), cost], [r, 1.0, q.dual], rtol=0, atol=1e-9)
        plans[key] = (z, p, src)
        rows.append(
            dict(panel=key, loss=loss, theta1_squared_l2=theta, theta2=b, target=r, risk=risk, cost=cost)
        )
    return (x, y, coef, plans), rows


def curve(version, key):
    """Fit a classifier and compute one Figure 5 curve."""
    import torch

    torch.set_num_threads(1)
    loss, tag, kind = key.split("_")
    div = "kl" if tag == "kl" else "chi2"
    epochs = 11 if loss == "ce" else 41
    net, x, y = train(kind, epochs)
    historical = version != "corrected"
    start = 0 if historical and (loss == "01" or div == "chi2") else 2000
    x, y = x[start : start + 2000], y[start : start + 2000]
    steps = 3000 if historical and loss == "ce" and div == "kl" else 5000
    if loss == "ce":
        a, b, r, lam = 0.1, 0.1, 0.5, None
    elif historical and div == "chi2":
        a, b, r, lam = 1.0, 0.1, 0.3, 0.5
    else:
        a, b, r, lam = 0.5, 0.2, 0.3, 0.1

    if version == "original":
        from original import core

        class FloatInputs(torch.nn.Module):
            def forward(self, z):
                return net(z.float())

        model = FloatInputs().eval()
        if loss == "ce":
            trace, z, p = core.ce(model, x, y, a, b, r, div, steps)
        else:
            attack = core.attack(model, x, y, lam)
            trace, z, p = core.binary(model, x, y, a, b, r, div, *attack)
        p = p.double() / p.double().sum()
        logits = model(z)
        loss_values = (
            torch.nn.functional.cross_entropy(logits, y, reduction="none")
            if loss == "ce"
            else logits.argmax(1) != y
        )
        actual = (p @ loss_values.double()).item()
        cost = None
    else:
        from corrected.adam import evaluate

        trace, q = evaluate(
            net.double(), x, y, kind, loss, div, a, b, r, steps, lam, 10000 if historical else 400
        )
        actual, cost = q.risk, q.score
    if len(trace) != steps or not np.isfinite(trace).all():
        raise ArithmeticError(key)
    row = dict(
        curve=key,
        fit_epochs=epochs,
        start_row=start,
        theta1_squared_l2=a / x.shape[1],
        theta2=b,
        attack_lambda=lam if kind == "mlp" or version == "original" else None,
        target=r,
        steps=steps,
        last=trace[-1],
        mean_last_500=np.mean(trace[-500:]),
        plan_risk=actual,
        plan_cost=cost,
    )
    return np.asarray(trace), row
