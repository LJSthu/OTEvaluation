"""Empirical distributional stability, fixed labels and squared Euclidean cost."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Result:
    baseline: float
    risk: float
    transport: float
    reweight: float
    dual: float
    h: float
    source: np.ndarray  # original row for each output atom
    points: np.ndarray
    mass: np.ndarray  # probability on the output atoms
    weights: np.ndarray  # probability on the n source rows (density = n * weights)
    trace: np.ndarray  # trial risks, then risk of the final plan

    @property
    def score(self):
        return self.transport + self.reweight


def _tilt(s, theta, divergence):
    """Return argmax p and value of p @ s - theta * D(p || uniform)."""
    n = len(s)
    if np.isinf(theta):
        return np.full(n, 1 / n), s.mean()
    shift = s.max()
    with np.errstate(over="ignore"):
        z = (s - shift) / theta
    if divergence == "kl":
        w = np.exp(z)
        log_mean = np.log1p(np.expm1(z).mean()) if z.min() > -0.5 else np.log(w.mean())
        return w / w.sum(), shift + theta * log_mean
    # Project z/2 onto the nonnegative simplex of total density n.
    z = np.maximum(z, -2 * n)  # lower values cannot carry mass
    u = np.sort(z / 2)[::-1]
    thresholds = (np.cumsum(u) - n) / np.arange(1, n + 1)
    tau = thresholds[np.count_nonzero(u > thresholds) - 1]
    w = np.maximum(z / 2 - tau, 0)
    p = w / w.sum()
    return p, shift + theta * (p.dot(z) - np.mean((w - 1) ** 2))


def _optimize(x, base, inner, r, theta1, theta2, divergence, ceiling):
    """Bisect the monotone risk. At jumps mix the two limiting optimal actions."""
    if not (theta1 > 0 and theta2 > 0 and np.isfinite(r) and r >= 0):
        raise ValueError("Require positive penalties and a finite, nonnegative target")
    if divergence not in ("kl", "chi2"):
        raise ValueError("divergence must be 'kl' or 'chi2'")
    n = len(x)
    ids = np.arange(n)
    trace = []
    uniform = np.full(n, 1 / n)

    def finish(h, dual, source, points, mass, losses):
        p = np.bincount(source, weights=mass, minlength=n)
        risk = mass.dot(losses)
        transport = reweight = 0.0
        if np.isfinite(theta1):
            transport = theta1 * mass.dot(np.sum((points - x[source]) ** 2, axis=1))
        if np.isfinite(theta2):
            w = n * p
            if divergence == "kl":
                # Use phi(w) to avoid cancellation when the tilt is tiny.
                phi = 1 - w
                pos = w > 0
                phi[pos] += w[pos] * np.log(w[pos])
                near = abs(w - 1) < 1e-4
                v = w[near] - 1
                phi[near] = v**2 * (0.5 - v / 6 + v**2 / 12)
                div = phi.mean()
            else:
                div = np.mean((w - 1) ** 2)
            reweight = theta2 * max(0.0, div)
        if not (
            abs(mass.sum() - 1) <= 1e-10
            and risk >= r - 1e-10
            and abs(transport + reweight - dual) <= 1e-8 * (1 + abs(dual))
        ):
            raise ArithmeticError("Plan failed the feasibility or duality check")
        return Result(
            base.mean(),
            risk,
            transport,
            reweight,
            dual,
            h,
            source,
            points,
            mass,
            p,
            np.array(trace + [risk]),
        )

    if r <= base.mean():
        return finish(0.0, 0.0, ids, x.copy(), uniform, base)
    if np.isinf(theta1):
        ceiling = base.max()

        def inner(h):
            return x, base, np.zeros(n)

    if r > ceiling or (np.isinf(theta1) and np.isinf(theta2)):
        raise ValueError("Target is unreachable under these constraints")
    if np.isinf(theta1) and r == ceiling:
        # At the support maximum the KL optimum is a limit as h -> infinity.
        mask = base == ceiling
        p = mask / mask.sum()
        ratio = n / mask.sum()
        dual = theta2 * (np.log(ratio) if divergence == "kl" else ratio - 1)
        return finish(np.inf, dual, ids, x.copy(), p, base)

    def trial(h):
        points, losses, penalty = inner(h)
        p, value = _tilt(h * losses - penalty, theta2, divergence)
        risk = p.dot(losses)
        trace.append(risk)
        return risk, points, losses, p, h * r - value

    # At a finite ceiling a dot product can round one ulp below the target.
    goal = r - 1e-14 if r == ceiling else r
    lo, hi = 0.0, 1.0
    left = (base.mean(), x, base, uniform, 0.0)
    for _ in range(100):
        right = trial(hi)
        if right[0] >= goal:
            break
        lo, left, hi = hi, right, 2 * hi
    else:
        raise ValueError("Target unreachable or unable to bracket its multiplier")
    for _ in range(90):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        step = trial(mid)
        if step[0] < goal:
            lo, left = mid, step
        else:
            hi, right = mid, step

    risk, points, losses, p, dual = right
    if risk <= r + 1e-12:
        return finish(hi, dual, ids, points, p, losses)
    # Keep both destinations of a tied source. Averaging their coordinates
    # would in general change the loss, especially under 0/1 loss.
    _, old_points, old_losses, _, _ = left
    split = (abs(losses - old_losses) > 1e-12) & (p > 0)
    jump = p[split].dot(losses[split] - old_losses[split])
    if jump <= 0:
        raise ArithmeticError("Failed to resolve the risk jump")
    fraction = np.clip(1 - (risk - r) / jump, 0.0, 1.0)
    source = np.r_[ids, ids[split]]
    mass = np.r_[np.where(split, fraction * p, p), (1 - fraction) * p[split]]
    return finish(
        hi, dual, source, np.vstack((points, old_points[split])), mass, np.r_[losses, old_losses[split]]
    )


def _ce_shift(margin, k):
    """Global maximizer of softplus(u-margin) - u²/(2k), 0 <= u <= k."""
    # Reflection u -> k-u favors the upper half iff margin <= k/2.
    # On that half the derivative is concave, on the other it is convex.
    # Bisection on the winning half avoids a second, local maximum for k > 4.
    lo = np.where(margin <= k / 2, k / 2, 0.0)
    hi = lo + k / 2
    for _ in range(54):
        u = (lo + hi) / 2
        rising = k * np.exp(-np.logaddexp(0.0, margin - u)) > u
        lo, hi = np.where(rising, u, lo), np.where(rising, hi, u)
    return (lo + hi) / 2


def solve(X, y, beta, intercept=0.0, *, r, theta1, theta2, loss="ce", divergence="kl", feature=None):
    """Solve for a fixed binary classifier with logit gap X @ beta + intercept.

    Labels are 0 and 1. Ties predict 0. Use np.inf for either hard constraint.
    Set feature to one column index to freeze all other coordinates.
    """
    x, y, beta = (np.asarray(a, dtype=float) for a in (X, y, beta))
    if (
        x.ndim != 2
        or not x.size
        or y.shape != (len(x),)
        or beta.shape != (x.shape[1],)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(x).all()
        or not np.isfinite(beta).all()
        or not np.isscalar(intercept)
        or not np.isfinite(intercept)
    ):
        raise ValueError("Expected finite X(n,d), binary y(n,), beta(d,) and scalar intercept")
    if loss not in ("ce", "01"):
        raise ValueError("loss must be 'ce' or '01'")
    direction = beta.copy()
    if feature is not None:
        if not isinstance(feature, (int, np.integer)) or not 0 <= feature < len(beta):
            raise ValueError("Invalid feature index")
        direction[np.arange(len(beta)) != feature] = 0
    norm2 = direction.dot(direction)
    sign = 2 * y - 1
    logits = x.dot(beta) + intercept
    margin = sign * logits
    base = np.logaddexp(0.0, -margin) if loss == "ce" else ((logits > 0) != y).astype(float)
    if not theta1 > 0:
        raise ValueError("theta1 must be positive")
    if norm2 == 0 or np.isinf(theta1):
        return _optimize(x, base, None, r, np.inf, theta2, divergence, base.max())
    if loss == "ce":
        ceiling = np.inf

        def inner(h):
            u = _ce_shift(margin, h * norm2 / (2 * theta1))
            points = x - (sign * u / norm2)[:, None] * direction
            return points, np.logaddexp(0.0, u - margin), theta1 * u**2 / norm2
    else:
        ceiling = 1.0
        u = np.maximum(margin, 0)
        cost = theta1 * u**2 / norm2
        # The infimum can be on an open boundary. Step just across in
        # float64, verify the actual predictions, and charge actual travel.
        eps = 64 * np.finfo(float).eps * (1 + abs(intercept) + abs(x).dot(abs(beta)))
        flipped = x - (sign * (u + eps) * (1 - base) / norm2)[:, None] * direction
        if np.any(((flipped.dot(beta) + intercept) > 0) == y):
            raise ArithmeticError("Boundary crossing lost to roundoff. Rescale X.")

        def inner(h):
            move = (h > cost) & (base == 0)
            return np.where(move[:, None], flipped, x), base + move, np.where(move, cost, 0.0)

    return _optimize(x, base, inner, r, theta1, theta2, divergence, ceiling)


def solve_candidates(points, losses, *, r, theta1, theta2, divergence="kl"):
    """Exact on a finite support, an upper bound for unrestricted perturbations.

    points[i,0] must be original sample i. losses[i,j] uses its original label.
    """
    z, ell = np.asarray(points, float), np.asarray(losses, float)
    if (
        z.ndim != 3
        or not z.size
        or ell.shape != z.shape[:2]
        or not np.isfinite(z).all()
        or not np.isfinite(ell).all()
        or (ell < 0).any()
    ):
        raise ValueError("Expected finite points(n,k,d) and nonnegative losses(n,k)")
    x = z[:, 0]
    cost = np.sum((z - x[:, None]) ** 2, axis=2)
    if np.isfinite(theta1):
        cost *= theta1
    ids = np.arange(len(z))
    ceiling = ell.max(axis=1).mean() if np.isinf(theta2) else ell.max()

    def inner(h):
        pick = np.argmax(h * ell - cost, axis=1)
        return z[ids, pick], ell[ids, pick], cost[ids, pick]

    return _optimize(x, ell[:, 0], inner, r, theta1, theta2, divergence, ceiling)
