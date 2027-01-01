"""Numerical tests for the solvers and experiments."""

import unittest

import numpy as np
import torch

from corrected import solve, solve_candidates
from corrected.adam import evaluate, flips, tilt
from experiments import gaussian_figure
from models import FIG23, gaussian, train
from original import core


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reconstructed_sample(self):
        x, y = gaussian()
        wrong = (x @ FIG23[:2] + FIG23[2] > 0) != y
        np.testing.assert_array_equal(np.flatnonzero(wrong), [49, 111, 150, 152])

    def test_historical_overshoot(self):
        x, y = gaussian()
        from models import frozen_lr

        x, y = torch.from_numpy(x).float(), torch.from_numpy(y)
        net = frozen_lr(FIG23)
        cost, z = core.attack(net, x, y, 0.1)
        curve, _, _ = core.sort_plan(x, 0.5, 0.25, 0.3, cost, z)
        self.assertEqual(len(curve), 30)
        self.assertAlmostEqual(curve[-1], 0.3357149, places=5)

    def test_corrected_panels(self):
        for version in ("corrected", "paired"):
            for fig in (2, 3, 4):
                _, rows = gaussian_figure(version, fig)
                for row in rows:
                    self.assertAlmostEqual(row["risk"], row["target"], places=9)
                    if row["panel"] == "3b":
                        want = 0.08308141261 if version == "corrected" else 0.04615916423
                        self.assertAlmostEqual(row["cost"], want, places=9)

    def test_chi_square_projection(self):
        # A negative threshold is possible for inexact inner maximizers.
        v = torch.tensor([0.2, -1.0], dtype=torch.double)
        old = core._search(v, 0.1)
        self.assertAlmostEqual(((v - old).clamp_min(0) / 0.4).sum().item(), 2.0)
        p = tilt(v - 0.2, 0.1, "chi2")
        torch.testing.assert_close(p, torch.tensor([1.0, 0.0], dtype=torch.double))
        self.assertTrue(torch.isfinite(tilt(10000 * v, 0.1, "kl")).all())

    def test_mixture(self):
        for div in ("kl", "chi2"):
            q = solve_candidates(
                [[[0.0], [1.0]], [[0.0], [1.0]]],
                [[0.0, 1.0], [0.0, 1.0]],
                r=0.3,
                theta1=1,
                theta2=0.2,
                divergence=div,
            )
            self.assertAlmostEqual(q.mass @ (q.points[:, 0] > 0), 0.3)
            self.assertAlmostEqual(q.score, 0.3)
            self.assertGreater(len(q.mass), 2)

    def test_reweight(self):
        x = np.ones((100, 1))
        x[0] = -1
        q = solve(x, np.ones(100), [1.0], r=0.3, theta1=np.inf, theta2=0.2, loss="01", divergence="chi2")
        self.assertAlmostEqual(q.score, 0.2 * (0.30 - 0.01) ** 2 / (0.01 * 0.99))

    def test_failed_attack(self):
        class Flat(torch.nn.Module):
            def forward(self, z):
                return torch.cat((torch.zeros_like(z), z.relu() - 10), dim=1)

        x = torch.zeros(2, 1, dtype=torch.double)
        y = torch.zeros(2, dtype=torch.long)
        torch.testing.assert_close(flips(Flat(), x, y, steps=4), x)
        torch.testing.assert_close(flips(Flat(), x, 1 - y, steps=4), x)

    def test_large_finite_dot_products(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(2000, 76))
        beta = rng.normal(scale=0.1, size=76)
        y = rng.integers(0, 2, size=len(x))
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            q = solve(x, y, beta, r=0.9, theta1=0.2, theta2=0.4)
            logit = np.sum(q.points * beta, axis=1)
            loss = np.logaddexp(0.0, (1 - 2 * y[q.source]) * logit)
            self.assertAlmostEqual(np.sum(q.mass * loss), 0.9, places=11)
            self.assertAlmostEqual(q.score, q.dual, places=11)

    def test_baseline_already_satisfies_target(self):
        net = torch.nn.Sequential(torch.nn.Linear(1, 2, dtype=torch.double))
        net.eval().requires_grad_(False)
        net[0].weight.copy_(torch.tensor([[0.0], [1.0]]))
        net[0].bias.zero_()
        x = torch.ones(2, 1, dtype=torch.double)
        y = torch.zeros(2, dtype=torch.long)
        for kind in ("lr", "mlp"):
            for loss in ("01", "ce"):
                for div in ("kl", "chi2"):
                    with self.subTest(kind=kind, loss=loss, divergence=div):
                        trace, plan = evaluate(net, x, y, kind, loss, div, 0.5, 0.2, 0.3, 2, 0.1, 2)
                        self.assertTrue(np.isfinite(trace).all())
                        self.assertGreater(plan.baseline, 0.3)
                        self.assertAlmostEqual(plan.risk, plan.baseline)
                        self.assertEqual(plan.score, 0.0)
                        np.testing.assert_array_equal(plan.points, x.numpy())

    def test_constant_classifier_only_reweights(self):
        net = torch.nn.Sequential(torch.nn.Linear(1, 2, dtype=torch.double))
        net.eval().requires_grad_(False)
        net[0].weight.zero_()
        net[0].bias.copy_(torch.tensor([1.0, 0.0]))
        x = torch.zeros(2, 1, dtype=torch.double)
        y = torch.tensor([0, 1])
        trace, plan = evaluate(net, x, y, "lr", "01", "chi2", 0.5, 0.2, 0.75, 2, None, 2)
        self.assertTrue(np.isfinite(trace).all())
        self.assertEqual(plan.transport, 0.0)
        self.assertAlmostEqual(plan.risk, 0.75)

    def test_fractional_knapsack_with_ties(self):
        x = np.array([[1.0], [1.0], [3.0]])
        q = solve(x, [1] * 3, [1], r=0.25, theta1=2, theta2=np.inf, loss="01")
        self.assertAlmostEqual(q.score, 0.5)
        self.assertAlmostEqual(q.mass @ (q.points[:, 0] <= 0), 0.25)
        np.testing.assert_allclose(q.weights, 1 / 3)
        self.assertGreater(len(q.mass), 3)

    def test_ce_two_global_maxima(self):
        q = solve([[3]], [1], [1], r=1.0, theta1=0.5, theta2=1)
        self.assertAlmostEqual(q.h, 6.0)
        self.assertEqual(len(q.mass), 2)
        self.assertAlmostEqual(q.mass @ np.logaddexp(0.0, -q.points[:, 0]), 1.0)
        self.assertAlmostEqual(q.score, q.dual, places=11)

    def test_feature_constraint(self):
        q = solve([[1, 1]], [1], [1, 2], feature=1, r=1.0, theta1=1, theta2=np.inf, loss="01")
        self.assertAlmostEqual(q.score, 2.25)
        np.testing.assert_array_equal(q.points[:, 0], 1)

    def test_infeasible_and_endpoint(self):
        with self.assertRaises(ValueError):
            solve([[1]], [1], [1], r=0.5, theta1=np.inf, theta2=1, loss="01")
        with self.assertRaises(ValueError):
            solve([[1]], [1], [0], r=2, theta1=0.5, theta2=0.5)
        q = solve([[1], [-1]], [1, 1], [1], r=1, theta1=np.inf, theta2=0.2, loss="01")
        self.assertAlmostEqual(q.score, 0.2 * np.log(2))

    def test_invalid_inputs(self):
        for param in [
            {"r": -1},
            {"theta1": 0},
            {"theta2": np.nan},
            {"divergence": "other"},
            {"loss": "other"},
            {"feature": 1},
        ]:
            args = {"r": 0.5, "theta1": 0.2, "theta2": 0.2}
            args.update(param)
            with self.assertRaises(ValueError):
                solve([[1]], [1], [1], **args)

    def test_finite_support_and_splitting(self):
        z = np.array([[[0.0], [2.0]], [[1.0], [4.0]]])
        q = solve_candidates(z, [[0, 1], [0, 1]], r=0.6, theta1=1, theta2=np.inf)
        self.assertAlmostEqual(q.score, 0.5 * 4 + 0.1 * 9)
        self.assertAlmostEqual(q.risk, 0.6)
        self.assertAlmostEqual(q.mass.sum(), 1)

    def test_kl_overflow_and_sparse_chi2(self):
        for div in ("kl", "chi2"):
            q = solve([[1000], [-1000]], [1, 1], [1], r=999, theta1=np.inf, theta2=0.01, divergence=div)
            self.assertAlmostEqual(q.risk, 999)
            self.assertAlmostEqual(q.dual, q.score)
        q = solve_candidates(
            [[[0]], [[1]], [[2]]], [[0], [1], [10]], r=9.99, theta1=1, theta2=0.1, divergence="chi2"
        )
        self.assertEqual(q.mass[0], 0)

    def test_acs_fit(self):
        model, x, y = train("mlp", 11)
        loss = torch.nn.functional.cross_entropy(model(x[2000:].float()), y[2000:]).item()
        self.assertAlmostEqual(loss, 0.220939, places=4)


if __name__ == "__main__":
    unittest.main()
