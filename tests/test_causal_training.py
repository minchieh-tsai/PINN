from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epi_pinn.losses import causal_pde_reduction


class CausalPdeReductionTests(unittest.TestCase):
    def test_epsilon_zero_matches_raw_loss_and_gradient(self):
        residual = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float64, requires_grad=True)
        tau = torch.tensor([0.1, 0.3, 0.6, 0.9], dtype=torch.float64)
        result = causal_pde_reduction(residual, tau, num_bins=2, epsilon=0.0)
        expected = residual.square().mean()
        torch.testing.assert_close(result["causal"], expected, rtol=0.0, atol=0.0)
        grad = torch.autograd.grad(result["causal"], residual)[0]
        torch.testing.assert_close(grad, 2.0 * residual.detach() / residual.numel())

    def test_hand_calculated_weights_and_stop_gradient(self):
        residual = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        tau = torch.tensor([0.1, 0.4, 0.8], dtype=torch.float64)
        result = causal_pde_reduction(residual, tau, num_bins=3, epsilon=1.0)
        expected_weights = torch.tensor(
            [1.0, math.exp(-1.0), math.exp(-5.0)], dtype=torch.float64
        )
        expected_loss = (1.0 + 4.0 * math.exp(-1.0) + 9.0 * math.exp(-5.0)) / 3.0
        torch.testing.assert_close(result["per_bin"], torch.tensor([1.0, 4.0, 9.0], dtype=torch.float64))
        torch.testing.assert_close(result["weights"], expected_weights)
        torch.testing.assert_close(result["causal"], torch.tensor(expected_loss, dtype=torch.float64))
        self.assertFalse(result["weights"].requires_grad)
        grad = torch.autograd.grad(result["causal"], residual)[0]
        torch.testing.assert_close(grad, 2.0 * expected_weights * residual.detach() / 3.0)

    def test_prefix_monotonicity_and_last_bin_is_not_in_a_gate(self):
        tau = torch.tensor([0.1, 0.4, 0.8], dtype=torch.float64)
        base = causal_pde_reduction(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            tau,
            num_bins=3,
            epsilon=1.0,
        )
        early_larger = causal_pde_reduction(
            torch.tensor([2.0, 2.0, 3.0], dtype=torch.float64),
            tau,
            num_bins=3,
            epsilon=1.0,
        )
        late_larger = causal_pde_reduction(
            torch.tensor([1.0, 2.0, 30.0], dtype=torch.float64),
            tau,
            num_bins=3,
            epsilon=1.0,
        )
        self.assertEqual(float(base["weights"][0]), 1.0)
        self.assertTrue(torch.all(base["weights"][1:] <= base["weights"][:-1]))
        self.assertLess(float(early_larger["weights"][1]), float(base["weights"][1]))
        torch.testing.assert_close(late_larger["weights"], base["weights"])

    def test_unequal_counts_shuffle_and_gate_scale_invariance(self):
        residual = torch.tensor([1., 2., 3., 4., 5., 6., 7.], dtype=torch.float64, requires_grad=True)
        tau = torch.tensor([0.05, 0.15, 0.35, 0.45, 0.65, 0.75, 0.95], dtype=torch.float64)
        result = causal_pde_reduction(residual, tau, num_bins=3, epsilon=0.7, scale=2.0)
        self.assertEqual(result["counts"].tolist(), [2, 3, 2])
        permutation = torch.tensor([6, 2, 0, 5, 1, 4, 3])
        shuffled_residual = residual.detach()[permutation].clone().requires_grad_(True)
        shuffled = causal_pde_reduction(
            shuffled_residual, tau[permutation], num_bins=3, epsilon=0.7, scale=2.0
        )
        torch.testing.assert_close(shuffled["per_bin"], result["per_bin"])
        torch.testing.assert_close(shuffled["weights"], result["weights"])
        torch.testing.assert_close(shuffled["causal"], result["causal"])
        grad = torch.autograd.grad(result["causal"], residual)[0]
        shuffled_grad = torch.autograd.grad(shuffled["causal"], shuffled_residual)[0]
        restored = torch.empty_like(shuffled_grad)
        restored[permutation] = shuffled_grad
        torch.testing.assert_close(restored, grad)

        scaled = causal_pde_reduction(
            residual.detach() * 3.0, tau, num_bins=3, epsilon=0.7, scale=6.0
        )
        torch.testing.assert_close(scaled["weights"], result["weights"])
        torch.testing.assert_close(scaled["raw"], result["raw"].detach() * 9.0)
        torch.testing.assert_close(scaled["causal"], result["causal"].detach() * 9.0)

    def test_boundaries_underflow_k1_and_invalid_inputs(self):
        boundary = causal_pde_reduction(
            torch.ones(4, dtype=torch.float64),
            torch.tensor([0.0, 0.5, 0.75, 1.0], dtype=torch.float64),
            num_bins=2,
            epsilon=1.0e9,
        )
        self.assertEqual(boundary["counts"].tolist(), [1, 3])
        self.assertEqual(float(boundary["weights"][0]), 1.0)
        self.assertEqual(float(boundary["weights"][1]), 0.0)
        k1 = causal_pde_reduction(
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([0.0, 1.0], dtype=torch.float32),
            num_bins=1,
            epsilon=100.0,
        )
        self.assertEqual(k1["weights"].tolist(), [1.0])

        cases = [
            (torch.ones(2), torch.ones(3), {"num_bins": 1, "epsilon": 1.0}),
            (torch.ones(2), torch.tensor([0.1, 0.2]), {"num_bins": 3, "epsilon": 1.0}),
            (torch.ones(2), torch.tensor([-0.1, 0.2]), {"num_bins": 1, "epsilon": 1.0}),
            (torch.ones(2), torch.tensor([0.1, float("nan")]), {"num_bins": 1, "epsilon": 1.0}),
            (torch.tensor([1.0, float("inf")]), torch.tensor([0.1, 0.2]), {"num_bins": 1, "epsilon": 1.0}),
            (torch.ones(2), torch.tensor([0.1, 0.2]), {"num_bins": 1, "epsilon": -1.0}),
            (torch.ones(2), torch.tensor([0.1, 0.2]), {"num_bins": 1, "epsilon": 1.0, "scale": 0.0}),
            (torch.ones(2), torch.tensor([0.1, 0.1]), {"num_bins": 2, "epsilon": 1.0}),
        ]
        for residual, tau, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                causal_pde_reduction(residual, tau, **kwargs)


if __name__ == "__main__":
    unittest.main()
