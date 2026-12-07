from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epi_pinn.sampling import sample_collocation_indices, sample_stratified_tau


def pools():
    return {
        "interface": np.arange(0, 100, dtype=np.int64),
        "contour": np.arange(100, 180, dtype=np.int64),
        "global": np.arange(180, 500, dtype=np.int64),
    }


class CausalSamplingTests(unittest.TestCase):
    def test_stratified_tau_budget_bins_and_reproducibility(self):
        first = sample_stratified_tau(8192, 16, np.random.default_rng(42))
        second = sample_stratified_tau(8192, 16, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        bins = np.minimum((first * 16).astype(np.int64), 15)
        np.testing.assert_array_equal(np.bincount(bins, minlength=16), np.full(16, 512))
        self.assertTrue(np.all((first >= 1.0e-4) & (first <= 1.0 - 1.0e-4)))

    def test_non_divisible_budget_has_no_empty_bins(self):
        tau = sample_stratified_tau(17, 5, np.random.default_rng(7))
        counts = np.bincount(np.minimum((tau * 5).astype(np.int64), 4), minlength=5)
        self.assertEqual(int(counts.sum()), 17)
        self.assertTrue(np.all(counts >= 3))
        self.assertTrue(np.all(counts <= 4))

    def test_stratified_collocation_preserves_budget_and_is_reproducible(self):
        args = (pools(), 101, 0.60, 0.20, 0.20)
        first = sample_collocation_indices(
            *args, np.random.default_rng(9), time_sampling="stratified", num_time_bins=8
        )
        second = sample_collocation_indices(
            *args, np.random.default_rng(9), time_sampling="stratified", num_time_bins=8
        )
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[0].shape, (101,))
        self.assertEqual(first[1].shape, (101,))
        bins = np.minimum((first[1] * 8).astype(np.int64), 7)
        self.assertTrue(np.all(np.bincount(bins, minlength=8) > 0))

    def test_iid_path_matches_historical_algorithm(self):
        seed = 13
        expected_rng = np.random.default_rng(seed)
        pool_map = pools()
        n_interface, n_contour, n_global = 6, 2, 2
        expected_indices = np.concatenate(
            [
                expected_rng.choice(pool_map["interface"], size=n_interface, replace=False),
                expected_rng.choice(pool_map["contour"], size=n_contour, replace=False),
                expected_rng.choice(pool_map["global"], size=n_global, replace=False),
            ]
        ).astype(np.int64)
        expected_rng.shuffle(expected_indices)
        expected_tau = expected_rng.uniform(1.0e-4, 1.0 - 1.0e-4, size=10).astype(np.float64)

        indices, tau = sample_collocation_indices(
            pool_map, 10, 0.6, 0.2, 0.2, np.random.default_rng(seed)
        )
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(tau, expected_tau)

    def test_invalid_sampling_configuration_fails(self):
        with self.assertRaises(ValueError):
            sample_stratified_tau(3, 4, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            sample_collocation_indices(
                pools(), 8, 0.6, 0.3, 0.3, np.random.default_rng(1),
                time_sampling="stratified", num_time_bins=4,
            )
        with self.assertRaises(ValueError):
            sample_collocation_indices(
                pools(), 8, 0.6, -0.1, 0.5, np.random.default_rng(1),
                time_sampling="stratified", num_time_bins=4,
            )


if __name__ == "__main__":
    unittest.main()
