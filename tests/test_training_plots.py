from pathlib import Path
import sys
import tempfile
import types
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Import training_plots.py without loading package __init__, which pulls in training dependencies.
PACKAGE = types.ModuleType("epi_pinn")
PACKAGE.__path__ = [str(ROOT / "src" / "epi_pinn")]
sys.modules.setdefault("epi_pinn", PACKAGE)

from epi_pinn import training_plots


class TrainingPlotTests(unittest.TestCase):
    def test_raw_loss_components_reads_known_log_columns(self):
        frame = pd.DataFrame(
            {
                "sdf_loss": [2.0],
                "dice_loss": [3.0],
                "unrelated": [99.0],
            }
        )

        raw = training_plots.raw_loss_components(frame)

        self.assertEqual(list(raw.columns), ["sdf", "dice"])
        self.assertAlmostEqual(raw.loc[0, "sdf"], 2.0)
        self.assertAlmostEqual(raw.loc[0, "dice"], 3.0)

    def test_weighted_loss_components_use_config_weights_and_skip_missing(self):
        frame = pd.DataFrame(
            {
                "sdf_loss": [2.0],
                "dice_loss": [3.0],
                "pde_loss": [4.0],
            }
        )

        weighted = training_plots.weighted_loss_components(
            frame,
            {"sdf": 0.5, "dice": 2.0, "pde": 0.25},
        )

        self.assertEqual(list(weighted.columns), ["sdf", "dice", "pde"])
        self.assertAlmostEqual(weighted.loc[0, "sdf"], 1.0)
        self.assertAlmostEqual(weighted.loc[0, "dice"], 6.0)
        self.assertAlmostEqual(weighted.loc[0, "pde"], 1.0)

    def test_weighted_pde_prefers_causal_column_with_legacy_fallback(self):
        causal_frame = pd.DataFrame({"pde_loss": [4.0], "pde_causal_loss": [1.5]})
        legacy_frame = pd.DataFrame({"pde_loss": [4.0]})

        causal = training_plots.weighted_loss_components(causal_frame, {"pde": 0.2})
        legacy = training_plots.weighted_loss_components(legacy_frame, {"pde": 0.2})

        self.assertAlmostEqual(causal.loc[0, "pde"], 0.3)
        self.assertAlmostEqual(legacy.loc[0, "pde"], 0.8)

    def test_loss_component_fractions_sum_to_one_and_handle_zero_rows(self):
        weighted = pd.DataFrame({"sdf": [1.0, 0.0], "dice": [3.0, 0.0]})

        fractions = training_plots.loss_component_fractions(weighted)

        self.assertAlmostEqual(fractions.loc[0].sum(), 1.0)
        self.assertAlmostEqual(fractions.loc[0, "sdf"], 0.25)
        self.assertAlmostEqual(fractions.loc[0, "dice"], 0.75)
        self.assertAlmostEqual(fractions.loc[1].sum(), 0.0)

    def test_smoothness_components_are_available_for_weighted_plots(self):
        frame = pd.DataFrame(
            {
                "normal_consistency_loss": [0.4],
                "velocity_smoothness_loss": [0.5],
            }
        )

        weighted = training_plots.weighted_loss_components(
            frame,
            {"normal_consistency": 0.1, "velocity_smoothness": 0.01},
        )

        self.assertAlmostEqual(weighted.loc[0, "normal_consistency"], 0.04)
        self.assertAlmostEqual(weighted.loc[0, "velocity_smoothness"], 0.005)

    def test_causal_diagnostic_plot_is_written(self):
        training_frame = pd.DataFrame(
            {
                "step": [1, 2],
                "pde_loss": [2.0, 1.0],
                "pde_causal_loss": [1.5, 0.8],
                "causal_epsilon": [1.0, 1.0],
                "causal_min_weight": [0.2, 0.4],
                "causal_mean_weight": [0.6, 0.7],
                "causal_last_weight": [0.2, 0.4],
            }
        )
        bin_frame = pd.DataFrame(
            {
                "step": [1, 1, 2, 2],
                "bin_index": [0, 1, 0, 1],
                "pde_bin_raw_loss": [1.0, 3.0, 0.5, 1.5],
                "causal_weight": [1.0, 0.2, 1.0, 0.4],
                "epsilon": [1.0, 1.0, 1.0, 1.0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "causal.png"
            training_plots._plot_causal_diagnostics(
                "deposition", training_frame, bin_frame, output
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
