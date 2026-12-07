from pathlib import Path
import csv
import tempfile
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from epi_pinn.config import CausalTrainingConfig, causal_training_config
from epi_pinn.losses import levelset_derivatives, pde_residual
from epi_pinn.models import DepositionPINN, EtchPINN
from epi_pinn.sampling import FEATURE_NAMES
from epi_pinn.train import (
    TRAINING_LOG_HEADER,
    _append_causal_bin_rows,
    _append_log_row,
    _compute_training_losses,
    _save_checkpoint,
    _validate_causal_training_contract,
)


class ToyPINN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.4, dtype=torch.float64))

    def forward(
        self,
        features,
        contour,
        raw_phi0,
        duration,
        rate,
        clip_distance,
        length_y=None,
    ):
        phi = raw_phi0 + features[:, 2] * (
            self.scale * features[:, 0] + 0.5 * features[:, 1]
        )
        velocity = self.scale.expand_as(phi)
        return phi, velocity


class CausalIntegrationTests(unittest.TestCase):
    def test_absent_config_is_legacy_iid(self):
        causal = causal_training_config({"training": {"adam_steps": 10}})
        self.assertFalse(causal.enabled)
        self.assertEqual(causal.time_sampling, "iid")
        self.assertEqual(causal.effective_epsilon(1, 10), (0.0, 0))

    def test_schedule_boundaries_and_validation(self):
        causal = causal_training_config(
            {
                "training": {
                    "adam_steps": 10,
                    "causal": {
                        "enabled": True,
                        "time_sampling": "stratified",
                        "epsilon_mode": "schedule",
                        "epsilon_schedule": [0.1, 1.0, 10.0],
                    },
                }
            }
        )
        self.assertEqual(causal.effective_epsilon(1, 10), (0.1, 0))
        self.assertEqual(causal.effective_epsilon(5, 10), (1.0, 1))
        self.assertEqual(causal.effective_epsilon(10, 10), (10.0, 2))

        with self.assertRaisesRegex(ValueError, "requires positive"):
            _validate_causal_training_contract(
                causal,
                collocation_batch_size=0,
                pde_weight=0.0,
                use_lbfgs=False,
                lbfgs_steps=0,
            )
        with self.assertRaisesRegex(ValueError, "LBFGS"):
            _validate_causal_training_contract(
                causal,
                collocation_batch_size=32,
                pde_weight=0.2,
                use_lbfgs=True,
                lbfgs_steps=1,
            )

    def test_hard_initial_condition_for_both_process_signs(self):
        config = {
            "solution_hidden_dim": 4,
            "solution_depth": 1,
            "velocity_hidden_dim": 4,
            "velocity_depth": 1,
            "contour_embedding_dim": 4,
            "hard_initial_condition": True,
        }
        features = torch.zeros((3, len(FEATURE_NAMES)), dtype=torch.float64)
        contour = torch.zeros((20, 3), dtype=torch.float64)
        raw_phi0 = torch.tensor([-2.0, 0.5, 3.0], dtype=torch.float64)
        duration = torch.tensor(5.0, dtype=torch.float64)
        rate = torch.tensor(0.2, dtype=torch.float64)
        for model in (DepositionPINN(config), EtchPINN(config)):
            phi, _ = model.to(dtype=torch.float64)(
                features, contour, raw_phi0, duration, rate, 32.0
            )
            torch.testing.assert_close(phi, raw_phi0)

    def test_loss_wiring_replaces_only_pde_component(self):
        features = np.zeros((8, len(FEATURE_NAMES)), dtype=np.float64)
        features[:, 0] = np.linspace(-0.8, 0.8, 8)
        features[:, 1] = np.linspace(0.5, -0.5, 8)
        item = {
            "features": features,
            "raw_phi0": np.zeros(8, dtype=np.float64),
            "phi_target": np.zeros(8, dtype=np.float64),
            "contour": np.zeros((20, 3), dtype=np.float64),
            "duration_s": 2.0,
            "average_rate": 1.0,
            "clip_distance": 32.0,
            "length_x": 2.0,
            "length_y": 2.0,
            "process_sign": 1.0,
            "shape": (2, 4),
        }
        batch = {
            "endpoint_indices": np.array([0, 7], dtype=np.int64),
            "collocation_indices": np.arange(8, dtype=np.int64),
            "collocation_tau": np.array(
                [0.05, 0.15, 0.30, 0.40, 0.55, 0.65, 0.80, 0.95], dtype=np.float64
            ),
        }
        weights = {
            "sdf": 1.0,
            "dice": 0.0,
            "mae": 0.0,
            "pde": 0.2,
            "eikonal": 0.0,
            "sign": 0.0,
            "velocity_jacobian": 0.0,
            "curvature_velocity": 0.0,
            "normal_consistency": 0.0,
            "velocity_smoothness": 0.0,
        }
        model = ToyPINN()
        causal = CausalTrainingConfig(
            enabled=True,
            time_sampling="stratified",
            num_bins=4,
            gate_scale="raw",
            epsilon=1.0,
        )
        result = _compute_training_losses(
            model,
            item,
            batch,
            torch.float64,
            "cpu",
            weights,
            True,
            causal_config=causal,
            causal_epsilon=1.0,
        )
        expected = result["sdf"] + 0.2 * result["pde_causal"]
        torch.testing.assert_close(result["loss"], expected)
        torch.testing.assert_close(
            result["loss_unweighted_pde"], result["sdf"] + 0.2 * result["pde"]
        )
        self.assertLessEqual(
            float(result["pde_causal"].detach()), float(result["pde"].detach())
        )
        result["loss"].backward()
        self.assertTrue(torch.isfinite(model.scale.grad))
        self.assertNotEqual(float(model.scale.grad), 0.0)

        bin_rows = []
        _append_causal_bin_rows(bin_rows, 1, {"id": "M1"}, result)
        self.assertEqual([row["bin_index"] for row in bin_rows], list(range(4)))
        self.assertEqual(sum(row["point_count"] for row in bin_rows), 8)

    def test_final_checkpoint_schema_remains_loadable(self):
        model = torch.nn.Linear(2, 1).to(dtype=torch.float64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deposition_best.pt"
            _save_checkpoint(
                model,
                path,
                "deposition",
                0.25,
                {"model": {}},
                checkpoint_selection="final",
                selection_step=20,
            )
            checkpoint = torch.load(path, map_location="cpu")
        self.assertEqual(checkpoint["process_name"], "deposition")
        self.assertEqual(checkpoint["checkpoint_selection"], "final")
        self.assertEqual(checkpoint["selection_step"], 20)
        self.assertEqual(set(checkpoint["model_state_dict"]), set(model.state_dict()))

    def test_constant_speed_plane_has_near_zero_residual(self):
        dtype = torch.float64
        features = torch.zeros((6, len(FEATURE_NAMES)), dtype=dtype, requires_grad=True)
        xi = torch.linspace(-1.0, 1.0, 6, dtype=dtype)
        tau = torch.linspace(0.0, 1.0, 6, dtype=dtype)
        with torch.no_grad():
            features[:, 0] = xi
            features[:, 2] = tau
        length_x = 4.0
        duration = torch.tensor(5.0, dtype=dtype)
        velocity = torch.full((6,), 0.3, dtype=dtype)
        phi = features[:, 0] * (length_x / 2.0) - velocity * duration * features[:, 2]
        phi_x, phi_y, phi_t = levelset_derivatives(
            phi, features, duration, length_x=length_x, length_y=2.0
        )
        residual = pde_residual(phi_x, phi_y, phi_t, velocity)
        self.assertLess(float(torch.max(torch.abs(residual))), 1.0e-8)

    def test_cpu_adam_smoke_writes_log_and_checkpoint(self):
        features = np.zeros((4, len(FEATURE_NAMES)), dtype=np.float64)
        features[:, 0] = [-0.8, -0.2, 0.2, 0.8]
        item = {
            "id": "synthetic",
            "features": features,
            "raw_phi0": np.zeros(4),
            "phi_target": np.zeros(4),
            "contour": np.zeros((20, 3)),
            "duration_s": 2.0,
            "average_rate": 1.0,
            "clip_distance": 32.0,
            "length_x": 2.0,
            "length_y": 2.0,
            "process_sign": 1.0,
            "shape": (2, 2),
        }
        batch = {
            "endpoint_indices": np.arange(4, dtype=np.int64),
            "collocation_indices": np.arange(4, dtype=np.int64),
            "collocation_tau": np.array([0.1, 0.3, 0.6, 0.9]),
        }
        loss_weights = {
            "sdf": 1.0,
            "dice": 0.0,
            "mae": 0.0,
            "pde": 0.2,
            "eikonal": 0.0,
            "sign": 0.0,
            "velocity_jacobian": 0.0,
            "curvature_velocity": 0.0,
            "normal_consistency": 0.0,
            "velocity_smoothness": 0.0,
        }
        causal = CausalTrainingConfig(
            enabled=True,
            time_sampling="stratified",
            num_bins=2,
            gate_scale="raw",
            epsilon=0.5,
        )
        model = ToyPINN()
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-2)
        rows = []
        for step in range(1, 4):
            optimizer.zero_grad(set_to_none=True)
            result = _compute_training_losses(
                model,
                item,
                batch,
                torch.float64,
                "cpu",
                loss_weights,
                True,
                causal_config=causal,
                causal_epsilon=0.5,
            )
            result["loss"].backward()
            optimizer.step()
            _append_log_row(rows, step, item, result, model)

        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            log_path = directory_path / "synthetic_training.csv"
            with log_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(TRAINING_LOG_HEADER)
                writer.writerows(rows)
            checkpoint_path = directory_path / "synthetic_best.pt"
            _save_checkpoint(
                model,
                checkpoint_path,
                "deposition",
                float(result["loss"].detach()),
                {"training": {"causal": {"enabled": True}}},
                checkpoint_selection="final",
                selection_step=3,
            )
            self.assertTrue(log_path.exists())
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 4)
            self.assertTrue(checkpoint_path.exists())


if __name__ == "__main__":
    unittest.main()
