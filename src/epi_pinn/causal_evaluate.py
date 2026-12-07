"""Fixed-probe diagnostics for causal PDE residuals."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch

from epi_pinn.config import (
    causal_training_config,
    device_name,
    load_config,
    output_dir,
    project_root_from_config_path,
)
from epi_pinn.excel_io import load_state_arrays
from epi_pinn.losses import causal_pde_reduction, levelset_derivatives, pde_residual
from epi_pinn.rollout import _load_model
from epi_pinn.sampling import sample_collocation_indices
from epi_pinn.train import _prepare_transitions, torch_dtype


PROBE_COLUMNS = [
    "process",
    "transition_id",
    "bin_index",
    "tau_lo",
    "tau_hi",
    "point_count",
    "pde_bin_raw_loss",
    "pde_bin_gate_loss",
    "causal_weight",
    "epsilon",
    "scale",
]


def _evaluate_transition(
    model: torch.nn.Module,
    item: Mapping[str, Any],
    *,
    process_name: str,
    num_points: int,
    num_bins: int,
    epsilon: float,
    gate_scale: str,
    rate_floor: float,
    sampling: Mapping[str, Any],
    rng: np.random.Generator,
    dtype: torch.dtype,
    device: str,
) -> tuple[list[Dict[str, Any]], Dict[str, float]]:
    indices, tau = sample_collocation_indices(
        item["collocation_pools"],
        num_points,
        float(sampling.get("collocation_interface_fraction", 0.60)),
        float(sampling.get("collocation_contour_fraction", 0.20)),
        float(sampling.get("collocation_global_fraction", 0.20)),
        rng,
        time_sampling="stratified",
        num_time_bins=num_bins,
    )
    feature_values = item["features"][indices].copy()
    feature_values[:, 2] = tau
    features = torch.as_tensor(feature_values, dtype=dtype, device=device).requires_grad_(True)
    raw_phi0 = torch.as_tensor(item["raw_phi0"][indices], dtype=dtype, device=device)
    contour = torch.as_tensor(item["contour"], dtype=dtype, device=device)
    duration = torch.tensor(float(item["duration_s"]), dtype=dtype, device=device)
    rate = torch.tensor(float(item["average_rate"]), dtype=dtype, device=device)

    phi, velocity = model(
        features,
        contour,
        raw_phi0,
        duration,
        rate,
        item["clip_distance"],
        length_y=item["length_y"],
    )
    phi_x, phi_y, phi_t = levelset_derivatives(
        phi,
        features,
        duration,
        item["length_x"],
        item["length_y"],
    )
    residual = pde_residual(phi_x, phi_y, phi_t, velocity)
    scale = 1.0 if gate_scale == "raw" else max(abs(float(item["average_rate"])), rate_floor)
    reduction = causal_pde_reduction(
        residual,
        features[:, 2],
        num_bins=num_bins,
        epsilon=epsilon,
        scale=scale,
    )
    counts = reduction["counts"].detach().cpu().tolist()
    raw_losses = reduction["per_bin"].detach().cpu().tolist()
    gate_losses = reduction["gate_loss"].detach().cpu().tolist()
    weights = reduction["weights"].detach().cpu().tolist()
    rows = []
    for index in range(num_bins):
        rows.append(
            {
                "process": process_name,
                "transition_id": str(item["id"]),
                "bin_index": index,
                "tau_lo": index / num_bins,
                "tau_hi": (index + 1) / num_bins,
                "point_count": int(counts[index]),
                "pde_bin_raw_loss": float(raw_losses[index]),
                "pde_bin_gate_loss": float(gate_losses[index]),
                "causal_weight": float(weights[index]),
                "epsilon": epsilon,
                "scale": scale,
            }
        )
    return rows, {
        "raw_pde_loss": float(reduction["raw"].detach().cpu()),
        "causal_pde_loss": float(reduction["causal"].detach().cpu()),
        "early_bin_raw_loss": float(raw_losses[0]),
        "late_bin_raw_loss": float(raw_losses[-1]),
        "max_bin_raw_loss": float(max(raw_losses)),
        "min_weight": float(min(weights)),
        "last_weight": float(weights[-1]),
    }


def evaluate_causal_residuals(
    config_path: str,
    *,
    processes: Sequence[str] = ("deposition", "etch"),
    num_points: int = 8192,
    seed: int = 12345,
    infer_missing_rates: bool = False,
) -> Dict[str, Path]:
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    config = load_config(config_path)
    causal = causal_training_config(config)
    if num_points < causal.num_bins:
        raise ValueError("num_points must be at least training.causal.num_bins")
    root = project_root_from_config_path(config_path)
    out_dir = output_dir(config, root)
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    states = load_state_arrays(config, base_dir=root)
    device = device_name(config)
    dtype = torch_dtype(config.get("training", {}).get("dtype", "float64"))
    epsilon, stage = causal.effective_epsilon(
        int(config.get("training", {}).get("adam_steps", 1)),
        int(config.get("training", {}).get("adam_steps", 1)),
    )
    rng = np.random.default_rng(seed)
    outputs: Dict[str, Path] = {}

    for process_name in processes:
        if process_name not in {"deposition", "etch"}:
            raise ValueError(f"Unsupported process: {process_name}")
        checkpoint_path = out_dir / "checkpoints" / f"{process_name}_best.pt"
        model = _load_model(config, process_name, checkpoint_path, device, dtype)
        if model is None:
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
        model.eval()
        probe_rows: list[Dict[str, Any]] = []
        transition_summaries = []
        for item in _prepare_transitions(config, states, process_name, infer_missing_rates):
            rows, transition_summary = _evaluate_transition(
                model,
                item,
                process_name=process_name,
                num_points=num_points,
                num_bins=causal.num_bins,
                epsilon=epsilon,
                gate_scale=causal.gate_scale,
                rate_floor=causal.rate_floor,
                sampling=config.get("sampling", {}),
                rng=rng,
                dtype=dtype,
                device=device,
            )
            probe_rows.extend(rows)
            transition_summaries.append({"transition_id": str(item["id"]), **transition_summary})

        csv_path = metrics_dir / f"{process_name}_causal_residual_probe.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=PROBE_COLUMNS)
            writer.writeheader()
            writer.writerows(probe_rows)
        summary = {
            "process": process_name,
            "checkpoint": str(checkpoint_path),
            "seed": seed,
            "num_points_per_transition": num_points,
            "num_bins": causal.num_bins,
            "epsilon": epsilon,
            "epsilon_stage": stage,
            "gate_scale": causal.gate_scale,
            "process_summary": {
                "raw_pde_loss": float(
                    np.mean([entry["raw_pde_loss"] for entry in transition_summaries])
                ),
                "causal_pde_loss": float(
                    np.mean([entry["causal_pde_loss"] for entry in transition_summaries])
                ),
                "early_bin_raw_loss": float(
                    np.mean([entry["early_bin_raw_loss"] for entry in transition_summaries])
                ),
                "late_bin_raw_loss": float(
                    np.mean([entry["late_bin_raw_loss"] for entry in transition_summaries])
                ),
                "max_bin_raw_loss": float(
                    max(entry["max_bin_raw_loss"] for entry in transition_summaries)
                ),
            },
            "transitions": transition_summaries,
        }
        json_path = metrics_dir / f"{process_name}_causal_residual_probe.json"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        outputs[process_name] = json_path
    return outputs
