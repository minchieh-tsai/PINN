"""Training entry points for deposition and etch PINN models."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from epi_pinn.baseline import estimate_average_rate_from_pair
from epi_pinn.config import (
    CausalTrainingConfig,
    average_rate,
    causal_training_config,
    device_name,
    load_config,
    output_dir,
    process_config,
    project_root_from_config_path,
    rate_reference,
    save_config,
    schedule_seconds,
)
from epi_pinn.contour import extract_contour20
from epi_pinn.excel_io import load_state_arrays
from epi_pinn.losses import (
    curvature_velocity_loss,
    dice_loss,
    eikonal_loss,
    endpoint_mae_loss,
    endpoint_sdf_loss,
    levelset_derivatives,
    normal_consistency_loss,
    causal_pde_reduction,
    pde_residual,
    pde_residual_loss,
    sign_loss,
    velocity_jacobian_loss,
    velocity_neighbor_smoothness_loss,
)
from epi_pinn.models import DepositionPINN, EtchPINN
from epi_pinn.sampling import (
    build_collocation_pools,
    build_features,
    full_grid_query,
    sample_collocation_indices,
    sample_endpoint_indices,
    sample_neighbor_stencils,
    transition_key,
)
from epi_pinn.sdf import ensure_signed_distance


LossRow = Tuple[Any, ...]


def torch_dtype(name: str) -> torch.dtype:
    return torch.float64 if str(name).lower() == "float64" else torch.float32


def make_model(process_name: str, config: Mapping[str, Any]) -> torch.nn.Module:
    if process_name == "deposition":
        return DepositionPINN(config.get("model", {}))
    if process_name == "etch":
        return EtchPINN(config.get("model", {}))
    raise ValueError("process_name must be 'deposition' or 'etch'")


def _current_scalar_parameter(model: torch.nn.Module, method_name: str) -> float:
    value_fn = getattr(model, method_name, None)
    if value_fn is None:
        return float("nan")
    with torch.no_grad():
        return float(value_fn().detach().cpu())


def current_beta_kappa(model: torch.nn.Module) -> float:
    return _current_scalar_parameter(model, "curvature_velocity_weight_value")


def current_transport_alpha(model: torch.nn.Module) -> float:
    return _current_scalar_parameter(model, "transport_alpha_value")


def current_transport_ld(model: torch.nn.Module) -> float:
    return _current_scalar_parameter(model, "transport_ld_value")


def _prepare_transitions(
    config: Mapping[str, Any],
    states: Mapping[str, np.ndarray],
    process_name: str,
    infer_missing_rates: bool,
) -> List[Dict[str, Any]]:
    transitions = config.get("transitions", {}).get(transition_key(config, process_name), [])
    if not transitions:
        raise ValueError(f"No configured training transitions for {process_name}")

    proc = process_config(config, process_name)
    process_sign = float(proc["sign"])
    level_cfg = config.get("level_set", {})
    contour_cfg = config.get("contour", {})
    spatial_cfg = config.get("spatial", {})
    narrow_band = float(level_cfg.get("narrow_band_distance", 8.0))
    clip_distance = float(level_cfg.get("phi_clip_distance", 32.0))
    duration_reference = float(proc.get("duration_reference_s", 1.0))
    pixel_size_x = float(spatial_cfg.get("pixel_size_x", 1.0))
    pixel_size_y = float(spatial_cfg.get("pixel_size_y", 1.0))
    prepared: List[Dict[str, Any]] = []

    for transition in transitions:
        cycle = int(transition["cycle"])
        input_state = str(transition["input_state"])
        target_state = str(transition["target_state"])
        phi_initial = ensure_signed_distance(states[input_state], level_cfg)
        phi_target = ensure_signed_distance(states[target_state], level_cfg)
        duration = schedule_seconds(config, process_name, cycle)
        inferred_rate = None
        if infer_missing_rates:
            inferred_rate = estimate_average_rate_from_pair(
                phi_initial,
                phi_target,
                duration,
                process_sign,
                narrow_band_distance=narrow_band,
            )
        rate = average_rate(config, process_name, cycle, fallback=inferred_rate)
        rate_ref = rate_reference(config, process_name, rate)
        contour = extract_contour20(
            phi_initial,
            num_points=int(contour_cfg.get("num_points", 20)),
            min_valid_points=int(contour_cfg.get("min_valid_points", 10)),
            crossing_policy=str(contour_cfg.get("crossing_policy", "closest_to_previous")),
            first_crossing_policy=str(contour_cfg.get("first_crossing_policy", "topmost")),
        )

        height, width = phi_initial.shape
        xi, eta, _x, _y = full_grid_query(height, width)
        tau = np.ones_like(xi)
        features, raw_phi0 = build_features(
            phi_initial,
            contour,
            xi,
            eta,
            tau,
            duration,
            rate,
            duration_reference,
            rate_ref,
            clip_distance,
            process_sign,
        )
        prepared.append(
            {
                "id": transition["id"],
                "cycle": cycle,
                "phi_target": phi_target.reshape(-1),
                "features": features,
                "raw_phi0": raw_phi0,
                "contour": contour.as_features(),
                "duration_s": duration,
                "average_rate": rate,
                "narrow_band": narrow_band,
                "clip_distance": clip_distance,
                "process_sign": process_sign,
                "shape": phi_target.shape,
                "pixel_size_x": pixel_size_x,
                "pixel_size_y": pixel_size_y,
                "length_x": max(pixel_size_x, (width - 1) * pixel_size_x),
                "length_y": max(pixel_size_y, (height - 1) * pixel_size_y),
                "collocation_pools": build_collocation_pools(phi_initial, contour, narrow_band),
            }
        )
    return prepared


def _sample_training_batch(
    item: Mapping[str, Any],
    batch_size: int,
    endpoint_fraction: float,
    collocation_batch_size: int,
    collocation_interface_fraction: float,
    collocation_contour_fraction: float,
    collocation_global_fraction: float,
    use_physics_terms: bool,
    smoothness_batch_size: int,
    use_smoothness_terms: bool,
    smoothness_band_distance: float,
    rng: np.random.Generator,
    causal_config: CausalTrainingConfig | None = None,
) -> Dict[str, np.ndarray]:
    batch = {
        "endpoint_indices": sample_endpoint_indices(
            item["phi_target"],
            batch_size,
            endpoint_fraction,
            item["narrow_band"],
            rng,
        )
    }
    if use_physics_terms:
        collocation_indices, collocation_tau = sample_collocation_indices(
            item["collocation_pools"],
            collocation_batch_size,
            collocation_interface_fraction,
            collocation_contour_fraction,
            collocation_global_fraction,
            rng,
            time_sampling=(causal_config.time_sampling if causal_config else "iid"),
            num_time_bins=(causal_config.num_bins if causal_config else 1),
        )
        batch["collocation_indices"] = collocation_indices
        batch["collocation_tau"] = collocation_tau
    if use_smoothness_terms:
        batch["smoothness_stencils"] = sample_neighbor_stencils(
            item["phi_target"].reshape(item["shape"]),
            smoothness_batch_size,
            smoothness_band_distance,
            rng,
        )
    return batch


def _compute_training_losses(
    model: torch.nn.Module,
    item: Mapping[str, Any],
    batch: Mapping[str, np.ndarray],
    dtype: torch.dtype,
    device: str,
    loss_weights: Mapping[str, float],
    use_physics_terms: bool,
    causal_config: CausalTrainingConfig | None = None,
    causal_epsilon: float = 0.0,
) -> Dict[str, torch.Tensor]:
    causal = causal_config or CausalTrainingConfig()
    endpoint_indices = batch["endpoint_indices"]
    features = torch.as_tensor(item["features"][endpoint_indices], dtype=dtype, device=device)
    raw_phi0 = torch.as_tensor(item["raw_phi0"][endpoint_indices], dtype=dtype, device=device)
    phi_target = torch.as_tensor(item["phi_target"][endpoint_indices], dtype=dtype, device=device)
    contour = torch.as_tensor(item["contour"], dtype=dtype, device=device)
    duration = torch.tensor(float(item["duration_s"]), dtype=dtype, device=device)
    rate = torch.tensor(float(item["average_rate"]), dtype=dtype, device=device)

    phi_pred, _velocity = model(features, contour, raw_phi0, duration, rate, item["clip_distance"])
    sdf = endpoint_sdf_loss(phi_pred, phi_target)
    dice = dice_loss(phi_pred, phi_target)
    mae = endpoint_mae_loss(phi_pred, phi_target)
    zero = torch.zeros((), dtype=dtype, device=device)
    pde = zero
    pde_causal = zero
    eikonal = zero
    sign = zero
    velocity_jacobian = zero
    curvature_velocity = zero
    normal_consistency = zero
    velocity_smoothness = zero
    causal_scale = 1.0
    causal_weights = torch.empty(0, dtype=dtype, device=device)
    causal_bin_losses = torch.empty(0, dtype=dtype, device=device)
    causal_gate_losses = torch.empty(0, dtype=torch.float64, device=device)
    causal_bin_counts = torch.empty(0, dtype=torch.long, device=device)
    loss = loss_weights["sdf"] * sdf + loss_weights["dice"] * dice + loss_weights["mae"] * mae

    if "smoothness_stencils" in batch:
        stencil_indices = batch["smoothness_stencils"]
        flat_indices = stencil_indices.reshape(-1)
        stencil_features = torch.as_tensor(
            item["features"][flat_indices], dtype=dtype, device=device
        )
        stencil_raw_phi0 = torch.as_tensor(
            item["raw_phi0"][flat_indices], dtype=dtype, device=device
        )
        stencil_phi, stencil_velocity = model(
            stencil_features,
            contour,
            stencil_raw_phi0,
            duration,
            rate,
            item["clip_distance"],
            length_y=item["length_y"],
        )
        stencil_shape = stencil_indices.shape
        stencil_phi = stencil_phi.reshape(stencil_shape)
        stencil_velocity = stencil_velocity.reshape(stencil_shape)
        stencil_target = torch.as_tensor(
            item["phi_target"][stencil_indices], dtype=dtype, device=device
        )
        if loss_weights["normal_consistency"] > 0.0:
            normal_consistency = normal_consistency_loss(
                stencil_phi,
                stencil_target,
                item["pixel_size_x"],
                item["pixel_size_y"],
            )
        if loss_weights["velocity_smoothness"] > 0.0:
            velocity_smoothness = velocity_neighbor_smoothness_loss(
                stencil_velocity,
                rate,
                item["pixel_size_x"],
                item["pixel_size_y"],
            )
        loss = (
            loss
            + loss_weights["normal_consistency"] * normal_consistency
            + loss_weights["velocity_smoothness"] * velocity_smoothness
        )

    if use_physics_terms:
        collocation_indices = batch["collocation_indices"]
        collocation_tau = batch["collocation_tau"]
        collocation_features_np = item["features"][collocation_indices].copy()
        collocation_features_np[:, 2] = collocation_tau
        collocation_features = torch.as_tensor(
            collocation_features_np, dtype=dtype, device=device
        ).requires_grad_(True)
        collocation_raw_phi0 = torch.as_tensor(
            item["raw_phi0"][collocation_indices], dtype=dtype, device=device
        )
        collocation_phi, collocation_velocity = model(
            collocation_features,
            contour,
            collocation_raw_phi0,
            duration,
            rate,
            item["clip_distance"],
            length_y=item["length_y"],
        )
        phi_x, phi_y, phi_t = levelset_derivatives(
            collocation_phi,
            collocation_features,
            duration,
            item["length_x"],
            item["length_y"],
        )
        if causal.diagnostics_enabled:
            residual = pde_residual(phi_x, phi_y, phi_t, collocation_velocity)
            causal_scale = (
                1.0
                if causal.gate_scale == "raw"
                else max(abs(float(item["average_rate"])), causal.rate_floor)
            )
            reduction = causal_pde_reduction(
                residual,
                collocation_features[:, 2],
                num_bins=causal.num_bins,
                epsilon=causal_epsilon,
                scale=causal_scale,
            )
            pde = reduction["raw"]
            pde_causal = reduction["causal"]
            causal_weights = reduction["weights"]
            causal_bin_losses = reduction["per_bin"]
            causal_gate_losses = reduction["gate_loss"]
            causal_bin_counts = reduction["counts"]
        else:
            pde = pde_residual_loss(phi_x, phi_y, phi_t, collocation_velocity)
            pde_causal = pde

        eikonal = eikonal_loss(phi_x, phi_y)
        sign = sign_loss(phi_t, float(item["process_sign"]))
        if loss_weights["velocity_jacobian"] > 0.0:
            velocity_jacobian = velocity_jacobian_loss(
                collocation_velocity,
                collocation_features,
                item["length_x"],
                item["length_y"],
            )
        if loss_weights["curvature_velocity"] > 0.0:
            velocity_components = model.velocity_components(
                collocation_features,
                contour,
                rate,
                length_y=item["length_y"],
            )
            curvature_velocity = curvature_velocity_loss(velocity_components["curvature"])
        loss = (
            loss
            + loss_weights["pde"] * pde_causal
            + loss_weights["eikonal"] * eikonal
            + loss_weights["sign"] * sign
            + loss_weights["velocity_jacobian"] * velocity_jacobian
            + loss_weights["curvature_velocity"] * curvature_velocity
        )

    loss_unweighted_pde = loss + loss_weights["pde"] * (pde - pde_causal)
    return {
        "loss": loss,
        "loss_unweighted_pde": loss_unweighted_pde,
        "sdf": sdf,
        "dice": dice,
        "mae": mae,
        "pde": pde,
        "pde_causal": pde_causal,
        "eikonal": eikonal,
        "sign": sign,
        "velocity_jacobian": velocity_jacobian,
        "curvature_velocity": curvature_velocity,
        "normal_consistency": normal_consistency,
        "velocity_smoothness": velocity_smoothness,
        "causal_epsilon": torch.tensor(float(causal_epsilon), dtype=dtype, device=device),
        "causal_scale": torch.tensor(float(causal_scale), dtype=dtype, device=device),
        "causal_weights": causal_weights,
        "causal_bin_losses": causal_bin_losses,
        "causal_gate_losses": causal_gate_losses,
        "causal_bin_counts": causal_bin_counts,
    }


TRAINING_LOG_HEADER = [
    "step",
    "transition_id",
    "loss",
    "sdf_loss",
    "dice_loss",
    "mae_loss",
    "pde_loss",
    "eikonal_loss",
    "sign_loss",
    "velocity_jacobian_loss",
    "curvature_velocity_loss",
    "normal_consistency_loss",
    "velocity_smoothness_loss",
    "beta_kappa",
    "transport_alpha",
    "transport_ld",
    "pde_causal_loss",
    "loss_unweighted_pde",
    "causal_epsilon",
    "causal_stage",
    "causal_scale",
    "causal_min_weight",
    "causal_mean_weight",
    "causal_last_weight",
    "causal_last_bin_raw_loss",
    "causal_gate_open",
    "causal_zero_weight_bins",
]
LEGACY_TRAINING_LOG_HEADER = TRAINING_LOG_HEADER[:16]

CAUSAL_BIN_LOG_HEADER = [
    "step",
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


def _detached_values(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().reshape(-1).tolist()


def _append_log_row(
    rows: List[LossRow],
    step: int,
    item: Mapping[str, Any],
    losses: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
    *,
    causal_stage: int = 0,
    convergence_delta: float = 0.99,
) -> None:
    weights = _detached_values(losses["causal_weights"])
    bin_losses = _detached_values(losses["causal_bin_losses"])
    epsilon = float(losses["causal_epsilon"].detach().cpu())
    min_weight = min(weights) if weights else 1.0
    mean_weight = float(np.mean(weights)) if weights else 1.0
    last_weight = weights[-1] if weights else 1.0
    last_bin_loss = bin_losses[-1] if bin_losses else float(losses["pde"].detach().cpu())
    gate_open = bool(
        epsilon > 0.0
        and len(weights) > 1
        and min_weight > float(convergence_delta)
    )
    rows.append(
        (
            step,
            str(item["id"]),
            float(losses["loss"].detach().cpu()),
            float(losses["sdf"].detach().cpu()),
            float(losses["dice"].detach().cpu()),
            float(losses["mae"].detach().cpu()),
            float(losses["pde"].detach().cpu()),
            float(losses["eikonal"].detach().cpu()),
            float(losses["sign"].detach().cpu()),
            float(losses["velocity_jacobian"].detach().cpu()),
            float(losses["curvature_velocity"].detach().cpu()),
            float(losses["normal_consistency"].detach().cpu()),
            float(losses["velocity_smoothness"].detach().cpu()),
            current_beta_kappa(model),
            current_transport_alpha(model),
            current_transport_ld(model),
            float(losses["pde_causal"].detach().cpu()),
            float(losses["loss_unweighted_pde"].detach().cpu()),
            epsilon,
            int(causal_stage),
            float(losses["causal_scale"].detach().cpu()),
            min_weight,
            mean_weight,
            last_weight,
            last_bin_loss,
            int(gate_open),
            int(sum(value == 0.0 for value in weights)),
        )
    )


def _append_causal_bin_rows(
    rows: List[Dict[str, Any]],
    step: int,
    item: Mapping[str, Any],
    losses: Mapping[str, torch.Tensor],
) -> None:
    counts = [int(value) for value in _detached_values(losses["causal_bin_counts"])]
    raw_losses = _detached_values(losses["causal_bin_losses"])
    gate_losses = _detached_values(losses["causal_gate_losses"])
    weights = _detached_values(losses["causal_weights"])
    if not counts:
        return
    epsilon = float(losses["causal_epsilon"].detach().cpu())
    scale = float(losses["causal_scale"].detach().cpu())
    num_bins = len(counts)
    for index in range(num_bins):
        rows.append(
            {
                "step": int(step),
                "transition_id": str(item["id"]),
                "bin_index": index,
                "tau_lo": index / num_bins,
                "tau_hi": (index + 1) / num_bins,
                "point_count": counts[index],
                "pde_bin_raw_loss": raw_losses[index],
                "pde_bin_gate_loss": gate_losses[index],
                "causal_weight": weights[index],
                "epsilon": epsilon,
                "scale": scale,
            }
        )


def _should_log_step(step: int, total_steps: int, log_every: int, transition_count: int) -> bool:
    if step == 1 or step == total_steps:
        return True
    if log_every <= 0:
        raise ValueError("training.log_every must be positive")
    position = step % log_every
    return position == 0 or position > log_every - min(transition_count, log_every)


def _runtime_metadata(config_path: str, device: str, dtype: torch.dtype) -> Dict[str, Any]:
    root = project_root_from_config_path(config_path)
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = "unknown"
    return {
        "git_sha": git_sha,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "dtype": str(dtype),
    }


def _save_checkpoint(
    model: torch.nn.Module,
    path: Path,
    process_name: str,
    best_loss: float,
    config: Mapping[str, Any],
    *,
    checkpoint_selection: str = "legacy",
    selection_step: int | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "process_name": process_name,
            "best_loss": best_loss,
            "config": config,
            "checkpoint_selection": checkpoint_selection,
            "selection_step": selection_step,
            "runtime_metadata": dict(runtime_metadata or {}),
        },
        path,
    )


def _validate_causal_training_contract(
    causal: CausalTrainingConfig,
    *,
    collocation_batch_size: int,
    pde_weight: float,
    use_lbfgs: bool,
    lbfgs_steps: int,
) -> None:
    if causal.enabled and (collocation_batch_size <= 0 or pde_weight <= 0.0):
        raise ValueError("causal training requires positive collocation_batch_size and loss.pde")
    if causal.diagnostics_enabled and collocation_batch_size < causal.num_bins:
        raise ValueError("collocation_batch_size must be at least training.causal.num_bins")
    if causal.time_sampling == "stratified" and use_lbfgs and lbfgs_steps > 0:
        raise ValueError("LBFGS is not supported with stratified or causal PDE training")


def train_process(config_path: str, process_name: str, infer_missing_rates: bool = False) -> Path:
    started_at = time.time()
    config = load_config(config_path)
    root = project_root_from_config_path(config_path)
    states = load_state_arrays(config, base_dir=root)
    training_cfg = config.get("training", {})
    loss_cfg = config.get("loss", {})
    sampling_cfg = config.get("sampling", {})
    causal_cfg = causal_training_config(config)
    checkpoint_selection = str(training_cfg.get("checkpoint_selection", "legacy")).lower()
    if checkpoint_selection not in {"legacy", "final"}:
        raise ValueError("training.checkpoint_selection must be 'legacy' or 'final'")

    device = device_name(config)
    dtype = torch_dtype(training_cfg.get("dtype", "float64"))
    seed = int(training_cfg.get("seed", 42))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    runtime_metadata = _runtime_metadata(config_path, device, dtype)

    prepared = _prepare_transitions(config, states, process_name, infer_missing_rates)
    model = make_model(process_name, config).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training_cfg.get("adam_lr", 1.0e-3)))
    steps = int(training_cfg.get("adam_steps", 10000))
    batch_size = int(training_cfg.get("endpoint_batch_size", 4096))
    collocation_batch_size = int(training_cfg.get("collocation_batch_size", batch_size))
    smoothness_batch_size = int(training_cfg.get("smoothness_batch_size", min(batch_size, 2048)))
    smoothness_band_distance = float(loss_cfg.get("normal_consistency_band_px", 4.0))
    if smoothness_band_distance <= 0.0:
        raise ValueError("loss.normal_consistency_band_px must be positive")
    log_every = int(training_cfg.get("log_every", 100))
    checkpoint_every = int(training_cfg.get("checkpoint_every", 500))
    grad_clip = float(training_cfg.get("grad_clip_norm", 10.0))
    endpoint_fraction = float(sampling_cfg.get("endpoint_interface_fraction", 0.70))
    collocation_interface_fraction = float(sampling_cfg.get("collocation_interface_fraction", 0.60))
    collocation_contour_fraction = float(sampling_cfg.get("collocation_contour_fraction", 0.20))
    collocation_global_fraction = float(sampling_cfg.get("collocation_global_fraction", 0.20))
    use_lbfgs = bool(training_cfg.get("use_lbfgs", False))
    lbfgs_steps = int(training_cfg.get("lbfgs_steps", 0))

    loss_weights = {
        "sdf": float(loss_cfg.get("sdf", 1.0)),
        "dice": float(loss_cfg.get("dice", 0.5)),
        "mae": float(loss_cfg.get("mae", 0.0)),
        "pde": float(loss_cfg.get("pde", 1.0)),
        "eikonal": float(loss_cfg.get("eikonal", 0.02)),
        "sign": float(loss_cfg.get("sign", 0.05)),
        "velocity_jacobian": float(loss_cfg.get("velocity_jacobian", 0.0)),
        "curvature_velocity": float(loss_cfg.get("curvature_velocity", 0.0)),
        "normal_consistency": float(loss_cfg.get("normal_consistency", 0.0)),
        "velocity_smoothness": float(loss_cfg.get("velocity_smoothness", 0.0)),
    }
    use_physics_terms = collocation_batch_size > 0 and any(
        loss_weights[name] > 0.0
        for name in ("pde", "eikonal", "sign", "velocity_jacobian", "curvature_velocity")
    )
    use_smoothness_terms = smoothness_batch_size > 0 and (
        loss_weights["normal_consistency"] > 0.0
        or loss_weights["velocity_smoothness"] > 0.0
    )
    _validate_causal_training_contract(
        causal_cfg,
        collocation_batch_size=collocation_batch_size,
        pde_weight=loss_weights["pde"],
        use_lbfgs=use_lbfgs,
        lbfgs_steps=lbfgs_steps,
    )

    out_dir = output_dir(config, root)
    checkpoint_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{process_name}_training.csv"
    bin_log_path = log_dir / f"{process_name}_causal_bins.csv"
    best_path = checkpoint_dir / f"{process_name}_best.pt"
    last_path = checkpoint_dir / f"{process_name}_last.pt"

    best_loss = float("inf")
    final_loss = float("nan")
    final_step = 0
    rows: List[LossRow] = []
    bin_rows: List[Dict[str, Any]] = []

    for step in range(1, steps + 1):
        item = prepared[(step - 1) % len(prepared)]
        epsilon, causal_stage = causal_cfg.effective_epsilon(step, steps)
        batch = _sample_training_batch(
            item,
            batch_size,
            endpoint_fraction,
            collocation_batch_size,
            collocation_interface_fraction,
            collocation_contour_fraction,
            collocation_global_fraction,
            use_physics_terms,
            smoothness_batch_size,
            use_smoothness_terms,
            smoothness_band_distance,
            rng,
            causal_config=causal_cfg,
        )
        optimizer.zero_grad(set_to_none=True)
        losses = _compute_training_losses(
            model,
            item,
            batch,
            dtype,
            device,
            loss_weights,
            use_physics_terms,
            causal_config=causal_cfg,
            causal_epsilon=epsilon,
        )
        losses["loss"].backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        final_loss = float(losses["loss"].detach().cpu())
        final_step = step
        should_log = (
            _should_log_step(step, steps, log_every, len(prepared))
            if causal_cfg.diagnostics_enabled
            else step % log_every == 0 or step == 1
        )
        if should_log:
            _append_log_row(
                rows,
                step,
                item,
                losses,
                model,
                causal_stage=causal_stage,
                convergence_delta=causal_cfg.convergence_delta,
            )
            if causal_cfg.diagnostics_enabled:
                _append_causal_bin_rows(bin_rows, step, item, losses)
            print(
                f"[{process_name}] step={step}/{steps} transition={item['id']} "
                f"loss={final_loss:.6g} pde_raw={float(losses['pde'].detach().cpu()):.6g} "
                f"pde_causal={float(losses['pde_causal'].detach().cpu()):.6g} "
                f"epsilon={epsilon:.6g} beta_kappa={current_beta_kappa(model):.6g}",
                flush=True,
            )
        if checkpoint_selection == "legacy" and final_loss < best_loss:
            best_loss = final_loss
            _save_checkpoint(
                model,
                best_path,
                process_name,
                best_loss,
                config,
                checkpoint_selection="legacy",
                selection_step=step,
                runtime_metadata=runtime_metadata,
            )
        elif checkpoint_selection == "legacy" and checkpoint_every > 0 and step % checkpoint_every == 0:
            _save_checkpoint(
                model,
                best_path,
                process_name,
                best_loss,
                config,
                checkpoint_selection="legacy",
                selection_step=step,
                runtime_metadata=runtime_metadata,
            )

    if use_lbfgs and lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=float(training_cfg.get("lbfgs_lr", 1.0)),
            max_iter=int(training_cfg.get("lbfgs_max_iter", 20)),
            history_size=int(training_cfg.get("lbfgs_history_size", 50)),
            line_search_fn=str(training_cfg.get("lbfgs_line_search_fn", "strong_wolfe")),
        )
        for lbfgs_step in range(1, lbfgs_steps + 1):
            global_step = steps + lbfgs_step
            item = prepared[(global_step - 1) % len(prepared)]
            batch = _sample_training_batch(
                item,
                batch_size,
                endpoint_fraction,
                collocation_batch_size,
                collocation_interface_fraction,
                collocation_contour_fraction,
                collocation_global_fraction,
                use_physics_terms,
                smoothness_batch_size,
                use_smoothness_terms,
                smoothness_band_distance,
                rng,
                causal_config=causal_cfg,
            )
            latest_losses: Dict[str, torch.Tensor] = {}

            def closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                closure_losses = _compute_training_losses(
                    model,
                    item,
                    batch,
                    dtype,
                    device,
                    loss_weights,
                    use_physics_terms,
                    causal_config=causal_cfg,
                )
                closure_losses["loss"].backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                latest_losses.clear()
                latest_losses.update(closure_losses)
                return closure_losses["loss"]

            lbfgs.step(closure)
            losses = latest_losses
            final_loss = float(losses["loss"].detach().cpu())
            final_step = global_step
            should_log = (
                _should_log_step(global_step, steps + lbfgs_steps, log_every, len(prepared))
                if causal_cfg.diagnostics_enabled
                else global_step % log_every == 0 or lbfgs_step == 1
            )
            if should_log:
                _append_log_row(rows, global_step, item, losses, model)
                print(
                    f"[{process_name}] lbfgs_step={lbfgs_step}/{lbfgs_steps} "
                    f"transition={item['id']} loss={final_loss:.6g}",
                    flush=True,
                )
            if checkpoint_selection == "legacy" and final_loss < best_loss:
                best_loss = final_loss
                _save_checkpoint(
                    model,
                    best_path,
                    process_name,
                    best_loss,
                    config,
                    checkpoint_selection="legacy",
                    selection_step=global_step,
                    runtime_metadata=runtime_metadata,
                )

    if checkpoint_selection == "final":
        best_loss = final_loss
        for path in (last_path, best_path):
            _save_checkpoint(
                model,
                path,
                process_name,
                final_loss,
                config,
                checkpoint_selection="final",
                selection_step=final_step,
                runtime_metadata=runtime_metadata,
            )

    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if causal_cfg.diagnostics_enabled:
            writer.writerow(TRAINING_LOG_HEADER)
            writer.writerows(rows)
        else:
            writer.writerow(LEGACY_TRAINING_LOG_HEADER)
            writer.writerows(row[: len(LEGACY_TRAINING_LOG_HEADER)] for row in rows)
    if causal_cfg.diagnostics_enabled:
        with bin_log_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CAUSAL_BIN_LOG_HEADER)
            writer.writeheader()
            writer.writerows(bin_rows)

    resolved_config_path = out_dir / "resolved_config.yaml"
    save_config(config, str(resolved_config_path))
    manifest = {
        "process_name": process_name,
        "seed": seed,
        "adam_steps": steps,
        "lbfgs_steps": lbfgs_steps if use_lbfgs else 0,
        "collocation_batch_size": collocation_batch_size,
        "adam_collocation_points": steps * collocation_batch_size if use_physics_terms else 0,
        "causal": {
            "enabled": causal_cfg.enabled,
            "time_sampling": causal_cfg.time_sampling,
            "num_bins": causal_cfg.num_bins,
            "epsilon_mode": causal_cfg.epsilon_mode,
        },
        "checkpoint_selection": checkpoint_selection,
        "selection_step": final_step if checkpoint_selection == "final" else None,
        "training_transitions": [str(item["id"]) for item in prepared],
        "infer_missing_rates": bool(infer_missing_rates),
        "final_loss": final_loss,
        "best_loss": best_loss,
        "wall_time_seconds": time.time() - started_at,
        "runtime": runtime_metadata,
    }
    with (out_dir / f"{process_name}_training_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return best_path
