"""Loss functions for level-set endpoint and geometry objectives."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def endpoint_sdf_loss(phi_pred: torch.Tensor, phi_target: torch.Tensor, alpha: float = 2.0, sigma: float = 8.0) -> torch.Tensor:
    weights = 1.0 + alpha * torch.exp(-torch.abs(phi_target) / sigma)
    return torch.mean(weights * F.smooth_l1_loss(phi_pred, phi_target, reduction="none"))


def endpoint_mae_loss(phi_pred: torch.Tensor, phi_target: torch.Tensor, alpha: float = 2.0, sigma: float = 8.0) -> torch.Tensor:
    weights = 1.0 + alpha * torch.exp(-torch.abs(phi_target) / sigma)
    return torch.mean(weights * torch.abs(phi_pred - phi_target))


def soft_mask(phi: torch.Tensor, epsilon_h: float = 1.0) -> torch.Tensor:
    return torch.sigmoid(-phi / epsilon_h)


def dice_loss(phi_pred: torch.Tensor, phi_target: torch.Tensor, epsilon_h: float = 1.0, eps: float = 1.0e-8) -> torch.Tensor:
    pred = soft_mask(phi_pred, epsilon_h)
    target = soft_mask(phi_target, epsilon_h)
    numerator = 2.0 * torch.sum(pred * target) + eps
    denominator = torch.sum(pred * pred) + torch.sum(target * target) + eps
    return 1.0 - numerator / denominator


def levelset_derivatives(
    phi: torch.Tensor,
    features: torch.Tensor,
    duration_s: torch.Tensor,
    length_x: float,
    length_y: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return physical derivatives phi_x, phi_y, phi_t.

    The model outputs phi in physical level-set units.  The first three feature
    columns are normalized xi, eta, and tau, so only coordinate chain-rule
    factors are needed here.
    """

    grads = torch.autograd.grad(
        outputs=phi,
        inputs=features,
        grad_outputs=torch.ones_like(phi),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    phi_x = grads[:, 0] * (2.0 / float(length_x))
    phi_y = grads[:, 1] * (2.0 / float(length_y))
    phi_t = grads[:, 2] / duration_s
    return phi_x, phi_y, phi_t


def pde_residual(
    phi_x: torch.Tensor,
    phi_y: torch.Tensor,
    phi_t: torch.Tensor,
    normal_velocity: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    grad_norm = torch.sqrt(phi_x * phi_x + phi_y * phi_y + eps)
    return phi_t + normal_velocity * grad_norm


def pde_residual_loss(
    phi_x: torch.Tensor,
    phi_y: torch.Tensor,
    phi_t: torch.Tensor,
    normal_velocity: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    residual = pde_residual(phi_x, phi_y, phi_t, normal_velocity, eps=eps)
    return torch.mean(residual * residual)


def eikonal_loss(phi_x: torch.Tensor, phi_y: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    grad_norm = torch.sqrt(phi_x * phi_x + phi_y * phi_y + eps)
    return torch.mean((grad_norm - 1.0) ** 2)


def sign_loss(phi_t: torch.Tensor, process_sign: float) -> torch.Tensor:
    if process_sign > 0:
        return torch.mean(torch.relu(phi_t) ** 2)
    return torch.mean(torch.relu(-phi_t) ** 2)


def curvature_velocity_loss(curvature_velocity: torch.Tensor) -> torch.Tensor:
    """Penalize large curvature-driven velocity corrections."""

    return torch.mean(curvature_velocity * curvature_velocity)


def normal_consistency_loss(
    phi_stencil: torch.Tensor,
    target_stencil: torch.Tensor,
    pixel_size_x: float = 1.0,
    pixel_size_y: float = 1.0,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Align predicted and target normals using center/left/right/up/down samples."""

    if phi_stencil.ndim != 2 or phi_stencil.shape[1] != 5:
        raise ValueError("phi_stencil must have shape (batch, 5)")
    if target_stencil.shape != phi_stencil.shape:
        raise ValueError("target_stencil must match phi_stencil")
    if pixel_size_x <= 0.0 or pixel_size_y <= 0.0:
        raise ValueError("pixel sizes must be positive")

    pred_x = (phi_stencil[:, 2] - phi_stencil[:, 1]) / (2.0 * float(pixel_size_x))
    pred_y = (phi_stencil[:, 4] - phi_stencil[:, 3]) / (2.0 * float(pixel_size_y))
    target_x = (target_stencil[:, 2] - target_stencil[:, 1]) / (2.0 * float(pixel_size_x))
    target_y = (target_stencil[:, 4] - target_stencil[:, 3]) / (2.0 * float(pixel_size_y))
    pred_norm = torch.sqrt(pred_x * pred_x + pred_y * pred_y + eps)
    target_norm = torch.sqrt(target_x * target_x + target_y * target_y + eps)
    cosine = (pred_x * target_x + pred_y * target_y) / (pred_norm * target_norm)
    return torch.mean(1.0 - torch.clamp(cosine, -1.0, 1.0))


def velocity_neighbor_smoothness_loss(
    velocity_stencil: torch.Tensor,
    average_rate: torch.Tensor,
    pixel_size_x: float = 1.0,
    pixel_size_y: float = 1.0,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Penalize full-feature velocity changes between adjacent grid points."""

    if velocity_stencil.ndim != 2 or velocity_stencil.shape[1] != 5:
        raise ValueError("velocity_stencil must have shape (batch, 5)")
    if pixel_size_x <= 0.0 or pixel_size_y <= 0.0:
        raise ValueError("pixel sizes must be positive")

    rate_scale = torch.clamp(torch.abs(average_rate), min=eps)
    normalized = velocity_stencil / rate_scale
    center = normalized[:, 0]
    differences = torch.stack(
        [
            (normalized[:, 1] - center) / float(pixel_size_x),
            (normalized[:, 2] - center) / float(pixel_size_x),
            (normalized[:, 3] - center) / float(pixel_size_y),
            (normalized[:, 4] - center) / float(pixel_size_y),
        ],
        dim=1,
    )
    return torch.mean(differences * differences)

def velocity_jacobian_loss(
    normal_velocity: torch.Tensor,
    features: torch.Tensor,
    length_x: float,
    length_y: float,
) -> torch.Tensor:
    """Penalize spatial roughness in predicted normal velocity."""

    if not normal_velocity.requires_grad:
        return torch.zeros((), dtype=normal_velocity.dtype, device=normal_velocity.device)

    grads = torch.autograd.grad(
        outputs=normal_velocity,
        inputs=features,
        grad_outputs=torch.ones_like(normal_velocity),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
        allow_unused=True,
    )[0]
    if grads is None:
        return torch.zeros((), dtype=normal_velocity.dtype, device=normal_velocity.device)
    velocity_x = grads[:, 0] * (2.0 / float(length_x))
    velocity_y = grads[:, 1] * (2.0 / float(length_y))
    return torch.mean(velocity_x * velocity_x + velocity_y * velocity_y)


def causal_pde_reduction(
    residual: torch.Tensor,
    tau: torch.Tensor,
    *,
    num_bins: int,
    epsilon: float,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Reduce pointwise PDE residuals with detached prefix-causal gates."""

    import math

    if residual.ndim != 1 or tau.shape != residual.shape:
        raise ValueError("residual and tau must have matching shape [N]")
    if residual.device != tau.device:
        raise ValueError("residual and tau must be on the same device")
    if not residual.is_floating_point() or not tau.is_floating_point():
        raise ValueError("residual and tau must use floating-point dtypes")
    if not 1 <= int(num_bins) <= residual.numel():
        raise ValueError("num_bins must satisfy 1 <= num_bins <= N")
    if not math.isfinite(float(epsilon)) or float(epsilon) < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be finite and positive")
    if not torch.isfinite(residual).all() or not torch.isfinite(tau).all():
        raise ValueError("non-finite residual or tau")
    if torch.any((tau < 0.0) | (tau > 1.0)):
        raise ValueError("tau outside [0, 1]")

    with torch.no_grad():
        bins = torch.floor(tau.detach() * int(num_bins)).to(torch.long)
        bins = torch.clamp(bins, max=int(num_bins) - 1)
        counts = torch.bincount(bins, minlength=int(num_bins))
        if torch.any(counts == 0):
            raise ValueError("empty causal time bin; use stratified sampling")

    residual_squared = residual.square()
    if not torch.isfinite(residual_squared).all():
        raise ValueError("non-finite squared PDE residual")
    raw = residual_squared.mean()
    sums = torch.stack(
        [residual_squared[bins == index].sum() for index in range(int(num_bins))]
    )
    per_bin = sums / counts.to(dtype=residual_squared.dtype)
    if not torch.isfinite(per_bin).all():
        raise ValueError("non-finite per-bin PDE residual")

    with torch.no_grad():
        gate_loss = per_bin.detach().to(torch.float64) / (float(scale) ** 2)
        if not torch.isfinite(gate_loss).all():
            raise ValueError("non-finite normalized gate loss")
        prefix = torch.cat(
            [gate_loss.new_zeros(1), torch.cumsum(gate_loss, dim=0)[:-1]]
        )
        if not torch.isfinite(prefix).all():
            raise ValueError("non-finite cumulative gate loss")
        weights = torch.exp(-float(epsilon) * prefix).to(residual_squared.dtype)

    causal = (
        raw
        if float(epsilon) == 0.0
        else torch.sum(weights * sums) / residual.numel()
    )
    return {
        "raw": raw,
        "causal": causal,
        "per_bin": per_bin.detach(),
        "gate_loss": gate_loss,
        "weights": weights,
        "counts": counts,
    }