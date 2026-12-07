"""Configuration loading and convenience accessors."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml


Config = Dict[str, Any]


def load_config(path: str) -> Config:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return config


def project_root_from_config_path(path: str) -> Path:
    config_path = Path(path).resolve()
    if config_path.parent.name == "configs":
        return config_path.parent.parent
    return Path.cwd()


def save_config(config: Mapping[str, Any], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(config), handle, sort_keys=False)


def output_dir(config: Mapping[str, Any], base_dir: Optional[Path] = None) -> Path:
    path = Path(config.get("project", {}).get("output_dir", "artifacts"))
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path


def expected_shape(config: Mapping[str, Any]) -> tuple:
    data = config.get("data", {})
    return (
        int(data.get("expected_height", 350)),
        int(data.get("expected_width", 200)),
    )


def process_config(config: Mapping[str, Any], process_name: str) -> Mapping[str, Any]:
    processes = config.get("processes", {})
    if process_name not in processes:
        raise KeyError(f"Unknown process {process_name!r}; expected one of {sorted(processes)}")
    return processes[process_name]


def schedule_seconds(config: Mapping[str, Any], process_name: str, cycle: int) -> float:
    schedule = config.get("schedule", {})
    key = "deposition_seconds" if process_name == "deposition" else "etch_seconds"
    values = schedule.get(key, {})
    try:
        return float(values[int(cycle)])
    except KeyError:
        try:
            return float(values[str(cycle)])
        except KeyError as exc:
            raise KeyError(f"Missing {key} for cycle {cycle}") from exc


def average_rate(
    config: Mapping[str, Any],
    process_name: str,
    cycle: int,
    fallback: Optional[float] = None,
) -> float:
    proc = process_config(config, process_name)
    by_cycle = proc.get("average_rate_by_cycle") or {}
    value = by_cycle.get(cycle, by_cycle.get(str(cycle)))
    if value is None:
        value = proc.get("average_rate_default")
    if value is None:
        value = fallback
    if value is None:
        raise ValueError(
            f"Missing average rate for {process_name} cycle {cycle}; "
            "set average_rate_by_cycle, average_rate_default, or use --infer-missing-rates."
        )
    value = float(value)
    if value <= 0:
        raise ValueError(f"Average rate must be positive for {process_name} cycle {cycle}: {value}")
    return value


def rate_reference(config: Mapping[str, Any], process_name: str, rate: float) -> float:
    proc = process_config(config, process_name)
    value = proc.get("rate_reference")
    if value is None:
        value = proc.get("average_rate_default")
    if value is None:
        value = rate
    value = float(value)
    if value <= 0:
        raise ValueError(f"Rate reference must be positive for {process_name}: {value}")
    return value


def device_name(config: Mapping[str, Any]) -> str:
    device = str(config.get("training", {}).get("device", "auto")).lower()
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@dataclass(frozen=True)
class CausalTrainingConfig:
    enabled: bool = False
    time_sampling: str = "iid"
    num_bins: int = 16
    gate_scale: str = "average_rate"
    rate_floor: float = 1.0e-8
    epsilon_mode: str = "fixed"
    epsilon: float = 1.0
    epsilon_schedule: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    convergence_delta: float = 0.99

    @property
    def diagnostics_enabled(self) -> bool:
        return self.enabled or self.time_sampling == "stratified"

    def effective_epsilon(self, step: int, adam_steps: int) -> tuple[float, int]:
        if not self.enabled:
            return 0.0, 0
        if self.epsilon_mode == "fixed":
            return self.epsilon, 0
        stage = min(
            len(self.epsilon_schedule) - 1,
            (int(step) - 1) * len(self.epsilon_schedule) // int(adam_steps),
        )
        return self.epsilon_schedule[stage], stage


def causal_training_config(config: Mapping[str, Any]) -> CausalTrainingConfig:
    training = config.get("training", {})
    raw = training.get("causal") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("training.causal must be a mapping")

    schedule = tuple(float(value) for value in raw.get(
        "epsilon_schedule", (0.01, 0.1, 1.0, 10.0, 100.0)
    ))
    resolved = CausalTrainingConfig(
        enabled=bool(raw.get("enabled", False)),
        time_sampling=str(raw.get("time_sampling", "iid")).lower(),
        num_bins=int(raw.get("num_bins", 16)),
        gate_scale=str(raw.get("gate_scale", "average_rate")).lower(),
        rate_floor=float(raw.get("rate_floor", 1.0e-8)),
        epsilon_mode=str(raw.get("epsilon_mode", "fixed")).lower(),
        epsilon=float(raw.get("epsilon", 1.0)),
        epsilon_schedule=schedule,
        convergence_delta=float(raw.get("convergence_delta", 0.99)),
    )
    if resolved.time_sampling not in {"iid", "stratified"}:
        raise ValueError("training.causal.time_sampling must be 'iid' or 'stratified'")
    if resolved.enabled and resolved.time_sampling != "stratified":
        raise ValueError("causal training requires training.causal.time_sampling='stratified'")
    if resolved.num_bins < 1:
        raise ValueError("training.causal.num_bins must be positive")
    if resolved.gate_scale not in {"raw", "average_rate"}:
        raise ValueError("training.causal.gate_scale must be 'raw' or 'average_rate'")
    if not math.isfinite(resolved.rate_floor) or resolved.rate_floor <= 0.0:
        raise ValueError("training.causal.rate_floor must be finite and positive")
    if resolved.epsilon_mode not in {"fixed", "schedule"}:
        raise ValueError("training.causal.epsilon_mode must be 'fixed' or 'schedule'")
    if not math.isfinite(resolved.epsilon) or resolved.epsilon < 0.0:
        raise ValueError("training.causal.epsilon must be finite and non-negative")
    if not schedule or any(not math.isfinite(value) or value < 0.0 for value in schedule):
        raise ValueError("training.causal.epsilon_schedule must contain finite non-negative values")
    if any(right < left for left, right in zip(schedule, schedule[1:])):
        raise ValueError("training.causal.epsilon_schedule must be non-decreasing")
    if not math.isfinite(resolved.convergence_delta) or not 0.0 <= resolved.convergence_delta <= 1.0:
        raise ValueError("training.causal.convergence_delta must be in [0, 1]")

    adam_steps = int(training.get("adam_steps", 10000))
    if resolved.epsilon_mode == "schedule" and resolved.enabled and adam_steps < len(schedule):
        raise ValueError("training.adam_steps must be at least the epsilon schedule length")
    return resolved
