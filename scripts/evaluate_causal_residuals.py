#!/usr/bin/env python
"""Evaluate trained checkpoints on a deterministic stratified PDE probe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_src_path() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--process", action="append", choices=["deposition", "etch"])
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--infer-missing-rates", action="store_true")
    args = parser.parse_args()

    add_src_path()
    from epi_pinn.causal_evaluate import evaluate_causal_residuals

    outputs = evaluate_causal_residuals(
        args.config,
        processes=args.process or ("deposition", "etch"),
        num_points=args.num_points,
        seed=args.seed,
        infer_missing_rates=args.infer_missing_rates,
    )
    for process_name, path in outputs.items():
        print(f"{process_name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
