#!/usr/bin/env python
"""Run paired Stage 1 experiments on deterministic nested parent subsets."""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT_ROOT / "outputs" / ".matplotlib"),
)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from critical_ising.stage1_pipeline import load_stage1_config, run_stage1


DEFAULT_PARENT_LIMITS = (192, 384, 768, 1536, 3072)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1_50k_expanded_server.json"),
        help="Base Stage 1 JSON config.",
    )
    parser.add_argument(
        "--parent-limits",
        type=int,
        nargs="+",
        default=list(DEFAULT_PARENT_LIMITS),
        help="Increasing total parent counts for the nested-prefix ablation.",
    )
    parser.add_argument(
        "--require-gate",
        action="store_true",
        help="Stop with a nonzero status if a run fails a scientific gate.",
    )
    return parser.parse_args()


def _ablation_config(base: dict, parent_limit: int) -> dict:
    config = deepcopy(base)
    data = config.setdefault("data", {})
    if data.get("train_parent_subset_seed") is None:
        raise ValueError(
            "the base config must set data.train_parent_subset_seed so subsets "
            "are reproducibly nested"
        )
    base_output = Path(str(config["output_dir"]))
    config["output_dir"] = str(
        base_output.with_name(f"{base_output.name}_parents{parent_limit}")
    )
    data["train_parent_limit"] = parent_limit
    return config


def main() -> int:
    args = parse_args()
    limits = [int(value) for value in args.parent_limits]
    if any(value < 1 for value in limits):
        raise ValueError("parent limits must be positive")
    if limits != sorted(set(limits)):
        raise ValueError("parent limits must be unique and strictly increasing")

    base = load_stage1_config(args.config.resolve())
    for parent_limit in limits:
        config = _ablation_config(base, parent_limit)
        output_dir = (PROJECT_ROOT / config["output_dir"]).resolve()
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite non-empty ablation output: {output_dir}"
            )
        print(f"\nStarting nested data ablation with {parent_limit} parents.")
        result = run_stage1(config, PROJECT_ROOT)
        print(f"Output: {result['output_dir']}")
        print(f"Status: {result['status']}")
        if (
            args.require_gate
            and not result["evaluation"]["all_trained_size_gates_pass"]
        ):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
