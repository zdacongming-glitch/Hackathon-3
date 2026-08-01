#!/usr/bin/env python
"""Train and evaluate the configured Stage 1 masked-generation baseline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT_ROOT / "outputs" / ".matplotlib"),
)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from critical_ising.stage1_pipeline import load_stage1_config, run_stage1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Stage 1 JSON config path.",
    )
    parser.add_argument(
        "--require-gate",
        action="store_true",
        help="Return a nonzero status when any scientific gate fails.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "Skip training and re-evaluate this checkpoint with the configured "
            "sampler. Existing training metadata in the output directory is kept."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage1_config(args.config.resolve())
    result = run_stage1(
        config,
        PROJECT_ROOT,
        checkpoint_path=args.checkpoint,
    )
    print("\nStage 1 finished.")
    print(f"Output: {result['output_dir']}")
    print(f"Status: {result['status']}")
    print(
        "Trained-size gates: "
        f"{result['evaluation']['all_trained_size_gates_pass']}"
    )
    if args.require_gate and not result["evaluation"]["all_trained_size_gates_pass"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
