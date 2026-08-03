#!/usr/bin/env python
"""Evaluate a frozen Stage 1 checkpoint on larger Ising context windows."""

from __future__ import annotations

import argparse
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

from critical_ising.stage2_pipeline import load_stage2_config, run_stage2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Stage 2 JSON protocol path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Validation-selected Stage 1 checkpoint. Stage 2 never trains it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_stage2_config(args.config.resolve())
    result = run_stage2(
        config,
        PROJECT_ROOT,
        checkpoint_path=args.checkpoint,
    )
    print("\nStage 2 finished.")
    print(f"Output: {result['output_dir']}")
    print(f"Status: {result['status']}")
    print(
        "Confirmatory tail widths: "
        f"{result['evaluation']['confirmatory_tail_widths']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
