#!/usr/bin/env python
"""Run the configured Stage 0 Monte Carlo reference pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from critical_ising.pipeline import load_config, run_stage0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON config path, relative to the current directory or absolute.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    result = run_stage0(config, PROJECT_ROOT)
    print("\nStage 0 finished.")
    print(f"Output: {result['output_dir']}")
    print(f"Elapsed: {result['elapsed_seconds']:.2f} seconds")
    print(f"Status: {result['validation']['overall_status']}")
    return 0 if result["validation"]["hard_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

