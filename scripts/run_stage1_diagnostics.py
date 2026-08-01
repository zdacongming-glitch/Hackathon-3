#!/usr/bin/env python
"""Run isolated Stage 1.1 sampler/conditional decomposition diagnostics."""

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

from critical_ising.stage1_diagnostics import (
    load_diagnostic_config,
    run_stage1_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Stage 1.1 diagnostic JSON config path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_diagnostic_config(args.config.resolve())
    result = run_stage1_diagnostics(config, PROJECT_ROOT)
    print("\nStage 1.1 diagnostics finished.")
    print(f"Output: {result['output_dir']}")
    for width, assessment in result["assessment"]["by_width"].items():
        print(f"W={width}: {assessment['preliminary_diagnosis']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
