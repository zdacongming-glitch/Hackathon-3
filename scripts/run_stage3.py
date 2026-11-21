#!/usr/bin/env python
"""Run the Stage 3 multi-width Ising diffusion protocol."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "outputs" / ".matplotlib"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from critical_ising.stage3_pipeline import load_stage3_config, run_stage3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--widths", type=int, nargs="+", help="Evaluate only these protocol widths.")
    parser.add_argument(
        "--same-scale-control", action="store_true",
        help="Also evaluate unseen widths using the validation RoPE coordinate scale.",
    )
    args = parser.parse_args()
    if args.phase == "train" and (args.widths is not None or args.same_scale_control):
        parser.error("--widths and --same-scale-control require evaluation")
    result = run_stage3(
        load_stage3_config(args.config, PROJECT_ROOT),
        PROJECT_ROOT,
        phase=args.phase,
        widths=args.widths,
        same_scale_control=args.same_scale_control,
    )
    print(f"Stage 3: {result['status']} | {result['output_dir']}")
    return 0 if result["status"] in {"trained", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
