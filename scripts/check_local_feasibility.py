#!/usr/bin/env python
"""Inspect local resources and micro-benchmark the Wolff Stage 0 kernel."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from critical_ising.pipeline import environment_report
from critical_ising.wolff import BETA_CRITICAL, simulate_wolff_chain, warm_up_numba


def gpu_report() -> dict[str, str]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        fields = [value.strip() for value in completed.stdout.strip().split(",")]
        return {
            "name": fields[0],
            "memory_total_mib": fields[1],
            "memory_free_mib": fields[2],
            "driver_version": fields[3],
        }
    except (OSError, subprocess.SubprocessError, IndexError):
        return {"status": "nvidia-smi unavailable"}


def main() -> int:
    report = environment_report()
    report["gpu"] = gpu_report()
    disk = shutil.disk_usage(PROJECT_ROOT)
    report["disk_free_gb"] = disk.free / 1024**3

    warm_up_numba()
    started = time.perf_counter()
    samples, metadata = simulate_wolff_chain(
        length=64,
        beta=BETA_CRITICAL,
        burnin_sweeps=10.0,
        sweeps_between_samples=1.0,
        n_samples=64,
        seed=20260731,
        adaptation_sweeps=3.0,
        pilot_cluster_steps=128,
        pilot_rounds=2,
    )
    elapsed = time.perf_counter() - started
    report["microbenchmark"] = {
        "length": 64,
        "n_samples": 64,
        "elapsed_seconds": elapsed,
        "samples_megabytes": samples.nbytes / 1024**2,
        **metadata,
    }
    report["stage0_local_feasible"] = bool(
        report.get("ram_total_gb", 0.0) >= 16.0
        and report["disk_free_gb"] >= 5.0
        and elapsed <= 60.0
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["stage0_local_feasible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
