#!/usr/bin/env python
"""Derive the cross-run Stage 0 audit statistics from saved artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = PROJECT_ROOT / "outputs" / "stage0_local"
EXTENSION_ROOT = PROJECT_ROOT / "outputs" / "stage0_l512_extension"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def log_log_slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def eta_fit(r: np.ndarray, g: np.ndarray, r_min: int, r_max: int) -> float:
    valid = (r >= r_min) & (r <= r_max) & (g > 0.0)
    return float(-np.polyfit(np.log(r[valid]), np.log(g[valid]), 1)[0])


def main() -> int:
    pilot_rows = read_csv(PILOT_ROOT / "tables" / "condition_summary.csv")
    extension_rows = read_csv(
        EXTENSION_ROOT / "tables" / "condition_summary.csv"
    )
    critical_rows = sorted(
        [row for row in pilot_rows if row["beta_label"] == "critical"],
        key=lambda row: int(row["length"]),
    )
    length = np.array([float(row["length"]) for row in critical_rows])
    abs_m = np.array(
        [float(row["abs_magnetization_mean"]) for row in critical_rows]
    )
    s_zero = np.array([float(row["s_zero"]) for row in critical_rows])

    pilot_corr = np.load(
        PILOT_ROOT / "observables" / "critical_L512.npz",
        allow_pickle=False,
    )
    extension_corr = np.load(
        EXTENSION_ROOT / "observables" / "critical_L512.npz",
        allow_pickle=False,
    )
    r = np.asarray(extension_corr["r"])
    g_pilot = np.asarray(pilot_corr["correlation_raw"])
    g_extension = np.asarray(extension_corr["correlation_raw"])

    tail_discrepancy: dict[str, float] = {}
    for upper in (16, 32, 64, 128):
        selected = (r >= 4) & (r <= upper)
        value = np.sqrt(
            np.sum((g_pilot[selected] - g_extension[selected]) ** 2)
            / np.sum(g_extension[selected] ** 2)
        )
        tail_discrepancy[f"r_4_to_{upper}"] = float(value)

    eta_by_window = {
        f"r_4_to_{upper}": eta_fit(r, g_extension, 4, upper)
        for upper in (16, 32, 64, 128)
    }
    extension_summary = extension_rows[0]
    audit = {
        "critical_finite_size_scaling": {
            "lengths": length.tolist(),
            "abs_m_exponent_estimate": -log_log_slope(length, abs_m),
            "abs_m_exact_exponent": 0.125,
            "s_zero_exponent_estimate": log_log_slope(length, s_zero),
            "s_zero_exact_exponent": 1.75,
        },
        "critical_l512_extension": {
            "energy_mean": float(extension_summary["energy_mean"]),
            "energy_exact_infinite_volume": float(-np.sqrt(2.0)),
            "binder_u4": float(extension_summary["binder_u4"]),
            "binder_torus_benchmark": 0.6106901,
            "xi_over_l": float(extension_summary["xi_over_l"]),
            "xi_over_l_torus_benchmark": 0.9050488,
            "minimum_chain_ess": float(extension_summary["min_chain_ess"]),
            "energy_split_rhat": float(extension_summary["energy_split_rhat"]),
            "abs_m_split_rhat": float(extension_summary["abs_m_split_rhat"]),
        },
        "eta_window_sensitivity": eta_by_window,
        "independent_mc_relative_correlation_discrepancy": tail_discrepancy,
    }
    output_path = PROJECT_ROOT / "outputs" / "stage0_audit.json"
    output_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

