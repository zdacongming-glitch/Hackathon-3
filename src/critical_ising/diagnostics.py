"""Autocorrelation diagnostics and Stage 0 validation rules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EXACT_CRITICAL_ENERGY = -math.sqrt(2.0)


def autocorrelation_fft(series: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation using an FFT convolution."""
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("series must be one-dimensional with length >= 2")
    centered = values - np.mean(values)
    variance = float(np.dot(centered, centered))
    if variance <= 0.0:
        return np.ones(1, dtype=np.float64)
    fft_length = 1 << (2 * len(values) - 1).bit_length()
    transformed = np.fft.rfft(centered, n=fft_length)
    autocovariance = np.fft.irfft(
        transformed * np.conjugate(transformed), n=fft_length
    )[: len(values)]
    normalizer = np.arange(len(values), 0, -1, dtype=np.float64)
    autocovariance = autocovariance / normalizer
    return autocovariance / autocovariance[0]


def integrated_autocorrelation_time(series: np.ndarray) -> dict[str, float]:
    """Estimate IAT with Geyer's initial-positive paired sequence."""
    values = np.asarray(series, dtype=np.float64)
    acf = autocorrelation_fft(values)
    if len(acf) == 1:
        return {
            "tau_int": 1.0,
            "ess": float(len(values)),
            "mcse_mean": 0.0,
            "window_lag": 0.0,
        }

    positive_rhos: list[float] = []
    previous_pair = float("inf")
    lag = 1
    while lag < len(acf):
        pair_sum = float(acf[lag])
        if lag + 1 < len(acf):
            pair_sum += float(acf[lag + 1])
        if pair_sum <= 0.0:
            break
        pair_sum = min(pair_sum, previous_pair)
        previous_pair = pair_sum
        positive_rhos.append(pair_sum)
        lag += 2

    tau = max(0.5 + float(np.sum(positive_rhos)), 0.5)
    statistical_inefficiency = 2.0 * tau
    ess = min(len(values) / statistical_inefficiency, float(len(values)))
    sample_variance = float(np.var(values, ddof=1))
    mcse = math.sqrt(sample_variance * statistical_inefficiency / len(values))
    return {
        "tau_int": float(tau),
        "statistical_inefficiency": float(statistical_inefficiency),
        "ess": float(ess),
        "mcse_mean": float(mcse),
        "window_lag": float(max(lag - 1, 0)),
    }


def summarize_independent_chains(values: list[float]) -> dict[str, float]:
    """Mean and standard error across independent chain-level estimates."""
    array = np.asarray(values, dtype=np.float64)
    valid = array[np.isfinite(array)]
    if len(valid) == 0:
        return {"mean": float("nan"), "se": float("nan"), "n_chains": 0.0}
    standard_error = (
        float(np.std(valid, ddof=1) / math.sqrt(len(valid)))
        if len(valid) > 1
        else float("nan")
    )
    return {
        "mean": float(np.mean(valid)),
        "se": standard_error,
        "n_chains": float(len(valid)),
    }


def split_rhat(chains: list[np.ndarray]) -> float:
    """Rank-unadjusted split R-hat for equally defined scalar chain series."""
    if len(chains) < 2:
        return float("nan")
    minimum_length = min(len(np.asarray(chain)) for chain in chains)
    half = minimum_length // 2
    if half < 4:
        return float("nan")
    split = []
    for chain in chains:
        values = np.asarray(chain, dtype=np.float64)[: 2 * half]
        split.append(values[:half])
        split.append(values[half:])
    matrix = np.stack(split, axis=0)
    within = float(np.mean(np.var(matrix, axis=1, ddof=1)))
    if within <= 0.0:
        return 1.0
    between = float(half * np.var(np.mean(matrix, axis=1), ddof=1))
    variance_hat = ((half - 1.0) / half) * within + between / half
    return float(math.sqrt(max(variance_hat / within, 0.0)))


def build_validation_report(
    condition_summaries: list[dict[str, Any]],
    local_calibration: dict[str, list[dict[str, float]]],
) -> dict[str, Any]:
    """Apply hard correctness checks and softer research-quality warnings."""
    checks: list[dict[str, Any]] = []

    for summary in condition_summaries:
        key = summary["condition_key"]
        g_zero = float(summary["g_zero"])
        checks.append(
            {
                "name": f"{key}: G(0)=1",
                "level": "hard",
                "passed": abs(g_zero - 1.0) < 1e-10,
                "value": g_zero,
                "criterion": "absolute error < 1e-10",
            }
        )
        checks.append(
            {
                "name": f"{key}: FFT/Parseval identities",
                "level": "hard",
                "passed": (
                    abs(float(summary["structure_sum_rule"]) - 1.0) < 1e-10
                    and float(summary["energy_correlation_error"]) < 1e-10
                    and float(summary["s_zero_identity_error"]) < 1e-10
                ),
                "value": max(
                    abs(float(summary["structure_sum_rule"]) - 1.0),
                    float(summary["energy_correlation_error"]),
                    float(summary["s_zero_identity_error"]),
                ),
                "criterion": "Parseval, energy-correlation, and S(0) identities < 1e-10",
            }
        )
        checks.append(
            {
                "name": f"{key}: finite scalar observables",
                "level": "hard",
                "passed": all(
                    np.isfinite(float(summary[name]))
                    for name in ("energy_mean", "binder_u4", "susceptibility")
                ),
                "value": None,
                "criterion": "energy, Binder U4, and susceptibility are finite",
            }
        )
        checks.append(
            {
                "name": f"{key}: split R-hat",
                "level": "warning",
                "passed": (
                    float(summary["energy_split_rhat"]) <= 1.05
                    and float(summary["abs_m_split_rhat"]) <= 1.05
                ),
                "value": max(
                    float(summary["energy_split_rhat"]),
                    float(summary["abs_m_split_rhat"]),
                ),
                "criterion": "energy and |m| split R-hat <= 1.05",
            }
        )
        checks.append(
            {
                "name": f"{key}: Wolff cluster/S(0) identity",
                "level": "warning",
                "passed": float(summary["cluster_s_zero_relative_error"]) <= 0.25,
                "value": float(summary["cluster_s_zero_relative_error"]),
                "criterion": "relative error between mean Wolff cluster size and S(0) <= 0.25",
            }
        )
        checks.append(
            {
                "name": f"{key}: chain ESS",
                "level": "warning",
                "passed": float(summary["min_chain_ess"]) >= 30.0,
                "value": float(summary["min_chain_ess"]),
                "criterion": "minimum ESS across energy, |m|, m2, m4, and S(k_min) >= 30",
            }
        )

        calibration_rows = local_calibration[key]
        eligible_errors = [
            row["absolute_error"]
            for row in calibration_rows
            if row["count"] >= 500.0 and np.isfinite(row["absolute_error"])
        ]
        max_error = max(eligible_errors) if eligible_errors else float("nan")
        checks.append(
            {
                "name": f"{key}: local Gibbs calibration",
                "level": "warning",
                "passed": bool(np.isfinite(max_error) and max_error <= 0.05),
                "value": max_error,
                "criterion": "max absolute error <= 0.05 in bins with count >= 500",
            }
        )

    critical_rows = [
        row for row in condition_summaries if row["beta_label"] == "critical"
    ]
    if critical_rows:
        largest = max(critical_rows, key=lambda row: int(row["length"]))
        energy_error = abs(float(largest["energy_mean"]) - EXACT_CRITICAL_ENERGY)
        checks.append(
            {
                "name": "largest critical lattice: exact-energy sanity check",
                "level": "warning",
                "passed": energy_error <= 0.08,
                "value": energy_error,
                "criterion": "|E/L^2 + sqrt(2)| <= 0.08",
            }
        )
        checks.append(
            {
                "name": "largest critical lattice: spin-flip symmetry",
                "level": "warning",
                "passed": abs(float(largest["magnetization_mean"])) <= 0.10,
                "value": float(largest["magnetization_mean"]),
                "criterion": "|mean signed magnetization| <= 0.10",
            }
        )
        checks.append(
            {
                "name": "largest critical lattice: finite-size Binder benchmark",
                "level": "warning",
                "passed": abs(float(largest["binder_u4"]) - 0.6106901) <= 0.10,
                "value": float(largest["binder_u4"]),
                "criterion": "|U4 - 0.6106901| <= 0.10",
            }
        )
        checks.append(
            {
                "name": "largest critical lattice: finite-size xi/L benchmark",
                "level": "warning",
                "passed": abs(float(largest["xi_over_l"]) - 0.9050488) <= 0.20,
                "value": float(largest["xi_over_l"]),
                "criterion": "|xi2/L - 0.9050488| <= 0.20",
            }
        )

    hard_passed = all(
        bool(check["passed"]) for check in checks if check["level"] == "hard"
    )
    warnings_passed = all(
        bool(check["passed"]) for check in checks if check["level"] == "warning"
    )
    return {
        "overall_status": (
            "pass" if hard_passed and warnings_passed else "pass_with_warnings"
        )
        if hard_passed
        else "fail",
        "hard_checks_passed": hard_passed,
        "research_quality_warnings_passed": warnings_passed,
        "checks": checks,
    }
