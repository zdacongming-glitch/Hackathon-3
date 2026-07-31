"""End-to-end Stage 0 Monte Carlo reference pipeline."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numba
import numpy as np
import scipy

from .diagnostics import (
    build_validation_report,
    integrated_autocorrelation_time,
    split_rhat,
    summarize_independent_chains,
)
from .observables import (
    correlation_and_structure,
    fit_eta,
    local_gibbs_calibration,
    low_mode_structure_series,
    thermodynamic_summary,
)
from .plotting import (
    plot_correlations,
    plot_local_calibration,
    plot_thermodynamics,
)
from .wolff import simulate_wolff_chain, warm_up_numba


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def environment_report() -> dict[str, Any]:
    """Collect only non-sensitive reproducibility information."""
    report: dict[str, Any] = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        report["physical_cpu_count"] = psutil.cpu_count(logical=False)
        report["ram_total_gb"] = memory.total / 1024**3
        report["ram_available_gb"] = memory.available / 1024**3
    except ImportError:
        report["psutil_available"] = False
    return report


def _seed_for(base_seed: int, beta_index: int, length: int, chain: int) -> int:
    sequence = np.random.SeedSequence([base_seed, beta_index, length, chain])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _chain_metrics(
    samples: np.ndarray,
    beta_label: str,
    beta: float,
    length: int,
    chain: int,
    seed: int,
    sampler_metadata: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    thermo = thermodynamic_summary(samples, beta)
    energy_diag = integrated_autocorrelation_time(thermo["energy"])
    abs_m_diag = integrated_autocorrelation_time(thermo["abs_magnetization"])
    magnetization = np.asarray(thermo["magnetization"])
    m2_diag = integrated_autocorrelation_time(magnetization**2)
    m4_diag = integrated_autocorrelation_time(magnetization**4)
    s_min_series = low_mode_structure_series(samples)
    s_min_diag = integrated_autocorrelation_time(s_min_series)
    metrics: dict[str, Any] = {
        "beta_label": beta_label,
        "beta": beta,
        "length": length,
        "chain": chain,
        "seed": seed,
        "n_samples": len(samples),
        "energy_mean": thermo["energy_mean"],
        "energy_sd": thermo["energy_sd"],
        "magnetization_mean": thermo["magnetization_mean"],
        "abs_magnetization_mean": thermo["abs_magnetization_mean"],
        "binder_u4": thermo["binder_u4"],
        "susceptibility": thermo["susceptibility"],
        "energy_tau_int": energy_diag["tau_int"],
        "energy_ess": energy_diag["ess"],
        "energy_mcse": energy_diag["mcse_mean"],
        "abs_m_tau_int": abs_m_diag["tau_int"],
        "abs_m_ess": abs_m_diag["ess"],
        "abs_m_mcse": abs_m_diag["mcse_mean"],
        "m2_tau_int": m2_diag["tau_int"],
        "m2_ess": m2_diag["ess"],
        "m4_tau_int": m4_diag["tau_int"],
        "m4_ess": m4_diag["ess"],
        "s_min_tau_int": s_min_diag["tau_int"],
        "s_min_ess": s_min_diag["ess"],
    }
    metrics.update(sampler_metadata)
    return metrics, thermo


def _condition_summary(
    beta_label: str,
    beta: float,
    length: int,
    chain_metrics: list[dict[str, Any]],
    chain_thermos: list[dict[str, Any]],
    pooled_samples: np.ndarray,
    correlation: dict[str, Any],
    eta: dict[str, float],
) -> dict[str, Any]:
    thermo = thermodynamic_summary(pooled_samples, beta)
    min_chain_ess = min(
        min(
            float(row["energy_ess"]),
            float(row["abs_m_ess"]),
            float(row["m2_ess"]),
            float(row["m4_ess"]),
            float(row["s_min_ess"]),
        )
        for row in chain_metrics
    )
    energy_chains = summarize_independent_chains(
        [float(row["energy_mean"]) for row in chain_metrics]
    )
    abs_m_chains = summarize_independent_chains(
        [float(row["abs_magnetization_mean"]) for row in chain_metrics]
    )
    energy_split_rhat = split_rhat(
        [np.asarray(thermo["energy"]) for thermo in chain_thermos]
    )
    abs_m_split_rhat = split_rhat(
        [np.asarray(thermo["abs_magnetization"]) for thermo in chain_thermos]
    )
    total_clusters = sum(
        int(row["production_cluster_flips"]) for row in chain_metrics
    )
    weighted_cluster_mean = (
        sum(
            float(row["mean_cluster_size"])
            * int(row["production_cluster_flips"])
            for row in chain_metrics
        )
        / total_clusters
    )
    s_zero = float(correlation["s_zero"])
    cluster_s_zero_relative_error = abs(weighted_cluster_mean - s_zero) / max(
        abs(s_zero), np.finfo(float).tiny
    )
    return {
        "condition_key": f"{beta_label}_L{length}",
        "beta_label": beta_label,
        "beta": beta,
        "length": length,
        "n_chains": len(chain_metrics),
        "n_samples_total": len(pooled_samples),
        "energy_mean": thermo["energy_mean"],
        "energy_chain_se": energy_chains["se"],
        "magnetization_mean": thermo["magnetization_mean"],
        "abs_magnetization_mean": thermo["abs_magnetization_mean"],
        "abs_magnetization_chain_se": abs_m_chains["se"],
        "binder_u4": thermo["binder_u4"],
        "susceptibility": thermo["susceptibility"],
        "xi_second_moment": correlation["xi_second_moment"],
        "xi_over_l": correlation["xi_over_l"],
        "s_zero": correlation["s_zero"],
        "s_min": correlation["s_min"],
        "structure_sum_rule": correlation["structure_sum_rule"],
        "energy_correlation_error": abs(
            thermo["energy_mean"] - correlation["energy_from_correlation"]
        ),
        "s_zero_identity_error": abs(
            correlation["s_zero"] - correlation["s_zero_from_magnetization"]
        ),
        "g_zero": float(correlation["correlation_raw"][0]),
        "min_chain_ess": min_chain_ess,
        "energy_split_rhat": energy_split_rhat,
        "abs_m_split_rhat": abs_m_split_rhat,
        "mean_cluster_size": weighted_cluster_mean,
        "cluster_s_zero_relative_error": cluster_s_zero_relative_error,
        **eta,
    }


def _correlation_standard_error(
    chain_correlations: list[np.ndarray],
) -> np.ndarray:
    stacked = np.stack(chain_correlations, axis=0)
    if len(stacked) == 1:
        return np.zeros_like(stacked[0])
    return np.std(stacked, axis=0, ddof=1) / np.sqrt(len(stacked))


def _render_markdown_report(
    config: dict[str, Any],
    elapsed_seconds: float,
    summaries: list[dict[str, Any]],
    validation: dict[str, Any],
) -> str:
    lines = [
        "# Stage 0 Monte Carlo 运行报告",
        "",
        f"- 运行名称：`{config['run_name']}`",
        f"- 总运行时间：{elapsed_seconds:.2f} 秒",
        f"- 自动状态：**{validation['overall_status']}**",
        f"- 独立链数：每个条件 {config['n_chains']} 条",
        f"- 每链保存样本：{config['n_samples_per_chain']}",
        "",
        "## 条件汇总",
        "",
        "| 条件 | L | 能量/自旋 | Binder U4 | xi2/L | eta 拟合 | 最小链 ESS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {label} | {length} | {energy:.6f} | {binder:.4f} | "
            "{xi:.4f} | {eta:.4f} | {ess:.1f} |".format(
                label=row["beta_label"],
                length=row["length"],
                energy=row["energy_mean"],
                binder=row["binder_u4"],
                xi=row["xi_over_l"],
                eta=row["eta_hat"],
                ess=row["min_chain_ess"],
            )
        )
    lines.extend(
        [
            "",
            "## 自动检查",
            "",
            "| 级别 | 检查 | 通过 | 数值 | 判据 |",
            "|---|---|---|---:|---|",
        ]
    )
    for check in validation["checks"]:
        value = check["value"]
        value_text = "" if value is None else f"{value:.6g}"
        lines.append(
            f"| {check['level']} | {check['name']} | "
            f"{'是' if check['passed'] else '否'} | {value_text} | "
            f"{check['criterion']} |"
        )
    lines.extend(
        [
            "",
            "## 解释",
            "",
            "- `hard` 检查失败表示实现或数值流程有问题，不能继续后续阶段。",
            "- `warning` 检查失败通常表示链太短、有效样本不足或有限尺寸效应较强，应增加采样后复查。",
            "- smoke 配置只验证代码链路；只有正式配置才可用于 Stage 0 初步物理判断。",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage0(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Execute all Stage 0 conditions and write a reproducible result bundle."""
    started = time.perf_counter()
    output_dir = (project_root / config["output_dir"]).resolve()
    sample_dir = output_dir / "samples"
    observable_dir = output_dir / "observables"
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    for directory in (sample_dir, observable_dir, table_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    _write_json(output_dir / "run_config.json", config)
    _write_json(output_dir / "environment.json", environment_report())

    print("Compiling Numba kernels...")
    warm_up_numba()

    all_chain_metrics: list[dict[str, Any]] = []
    condition_summaries: list[dict[str, Any]] = []
    condition_plot_data: list[dict[str, Any]] = []
    calibration_by_condition: dict[str, list[dict[str, float]]] = {}

    for beta_index, beta_spec in enumerate(config["betas"]):
        beta_label = str(beta_spec["label"])
        beta = float(beta_spec["value"])
        for length in [int(value) for value in config["sizes"]]:
            print(f"\nCondition {beta_label}: beta={beta:.12f}, L={length}")
            condition_chain_metrics: list[dict[str, Any]] = []
            condition_chain_thermos: list[dict[str, Any]] = []
            condition_samples: list[np.ndarray] = []
            chain_correlations: list[np.ndarray] = []

            for chain in range(int(config["n_chains"])):
                seed = _seed_for(
                    int(config["base_seed"]), beta_index, length, chain
                )
                initial_states = ("plus", "minus", "random", "random")
                initial_state = initial_states[chain % len(initial_states)]
                chain_started = time.perf_counter()
                samples, sampler_metadata = simulate_wolff_chain(
                    length=length,
                    beta=beta,
                    burnin_sweeps=float(config["burnin_sweeps"]),
                    sweeps_between_samples=float(
                        config["sweeps_between_samples"]
                    ),
                    n_samples=int(config["n_samples_per_chain"]),
                    seed=seed,
                    adaptation_sweeps=float(config["adaptation_sweeps"]),
                    pilot_cluster_steps=int(config["pilot_cluster_steps"]),
                    pilot_rounds=int(config["pilot_rounds"]),
                    initial_state=initial_state,
                )
                metrics, chain_thermo = _chain_metrics(
                    samples=samples,
                    beta_label=beta_label,
                    beta=beta,
                    length=length,
                    chain=chain,
                    seed=seed,
                    sampler_metadata=sampler_metadata,
                )
                metrics["runtime_seconds"] = time.perf_counter() - chain_started
                condition_chain_metrics.append(metrics)
                condition_chain_thermos.append(chain_thermo)
                all_chain_metrics.append(metrics)
                condition_samples.append(samples)

                chain_corr = correlation_and_structure(
                    samples, batch_size=int(config["fft_batch_size"])
                )
                chain_correlations.append(
                    np.asarray(chain_corr["correlation_raw"])
                )

                if bool(config.get("save_samples", True)):
                    np.savez_compressed(
                        sample_dir
                        / f"{beta_label}_beta{beta:.8f}_L{length}_chain{chain}.npz",
                        spins=samples,
                        beta=np.array(beta),
                        length=np.array(length),
                        chain=np.array(chain),
                        seed=np.array(seed, dtype=np.uint32),
                    )
                print(
                    "  chain {chain}: {runtime:.2f}s, E={energy:.5f}, "
                    "ESS_min={ess:.1f}".format(
                        chain=chain,
                        runtime=metrics["runtime_seconds"],
                        energy=metrics["energy_mean"],
                        ess=min(metrics["energy_ess"], metrics["abs_m_ess"]),
                    )
                )

            pooled_samples = np.concatenate(condition_samples, axis=0)
            correlation = correlation_and_structure(
                pooled_samples, batch_size=int(config["fft_batch_size"])
            )
            eta = fit_eta(
                np.asarray(correlation["r"]),
                np.asarray(correlation["correlation_raw"]),
                r_min=int(config["eta_fit_r_min"]),
                r_max=max(
                    int(config["eta_fit_r_min"]) + 2,
                    int(
                        length
                        * float(config["eta_fit_r_max_fraction"])
                    ),
                ),
            )
            summary = _condition_summary(
                beta_label=beta_label,
                beta=beta,
                length=length,
                chain_metrics=condition_chain_metrics,
                chain_thermos=condition_chain_thermos,
                pooled_samples=pooled_samples,
                correlation=correlation,
                eta=eta,
            )
            condition_summaries.append(summary)
            condition_key = summary["condition_key"]
            calibration = local_gibbs_calibration(pooled_samples, beta)
            calibration_by_condition[condition_key] = calibration
            correlation_se = _correlation_standard_error(chain_correlations)
            condition_plot_data.append(
                {
                    **summary,
                    "r": correlation["r"],
                    "correlation_raw": correlation["correlation_raw"],
                    "correlation_se": correlation_se,
                }
            )

            np.savez_compressed(
                observable_dir / f"{condition_key}.npz",
                r=correlation["r"],
                correlation_raw=correlation["correlation_raw"],
                correlation_connected=correlation["correlation_connected"],
                correlation_chain_se=correlation_se,
                radial_counts=correlation["radial_counts"],
                structure_factor=correlation["structure_factor"],
                correlation_2d=correlation["correlation_2d"],
                axis_distance=correlation["axis_distance"],
                correlation_axis=correlation["correlation_axis"],
                correlation_diagonal=correlation["correlation_diagonal"],
            )
            _write_csv(
                table_dir / f"local_gibbs_{condition_key}.csv",
                calibration,
            )

    _write_csv(table_dir / "chain_metrics.csv", all_chain_metrics)
    _write_csv(table_dir / "condition_summary.csv", condition_summaries)
    _write_json(
        observable_dir / "local_gibbs_all_conditions.json",
        calibration_by_condition,
    )

    validation = build_validation_report(
        condition_summaries, calibration_by_condition
    )
    _write_json(output_dir / "validation_report.json", validation)

    plot_correlations(condition_plot_data, figure_dir)
    plot_thermodynamics(condition_summaries, figure_dir)
    plot_local_calibration(
        calibration_by_condition, condition_summaries, figure_dir
    )

    elapsed = time.perf_counter() - started
    report_text = _render_markdown_report(
        config, elapsed, condition_summaries, validation
    )
    (output_dir / "STAGE0_REPORT.md").write_text(report_text, encoding="utf-8")
    result = {
        "output_dir": str(output_dir),
        "elapsed_seconds": elapsed,
        "validation": validation,
        "condition_summaries": condition_summaries,
    }
    _write_json(output_dir / "run_result.json", result)
    return result


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "run_name",
        "output_dir",
        "base_seed",
        "betas",
        "sizes",
        "n_chains",
        "n_samples_per_chain",
        "adaptation_sweeps",
        "pilot_cluster_steps",
        "pilot_rounds",
        "burnin_sweeps",
        "sweeps_between_samples",
        "fft_batch_size",
        "eta_fit_r_min",
        "eta_fit_r_max_fraction",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Missing config keys: {missing}")
    return config
