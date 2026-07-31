"""Publication-style Stage 0 diagnostic figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "lines.linewidth": 1.7,
            "lines.markersize": 4,
        }
    )


def _save_figure(fig: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"))
    fig.savefig(output_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def plot_correlations(
    condition_data: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    apply_publication_style()
    labels = sorted({str(item["beta_label"]) for item in condition_data})
    for beta_label in labels:
        selected = sorted(
            [item for item in condition_data if item["beta_label"] == beta_label],
            key=lambda item: int(item["length"]),
        )
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for index, item in enumerate(selected):
            r = np.asarray(item["r"])
            g = np.asarray(item["correlation_raw"])
            se = np.asarray(item["correlation_se"])
            valid = (r >= 1) & (g > 0)
            color = COLORS[index % len(COLORS)]
            ax.plot(r[valid], g[valid], marker="o", markevery=max(1, len(r) // 10),
                    label=f"L={item['length']}", color=color)
            lower = np.maximum(g[valid] - se[valid], np.finfo(float).tiny)
            upper = g[valid] + se[valid]
            ax.fill_between(r[valid], lower, upper, color=color, alpha=0.12)

        if beta_label == "critical" and selected:
            anchor_item = selected[-1]
            r = np.asarray(anchor_item["r"])
            g = np.asarray(anchor_item["correlation_raw"])
            anchor_candidates = np.where((r >= 2) & (g > 0))[0]
            if len(anchor_candidates):
                anchor = anchor_candidates[0]
                valid = r >= r[anchor]
                reference = g[anchor] * (r[anchor] / r[valid]) ** 0.25
                ax.plot(r[valid], reference, "--", color="#444444",
                        label=r"$r^{-1/4}$ reference")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Periodic distance r")
        ax.set_ylabel("Two-point correlation G(r)")
        ax.set_title(f"Ising correlation: {beta_label}")
        ax.legend(ncol=2)
        _save_figure(fig, output_dir / f"fig_correlation_{beta_label}")


def plot_thermodynamics(
    condition_summaries: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    apply_publication_style()
    labels = sorted({str(item["beta_label"]) for item in condition_summaries})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    metrics = [
        ("energy_mean", "Energy per spin"),
        ("binder_u4", "Binder $U_4$"),
        ("xi_over_l", r"$\xi_2/L$"),
        ("min_chain_ess", "Minimum chain ESS"),
    ]
    for beta_index, beta_label in enumerate(labels):
        selected = sorted(
            [
                item
                for item in condition_summaries
                if item["beta_label"] == beta_label
            ],
            key=lambda item: int(item["length"]),
        )
        lengths = [int(item["length"]) for item in selected]
        color = COLORS[beta_index % len(COLORS)]
        for axis, (metric, ylabel) in zip(axes.ravel(), metrics):
            values = [float(item[metric]) for item in selected]
            axis.plot(lengths, values, marker="o", label=beta_label, color=color)
            axis.set_xscale("log", base=2)
            axis.set_xlabel("L")
            axis.set_ylabel(ylabel)
    axes[0, 0].axhline(-np.sqrt(2.0), linestyle="--", color="#666666",
                       linewidth=1.0, label=r"$-\sqrt{2}$")
    axes[0, 0].legend()
    for axis in axes.ravel()[1:]:
        axis.legend()
    fig.suptitle("Stage 0 thermodynamic and mixing diagnostics", y=1.01)
    fig.tight_layout()
    _save_figure(fig, output_dir / "fig_thermodynamics")


def plot_local_calibration(
    calibration_by_condition: dict[str, list[dict[str, float]]],
    condition_summaries: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    apply_publication_style()
    largest_by_beta: dict[str, dict[str, Any]] = {}
    for summary in condition_summaries:
        label = str(summary["beta_label"])
        if label not in largest_by_beta or int(summary["length"]) > int(
            largest_by_beta[label]["length"]
        ):
            largest_by_beta[label] = summary

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for index, (label, summary) in enumerate(sorted(largest_by_beta.items())):
        rows = calibration_by_condition[summary["condition_key"]]
        neighbor_sum = np.array([row["neighbor_sum"] for row in rows])
        empirical = np.array([row["empirical_p_plus"] for row in rows])
        exact = np.array([row["exact_p_plus"] for row in rows])
        se = np.array([row["binomial_se"] for row in rows])
        color = COLORS[index % len(COLORS)]
        ax.errorbar(
            neighbor_sum,
            empirical,
            yerr=1.96 * se,
            fmt="o",
            color=color,
            capsize=2,
            label=f"{label}, empirical",
        )
        ax.plot(neighbor_sum, exact, "--", color=color, label=f"{label}, exact")
    ax.set_xlabel("Nearest-neighbor spin sum")
    ax.set_ylabel(r"$P(s_i=+1\mid s_{\partial i})$")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Local Gibbs calibration on largest lattices")
    ax.legend(ncol=2)
    _save_figure(fig, output_dir / "fig_local_gibbs_calibration")
