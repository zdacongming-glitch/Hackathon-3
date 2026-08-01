#!/usr/bin/env python3
"""Plot the controlled sampler-step ablation for the Stage 1 baseline.

Values come from the fixed-checkpoint, 256-sample-per-condition diagnostic in
outputs/stage1_1_sampler_conditional_diagnostics/sampler_steps.csv. They are
embedded here so this compact GitHub result package remains self-contained.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STEPS = np.asarray([16, 32, 64])
G_RELATIVE_L2 = {
    32: np.asarray([0.15286967840709895, 0.02560827707987908, 0.014811970240654894]),
    64: np.asarray([0.4017885994503725, 0.11506592900327144, 0.0366207870502791]),
}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "lines.linewidth": 1.9,
            "lines.markersize": 5.5,
        }
    )

    colors = {32: "#0072B2", 64: "#D55E00"}  # Okabe-Ito blue/vermillion
    markers = {32: "o", 64: "s"}
    fig, ax = plt.subplots(figsize=(5.5, 3.15))

    for width, values in G_RELATIVE_L2.items():
        ax.plot(
            STEPS,
            values,
            color=colors[width],
            marker=markers[width],
            label=f"W={width}",
            zorder=3,
        )
        ax.annotate(
            f"{values[-1]:.3f}",
            (STEPS[-1], values[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=colors[width],
        )

    ax.axhline(
        0.10,
        color="#777777",
        linewidth=1.25,
        linestyle="--",
        label="engineering gate (0.10)",
        zorder=2,
    )
    ax.set_yscale("log")
    ax.set_xticks(STEPS)
    ax.set_xlabel("Absorbing-diffusion sampling steps")
    ax.set_ylabel(r"Relative $L_2$ error of $G(r)$")
    ax.set_title("Sampler-step ablation at a fixed checkpoint")
    ax.legend(loc="upper right")
    ax.set_xlim(13, 70)
    ax.set_ylim(0.01, 0.55)

    output_dir = Path(__file__).resolve().parent
    fig.savefig(output_dir / "old16_vs_new64_summary.png")
    fig.savefig(output_dir / "old16_vs_new64_summary.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
