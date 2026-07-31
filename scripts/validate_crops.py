#!/usr/bin/env python
"""Validate parent-size stability and crop-boundary handling for Protocol W."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from critical_ising.crops import (
    curve_standard_error,
    extract_one_random_crop_per_sample,
    normalized_curve_discrepancy,
    open_window_correlation,
)
from critical_ising.observables import correlation_and_structure
from critical_ising.plotting import COLORS, apply_publication_style


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-run",
        type=Path,
        default=Path("outputs/stage0_local"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage0_crop_validation"),
    )
    parser.add_argument("--beta-label", default="critical")
    parser.add_argument("--parent-sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--crop-sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--base-seed", type=int, default=20260733)
    return parser.parse_args()


def load_parent_chains(
    sample_dir: Path,
    beta_label: str,
    parent_size: int,
) -> list[np.ndarray]:
    paths = sorted(
        sample_dir.glob(f"{beta_label}_beta*_L{parent_size}_chain*.npz")
    )
    if len(paths) < 2:
        raise FileNotFoundError(
            f"Need at least two chains for {beta_label}, L={parent_size}"
        )
    chains: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            chains.append(np.asarray(payload["spins"], dtype=np.int8))
    return chains


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figures(
    curve_data: dict[tuple[int, int], dict[str, np.ndarray]],
    comparison_rows: list[dict[str, float | int | str]],
    crop_sizes: list[int],
    parent_sizes: list[int],
    output_dir: Path,
) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(
        1,
        len(crop_sizes),
        figsize=(3.2 * len(crop_sizes), 3.0),
        squeeze=False,
    )
    for axis, crop_size in zip(axes[0], crop_sizes):
        for index, parent_size in enumerate(parent_sizes):
            item = curve_data[(parent_size, crop_size)]
            r = item["r"]
            g = item["open_mean"]
            se = item["open_se"]
            valid = (r >= 1) & (g > 0.0)
            color = COLORS[index]
            axis.plot(
                r[valid],
                g[valid],
                marker="o",
                markevery=max(1, len(r) // 8),
                color=color,
                label=f"parent L={parent_size}",
            )
            axis.fill_between(
                r[valid],
                np.maximum(g[valid] - se[valid], np.finfo(float).tiny),
                g[valid] + se[valid],
                color=color,
                alpha=0.12,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"crop W={crop_size}")
        axis.set_xlabel("Open-window distance r")
        axis.set_ylabel("G(r)")
        axis.legend()
    fig.suptitle("Critical crop correlation: parent-size stability", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_parent_size_stability.pdf")
    fig.savefig(output_dir / "fig_parent_size_stability.png", dpi=300)
    plt.close(fig)

    labels = [f"W={int(row['crop_size'])}" for row in comparison_rows]
    discrepancies = [float(row["parent_discrepancy"]) for row in comparison_rows]
    thresholds = [float(row["acceptance_threshold"]) for row in comparison_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.bar(x - 0.18, discrepancies, width=0.36, color=COLORS[0],
           label="parent discrepancy")
    ax.bar(x + 0.18, thresholds, width=0.36, color=COLORS[1],
           label="acceptance threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Relative curve L2 scale")
    ax.set_title("Parent-size stability gate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_parent_size_gate.pdf")
    fig.savefig(output_dir / "fig_parent_size_gate.png", dpi=300)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    input_root = (PROJECT_ROOT / args.input_run).resolve()
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = input_root / "samples"
    parent_sizes = sorted(args.parent_sizes)
    crop_sizes = sorted(args.crop_sizes)
    if len(parent_sizes) != 2:
        raise ValueError("This audit currently compares exactly two parent sizes")

    curve_data: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for parent_size in parent_sizes:
        parent_chains = load_parent_chains(
            sample_dir,
            args.beta_label,
            parent_size,
        )
        for crop_size in crop_sizes:
            open_curves: list[np.ndarray] = []
            periodic_curves: list[np.ndarray] = []
            radius: np.ndarray | None = None
            for chain_index, parents in enumerate(parent_chains):
                seed_sequence = np.random.SeedSequence(
                    [args.base_seed, parent_size, crop_size, chain_index]
                )
                seed = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])
                crops = extract_one_random_crop_per_sample(
                    parents,
                    crop_size,
                    seed,
                )
                open_result = open_window_correlation(crops, batch_size=16)
                periodic_result = correlation_and_structure(
                    crops,
                    batch_size=16,
                )
                radius = np.asarray(open_result["r"])
                open_curves.append(np.asarray(open_result["correlation_raw"]))
                periodic_curves.append(
                    np.asarray(periodic_result["correlation_raw"])
                )
            open_stack = np.stack(open_curves)
            periodic_stack = np.stack(periodic_curves)
            curve_data[(parent_size, crop_size)] = {
                "r": np.asarray(radius),
                "open_mean": np.mean(open_stack, axis=0),
                "open_se": curve_standard_error(open_curves),
                "periodic_mean": np.mean(periodic_stack, axis=0),
                "periodic_se": curve_standard_error(periodic_curves),
            }
            np.savez_compressed(
                output_dir / f"crop_W{crop_size}_parent_L{parent_size}.npz",
                **curve_data[(parent_size, crop_size)],
            )

    rows: list[dict[str, float | int | str]] = []
    for crop_size in crop_sizes:
        first = curve_data[(parent_sizes[0], crop_size)]
        second = curve_data[(parent_sizes[1], crop_size)]
        r = first["r"]
        selected = (r >= 2) & (r <= crop_size // 4)
        discrepancy, noise = normalized_curve_discrepancy(
            first["open_mean"],
            second["open_mean"],
            first["open_se"],
            second["open_se"],
            selected,
        )
        threshold = max(3.0 * noise, 0.03)
        boundary_selected = (r >= 2) & (r <= crop_size // 2)
        boundary_bias, boundary_noise = normalized_curve_discrepancy(
            second["open_mean"],
            second["periodic_mean"],
            second["open_se"],
            second["periodic_se"],
            boundary_selected,
        )
        rows.append(
            {
                "beta_label": args.beta_label,
                "crop_size": crop_size,
                "parent_small": parent_sizes[0],
                "parent_large": parent_sizes[1],
                "evaluation_r_min": 2,
                "evaluation_r_max": crop_size // 4,
                "parent_discrepancy": discrepancy,
                "combined_chain_noise": noise,
                "acceptance_threshold": threshold,
                "parent_stability_passed": bool(discrepancy <= threshold),
                "wrong_periodic_boundary_bias_r_to_w_over_2": boundary_bias,
                "wrong_periodic_boundary_noise": boundary_noise,
            }
        )

    write_csv(output_dir / "crop_validation.csv", rows)
    result = {
        "overall_status": (
            "pass"
            if all(bool(row["parent_stability_passed"]) for row in rows)
            else "fail"
        ),
        "input_run": str(input_root),
        "independence_rule": "one crop per saved parent configuration",
        "rows": rows,
    }
    (output_dir / "crop_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_figures(curve_data, rows, crop_sizes, parent_sizes, output_dir)

    report_lines = [
        "# Stage 0 Crop 与父尺寸验证",
        "",
        f"- 自动状态：**{result['overall_status']}**",
        "- 独立性规则：每个保存的父组态对每个窗口尺寸只抽取一个随机 crop。",
        "- 关联估计：零填充 FFT，按有效自旋对数归一化，不进行周期 wrap。",
        "",
        "| crop W | 比较距离 | 父尺寸相对差异 | 链级噪声 | 接受阈值 | 通过 | 错误周期 wrap 偏差 |",
        "|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        report_lines.append(
            "| {crop} | 2–{rmax} | {difference:.5f} | {noise:.5f} | "
            "{threshold:.5f} | {passed} | {boundary:.5f} |".format(
                crop=row["crop_size"],
                rmax=row["evaluation_r_max"],
                difference=row["parent_discrepancy"],
                noise=row["combined_chain_noise"],
                threshold=row["acceptance_threshold"],
                passed="是" if bool(row["parent_stability_passed"]) else "否",
                boundary=row["wrong_periodic_boundary_bias_r_to_w_over_2"],
            )
        )
    report_lines.extend(
        [
            "",
            "接受阈值定义为 `max(3 × combined chain-level SE scale, 0.03)`。",
            "错误周期 wrap 偏差只作描述性诊断，用来证明 crop 不能按独立小环面处理。",
            "",
        ]
    )
    (output_dir / "CROP_VALIDATION_REPORT.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["overall_status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
