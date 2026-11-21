"""Frozen-checkpoint context extrapolation for the Stage 1 Ising baseline.

This module intentionally imports the Stage 1 model and sampler instead of
copying or changing them.  Stage 2 changes only the spatial shape at inference
time and adds open-window diagnostics for distances beyond the training range.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch
from tqdm.auto import tqdm

from .masked_transformer import MaskedTransformerConfig
from .stage1_data import ParentPool, tokens_to_spins
from .stage1_metrics import (
    compare_ensembles,
    open_two_point_correlation,
    to_json_safe,
)
from .stage1_pipeline import (
    _amp_dtype,
    _discover_stage1_sources,
    _generate_samples,
    _model_from_config,
    _probe_forward_size,
    _resolve_device,
    _sampling_repeat_plan,
    _set_seed,
    _source_manifest,
    _write_json,
    load_stage1_config,
    stage1_environment_report,
)
from .stage2_metrics import low_k_structure_metrics, tail_correlation_metrics


def load_stage2_config(path: str | Path) -> dict[str, Any]:
    """Load a Stage 2 JSON configuration."""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Stage 2 config must be a JSON object")
    return config


def _integer_mapping(
    value: Any,
    *,
    name: str,
    widths: list[int],
) -> dict[int, int]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object keyed by width")
    parsed = {int(key): int(item) for key, item in value.items()}
    if set(parsed) != set(widths):
        raise ValueError(f"{name} keys must exactly match evaluation.test_widths")
    if any(item < 1 for item in parsed.values()):
        raise ValueError(f"all {name} values must be positive")
    return parsed


def validate_stage2_config(
    config: dict[str, Any],
    stage1_config: dict[str, Any],
) -> dict[str, Any]:
    """Validate and normalize the deliberately narrow Stage 2 protocol."""

    required_top = {"seed", "output_dir", "stage1_config", "evaluation"}
    missing = sorted(required_top.difference(config))
    extra = sorted(set(config).difference(required_top))
    if missing or extra:
        raise ValueError(
            "Stage 2 config must contain only seed/output_dir/stage1_config/"
            f"evaluation; missing={missing}, extra={extra}"
        )
    if not isinstance(config["evaluation"], dict):
        raise ValueError("evaluation must be a JSON object")
    evaluation = config["evaluation"]
    allowed_evaluation = {
        "test_widths",
        "n_generated_by_width",
        "batch_size_by_width",
        "reference_parent_count_by_width",
        "r_min",
        "r_seen",
        "tail_max_fraction",
        "low_k_max_index",
        "seed_repeats",
        "seed_stride",
        "continue_after_oom",
        "configuration_examples",
        "progress_bar",
    }
    required_evaluation = allowed_evaluation.difference(
        {"continue_after_oom", "configuration_examples", "progress_bar"}
    )
    missing_evaluation = sorted(required_evaluation.difference(evaluation))
    extra_evaluation = sorted(set(evaluation).difference(allowed_evaluation))
    if missing_evaluation or extra_evaluation:
        raise ValueError(
            "invalid Stage 2 evaluation keys; "
            f"missing={missing_evaluation}, extra={extra_evaluation}"
        )

    widths = [int(value) for value in evaluation["test_widths"]]
    if not widths or widths != sorted(set(widths)) or any(width < 4 for width in widths):
        raise ValueError("test_widths must be unique increasing integers >= 4")
    trained_widths = [int(value) for value in stage1_config["data"]["train_widths"]]
    maximum_train_width = max(trained_widths)
    if maximum_train_width not in widths:
        raise ValueError(
            "test_widths must include the maximum Stage 1 width as an in-"
            "distribution positive control"
        )
    if not any(width > maximum_train_width for width in widths):
        raise ValueError("Stage 2 requires at least one width above the training range")
    parent_length = int(stage1_config["data"]["parent_length"])
    if any(width > parent_length for width in widths):
        raise ValueError(
            "Protocol W references require every test width to fit the Stage 0 "
            f"parent length ({parent_length})"
        )

    generated_counts = _integer_mapping(
        evaluation["n_generated_by_width"],
        name="evaluation.n_generated_by_width",
        widths=widths,
    )
    generation_batches = _integer_mapping(
        evaluation["batch_size_by_width"],
        name="evaluation.batch_size_by_width",
        widths=widths,
    )
    reference_counts = _integer_mapping(
        evaluation["reference_parent_count_by_width"],
        name="evaluation.reference_parent_count_by_width",
        widths=widths,
    )
    repeat_count = int(evaluation["seed_repeats"])
    seed_stride = int(evaluation["seed_stride"])
    if repeat_count < 2:
        raise ValueError("seed_repeats must be at least two")
    if seed_stride < 1:
        raise ValueError("seed_stride must be positive")
    if any(count % repeat_count != 0 for count in generated_counts.values()):
        raise ValueError("every generated sample count must divide by seed_repeats")
    if any(generation_batches[width] > generated_counts[width] for width in widths):
        raise ValueError("a generation batch cannot exceed its sample count")

    r_min = float(evaluation["r_min"])
    r_seen = float(evaluation["r_seen"])
    tail_fraction = float(evaluation["tail_max_fraction"])
    if r_min < 0.0:
        raise ValueError("r_min must be non-negative")
    if r_seen < r_min or r_seen > maximum_train_width / 2:
        raise ValueError(
            "r_seen must lie between r_min and half the largest training width"
        )
    if not 0.0 < tail_fraction <= 0.5:
        raise ValueError("tail_max_fraction must lie in (0, 0.5]")
    low_k_max_index = int(evaluation["low_k_max_index"])
    if low_k_max_index < 1:
        raise ValueError("low_k_max_index must be positive")
    configuration_examples = int(evaluation.get("configuration_examples", 4))
    if configuration_examples < 1:
        raise ValueError("configuration_examples must be positive")

    return {
        "widths": widths,
        "trained_widths": trained_widths,
        "maximum_train_width": maximum_train_width,
        "parent_length": parent_length,
        "generated_counts": generated_counts,
        "generation_batches": generation_batches,
        "reference_counts": reference_counts,
        "seed_repeats": repeat_count,
        "seed_stride": seed_stride,
        "r_min": r_min,
        "r_seen": r_seen,
        "tail_max_fraction": tail_fraction,
        "low_k_max_index": low_k_max_index,
        "continue_after_oom": bool(evaluation.get("continue_after_oom", False)),
        "configuration_examples": configuration_examples,
        "progress_bar": bool(evaluation.get("progress_bar", True)),
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checkpoint(
    checkpoint: dict[str, Any],
    stage1_config: dict[str, Any],
) -> dict[str, Any]:
    required = {"model_state", "model_config", "update"}
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise ValueError(f"Stage 1 checkpoint is missing keys: {missing}")
    expected_model = asdict(MaskedTransformerConfig(**stage1_config["model"]))
    checkpoint_model = dict(checkpoint["model_config"])
    checkpoint_model.setdefault("rope_coordinate_scale", 1.0)
    if expected_model["rope_coordinate_scale"] != 1.0:
        raise ValueError("Stage 2 requires unscaled RoPE")
    if checkpoint_model != expected_model:
        raise ValueError(
            "checkpoint model_config differs from the declared Stage 1 config; "
            "Stage 2 refuses an ambiguous architecture change"
        )
    expected_objective = str(
        stage1_config.get("training", {}).get("loss_objective", "masked_mean")
    )
    expected_conditioning = str(
        stage1_config.get("training", {}).get(
            "mask_conditioning",
            "realized_mask_ratio",
        )
    )
    if checkpoint.get("loss_objective", expected_objective) != expected_objective:
        raise ValueError("checkpoint loss_objective differs from Stage 1 config")
    if checkpoint.get("mask_conditioning", expected_conditioning) != expected_conditioning:
        raise ValueError("checkpoint mask_conditioning differs from Stage 1 config")

    sampling = stage1_config["sampling"]
    method = str(sampling.get("method", "maskgit"))
    if method == "absorbing_diffusion" and expected_conditioning != "sampled_t":
        raise ValueError(
            "absorbing_diffusion requires the Stage 1 checkpoint to use sampled_t"
        )
    if method not in {"maskgit", "absorbing_diffusion"}:
        raise ValueError("unsupported frozen Stage 1 sampling method")
    return {
        "update": int(checkpoint["update"]),
        "val_loss": (
            float(checkpoint["val_loss"])
            if checkpoint.get("val_loss") is not None
            else None
        ),
        "model_config": checkpoint_model,
        "loss_objective": expected_objective,
        "mask_conditioning": expected_conditioning,
        "sampler": {
            "method": method,
            "steps": int(sampling["steps"]),
            "temperature": float(sampling["temperature"]),
            "confidence_noise_scale": float(
                sampling.get("confidence_noise_scale", 1.0)
            ),
            "time_schedule": str(sampling.get("time_schedule", "cosine")),
            "time_grid": (
                [float(value) for value in sampling["time_grid"]]
                if sampling.get("time_grid") is not None
                else None
            ),
        },
    }


def _generate_repeat(
    model: torch.nn.Module,
    *,
    width: int,
    count: int,
    batch_size: int,
    sampler: dict[str, Any],
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    show_progress: bool,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    progress = tqdm(
        total=count,
        desc=f"Stage 2 W={width}, seed={seed}",
        unit="sample",
        leave=False,
        disable=not show_progress,
    )
    try:
        for start in range(0, count, batch_size):
            current = min(batch_size, count - start)
            parts.append(
                _generate_samples(
                    model,
                    width=width,
                    count=current,
                    batch_size=current,
                    method=str(sampler["method"]),
                    steps=int(sampler["steps"]),
                    temperature=float(sampler["temperature"]),
                    confidence_noise_scale=float(
                        sampler["confidence_noise_scale"]
                    ),
                    time_schedule=str(sampler["time_schedule"]),
                    time_grid=sampler["time_grid"],
                    seed=seed + start,
                    device=device,
                    amp_dtype=amp_dtype,
                )
            )
            progress.update(current)
    finally:
        progress.close()
    return np.concatenate(parts, axis=0)


def _save_figure_pair(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def _positive_curve(axis: plt.Axes, r: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
    selected = np.isfinite(r) & np.isfinite(y) & (r > 0.0) & (y > 0.0)
    if np.any(selected):
        axis.plot(r[selected], y[selected], **kwargs)


def _plot_correlations(
    *,
    width: int,
    model: dict[str, Any],
    reference: dict[str, Any],
    independent_mc: dict[str, Any],
    r_seen: float,
    tail_r_max: float,
    stem: Path,
    model_label: str = "frozen Stage 1 model",
    title: str | None = None,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    specifications = (
        ("correlation_raw", "Raw open-window correlation $G(r)$"),
        ("correlation_connected", "Connected correlation $G_c(r)$"),
    )
    r_reference = np.asarray(reference["r"], dtype=np.float64)
    for axis, (key, panel_title) in zip(axes, specifications, strict=True):
        for curve, label, color, style, width_line in (
            (reference, "MC reference", "#222222", "-", 2.4),
            (independent_mc, "independent MC", "#888888", ":", 2.0),
            (model, model_label, "#d95f02", "--", 2.4),
        ):
            _positive_curve(
                axis,
                np.asarray(curve["r"], dtype=np.float64),
                np.asarray(curve[key], dtype=np.float64),
                label=label,
                color=color,
                linestyle=style,
                linewidth=width_line,
            )
        positive_reference = np.asarray(reference[key], dtype=np.float64)
        anchors = np.flatnonzero(
            (r_reference >= 2.0) & np.isfinite(positive_reference) & (positive_reference > 0)
        )
        if len(anchors):
            anchor = int(anchors[0])
            guide_r = r_reference[(r_reference >= r_reference[anchor]) & (r_reference <= tail_r_max)]
            if len(guide_r):
                guide = positive_reference[anchor] * (
                    guide_r / r_reference[anchor]
                ) ** (-0.25)
                axis.plot(
                    guide_r,
                    guide,
                    color="#777777",
                    linestyle=(0, (1, 2)),
                    linewidth=1.8,
                    label="$r^{-1/4}$ guide",
                )
        if r_seen <= r_reference[-1]:
            axis.axvline(
                r_seen,
                color="#1b9e77",
                linewidth=1.4,
                linestyle="-.",
                label="$R_{seen}$",
            )
        if tail_r_max > r_seen:
            axis.axvspan(r_seen, tail_r_max, color="#1b9e77", alpha=0.08)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("distance $r$")
        axis.set_ylabel("correlation")
        axis.set_title(panel_title)
        axis.grid(True, which="both", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=False))
    figure.legend(
        unique.values(),
        unique.keys(),
        loc="lower center",
        ncol=min(4, len(unique)),
        frameon=False,
    )
    figure.suptitle(title or f"Frozen Stage 1 context extrapolation at W={width}", weight="bold")
    figure.subplots_adjust(bottom=0.22, top=0.84, wspace=0.25)
    _save_figure_pair(figure, stem)
    plt.close(figure)


def _plot_configurations(
    generated: np.ndarray,
    reference: np.ndarray,
    *,
    width: int,
    count: int,
    stem: Path,
    model_label: str = "Frozen Stage 1 generation",
) -> None:
    count = min(count, len(generated), len(reference))
    colors = ListedColormap(["#264653", "#f4a261"])
    norm = BoundaryNorm([-1.5, 0.0, 1.5], colors.N)
    figure, axes = plt.subplots(count, 2, figsize=(7.8, 3.5 * count), squeeze=False)
    for index in range(count):
        axes[index, 0].imshow(reference[index], cmap=colors, norm=norm, interpolation="nearest")
        axes[index, 1].imshow(generated[index], cmap=colors, norm=norm, interpolation="nearest")
        axes[index, 0].set_ylabel(f"example {index + 1}")
        for axis in axes[index]:
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].set_title("Independent MC reference")
    axes[0, 1].set_title(model_label)
    figure.suptitle(f"Complete W={width} configurations", weight="bold")
    figure.subplots_adjust(top=0.94, hspace=0.08, wspace=0.06)
    _save_figure_pair(figure, stem)
    plt.close(figure)


def _plot_width_summary(size_results: dict[str, Any], stem: Path) -> None:
    completed = [
        result
        for result in size_results.values()
        if result.get("status") == "completed"
    ]
    if not completed:
        return
    completed.sort(key=lambda item: int(item["width"]))
    widths = np.asarray([item["width"] for item in completed], dtype=np.float64)
    short = np.asarray(
        [item["short_range"]["model_vs_mc"]["g_connected_relative_l2"] for item in completed],
        dtype=np.float64,
    )
    short_mc = np.asarray(
        [item["short_range"]["mc_vs_mc"]["g_connected_relative_l2"] for item in completed],
        dtype=np.float64,
    )
    tail_widths: list[float] = []
    tail_values: list[float] = []
    tail_mc_values: list[float] = []
    for item in completed:
        if item["tail"]["model_vs_mc"].get("available"):
            tail_widths.append(float(item["width"]))
            tail_values.append(float(item["tail"]["model_vs_mc"]["g_connected_relative_l2"]))
            tail_mc_values.append(float(item["tail"]["mc_vs_mc"]["g_connected_relative_l2"]))

    figure, axis = plt.subplots(figsize=(7.4, 4.8))
    axis.plot(widths, np.maximum(short, 1e-12), "o-", color="#d95f02", label="model, short range")
    axis.plot(widths, np.maximum(short_mc, 1e-12), "o:", color="#777777", label="MC noise, short range")
    if tail_widths:
        axis.plot(tail_widths, np.maximum(tail_values, 1e-12), "s--", color="#7570b3", label="model, unseen tail")
        axis.plot(tail_widths, np.maximum(tail_mc_values, 1e-12), "s:", color="#1b9e77", label="MC noise, unseen tail")
    axis.set_xlabel("generated lattice width W")
    axis.set_ylabel("connected-correlation relative $L_2$")
    axis.set_yscale("log")
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(frameon=False)
    axis.set_title("Frozen-baseline error versus context size", weight="bold")
    _save_figure_pair(figure, stem)
    plt.close(figure)


def _cuda_peak_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device) / 1024**2)


def _is_cuda_oom(exc: BaseException, device: torch.device) -> bool:
    return device.type == "cuda" and "out of memory" in str(exc).lower()


def _flatten_width_row(result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "width": result["width"],
        "status": result["status"],
        "is_training_width": result.get("is_training_width"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "generation_seconds": result.get("generation_seconds"),
        "peak_cuda_memory_mb": result.get("peak_cuda_memory_mb"),
        "n_generated": result.get("n_generated"),
        "n_reference": result.get("n_reference"),
        "error": result.get("error"),
    }
    if result.get("status") == "completed":
        short = result["short_range"]["model_vs_mc"]
        short_mc = result["short_range"]["mc_vs_mc"]
        tail = result["tail"]["model_vs_mc"]
        tail_mc = result["tail"]["mc_vs_mc"]
        low_k = result["low_k"]["model_vs_mc"]
        row.update(
            {
                "short_g_relative_l2": short["g_relative_l2"],
                "short_gc_relative_l2": short["g_connected_relative_l2"],
                "short_mc_gc_relative_l2": short_mc["g_connected_relative_l2"],
                "tail_available": tail.get("available", False),
                "tail_g_relative_l2": tail.get("g_relative_l2"),
                "tail_gc_relative_l2": tail.get("g_connected_relative_l2"),
                "tail_mc_gc_relative_l2": tail_mc.get("g_connected_relative_l2"),
                "tail_eta_model": (tail.get("model_eta_fit") or {}).get("eta"),
                "tail_eta_reference": (tail.get("reference_eta_fit") or {}).get("eta"),
                "low_k_relative_l2": low_k.get("relative_l2"),
                "energy_wasserstein": short["energy_wasserstein"],
                "magnetization_wasserstein": short["magnetization_wasserstein"],
                "binder_absolute_error": short["binder_u4_absolute_error"],
            }
        )
    return row


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_stage2_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# Stage 2 frozen-context extrapolation report",
        "",
        "## Protocol lock",
        "",
        "This run is an inference-only neutral test of the frozen Stage 1 baseline.",
        "No training, fine-tuning, target-size checkpoint selection, RoPE scaling,",
        "patch tokenization, or RG augmentation is performed.",
        "",
        f"- Stage 1 checkpoint update: {result['checkpoint']['update']}",
        f"- Sampler: `{result['checkpoint']['sampler']['method']}` with "
        f"{result['checkpoint']['sampler']['steps']} steps",
        f"- Training widths: {result['protocol']['trained_widths']}",
        f"- Predeclared seen radius: $R_{{seen}}={result['protocol']['r_seen']}$",
        "- Tail definition: $R_{seen}<r\\le W/4$",
        "- Scientific status: descriptive only; no post-hoc pass/fail threshold",
        "",
        "## Width-by-width results",
        "",
        "| W | status | generated | seconds | peak CUDA MB | short $G_c$ rel-$L_2$ | tail $G_c$ rel-$L_2$ | tail $\\eta$ model / MC | low-k rel-$L_2$ |",
        "|---:|:---|---:|---:|---:|---:|---:|:---|---:|",
    ]
    for width in result["protocol"]["test_widths"]:
        item = result["evaluation"]["by_width"].get(str(width), {})
        if item.get("status") != "completed":
            lines.append(
                f"| {width} | {item.get('status', 'not run')} |  | "
                f"{_format_number(item.get('elapsed_seconds'))} | "
                f"{_format_number(item.get('peak_cuda_memory_mb'))} |  |  |  |  |"
            )
            continue
        tail = item["tail"]["model_vs_mc"]
        if tail.get("available"):
            model_eta = (tail.get("model_eta_fit") or {}).get("eta")
            reference_eta = (tail.get("reference_eta_fit") or {}).get("eta")
            if model_eta is None or reference_eta is None:
                eta_cell = "fit unavailable"
            else:
                eta_cell = (
                    f"{_format_number(model_eta)} / "
                    f"{_format_number(reference_eta)}"
                )
        else:
            eta_cell = "not available"
        lines.append(
            f"| {width} | completed | {item['n_generated']} | "
            f"{_format_number(item['elapsed_seconds'])} | "
            f"{_format_number(item.get('peak_cuda_memory_mb'))} | "
            f"{_format_number(item['short_range']['model_vs_mc']['g_connected_relative_l2'])} | "
            f"{_format_number(tail.get('g_connected_relative_l2')) if tail.get('available') else 'no confirmatory tail'} | "
            f"{eta_cell} | "
            f"{_format_number(item['low_k']['model_vs_mc'].get('relative_l2'))} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "An OOM is an engineering context limit, not evidence that the learned",
            "distribution is physically wrong. Conversely, successful execution at a",
            "larger width is only shape extrapolation; physical extrapolation requires",
            "agreement with independent Monte Carlo in the predeclared unseen tail.",
            "Widths for which $W/4\\le R_{seen}$ are explicitly non-confirmatory.",
            "",
            f"Overall run status: **{result['status']}**.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_number(value: Any) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.4g}"


def _update_outputs(output_dir: Path, result: dict[str, Any], seed_rows: list[dict[str, Any]]) -> None:
    _write_json(output_dir / "stage2_result.json", result)
    rows = [
        _flatten_width_row(result["evaluation"]["by_width"][str(width)])
        for width in result["protocol"]["test_widths"]
        if str(width) in result["evaluation"]["by_width"]
    ]
    _write_csv(output_dir / "tables" / "width_metrics.csv", rows)
    _write_csv(output_dir / "tables" / "sampling_seed_metrics.csv", seed_rows)
    _write_stage2_report(output_dir / "STAGE2_REPORT.md", result)


def run_stage2(
    config: dict[str, Any],
    project_root: str | Path,
    *,
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Run the neutral, inference-only Stage 2 context extrapolation protocol."""

    root = Path(project_root).resolve()
    stage1_config_path = Path(config["stage1_config"])
    if not stage1_config_path.is_absolute():
        stage1_config_path = root / stage1_config_path
    stage1_config_path = stage1_config_path.resolve()
    stage1_config = load_stage1_config(stage1_config_path)
    protocol = validate_stage2_config(config, stage1_config)

    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir = output_dir.resolve()
    for directory in ("figures", "samples", "tables"):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    seed = int(config["seed"])
    _set_seed(seed)
    torch.set_float32_matmul_precision("high")
    device = _resolve_device(str(stage1_config["training"]["device"]))
    amp_dtype = _amp_dtype(str(stage1_config["training"]["amp_dtype"]), device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_manifest = _validate_checkpoint(checkpoint, stage1_config)
    checkpoint_manifest.update(
        {
            "path": str(checkpoint_path),
            "sha256": _sha256_file(checkpoint_path),
        }
    )
    model = _model_from_config(checkpoint_manifest["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Stage 2 model freeze failed")
    del checkpoint

    sources = _discover_stage1_sources(root, stage1_config["data"])
    if len(sources["test"]) < 4:
        raise ValueError("Stage 2 requires four independent Stage 0 test chains")
    target_pool = ParentPool(sources["test"][:2], seed=seed + 3000)
    control_pool = ParentPool(sources["test"][2:], seed=seed + 4000)

    environment = stage1_environment_report(device, model)
    checkpoint_manifest["sampler"] = dict(checkpoint_manifest["sampler"])
    result: dict[str, Any] = {
        "status": "running",
        "seed": seed,
        "output_dir": str(output_dir),
        "training_performed": False,
        "checkpoint_frozen": True,
        "position_encoding": {
            "type": "axial_2d_rope",
            "coordinates": "raw_integer_row_and_column",
            "scaling": "none",
        },
        "scientific_decision_rule": "descriptive_only_no_post_hoc_threshold",
        "stage1_config": str(stage1_config_path),
        "checkpoint": checkpoint_manifest,
        "protocol": {
            "name": "Protocol W open-window direct context extrapolation",
            "test_widths": protocol["widths"],
            "trained_widths": protocol["trained_widths"],
            "r_seen": protocol["r_seen"],
            "tail_definition": "r > r_seen and r <= floor(W * tail_max_fraction)",
            "tail_max_fraction": protocol["tail_max_fraction"],
            "target_mc_chains": [source.source_key for source in sources["test"][:2]],
            "control_mc_chains": [source.source_key for source in sources["test"][2:]],
        },
        "environment": environment,
        "evaluation": {"by_width": {}},
    }
    _write_json(output_dir / "run_config.json", config)
    _write_json(output_dir / "stage1_config_snapshot.json", stage1_config)
    _write_json(output_dir / "checkpoint_manifest.json", checkpoint_manifest)
    _write_json(output_dir / "environment.json", environment)
    _write_json(output_dir / "source_manifest.json", _source_manifest(sources, root))
    seed_rows: list[dict[str, Any]] = []
    _update_outputs(output_dir, result, seed_rows)

    stop_after_oom = False
    for width in protocol["widths"]:
        width_key = str(width)
        if stop_after_oom:
            result["evaluation"]["by_width"][width_key] = {
                "width": width,
                "status": "not_run_after_oom",
                "is_training_width": width in protocol["trained_widths"],
            }
            _update_outputs(output_dir, result, seed_rows)
            continue

        print(f"\nStage 2: probing W={width}", flush=True)
        forward_probe = _probe_forward_size(
            model,
            width,
            device=device,
            amp_dtype=amp_dtype,
        )
        if forward_probe["status"] == "oom":
            item = {
                "width": width,
                "status": "oom",
                "failure_stage": "single_forward_probe",
                "is_training_width": width in protocol["trained_widths"],
                "forward_probe": forward_probe,
                "elapsed_seconds": forward_probe["elapsed_seconds"],
                "error": forward_probe.get("error"),
            }
            result["evaluation"]["by_width"][width_key] = item
            _update_outputs(output_dir, result, seed_rows)
            stop_after_oom = not protocol["continue_after_oom"]
            continue

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        width_started = time.perf_counter()
        generation_started = time.perf_counter()
        repeat_plan = _sampling_repeat_plan(
            total_count=protocol["generated_counts"][width],
            repeat_count=protocol["seed_repeats"],
            base_seed=seed + 10_000 + width,
            seed_stride=protocol["seed_stride"],
        )
        generated_parts: list[np.ndarray] = []
        try:
            for repeat in repeat_plan:
                print(
                    f"W={width}: sampler seed {repeat['repeat_index'] + 1}/"
                    f"{protocol['seed_repeats']}, seed={repeat['seed']}, "
                    f"n={repeat['count']}",
                    flush=True,
                )
                generated_parts.append(
                    _generate_repeat(
                        model,
                        width=width,
                        count=repeat["count"],
                        batch_size=protocol["generation_batches"][width],
                        sampler=checkpoint_manifest["sampler"],
                        seed=repeat["seed"],
                        device=device,
                        amp_dtype=amp_dtype,
                        show_progress=(
                            protocol["progress_bar"] and sys.stderr.isatty()
                        ),
                    )
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            generation_seconds = time.perf_counter() - generation_started
            peak_cuda = _cuda_peak_mb(device)
        except (RuntimeError, MemoryError) as exc:
            if not (_is_cuda_oom(exc, device) or isinstance(exc, MemoryError)):
                raise
            peak_cuda = _cuda_peak_mb(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            item = {
                "width": width,
                "status": "oom" if _is_cuda_oom(exc, device) else "memory_error",
                "failure_stage": "full_reverse_sampling",
                "is_training_width": width in protocol["trained_widths"],
                "forward_probe": forward_probe,
                "elapsed_seconds": time.perf_counter() - width_started,
                "peak_cuda_memory_mb": peak_cuda,
                "error": str(exc),
            }
            result["evaluation"]["by_width"][width_key] = item
            _update_outputs(output_dir, result, seed_rows)
            stop_after_oom = not protocol["continue_after_oom"]
            continue

        generated = np.concatenate(generated_parts, axis=0)
        requested_reference = protocol["reference_counts"][width]
        comparison_count = min(len(generated), requested_reference)
        target_batch = target_pool.fixed_evaluation_crops(
            crop_size=width,
            seed=seed + 20_000 + width,
            max_parents=comparison_count,
        )
        control_batch = control_pool.fixed_evaluation_crops(
            crop_size=width,
            seed=seed + 25_000 + width,
            max_parents=comparison_count,
        )
        reference = tokens_to_spins(target_batch.tokens)
        independent_mc = tokens_to_spins(control_batch.tokens)
        comparison_count = min(len(generated), len(reference), len(independent_mc))
        generated_eval = generated[:comparison_count]
        reference = reference[:comparison_count]
        independent_mc = independent_mc[:comparison_count]

        short_r_max = min(
            protocol["r_seen"],
            float(math.floor(width * protocol["tail_max_fraction"])),
        )
        short_r_max = max(protocol["r_min"], short_r_max)
        model_short = compare_ensembles(
            generated_eval,
            reference,
            r_min=protocol["r_min"],
            r_max=short_r_max,
        )
        mc_short = compare_ensembles(
            independent_mc,
            reference,
            r_min=protocol["r_min"],
            r_max=short_r_max,
        )
        model_correlation = open_two_point_correlation(generated_eval)
        reference_correlation = open_two_point_correlation(reference)
        control_correlation = open_two_point_correlation(independent_mc)
        tail_r_max = float(math.floor(width * protocol["tail_max_fraction"]))
        model_tail = tail_correlation_metrics(
            model_correlation,
            reference_correlation,
            r_seen=protocol["r_seen"],
            r_max=tail_r_max,
        )
        mc_tail = tail_correlation_metrics(
            control_correlation,
            reference_correlation,
            r_seen=protocol["r_seen"],
            r_max=tail_r_max,
        )
        model_low_k = low_k_structure_metrics(
            generated_eval,
            reference,
            k_max_index=protocol["low_k_max_index"],
        )
        mc_low_k = low_k_structure_metrics(
            independent_mc,
            reference,
            k_max_index=protocol["low_k_max_index"],
        )

        for repeat in repeat_plan:
            repeat_samples = generated[
                repeat["start"] : repeat["stop"]
            ]
            repeat_short = compare_ensembles(
                repeat_samples,
                reference,
                r_min=protocol["r_min"],
                r_max=short_r_max,
            )
            repeat_correlation = open_two_point_correlation(repeat_samples)
            repeat_tail = tail_correlation_metrics(
                repeat_correlation,
                reference_correlation,
                r_seen=protocol["r_seen"],
                r_max=tail_r_max,
            )
            seed_rows.append(
                {
                    "width": width,
                    "repeat_index": repeat["repeat_index"],
                    "seed": repeat["seed"],
                    "n_samples": repeat["count"],
                    "short_g_relative_l2": repeat_short["g_relative_l2"],
                    "short_gc_relative_l2": repeat_short[
                        "g_connected_relative_l2"
                    ],
                    "tail_available": repeat_tail.get("available", False),
                    "tail_g_relative_l2": repeat_tail.get("g_relative_l2"),
                    "tail_gc_relative_l2": repeat_tail.get(
                        "g_connected_relative_l2"
                    ),
                    "tail_eta": (
                        repeat_tail.get("model_eta_fit") or {}
                    ).get("eta"),
                }
            )

        sample_path = output_dir / "samples" / f"stage2_W{width}.npz"
        np.savez_compressed(
            sample_path,
            generated=generated,
            reference=reference,
            independent_mc=independent_mc,
            target_parent_indices=target_batch.parent_indices[:comparison_count],
            target_top=target_batch.top[:comparison_count],
            target_left=target_batch.left[:comparison_count],
            control_parent_indices=control_batch.parent_indices[:comparison_count],
            control_top=control_batch.top[:comparison_count],
            control_left=control_batch.left[:comparison_count],
        )
        _plot_correlations(
            width=width,
            model=model_correlation,
            reference=reference_correlation,
            independent_mc=control_correlation,
            r_seen=protocol["r_seen"],
            tail_r_max=tail_r_max,
            stem=output_dir / "figures" / f"stage2_correlation_W{width}",
        )
        _plot_configurations(
            generated_eval,
            reference,
            width=width,
            count=protocol["configuration_examples"],
            stem=output_dir / "figures" / f"stage2_configurations_W{width}",
        )

        item = {
            "width": width,
            "status": "completed",
            "is_training_width": width in protocol["trained_widths"],
            "forward_probe": forward_probe,
            "n_generated": int(len(generated)),
            "n_reference_requested": int(requested_reference),
            "n_reference": int(comparison_count),
            "seed_repeats": repeat_plan,
            "generation_seconds": generation_seconds,
            "elapsed_seconds": time.perf_counter() - width_started,
            "peak_cuda_memory_mb": peak_cuda,
            "short_range": {
                "r_min": protocol["r_min"],
                "r_max": short_r_max,
                "model_vs_mc": model_short,
                "mc_vs_mc": mc_short,
            },
            "tail": {
                "r_seen": protocol["r_seen"],
                "r_max": tail_r_max,
                "model_vs_mc": model_tail,
                "mc_vs_mc": mc_tail,
            },
            "low_k": {
                "k_max_index": protocol["low_k_max_index"],
                "model_vs_mc": model_low_k,
                "mc_vs_mc": mc_low_k,
            },
            "artifacts": {
                "samples": str(sample_path),
                "correlation_figure": str(
                    output_dir / "figures" / f"stage2_correlation_W{width}.png"
                ),
                "configuration_figure": str(
                    output_dir / "figures" / f"stage2_configurations_W{width}.png"
                ),
            },
        }
        result["evaluation"]["by_width"][width_key] = to_json_safe(item)
        _plot_width_summary(
            result["evaluation"]["by_width"],
            output_dir / "figures" / "stage2_width_summary",
        )
        _update_outputs(output_dir, result, seed_rows)
        target_pool.clear_cache()
        control_pool.clear_cache()

    statuses = [
        item["status"] for item in result["evaluation"]["by_width"].values()
    ]
    if statuses and all(status == "completed" for status in statuses):
        result["status"] = "completed"
    elif any(status == "completed" for status in statuses):
        result["status"] = "partial_engineering_limit"
    else:
        result["status"] = "engineering_limit_no_width_completed"
    result["evaluation"]["confirmatory_tail_widths"] = [
        int(width)
        for width, item in result["evaluation"]["by_width"].items()
        if item.get("status") == "completed"
        and item["tail"]["model_vs_mc"].get("available")
    ]
    _plot_width_summary(
        result["evaluation"]["by_width"],
        output_dir / "figures" / "stage2_width_summary",
    )
    _update_outputs(output_dir, result, seed_rows)
    return result


__all__ = ["load_stage2_config", "run_stage2", "validate_stage2_config"]
