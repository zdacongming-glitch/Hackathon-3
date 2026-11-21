"""End-to-end Stage 1 masked-generation training and physical evaluation."""

from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import torch
from tqdm.auto import tqdm

from .masked_generation import (
    absorbing_diffusion_sample,
    corrupt_tokens,
    masked_loss_and_accuracy,
    masked_site_sums,
    maskgit_sample,
    nelbo_loss_and_accuracy,
    objective_loss_and_accuracy,
)
from .masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
from .stage1_data import (
    ParentPool,
    ParentSource,
    discover_configured_sources,
    discover_default_sources,
    tokens_to_spins,
)
from .stage1_metrics import (
    compare_ensembles,
    ensemble_observables,
    patch_shuffle,
    to_json_safe,
)


def load_stage1_config(path: str | Path) -> dict[str, Any]:
    """Load a Stage 1 JSON configuration."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Stage 1 config must be a JSON object")
    return config


def _discover_stage1_sources(
    project_root: Path,
    data_config: dict[str, Any],
) -> dict[str, list[ParentSource]]:
    """Use explicit source runs when configured, otherwise retain the legacy split."""

    parent_length = int(data_config["parent_length"])
    source_spec = data_config.get("sources")
    if source_spec is None:
        return discover_default_sources(project_root, length=parent_length)
    if not isinstance(source_spec, dict):
        raise ValueError("data.sources must be a train/val/test object")
    return discover_configured_sources(
        project_root,
        source_spec,
        length=parent_length,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def _amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or name == "float32":
        return None
    if name == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 AMP was requested but is unsupported")
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    raise ValueError("amp_dtype must be float32, float16, or bfloat16")


def _autocast(device: torch.device, dtype: torch.dtype | None):
    return torch.autocast(
        device_type=device.type,
        dtype=dtype,
        enabled=dtype is not None,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _learning_rate(
    update: int,
    *,
    peak: float,
    minimum: float,
    warmup_updates: int,
    total_updates: int,
) -> float:
    if warmup_updates > 0 and update <= warmup_updates:
        return peak * update / warmup_updates
    if total_updates <= warmup_updates:
        return peak
    progress = min(
        max((update - warmup_updates) / (total_updates - warmup_updates), 0.0),
        1.0,
    )
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum + coefficient * (peak - minimum)


def _model_from_config(config: dict[str, Any]) -> MaskedSpinTransformer:
    model_config = MaskedTransformerConfig(**config)
    return MaskedSpinTransformer(model_config)


def _source_manifest(
    sources: dict[str, list[ParentSource]],
    project_root: Path,
) -> dict[str, list[dict[str, Any]]]:
    manifest: dict[str, list[dict[str, Any]]] = {}
    for split, entries in sources.items():
        manifest[split] = []
        for source in entries:
            try:
                path = str(source.path.relative_to(project_root))
            except ValueError:
                path = str(source.path)
            manifest[split].append(
                {
                    "source_run": source.source_run,
                    "path": path,
                    "split": source.split,
                    "chain": source.chain,
                    "seed": source.seed,
                    "n_samples": source.n_samples,
                    "length": source.length,
                    "source_key": source.source_key,
                    "sha256": _sha256_file(source.path),
                }
            )
    return manifest


def _parent_subset_manifest(pool: ParentPool) -> dict[str, Any]:
    """Record the exact nested parent-frame subset used by a training pool."""

    selected = pool.selected_parent_indices
    return {
        "selected_parent_count": pool.selected_parent_count,
        "parent_limit": pool.parent_limit,
        "parent_subset_seed": pool.parent_subset_seed,
        "source_counts": {
            source_key: len(indices) for source_key, indices in selected.items()
        },
        "parent_indices": selected,
    }


_SLOW_ESS_FIELDS = (
    "energy_ess",
    "abs_m_ess",
    "m2_ess",
    "m4_ess",
    "s_min_ess",
)


def _audit_train_source_ess(
    project_root: Path,
    sources: list[ParentSource],
) -> dict[str, Any]:
    """Aggregate conservative Stage 0 slow-observable ESS across train chains."""

    cached_rows: dict[str, list[dict[str, str]]] = {}
    chain_results: list[dict[str, Any]] = []
    for source in sources:
        if source.source_run not in cached_rows:
            table_path = (
                project_root
                / "outputs"
                / source.source_run
                / "tables"
                / "chain_metrics.csv"
            )
            if not table_path.is_file():
                raise FileNotFoundError(
                    f"missing Stage 0 chain metrics for ESS audit: {table_path}"
                )
            with table_path.open("r", encoding="utf-8-sig", newline="") as handle:
                cached_rows[source.source_run] = list(csv.DictReader(handle))

        matches = [
            row
            for row in cached_rows[source.source_run]
            if row.get("beta_label") == "critical"
            and int(row["length"]) == source.length
            and int(row["chain"]) == source.chain
        ]
        if len(matches) != 1:
            raise ValueError(
                "ESS audit requires exactly one critical chain-metrics row for "
                f"{source.source_key}; found {len(matches)}"
            )
        ess_by_observable = {
            field: float(matches[0][field]) for field in _SLOW_ESS_FIELDS
        }
        if any(
            not np.isfinite(value) or value <= 0.0
            for value in ess_by_observable.values()
        ):
            raise ValueError(
                f"ESS audit found a non-positive or non-finite value for "
                f"{source.source_key}: {ess_by_observable}"
            )
        chain_results.append(
            {
                "source_key": source.source_key,
                "ess_by_observable": ess_by_observable,
                "conservative_slow_ess": min(ess_by_observable.values()),
            }
        )

    return {
        "definition": "sum across chains of the minimum ESS over slow observables",
        "slow_observables": list(_SLOW_ESS_FIELDS),
        "n_chains": len(chain_results),
        "total_conservative_slow_ess": float(
            sum(row["conservative_slow_ess"] for row in chain_results)
        ),
        "chains": chain_results,
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stage1_environment_report(
    device: torch.device,
    model: MaskedSpinTransformer,
) -> dict[str, Any]:
    """Collect non-sensitive environment and model information."""
    report: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "selected_device": str(device),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        report.update(
            {
                "cuda_device_name": properties.name,
                "cuda_total_memory_gb": properties.total_memory / 1024**3,
                "cuda_capability": list(torch.cuda.get_device_capability(device)),
                "cuda_bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    return report


def _next_training_width(
    widths: list[int],
    update: int,
    micro_step: int,
    accumulation_steps: int,
) -> int:
    index = ((update - 1) * accumulation_steps + micro_step) % len(widths)
    return widths[index]


def _conditioning_values(
    source: str,
    *,
    sampled_t: torch.Tensor,
    realized_mask_ratio: torch.Tensor,
) -> torch.Tensor:
    if source == "sampled_t":
        return sampled_t
    if source == "realized_mask_ratio":
        return realized_mask_ratio
    if source == "none":
        return torch.zeros_like(sampled_t)
    raise ValueError(
        "mask_conditioning must be 'sampled_t', "
        "'realized_mask_ratio', or 'none'"
    )


def _prepare_validation_batches(
    pool: ParentPool,
    *,
    widths: list[int],
    batch_sizes: dict[int, int],
    batches_per_width: int | None = None,
    parent_count_by_width: dict[int, int] | None = None,
    mask_ratios: list[float],
    seed: int,
    ensure_at_least_one: bool = True,
) -> list[dict[str, Any]]:
    """Freeze the clean-batch by noise-grid Cartesian product."""

    if batches_per_width is None and parent_count_by_width is None:
        raise ValueError(
            "either batches_per_width or parent_count_by_width must be provided"
        )
    if batches_per_width is not None and batches_per_width < 1:
        raise ValueError("batches_per_width must be positive")
    if parent_count_by_width is not None:
        missing_widths = sorted(set(widths).difference(parent_count_by_width))
        if missing_widths:
            raise ValueError(
                f"validation parent counts are missing widths {missing_widths}"
            )
        if any(parent_count_by_width[width] < 1 for width in widths):
            raise ValueError("validation parent counts must be positive")
    if not mask_ratios:
        raise ValueError("mask_ratios must contain at least one noise level")
    if any(value <= 0.0 or value > 1.0 for value in mask_ratios):
        raise ValueError("validation noise levels must lie in (0, 1]")
    batches: list[dict[str, Any]] = []
    for width in widths:
        batch_size = batch_sizes[width]
        parent_count = (
            int(parent_count_by_width[width])
            if parent_count_by_width is not None
            else int(batches_per_width) * batch_size
        )
        fixed = pool.fixed_evaluation_crops(
            crop_size=width,
            seed=seed + width,
            max_parents=parent_count,
        )
        if len(fixed) != parent_count:
            raise ValueError(
                f"requested {parent_count} validation parents for W={width}, "
                f"but only {len(fixed)} are available"
            )
        generators = []
        for grid_index, _ in enumerate(mask_ratios):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed + 10_000 * width + grid_index)
            generators.append(generator)
        for batch_index, start in enumerate(range(0, parent_count, batch_size)):
            stop = min(start + batch_size, parent_count)
            clean = torch.from_numpy(fixed.tokens[start:stop]).long()
            for grid_index, ratio in enumerate(mask_ratios):
                current_batch_size = len(clean)
                sampled_t = torch.full(
                    (current_batch_size,),
                    float(ratio),
                    dtype=torch.float32,
                )
                corrupted, mask = corrupt_tokens(
                    clean,
                    sampled_t,
                    ensure_at_least_one=ensure_at_least_one,
                    generator=generators[grid_index],
                )
                realized = mask.flatten(1).float().mean(dim=1)
                batches.append(
                    {
                        "width": width,
                        "clean": clean,
                        "corrupted": corrupted,
                        "mask": mask,
                        "sampled_t": sampled_t,
                        "realized_mask_ratio": realized,
                        "mask_ratio": realized,
                        "grid_index": grid_index,
                    }
                )
    return batches


@torch.no_grad()
def _masked_validation(
    model: MaskedSpinTransformer,
    batches: list[dict[str, Any]],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    objective: str = "masked_mean",
    mask_conditioning: str = "realized_mask_ratio",
) -> dict[str, float]:
    def finite_mean(values: list[float]) -> float:
        finite = [value for value in values if math.isfinite(value)]
        return float(np.mean(finite)) if finite else float("nan")

    model.eval()
    primary_losses: list[float] = []
    masked_mean_losses: list[float] = []
    fixed_n_losses: list[float] = []
    accuracies: list[float] = []
    by_width: dict[int, list[tuple[float, float, float]]] = {}
    by_width_t: dict[tuple[int, int], dict[str, float]] = {}
    for batch in batches:
        width = int(batch["width"])
        clean = batch["clean"].to(device=device, non_blocking=True)
        corrupted = batch["corrupted"].to(device=device, non_blocking=True)
        mask = batch["mask"].to(device=device, non_blocking=True)
        sampled_t = batch["sampled_t"].to(device=device, non_blocking=True)
        realized = batch["realized_mask_ratio"].to(
            device=device,
            non_blocking=True,
        )
        conditioning = _conditioning_values(
            mask_conditioning,
            sampled_t=sampled_t,
            realized_mask_ratio=realized,
        )
        with _autocast(device, amp_dtype):
            logits = model(corrupted, mask_ratio=conditioning)
            fixed_n_loss, fixed_n_accuracy = nelbo_loss_and_accuracy(
                logits,
                clean,
                mask,
                sampled_t,
            )
            ce_sum, correct_sum, masked_count = masked_site_sums(
                logits,
                clean,
                mask,
            )
        fixed_n_value = float(fixed_n_loss)
        if bool(mask.any()):
            masked_mean_loss, masked_mean_accuracy = (
                masked_loss_and_accuracy(
                    logits,
                    clean,
                    mask,
                )
            )
            masked_mean_value = float(masked_mean_loss)
            masked_mean_accuracy_value = float(masked_mean_accuracy)
        else:
            masked_mean_value = float("nan")
            masked_mean_accuracy_value = float("nan")
        if objective == "nelbo":
            primary_value = fixed_n_value
            accuracy_value = float(fixed_n_accuracy)
        elif objective == "masked_mean":
            primary_value = masked_mean_value
            accuracy_value = masked_mean_accuracy_value
        else:
            raise ValueError("objective must be 'masked_mean' or 'nelbo'")
        primary_losses.append(primary_value)
        masked_mean_losses.append(masked_mean_value)
        fixed_n_losses.append(fixed_n_value)
        accuracies.append(accuracy_value)
        by_width.setdefault(width, []).append(
            (primary_value, fixed_n_value, accuracy_value)
        )
        key = (width, int(batch["grid_index"]))
        accumulator = by_width_t.setdefault(
            key,
            {
                "sampled_t": float(sampled_t[0]),
                "ce_sum": 0.0,
                "correct_sum": 0.0,
                "masked_count": 0.0,
                "fixed_n_sum": 0.0,
                "batch_count": 0.0,
            },
        )
        accumulator["ce_sum"] += float(ce_sum)
        accumulator["correct_sum"] += float(correct_sum)
        accumulator["masked_count"] += float(masked_count)
        accumulator["fixed_n_sum"] += fixed_n_value
        accumulator["batch_count"] += 1.0

    per_grid_masked_ce: list[float] = []
    per_grid_accuracy: list[float] = []
    result: dict[str, float] = {
        "val_masked_mean_ce": finite_mean(masked_mean_losses),
        "val_fixed_n_nelbo": float(np.mean(fixed_n_losses)),
        "val_accuracy": finite_mean(accuracies),
    }
    for (width, grid_index), values in sorted(by_width_t.items()):
        masked_count = values["masked_count"]
        if masked_count > 0.0:
            masked_ce = values["ce_sum"] / masked_count
            accuracy = values["correct_sum"] / masked_count
        else:
            masked_ce = float("nan")
            accuracy = float("nan")
        fixed_n = values["fixed_n_sum"] / values["batch_count"]
        per_grid_masked_ce.append(masked_ce)
        per_grid_accuracy.append(accuracy)
        suffix = f"W{width}_t{grid_index}"
        result[f"val_masked_ce_{suffix}"] = masked_ce
        result[f"val_accuracy_{suffix}"] = accuracy
        result[f"val_fixed_n_nelbo_{suffix}"] = fixed_n
        result[f"val_sampled_t_{suffix}"] = values["sampled_t"]
    result["val_upstream_grid_nelbo"] = finite_mean(per_grid_masked_ce)
    result["val_nelbo"] = result["val_fixed_n_nelbo"]
    result["val_grid_accuracy"] = finite_mean(per_grid_accuracy)
    result["val_loss"] = (
        result["val_nelbo"]
        if objective == "nelbo"
        else finite_mean(primary_losses)
    )
    for width, values in by_width.items():
        result[f"val_loss_W{width}"] = finite_mean(
            [value[0] for value in values]
        )
        result[f"val_fixed_n_nelbo_W{width}"] = float(
            np.mean([value[1] for value in values])
        )
        result[f"val_accuracy_W{width}"] = finite_mean(
            [value[2] for value in values]
        )
    model.train()
    return result


def _train(
    model: MaskedSpinTransformer,
    train_pool: ParentPool,
    val_pool: ParentPool,
    config: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    output_dir: Path,
    seed: int,
    stage_label: str = "Stage 1",
    rope_scale_schedule: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    training = config["training"]
    data = config["data"]
    loss_objective = str(training.get("loss_objective", "masked_mean"))
    if loss_objective not in {"masked_mean", "nelbo"}:
        raise ValueError("loss_objective must be 'masked_mean' or 'nelbo'")
    mask_conditioning = str(
        training.get("mask_conditioning", "realized_mask_ratio")
    )
    if mask_conditioning not in {
        "sampled_t",
        "realized_mask_ratio",
        "none",
    }:
        raise ValueError(
            "mask_conditioning must be 'sampled_t', "
            "'realized_mask_ratio', or 'none'"
        )
    ensure_at_least_one = bool(training.get("ensure_at_least_one", True))
    force_all_probability = float(training["force_all_mask_probability"])
    noise_min = float(training["mask_ratio_min"])
    noise_max = float(training["mask_ratio_max"])
    if not 0.0 <= noise_min <= noise_max <= 1.0:
        raise ValueError("training mask-ratio bounds must lie in [0, 1]")
    if loss_objective == "nelbo":
        if noise_min <= 0.0:
            raise ValueError("NELBO training requires mask_ratio_min > 0")
        if force_all_probability != 0.0:
            raise ValueError(
                "NELBO training requires force_all_mask_probability == 0"
            )
        if ensure_at_least_one:
            raise ValueError(
                "NELBO training requires ensure_at_least_one == false"
            )
    widths = [int(value) for value in data["train_widths"]]
    batch_sizes = {
        int(key): int(value)
        for key, value in data["batch_size_by_width"].items()
    }
    for width in widths:
        if width not in batch_sizes:
            raise ValueError(f"missing batch size for training width {width}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        betas=tuple(float(value) for value in training["betas"]),
        weight_decay=float(training["weight_decay"]),
    )
    max_updates = int(training["max_updates"])
    accumulation_steps = int(training["gradient_accumulation_steps"])
    if max_updates < 1 or accumulation_steps < 1:
        raise ValueError("max_updates and gradient_accumulation_steps must be positive")

    if rope_scale_schedule is not None and rope_scale_schedule.shape != (max_updates, accumulation_steps):
        raise ValueError("RoPE schedule must provide one scale for each training microbatch")

    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 1000)
    mask_rng = np.random.default_rng(seed + 2000)
    validation_batches = _prepare_validation_batches(
        val_pool,
        widths=widths,
        batch_sizes=batch_sizes,
        batches_per_width=(
            int(training["validation_batches_per_width"])
            if training.get("validation_batches_per_width") is not None
            else None
        ),
        parent_count_by_width=(
            {
                int(key): int(value)
                for key, value in training[
                    "validation_parent_count_by_width"
                ].items()
            }
            if training.get("validation_parent_count_by_width") is not None
            else None
        ),
        mask_ratios=[
            float(value)
            for value in (
                training.get("validation_t_grid")
                or training["validation_mask_ratios"]
            )
        ],
        seed=seed + 3000,
        ensure_at_least_one=ensure_at_least_one,
    )
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    best_val_loss = float("inf")
    best_update = 0

    progress = tqdm(
        range(1, max_updates + 1),
        desc=f"{stage_label} training",
        unit="update",
        dynamic_ncols=True,
        mininterval=0.5,
        smoothing=0.1,
        disable=(
            not bool(training.get("progress_bar", True))
            or not sys.stderr.isatty()
        ),
    )
    model.train()
    for update in progress:
        lr = _learning_rate(
            update,
            peak=float(training["learning_rate"]),
            minimum=float(training["min_learning_rate"]),
            warmup_updates=int(training["warmup_updates"]),
            total_updates=max_updates,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        update_losses: list[float] = []
        update_accuracies: list[float] = []
        update_sampled_t: list[float] = []
        update_realized_mask_ratio: list[float] = []
        update_widths: list[int] = []
        update_rope_scales: list[float] = []
        for micro_step in range(accumulation_steps):
            width = _next_training_width(
                widths,
                update,
                micro_step,
                accumulation_steps,
            )
            update_widths.append(width)
            batch = train_pool.sample_batch(
                batch_size=batch_sizes[width],
                crop_size=width,
            )
            clean = torch.from_numpy(batch.tokens).to(
                device=device,
                dtype=torch.long,
                non_blocking=True,
            )
            requested_ratios = mask_rng.uniform(
                noise_min,
                noise_max,
                size=len(clean),
            ).astype(np.float32)
            sampled_t = torch.from_numpy(requested_ratios).to(device)
            corrupted, mask = corrupt_tokens(
                clean,
                sampled_t,
                force_all_mask_probability=force_all_probability,
                ensure_at_least_one=ensure_at_least_one,
                generator=generator,
            )
            realized_mask_ratio = mask.flatten(1).float().mean(dim=1)
            conditioning = _conditioning_values(
                mask_conditioning,
                sampled_t=sampled_t,
                realized_mask_ratio=realized_mask_ratio,
            )
            with _autocast(device, amp_dtype):
                if rope_scale_schedule is None:
                    logits = model(corrupted, mask_ratio=conditioning)
                else:
                    scale = float(rope_scale_schedule[update - 1, micro_step])
                    logits = model(corrupted, mask_ratio=conditioning, rope_scale=scale)
                    update_rope_scales.append(scale)
                loss, accuracy = objective_loss_and_accuracy(
                    logits,
                    clean,
                    mask,
                    objective=loss_objective,
                    sampled_t=sampled_t,
                )
                scaled_loss = loss / accumulation_steps
            scaler.scale(scaled_loss).backward()
            update_losses.append(float(loss.detach()))
            update_accuracies.append(float(accuracy.detach()))
            update_sampled_t.append(float(sampled_t.mean()))
            update_realized_mask_ratio.append(
                float(realized_mask_ratio.mean())
            )

        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(training["grad_clip"]),
        )
        scaler.step(optimizer)
        scaler.update()

        row: dict[str, Any] = {
            "update": update,
            "elapsed_seconds": time.perf_counter() - started,
            "learning_rate": lr,
            "train_loss": float(np.mean(update_losses)),
            "train_accuracy": float(np.mean(update_accuracies)),
            "sampled_t_mean": float(np.mean(update_sampled_t)),
            "realized_mask_ratio_mean": float(
                np.mean(update_realized_mask_ratio)
            ),
            "gradient_norm": float(gradient_norm),
            "microbatch_widths": ",".join(str(value) for value in update_widths),
        }
        if update_rope_scales:
            row["microbatch_rope_scales"] = ",".join(f"{value:g}" for value in update_rope_scales)
        should_validate = (
            update == 1
            or update % int(training["validation_interval"]) == 0
            or update == max_updates
        )
        if should_validate:
            validation = _masked_validation(
                model,
                validation_batches,
                device=device,
                amp_dtype=amp_dtype,
                objective=loss_objective,
                mask_conditioning=mask_conditioning,
            )
            row.update(validation)
            if validation["val_loss"] < best_val_loss:
                best_val_loss = validation["val_loss"]
                best_update = update
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": asdict(model.config),
                        "update": update,
                        "val_loss": best_val_loss,
                        "loss_objective": loss_objective,
                        "mask_conditioning": mask_conditioning,
                    },
                    output_dir / "checkpoint_best.pt",
                )
        history.append(row)
        postfix = {
            "loss": f"{row['train_loss']:.4f}",
            "acc": f"{row['train_accuracy']:.3f}",
            "lr": f"{lr:.2e}",
        }
        if "val_loss" in row:
            postfix["val"] = f"{row['val_loss']:.4f}"
        progress.set_postfix(postfix, refresh=False)
        if update == 1 or update % int(training["log_interval"]) == 0:
            message = (
                f"update {update:4d}/{max_updates} "
                f"loss={row['train_loss']:.4f} "
                f"acc={row['train_accuracy']:.3f} "
                f"lr={lr:.2e} "
                f"W={row['microbatch_widths']}"
            )
            if update_rope_scales:
                message += f" rope_scale={row['microbatch_rope_scales']}"
            if "val_loss" in row:
                message += (
                    f" val={row['val_loss']:.4f}"
                    f"/{row['val_accuracy']:.3f}"
                )
            if progress.disable:
                print(message, flush=True)
            else:
                progress.write(message)

    final_checkpoint = {
        "model_state": model.state_dict(),
        "model_config": asdict(model.config),
        "optimizer_state": optimizer.state_dict(),
        "update": max_updates,
        "config": config,
        "best_val_loss": best_val_loss,
        "best_update": best_update,
        "loss_objective": loss_objective,
        "mask_conditioning": mask_conditioning,
    }
    torch.save(final_checkpoint, output_dir / "checkpoint_final.pt")
    validation_parent_count_config = training.get(
        "validation_parent_count_by_width"
    )
    legacy_validation_batches = training.get("validation_batches_per_width")
    summary = {
        "updates": max_updates,
        "gradient_accumulation_steps": accumulation_steps,
        "best_val_loss": best_val_loss,
        "best_update": best_update,
        "elapsed_seconds": time.perf_counter() - started,
        "loss_objective": loss_objective,
        "mask_conditioning": mask_conditioning,
        "train_parent_count": train_pool.selected_parent_count,
        "train_parent_subset_seed": train_pool.parent_subset_seed,
        "validation_parent_pool_count": val_pool.selected_parent_count,
        "validation_parent_count_by_width": {
            str(width): (
                int(validation_parent_count_config[str(width)])
                if validation_parent_count_config is not None
                else int(legacy_validation_batches) * batch_sizes[width]
            )
            for width in widths
        },
    }
    if history:
        summary.update(
            {
                key: value
                for key, value in history[-1].items()
                if key.startswith("val_")
            }
        )
    if device.type == "cuda":
        summary["peak_cuda_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 1024**2
        )
    return history, summary


def _generate_samples(
    model: MaskedSpinTransformer,
    *,
    width: int,
    count: int,
    batch_size: int,
    method: str,
    steps: int,
    temperature: float,
    confidence_noise_scale: float,
    time_schedule: str,
    time_grid: list[float] | None,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> np.ndarray:
    generated: list[np.ndarray] = []
    for start in range(0, count, batch_size):
        current = min(batch_size, count - start)
        with _autocast(device, amp_dtype):
            if method == "maskgit":
                tokens = maskgit_sample(
                    model,
                    (current, width, width),
                    steps=steps,
                    temperature=temperature,
                    confidence_noise_scale=confidence_noise_scale,
                    seed=seed + start,
                    device=device,
                )
            elif method == "absorbing_diffusion":
                tokens = absorbing_diffusion_sample(
                    model,
                    (current, width, width),
                    steps=steps,
                    temperature=temperature,
                    schedule=time_schedule,
                    time_grid=time_grid,
                    seed=seed + start,
                    device=device,
                )
            else:
                raise ValueError(
                    "sampling method must be 'maskgit' or "
                    "'absorbing_diffusion'"
                )
        generated.append(tokens.cpu().numpy().astype(np.uint8, copy=False))
    return tokens_to_spins(np.concatenate(generated, axis=0))


def _sampling_repeat_plan(
    *,
    total_count: int,
    repeat_count: int,
    base_seed: int,
    seed_stride: int,
) -> list[dict[str, int]]:
    """Partition a fixed total sample budget across independent sampler seeds."""

    if total_count < 1:
        raise ValueError("total_count must be positive")
    if repeat_count < 1:
        raise ValueError("sampling.seed_repeats must be positive")
    if seed_stride < 1:
        raise ValueError("sampling.seed_stride must be positive")
    if total_count % repeat_count != 0:
        raise ValueError(
            "n_generated_by_width must be divisible by sampling.seed_repeats"
        )
    count = total_count // repeat_count
    return [
        {
            "repeat_index": repeat,
            "seed": base_seed + repeat * seed_stride,
            "start": repeat * count,
            "stop": (repeat + 1) * count,
            "count": count,
        }
        for repeat in range(repeat_count)
    ]


def _sampling_repeat_summary(
    repeats: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize between-seed variation without treating samples as replicates."""

    if not repeats:
        raise ValueError("at least one sampling repeat is required")
    metrics = (
        "energy_wasserstein",
        "magnetization_wasserstein",
        "abs_magnetization_wasserstein",
        "binder_u4_absolute_error",
        "g_relative_l2",
        "g_connected_relative_l2",
        "g_axis_relative_l2",
        "g_diagonal_relative_l2",
    )
    summary: dict[str, Any] = {
        "n_seed_repeats": len(repeats),
        "metrics": {},
    }
    for metric in metrics:
        values = np.asarray(
            [repeat["comparison"][metric] for repeat in repeats],
            dtype=np.float64,
        )
        summary["metrics"][metric] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return summary


def _plot_size_comparison(
    model_samples: np.ndarray,
    reference_samples: np.ndarray,
    path: Path,
) -> None:
    model = ensemble_observables(model_samples)
    reference = ensemble_observables(reference_samples)
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    energy_bins = np.histogram_bin_edges(
        np.concatenate((reference["energy"], model["energy"])),
        bins=20,
    )
    axes[0].hist(
        reference["energy"],
        bins=energy_bins,
        density=True,
        alpha=0.55,
        label="MC reference",
    )
    axes[0].hist(
        model["energy"],
        bins=energy_bins,
        density=True,
        alpha=0.55,
        label="model",
    )
    axes[0].set_xlabel("open-boundary energy")
    axes[0].set_ylabel("density")
    axes[0].legend(frameon=False)

    magnetization_bins = np.histogram_bin_edges(
        np.concatenate(
            (
                reference["abs_magnetization"],
                model["abs_magnetization"],
            )
        ),
        bins=20,
    )
    axes[1].hist(
        reference["abs_magnetization"],
        bins=magnetization_bins,
        density=True,
        alpha=0.55,
        label="MC reference",
    )
    axes[1].hist(
        model["abs_magnetization"],
        bins=magnetization_bins,
        density=True,
        alpha=0.55,
        label="model",
    )
    axes[1].set_xlabel("absolute magnetization")
    axes[1].set_ylabel("density")

    reference_correlation = reference["correlation"]
    model_correlation = model["correlation"]
    axes[2].plot(
        reference_correlation["r"][1:],
        reference_correlation["correlation_raw"][1:],
        marker="o",
        markersize=3,
        label="MC reference",
    )
    axes[2].plot(
        model_correlation["r"][1:],
        model_correlation["correlation_raw"][1:],
        marker="s",
        markersize=3,
        label="model",
    )
    axes[2].set_xlabel("distance r")
    axes[2].set_ylabel("G(r)")
    axes[2].set_xscale("log")
    axes[2].set_yscale("symlog", linthresh=1e-3)
    axes[2].legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _save_figure_pair(figure: plt.Figure, path_stem: Path) -> None:
    """Save one reproducible figure as a 300 DPI PNG and vector PDF."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path_stem.with_suffix(".png"),
        dpi=300,
        bbox_inches="tight",
    )
    figure.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")


def _plot_training_loss(
    history: list[dict[str, Any]],
    path_stem: Path,
    *,
    objective: str,
    smoothing_window: int = 25,
    stage_label: str = "Stage 1",
) -> None:
    """Plot raw/smoothed training loss and fixed-validation loss."""
    if not history:
        raise ValueError("training history must not be empty")
    updates = np.asarray([row["update"] for row in history], dtype=np.int64)
    train_loss = np.asarray(
        [row["train_loss"] for row in history],
        dtype=np.float64,
    )
    finite = np.isfinite(train_loss)
    if np.count_nonzero(finite) < 1:
        raise ValueError("training history contains no finite train_loss")

    window = min(max(int(smoothing_window), 1), len(train_loss))
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(train_loss, kernel, mode="valid")
    smooth_updates = updates[window - 1 :]
    val_updates = np.asarray(
        [row["update"] for row in history if "val_loss" in row],
        dtype=np.int64,
    )
    val_loss = np.asarray(
        [row["val_loss"] for row in history if "val_loss" in row],
        dtype=np.float64,
    )

    objective_labels = {
        "masked_mean": "masked-site mean cross-entropy",
        "nelbo": "fixed-N, 1/t-weighted NELBO",
    }
    objective_label = objective_labels.get(objective, objective)
    figure, axis = plt.subplots(figsize=(6.75, 3.4))
    axis.plot(
        updates[finite],
        train_loss[finite],
        color="#56B4E9",
        linewidth=0.7,
        alpha=0.28,
        label="training loss (per update)",
    )
    axis.plot(
        smooth_updates,
        smoothed,
        color="#0072B2",
        linewidth=2.0,
        label=f"training loss ({window}-update mean)",
    )
    finite_val = np.isfinite(val_loss)
    if np.any(finite_val):
        axis.plot(
            val_updates[finite_val],
            val_loss[finite_val],
            color="#D55E00",
            marker="o",
            markersize=4.5,
            linewidth=1.6,
            label="fixed validation loss",
            zorder=3,
        )
        best_index = int(np.nanargmin(val_loss))
        axis.scatter(
            [val_updates[best_index]],
            [val_loss[best_index]],
            color="#D55E00",
            edgecolor="white",
            linewidth=0.7,
            marker="*",
            s=90,
            zorder=4,
            label="best validation checkpoint",
        )
    axis.set_xlabel("optimizer update")
    axis.set_ylabel("loss")
    axis.set_title(f"{stage_label} training trajectory: {objective_label}")
    axis.grid(alpha=0.15, linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    _save_figure_pair(figure, path_stem)
    plt.close(figure)


def _plot_configuration_examples(
    model_samples: np.ndarray,
    reference_samples: np.ndarray,
    path_stem: Path,
    *,
    n_examples: int = 4,
    seed: int = 0,
) -> None:
    """Compare unpaired complete Wolff crops and unconditional generations."""
    model = np.asarray(model_samples)
    reference = np.asarray(reference_samples)
    if (
        model.ndim != 3
        or reference.ndim != 3
        or model.shape[1:] != reference.shape[1:]
    ):
        raise ValueError(
            "model and reference samples must have matching (n, W, W) shapes"
        )
    count = min(int(n_examples), len(model), len(reference))
    if count < 1:
        raise ValueError("at least one model and reference sample is required")
    rng = np.random.default_rng(seed)
    model_indices = rng.choice(len(model), size=count, replace=False)
    reference_indices = rng.choice(len(reference), size=count, replace=False)

    palette = ListedColormap(["#264653", "#F4A261"])
    figure, axes = plt.subplots(
        2,
        count,
        figsize=(1.75 * count, 4.0),
        squeeze=False,
    )
    rows = (
        (reference, reference_indices, "Wolff MC reference"),
        (model, model_indices, "model generation"),
    )
    for row_index, (samples, indices, row_label) in enumerate(rows):
        for column, sample_index in enumerate(indices):
            sample = samples[int(sample_index)]
            axis = axes[row_index, column]
            axis.imshow(
                sample,
                cmap=palette,
                vmin=-1,
                vmax=1,
                interpolation="nearest",
                rasterized=True,
            )
            axis.set_title(
                f"sample {column + 1}: m={np.mean(sample):+.3f}",
                fontsize=8,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row_index, 0].set_ylabel(
            row_label,
            fontsize=9,
            fontweight="bold",
            labelpad=9,
        )
    width = int(model.shape[-1])
    figure.suptitle(
        f"Complete W={width} configurations: unpaired ensemble draws\n"
        "Model samples are unconditional generations, not reconstructions",
        fontsize=10,
        fontweight="bold",
    )
    figure.legend(
        handles=(
            Patch(facecolor="#264653", label="spin -1"),
            Patch(facecolor="#F4A261", label="spin +1"),
        ),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    figure.subplots_adjust(top=0.80, bottom=0.12, wspace=0.05, hspace=0.18)
    _save_figure_pair(figure, path_stem)
    plt.close(figure)


def _plot_parent_crop_mask(
    parent: np.ndarray,
    mask: np.ndarray,
    path_stem: Path,
    *,
    top: int,
    left: int,
    sampled_t: float,
) -> None:
    """Show a full Wolff parent, one training crop, and its masked input."""
    field = np.asarray(parent)
    selected = np.asarray(mask, dtype=np.bool_)
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("parent must be one square 2D configuration")
    if not np.all((field == -1) | (field == 1)):
        raise ValueError("parent must contain only -1 and +1 spins")
    if selected.ndim != 2 or selected.shape[0] != selected.shape[1]:
        raise ValueError("mask must be one square 2D array")
    width = int(selected.shape[0])
    length = int(field.shape[0])
    if top < 0 or left < 0 or top + width > length or left + width > length:
        raise ValueError("crop coordinates do not fit inside the parent field")

    crop = field[top : top + width, left : left + width]
    corrupted_display = crop.astype(np.int8, copy=True)
    corrupted_display[selected] = 0
    realized = float(np.mean(selected))

    spin_palette = ListedColormap(["#264653", "#F4A261"])
    input_palette = ListedColormap(["#264653", "#CC79A7", "#F4A261"])
    input_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], input_palette.N)
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(10.5, 3.8),
        gridspec_kw={"width_ratios": (1.35, 1.0, 1.0)},
    )

    full_axis, clean_axis, masked_axis = axes
    full_axis.imshow(
        field,
        cmap=spin_palette,
        vmin=-1,
        vmax=1,
        interpolation="nearest",
        rasterized=True,
    )
    full_mask = np.zeros((length, length), dtype=np.bool_)
    full_mask[top : top + width, left : left + width] = selected
    mask_overlay = np.ma.masked_where(~full_mask, full_mask.astype(np.float32))
    full_axis.imshow(
        mask_overlay,
        cmap=ListedColormap(["#CC79A7"]),
        vmin=0,
        vmax=1,
        alpha=0.90,
        interpolation="nearest",
        rasterized=True,
    )
    full_axis.add_patch(
        Rectangle(
            (left - 0.5, top - 0.5),
            width,
            width,
            facecolor="none",
            edgecolor="#D55E00",
            linewidth=2.0,
        )
    )
    full_axis.set_title(f"Full Wolff parent field\nL={length}, train split")
    full_axis.set_xlabel("lattice x")
    full_axis.set_ylabel("lattice y")

    clean_axis.imshow(
        crop,
        cmap=spin_palette,
        vmin=-1,
        vmax=1,
        interpolation="nearest",
        rasterized=True,
    )
    clean_axis.set_title(f"Clean training target\nW={width}")
    clean_axis.set_xticks([])
    clean_axis.set_yticks([])

    masked_axis.imshow(
        corrupted_display,
        cmap=input_palette,
        norm=input_norm,
        interpolation="nearest",
        rasterized=True,
    )
    masked_axis.set_title(
        "Corrupted model input\n"
        f"sampled t={sampled_t:.2f}, realized={realized:.3f}"
    )
    masked_axis.set_xticks([])
    masked_axis.set_yticks([])
    for axis in (clean_axis, masked_axis):
        for spine in axis.spines.values():
            spine.set_visible(False)

    figure.suptitle(
        "Stage 1 data path: full Wolff field -> crop -> masked input",
        fontsize=12,
        fontweight="bold",
    )
    figure.legend(
        handles=(
            Patch(facecolor="#264653", label="spin -1"),
            Patch(facecolor="#F4A261", label="spin +1"),
            Patch(facecolor="#CC79A7", label="MASK / prediction site"),
            Patch(
                facecolor="none",
                edgecolor="#D55E00",
                linewidth=1.5,
                label="training crop boundary",
            ),
        ),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    figure.subplots_adjust(top=0.78, bottom=0.18, wspace=0.24)
    _save_figure_pair(figure, path_stem)
    plt.close(figure)


def _create_parent_crop_mask_visualization(
    train_pool: ParentPool,
    config: dict[str, Any],
    output_dir: Path,
    *,
    seed: int,
) -> dict[str, Any]:
    """Create one fixed training-corruption example without changing train RNG."""
    train_sources = list(train_pool.sources)
    if not train_sources:
        raise ValueError("at least one training source is required")
    width = max(int(value) for value in config["data"]["train_widths"])
    crop_seed = seed + 50_000
    mask_seed = seed + 51_000
    crop_batch = train_pool.fixed_evaluation_crops(
        crop_size=width,
        seed=crop_seed,
        max_parents=1,
        augment_d4=False,
        global_spin_flip=False,
    )
    source_key = crop_batch.source_keys[0]
    source = next(
        candidate
        for candidate in train_sources
        if candidate.source_key == source_key
    )
    parent_index = int(crop_batch.parent_indices[0])
    top = int(crop_batch.top[0])
    left = int(crop_batch.left[0])
    with np.load(source.path, allow_pickle=False) as npz:
        parent = np.asarray(npz["spins"][parent_index], dtype=np.int8)

    sampled_t_value = float(
        config.get("visualization", {}).get("parent_mask_ratio", 0.5)
    )
    if not 0.0 <= sampled_t_value <= 1.0:
        raise ValueError("visualization parent_mask_ratio must lie in [0, 1]")
    clean = torch.from_numpy(crop_batch.tokens).to(dtype=torch.long)
    sampled_t = torch.full((1,), sampled_t_value, dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(mask_seed)
    _, mask = corrupt_tokens(
        clean,
        sampled_t,
        force_all_mask_probability=float(
            config["training"]["force_all_mask_probability"]
        ),
        ensure_at_least_one=bool(
            config["training"].get("ensure_at_least_one", True)
        ),
        generator=generator,
    )
    mask_array = mask[0].cpu().numpy().astype(np.bool_, copy=False)
    safe_source_run = "".join(
        character
        if character.isalnum() or character in {"-", "_"}
        else "-"
        for character in source.source_run
    ).strip("-_")
    path_stem = output_dir / "figures" / (
        f"stage1_parent_crop_mask_L{source.length}_W{width}_train_"
        f"{safe_source_run or 'source'}_chain{source.chain}_seed{source.seed}_"
        f"parent{parent_index}_top{top}_left{left}_fixed_noaug"
    )
    _plot_parent_crop_mask(
        parent,
        mask_array,
        path_stem,
        top=top,
        left=left,
        sampled_t=sampled_t_value,
    )
    provenance = {
        "figure_png": str(path_stem.with_suffix(".png")),
        "figure_pdf": str(path_stem.with_suffix(".pdf")),
        "source_key": source.source_key,
        "source_path": str(source.path),
        "parent_index": parent_index,
        "parent_length": int(source.length),
        "crop_width": width,
        "top": top,
        "left": left,
        "sampled_t": sampled_t_value,
        "realized_mask_ratio": float(np.mean(mask_array)),
        "crop_seed": crop_seed,
        "mask_seed": mask_seed,
        "d4_index": 0,
        "global_spin_flip": False,
        "note": (
            "Fixed representative example; historical training microbatch "
            "provenance was not recorded."
        ),
    }
    _write_json(path_stem.with_suffix(".json"), provenance)
    return provenance


def _plot_correlation_diagnostic(
    model_samples: np.ndarray,
    reference_samples: np.ndarray,
    path_stem: Path,
    *,
    model_label: str,
) -> None:
    """Plot raw and connected open-axis correlations in publication style."""
    model = ensemble_observables(model_samples)["directional_correlation"]
    reference = ensemble_observables(reference_samples)[
        "directional_correlation"
    ]
    r = np.asarray(reference["r"], dtype=np.float64)[1:]
    if not np.array_equal(r, np.asarray(model["r"], dtype=np.float64)[1:]):
        raise ValueError("model and reference directional distances must match")
    raw_reference = np.asarray(
        reference["correlation_axis"], dtype=np.float64
    )[1:]
    raw_model = np.asarray(model["correlation_axis"], dtype=np.float64)[1:]
    connected_reference = np.asarray(
        reference["correlation_axis_connected"], dtype=np.float64
    )[1:]
    connected_model = np.asarray(
        model["correlation_axis_connected"], dtype=np.float64
    )[1:]

    width = int(np.asarray(model_samples).shape[-1])
    fit = (r >= 2.0) & (r <= width / 4.0) & (raw_reference > 0.0)
    if np.count_nonzero(fit) < 2:
        positive_indices = np.flatnonzero((r >= 1.0) & (raw_reference > 0.0))
        if positive_indices.size < 2:
            raise ValueError(
                "not enough positive reference points for r^-1/4 guide"
            )
        fit = np.zeros_like(r, dtype=np.bool_)
        fit[positive_indices[: min(4, positive_indices.size)]] = True
    log_amplitude = float(
        np.mean(np.log(raw_reference[fit]) + 0.25 * np.log(r[fit]))
    )
    guide = np.exp(log_amplitude) * r ** (-0.25)

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    panels = (
        (raw_reference, raw_model, "Raw axis correlation $G(r)$"),
        (
            connected_reference,
            connected_model,
            "Connected axis correlation $G_c(r)$",
        ),
    )
    for axis, (reference_curve, model_curve, title) in zip(
        axes, panels, strict=True
    ):
        axis.plot(
            r,
            np.where(reference_curve > 0.0, reference_curve, np.nan),
            color="#222222",
            linewidth=2.4,
            label="Wolff MC reference",
            zorder=3,
        )
        axis.plot(
            r,
            np.where(model_curve > 0.0, model_curve, np.nan),
            color="#D55E00",
            linewidth=2.4,
            linestyle="--",
            label=model_label,
            zorder=3,
        )
        axis.plot(
            r,
            guide,
            color="#7A7A7A",
            linewidth=1.7,
            linestyle=":",
            label=r"$r^{-1/4}$ guide",
            zorder=4,
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("distance r")
        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.grid(True, which="both", alpha=0.18, linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("correlation")
    positive_connected = np.concatenate(
        (
            connected_reference[connected_reference > 0.0],
            connected_model[connected_model > 0.0],
            guide,
        )
    )
    lower_connected = max(
        10.0 ** math.floor(math.log10(float(np.min(positive_connected)))),
        1e-6,
    )
    axes[1].set_ylim(lower_connected, 1.05)
    nonpositive = np.flatnonzero(connected_model <= 0.0)
    if nonpositive.size:
        crossing_r = int(r[int(nonpositive[0])])
        axes[1].text(
            0.98,
            0.04,
            f"model $G_c(r) \\leq 0$ from r={crossing_r}",
            transform=axes[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#D55E00",
        )
    figure.suptitle(
        f"Stage 1 ensemble correlation diagnostic at W={width}",
        fontsize=13,
        fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    figure.subplots_adjust(top=0.78, bottom=0.22, wspace=0.24)
    _save_figure_pair(figure, path_stem)
    plt.close(figure)


def _gate_checks(
    comparison: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, bool]:
    mapping = {
        "energy_wasserstein": "max_energy_wasserstein",
        "magnetization_wasserstein": "max_magnetization_wasserstein",
        "abs_magnetization_wasserstein": "max_abs_magnetization_wasserstein",
        "binder_u4_absolute_error": "max_binder_absolute_error",
        "g_relative_l2": "max_g_relative_l2",
        "g_connected_relative_l2": "max_g_connected_relative_l2",
        "g_axis_relative_l2": "max_g_axis_relative_l2",
        "g_diagonal_relative_l2": "max_g_diagonal_relative_l2",
    }
    return {
        metric: float(comparison[metric]) <= float(thresholds[threshold])
        for metric, threshold in mapping.items()
    }


@torch.no_grad()
def _probe_forward_size(
    model: MaskedSpinTransformer,
    width: int,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        tokens = torch.full(
            (1, width, width),
            model.config.mask_token,
            device=device,
            dtype=torch.long,
        )
        with _autocast(device, amp_dtype):
            logits = model(tokens, mask_ratio=1.0)
        checksum = float(logits.float().mean())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result: dict[str, Any] = {
            "width": width,
            "status": "pass",
            "elapsed_seconds": time.perf_counter() - started,
            "logit_mean": checksum,
        }
        if device.type == "cuda":
            result["peak_cuda_memory_mb"] = (
                torch.cuda.max_memory_allocated(device) / 1024**2
            )
        return result
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            return {
                "width": width,
                "status": "oom",
                "elapsed_seconds": time.perf_counter() - started,
                "error": str(exc),
            }
        raise


def _evaluate_generation(
    model: MaskedSpinTransformer,
    sources: dict[str, list[ParentSource]],
    config: dict[str, Any],
    *,
    output_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    seed: int,
) -> dict[str, Any]:
    sampling = config["sampling"]
    evaluation = config["evaluation"]
    sampler_method = str(sampling.get("method", "maskgit"))
    mask_conditioning = str(
        config.get("training", {}).get(
            "mask_conditioning",
            "realized_mask_ratio",
        )
    )
    if (
        sampler_method == "absorbing_diffusion"
        and mask_conditioning != "sampled_t"
    ):
        raise ValueError(
            "absorbing_diffusion sampling requires a model conditioned on "
            "sampled_t, because each reverse kernel is evaluated at the "
            "scheduled diffusion time t"
        )
    trained_widths = [int(value) for value in config["data"]["train_widths"]]
    objective_label = {
        "masked_mean": "masked mean",
        "nelbo": "NELBO",
    }.get(
        str(config.get("training", {}).get("loss_objective", "masked_mean")),
        str(config.get("training", {}).get("loss_objective", "masked_mean")),
    )
    sampler_label = {
        "maskgit": "MaskGIT",
        "absorbing_diffusion": "absorbing diffusion",
    }.get(sampler_method, sampler_method)
    generated_counts = {
        int(key): int(value)
        for key, value in sampling["n_generated_by_width"].items()
    }
    seed_repeats = int(sampling.get("seed_repeats", 1))
    seed_stride = int(sampling.get("seed_stride", 1_000_003))
    generation_batches = {
        int(key): int(value)
        for key, value in sampling["batch_size_by_width"].items()
    }
    tile_sizes = {
        int(key): int(value)
        for key, value in evaluation["patch_tile_by_width"].items()
    }
    if len(sources["test"]) < 4:
        raise ValueError("Stage 1 evaluation requires four independent test chains")
    target_pool = ParentPool(sources["test"][:2], seed=seed + 3000)
    control_pool = ParentPool(sources["test"][2:], seed=seed + 4000)
    size_results: dict[str, Any] = {}
    sampling_seed_metric_rows: list[dict[str, Any]] = []
    all_trained_gates_pass = True

    model.eval()
    for width in trained_widths:
        repeat_plan = _sampling_repeat_plan(
            total_count=generated_counts[width],
            repeat_count=seed_repeats,
            base_seed=seed + 10_000 + width,
            seed_stride=seed_stride,
        )
        generated_parts: list[np.ndarray] = []
        for repeat in repeat_plan:
            print(
                f"W={width}: sampler seed "
                f"{repeat['repeat_index'] + 1}/{seed_repeats}, "
                f"seed={repeat['seed']}, n={repeat['count']}",
                flush=True,
            )
            generated_parts.append(
                _generate_samples(
                    model,
                    width=width,
                    count=repeat["count"],
                    batch_size=generation_batches[width],
                    method=sampler_method,
                    steps=int(sampling["steps"]),
                    temperature=float(sampling["temperature"]),
                    confidence_noise_scale=float(
                        sampling["confidence_noise_scale"]
                    ),
                    time_schedule=str(
                        sampling.get("time_schedule", "cosine")
                    ),
                    time_grid=(
                        [float(value) for value in sampling["time_grid"]]
                        if sampling.get("time_grid") is not None
                        else None
                    ),
                    seed=repeat["seed"],
                    device=device,
                    amp_dtype=amp_dtype,
                )
            )
        generated = np.concatenate(generated_parts, axis=0)
        comparison_count = min(
            len(generated),
            int(evaluation["reference_parent_count"]),
        )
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
        generated_for_comparison = generated[:comparison_count]
        r_max = max(
            int(evaluation["r_min"]),
            int(math.floor(width * float(evaluation["r_max_fraction"]))),
        )
        comparison = compare_ensembles(
            generated_for_comparison,
            reference,
            r_min=float(evaluation["r_min"]),
            r_max=float(r_max),
        )
        seed_repeat_results: list[dict[str, Any]] = []
        for repeat in repeat_plan:
            repeat_samples = generated[
                repeat["start"] : repeat["stop"]
            ]
            seed_repeat_results.append(
                {
                    **repeat,
                    "comparison": compare_ensembles(
                        repeat_samples,
                        reference,
                        r_min=float(evaluation["r_min"]),
                        r_max=float(r_max),
                    ),
                }
            )
        seed_repeat_summary = _sampling_repeat_summary(seed_repeat_results)
        for repeat in seed_repeat_results:
            repeat_comparison = repeat["comparison"]
            sampling_seed_metric_rows.append(
                {
                    "width": width,
                    "repeat_index": repeat["repeat_index"],
                    "sampling_seed": repeat["seed"],
                    "n_generated": repeat["count"],
                    "reference_count": len(reference),
                    "sampling_steps": int(sampling["steps"]),
                    "energy_wasserstein": repeat_comparison[
                        "energy_wasserstein"
                    ],
                    "magnetization_wasserstein": repeat_comparison[
                        "magnetization_wasserstein"
                    ],
                    "abs_magnetization_wasserstein": repeat_comparison[
                        "abs_magnetization_wasserstein"
                    ],
                    "binder_u4_absolute_error": repeat_comparison[
                        "binder_u4_absolute_error"
                    ],
                    "g_relative_l2": repeat_comparison["g_relative_l2"],
                    "g_connected_relative_l2": repeat_comparison[
                        "g_connected_relative_l2"
                    ],
                    "g_axis_relative_l2": repeat_comparison[
                        "g_axis_relative_l2"
                    ],
                    "g_diagonal_relative_l2": repeat_comparison[
                        "g_diagonal_relative_l2"
                    ],
                }
            )
        mc_noise_baseline = compare_ensembles(
            independent_mc,
            reference,
            r_min=float(evaluation["r_min"]),
            r_max=float(r_max),
        )
        negative_control_repeats = []
        for repeat in range(int(evaluation["patch_shuffle_repeats"])):
            shuffled = patch_shuffle(
                independent_mc,
                tile_size=tile_sizes[width],
                seed=seed + 30_000 + 100 * width + repeat,
            )
            negative_control_repeats.append(
                compare_ensembles(
                    shuffled,
                    reference,
                    r_min=float(evaluation["r_min"]),
                    r_max=float(r_max),
                )
            )
        median_shuffle_g = float(
            np.median(
                [
                    entry["g_relative_l2"]
                    for entry in negative_control_repeats
                ]
            )
        )
        median_shuffle_connected_g = float(
            np.median(
                [
                    entry["g_connected_relative_l2"]
                    for entry in negative_control_repeats
                ]
            )
        )
        negative_control = {
            "n_repeats": len(negative_control_repeats),
            "median_g_relative_l2": median_shuffle_g,
            "median_g_connected_relative_l2": median_shuffle_connected_g,
            "repeats": negative_control_repeats,
        }
        gates = _gate_checks(comparison, evaluation["gate_thresholds"])
        gates["patch_shuffle_worse_than_model_g"] = (
            median_shuffle_g
            > float(comparison["g_relative_l2"])
        )
        gates["patch_shuffle_worse_than_model_connected_g"] = (
            median_shuffle_connected_g
            > float(comparison["g_connected_relative_l2"])
        )
        width_pass = all(gates.values())
        all_trained_gates_pass = all_trained_gates_pass and width_pass
        size_results[str(width)] = {
            "comparison": comparison,
            "sampling_design": {
                "total_generated": len(generated),
                "n_seed_repeats": seed_repeats,
                "samples_per_seed": repeat_plan[0]["count"],
                "seed_stride": seed_stride,
                "seeds": [repeat["seed"] for repeat in repeat_plan],
                "pooled_metrics_are_primary": True,
                "shared_reference_across_seeds": True,
                "seed_repeat_metrics_estimate": (
                    "sampler stochastic variation for one fixed checkpoint"
                ),
            },
            "sampling_seed_repeats": seed_repeat_results,
            "sampling_seed_summary": seed_repeat_summary,
            "independent_mc_noise_baseline": mc_noise_baseline,
            "patch_shuffle_negative_control": negative_control,
            "gates": gates,
            "gate_pass": width_pass,
            "target_reference_provenance": {
                "source_keys": list(target_batch.source_keys),
                "parent_indices": target_batch.parent_indices,
                "top": target_batch.top,
                "left": target_batch.left,
            },
            "independent_mc_control_provenance": {
                "source_keys": list(control_batch.source_keys),
                "parent_indices": control_batch.parent_indices,
                "top": control_batch.top,
                "left": control_batch.left,
            },
        }
        np.savez_compressed(
            output_dir / f"generated_W{width}.npz",
            spins=generated,
            width=np.int32(width),
            sampling_repeat_index=np.concatenate(
                [
                    np.full(
                        repeat["count"],
                        repeat["repeat_index"],
                        dtype=np.int16,
                    )
                    for repeat in repeat_plan
                ]
            ),
            sampling_seed=np.concatenate(
                [
                    np.full(
                        repeat["count"],
                        repeat["seed"],
                        dtype=np.int64,
                    )
                    for repeat in repeat_plan
                ]
            ),
            sampling_steps=np.int32(sampling["steps"]),
        )
        np.savez_compressed(
            output_dir / f"reference_crops_W{width}.npz",
            spins=reference,
            width=np.int32(width),
        )
        np.savez_compressed(
            output_dir / f"independent_mc_control_W{width}.npz",
            spins=independent_mc,
            width=np.int32(width),
        )
        _plot_size_comparison(
            generated_for_comparison,
            reference,
            output_dir / "figures" / f"stage1_W{width}.png",
        )
        if width == max(trained_widths):
            _plot_configuration_examples(
                generated_for_comparison,
                reference,
                output_dir
                / "figures"
                / f"stage1_configuration_examples_W{width}",
                n_examples=int(evaluation.get("configuration_examples", 4)),
                seed=seed + 40_000 + width,
            )
            _plot_correlation_diagnostic(
                generated_for_comparison,
                reference,
                output_dir
                / "figures"
                / f"stage1_correlation_diagnostic_W{width}",
                model_label=f"{objective_label} + {sampler_label}",
            )
        print(
            f"W={width}: energy W1={comparison['energy_wasserstein']:.4f}, "
            f"m W1={comparison['magnetization_wasserstein']:.4f}, "
            f"|m| W1={comparison['abs_magnetization_wasserstein']:.4f}, "
            f"G rel-L2={comparison['g_relative_l2']:.4f}, "
            f"Gc rel-L2={comparison['g_connected_relative_l2']:.4f}, "
            f"seed-G mean±sd="
            f"{seed_repeat_summary['metrics']['g_relative_l2']['mean']:.4f}±"
            f"{seed_repeat_summary['metrics']['g_relative_l2']['sd']:.4f}, "
            f"gate={'PASS' if width_pass else 'FAIL'}",
            flush=True,
        )

    _write_history(
        output_dir / "sampling_seed_metrics.csv",
        sampling_seed_metric_rows,
    )
    probes = [
        _probe_forward_size(
            model,
            int(width),
            device=device,
            amp_dtype=amp_dtype,
        )
        for width in evaluation["forward_probe_widths"]
    ]
    return {
        "sampler": sampler_method,
        "sampling_steps": int(sampling["steps"]),
        "sampling_seed_repeats": seed_repeats,
        "sampling_seed_stride": seed_stride,
        "sampling_seed_metrics_file": str(
            output_dir / "sampling_seed_metrics.csv"
        ),
        "time_schedule": str(sampling.get("time_schedule", "cosine")),
        "trained_size_results": size_results,
        "all_trained_size_gates_pass": all_trained_gates_pass,
        "forward_size_probes": probes,
    }


def _write_stage1_report(
    path: Path,
    result: dict[str, Any],
    config: dict[str, Any],
) -> None:
    evaluation = result["evaluation"]
    loss_objective = str(
        config.get("training", {}).get("loss_objective", "masked_mean")
    )
    sampler = str(config.get("sampling", {}).get("method", "maskgit"))
    probe_widths = ", ".join(
        f"$W={entry['width']}$"
        for entry in evaluation["forward_size_probes"]
    )
    lines = [
        "# Stage 1 报告：临界 Ising 掩码生成基线",
        "",
        f"> 状态：**{result['status']}**  ",
        f"> 设备：`{result['environment']['selected_device']}`  ",
        f"> 训练耗时：{result['training']['elapsed_seconds']:.1f} 秒",
        "",
        "## 本阶段完成的内容",
        "",
        "- 按独立 Monte Carlo run/chain 先划分 train、validation、test，再裁 crop；",
        "- 在固定临界点训练双向、非因果 Transformer；",
        "- 对 query/key 使用 axial 2D RoPE，并以 mask ratio 条件化；",
        f"- 训练目标：`{loss_objective}`；生成采样器：`{sampler}`；",
        "- 用开放边界能量、磁化、Binder 累积量和两点关联函数 $G(r)$ 评估；",
        "- 使用 patch-shuffle 作为破坏长程结构的负控制。",
        "",
        "## 训练分布内结果",
        "",
        "| $W$ | 能量 W1 | signed $m$ W1 | $|m|$ W1 | Binder 误差 | $G$ rel-$L_2$ | $G_c$ rel-$L_2$ | axis $G$ | diagonal $G$ | MC-vs-MC $G$ | 门禁 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for width in config["data"]["train_widths"]:
        entry = evaluation["trained_size_results"][str(width)]
        comparison = entry["comparison"]
        mc_baseline = entry["independent_mc_noise_baseline"]
        lines.append(
            f"| {width} | {comparison['energy_wasserstein']:.4f} | "
            f"{comparison['magnetization_wasserstein']:.4f} | "
            f"{comparison['abs_magnetization_wasserstein']:.4f} | "
            f"{comparison['binder_u4_absolute_error']:.4f} | "
            f"{comparison['g_relative_l2']:.4f} | "
            f"{comparison['g_connected_relative_l2']:.4f} | "
            f"{comparison['g_axis_relative_l2']:.4f} | "
            f"{comparison['g_diagonal_relative_l2']:.4f} | "
            f"{mc_baseline['g_relative_l2']:.4f} | "
            f"{'PASS' if entry['gate_pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## 尺寸接口探测",
            "",
            f"这里仅测试同一个 RoPE 模型能否在配置尺寸 {probe_widths} 做一次全 mask 前向传播；"
            "它不是生成质量或真正尺度外推的证据。",
            "",
            "| $W$ | 状态 | 时间（秒） | 峰值显存（MB） |",
            "|---:|:---:|---:|---:|",
        ]
    )
    for probe in evaluation["forward_size_probes"]:
        lines.append(
            f"| {probe['width']} | {probe['status']} | "
            f"{probe['elapsed_seconds']:.3f} | "
            f"{probe.get('peak_cuda_memory_mb', float('nan')):.1f} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- Stage 1 的成功标准只针对训练尺寸内的生成质量；",
            f"- {probe_widths} 的单次前向通过只说明架构接口可以扩展，不说明模型学会临界长程物理；",
            "- crop 来自同一父组态的多次裁剪属于技术重复，不作为独立统计重复；",
            "- 此处 Binder 是大父场 crop 的 block Binder，不是同尺寸周期格点的 universal Binder 值；",
            "- 当前门槛是 engineering gate；MC-vs-MC 点估计用于标注噪声量级，但尚未替代链级 bootstrap 置信区间；",
            "- 真正的未见距离检验、尾部 $G(r)$ 和临界指数分析留给 Stage 2。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_stage1(
    config: dict[str, Any],
    project_root: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate Stage 1, or evaluate a supplied checkpoint."""
    root = Path(project_root).resolve()
    output_dir = (root / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    _set_seed(seed)
    torch.set_float32_matmul_precision("high")

    device = _resolve_device(str(config["training"]["device"]))
    amp_dtype = _amp_dtype(str(config["training"]["amp_dtype"]), device)
    data_config = config["data"]
    sources = _discover_stage1_sources(root, data_config)
    minimum_train_slow_ess = data_config.get("minimum_train_slow_ess")
    train_source_ess: dict[str, Any] | None = None
    if minimum_train_slow_ess is not None:
        minimum_train_slow_ess = float(minimum_train_slow_ess)
        if minimum_train_slow_ess <= 0.0:
            raise ValueError("data.minimum_train_slow_ess must be positive")
        train_source_ess = _audit_train_source_ess(root, sources["train"])
        train_source_ess["minimum_required"] = minimum_train_slow_ess
        train_source_ess["passed"] = bool(
            train_source_ess["total_conservative_slow_ess"]
            >= minimum_train_slow_ess
        )
        _write_json(output_dir / "train_source_ess.json", train_source_ess)
        if not train_source_ess["passed"]:
            raise ValueError(
                "training source ESS gate failed: total conservative slow ESS "
                f"is {train_source_ess['total_conservative_slow_ess']:.1f}, "
                f"below required {minimum_train_slow_ess:.1f}"
            )
    parent_subset_seed = int(data_config.get("train_parent_subset_seed", seed + 17))
    train_pool = ParentPool(
        sources["train"],
        seed=seed,
        augment_d4=True,
        global_spin_flip=True,
        parent_limit=(
            int(data_config["train_parent_limit"])
            if data_config.get("train_parent_limit") is not None
            else None
        ),
        parent_subset_seed=parent_subset_seed,
    )
    val_pool = ParentPool(
        sources["val"],
        seed=seed + 1,
        augment_d4=False,
        global_spin_flip=False,
    )
    model = _model_from_config(config["model"]).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    environment = stage1_environment_report(device, model)
    _write_json(output_dir / "run_config.json", config)
    _write_json(output_dir / "environment.json", environment)
    _write_json(
        output_dir / "source_manifest.json",
        _source_manifest(sources, root),
    )
    _write_json(
        output_dir / "train_parent_subset.json",
        _parent_subset_manifest(train_pool),
    )
    _create_parent_crop_mask_visualization(
        train_pool,
        config,
        output_dir,
        seed=seed,
    )

    if checkpoint_path is None:
        history, training_summary = _train(
            model,
            train_pool,
            val_pool,
            config,
            device=device,
            amp_dtype=amp_dtype,
            output_dir=output_dir,
            seed=seed,
        )
        _write_history(output_dir / "training_history.csv", history)
        _write_json(output_dir / "training_history.json", history)
        _plot_training_loss(
            history,
            output_dir / "figures" / "stage1_training_loss",
            objective=str(training_summary["loss_objective"]),
        )
        checkpoint_choice = str(
            config["training"].get("evaluation_checkpoint", "best")
        )
        if checkpoint_choice == "best":
            selected_checkpoint = output_dir / "checkpoint_best.pt"
        elif checkpoint_choice == "final":
            selected_checkpoint = output_dir / "checkpoint_final.pt"
        else:
            raise ValueError(
                "evaluation_checkpoint must be 'best' or 'final'"
            )
    else:
        selected_checkpoint = Path(checkpoint_path)
        if not selected_checkpoint.is_absolute():
            selected_checkpoint = root / selected_checkpoint
        selected_checkpoint = selected_checkpoint.resolve()
        existing_result_path = output_dir / "stage1_result.json"
        existing_training: dict[str, Any] | None = None
        if existing_result_path.exists():
            with existing_result_path.open("r", encoding="utf-8") as handle:
                existing_result = json.load(handle)
            if isinstance(existing_result, dict) and isinstance(
                existing_result.get("training"),
                dict,
            ):
                existing_training = dict(existing_result["training"])
        if existing_training is None:
            existing_training = {
                "updates": 0,
                "gradient_accumulation_steps": 0,
                "best_val_loss": float("nan"),
                "best_update": 0,
                "elapsed_seconds": 0.0,
                "loss_objective": str(
                    config["training"].get(
                        "loss_objective",
                        "masked_mean",
                    )
                ),
                "mask_conditioning": str(
                    config["training"].get(
                        "mask_conditioning",
                        "realized_mask_ratio",
                    )
                ),
            }
        training_summary = existing_training
        training_summary["evaluation_only"] = True
        training_summary["reused_checkpoint"] = str(selected_checkpoint)
    checkpoint = torch.load(
        selected_checkpoint,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state"])
    training_summary["evaluated_checkpoint"] = str(selected_checkpoint)
    training_summary["evaluated_update"] = int(checkpoint["update"])

    evaluation = _evaluate_generation(
        model,
        sources,
        config,
        output_dir=output_dir,
        device=device,
        amp_dtype=amp_dtype,
        seed=seed,
    )
    status = (
        "engineering_gate_pass"
        if evaluation["all_trained_size_gates_pass"]
        else "engineering_gate_fail"
    )
    result = {
        "status": status,
        "seed": seed,
        "output_dir": str(output_dir),
        "environment": environment,
        "training": training_summary,
        "evaluation": evaluation,
    }
    _write_json(output_dir / "stage1_result.json", result)
    _write_stage1_report(
        output_dir / "STAGE1_REPORT.md",
        result,
        config,
    )
    return result


__all__ = [
    "load_stage1_config",
    "run_stage1",
    "stage1_environment_report",
]
