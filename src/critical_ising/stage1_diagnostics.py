"""Stage 1.1 diagnostics that leave the trained Stage 1 baseline untouched.

The diagnostics separate five questions:

1. Does increasing the absorbing reverse-process step count improve physics?
2. Can the model reconstruct real Monte Carlo fields after forward corruption?
3. Does the reverse sampler visit states unlike real forward-corruption states?
4. Does a revision-capable random-remasking refinement improve generated fields?
5. Is the checkpoint with the best validation NELBO also best in physical metrics?

All inputs are read from an existing Stage 1 output directory.  All new files are
written to a separate diagnostic output directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .masked_generation import MASK_TOKEN, corrupt_tokens
from .masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
from .stage1_data import spins_to_tokens, tokens_to_spins
from .stage1_metrics import compare_ensembles, to_json_safe


def load_diagnostic_config(path: str | Path) -> dict[str, Any]:
    """Load a Stage 1.1 JSON configuration."""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("diagnostic config must be a JSON object")
    return config


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resolve_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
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


def _condition_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    return int((base_seed + offset) % (2**31 - 1))


def _reverse_time_grid(steps: int, schedule: str) -> list[float]:
    if steps < 1:
        raise ValueError("steps must be positive")
    if schedule == "linear":
        grid = [1.0 - index / steps for index in range(steps + 1)]
    elif schedule == "cosine":
        grid = [
            math.cos(0.5 * math.pi * index / steps)
            for index in range(steps + 1)
        ]
        grid[-1] = 0.0
    else:
        raise ValueError("schedule must be 'linear' or 'cosine'")
    return grid


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[MaskedSpinTransformer, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if "model_config" not in checkpoint or "model_state" not in checkpoint:
        raise ValueError(f"invalid Stage 1 checkpoint: {checkpoint_path}")
    model = MaskedSpinTransformer(
        MaskedTransformerConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    metadata = {
        "path": str(checkpoint_path),
        "update": checkpoint.get("update"),
        "val_loss": checkpoint.get("val_loss"),
        "best_val_loss_recorded": checkpoint.get("best_val_loss"),
        "best_update_recorded": checkpoint.get("best_update"),
        "model_config": checkpoint["model_config"],
    }
    return model, metadata


def _validation_loss_by_update(baseline_dir: Path) -> dict[int, float]:
    """Read checkpoint-time validation losses from the baseline history."""

    path = baseline_dir / "training_history.csv"
    if not path.exists():
        return {}
    result: dict[int, float] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            update = row.get("update", "")
            loss = row.get("val_loss", "")
            if update and loss:
                result[int(update)] = float(loss)
    return result


def _sample_binary_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(
        probabilities.reshape(-1, 2),
        num_samples=1,
        generator=generator,
    ).reshape(logits.shape[:-1])


@torch.no_grad()
def absorbing_sample_with_trace(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    *,
    steps: int,
    temperature: float = 1.0,
    schedule: str = "cosine",
    capture_times: Sequence[float] = (),
    seed: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[float, dict[str, Any]]]:
    """Run absorbing sampling and optionally retain pre-transition states.

    A captured state is the actual state visited by the reverse process.  Its
    comparison with the final generated sample is therefore a path
    self-consistency diagnostic, not supervised denoising accuracy.
    """

    if len(shape) != 3 or any(int(value) < 1 for value in shape):
        raise ValueError("shape must be a positive (B, H, W) tuple")
    grid = _reverse_time_grid(steps, schedule)
    target_device = (
        torch.device(device) if device is not None else _model_device(model)
    )
    generator = None
    if seed is not None:
        generator = torch.Generator(device=target_device)
        generator.manual_seed(int(seed))

    capture_indices: dict[int, list[float]] = {}
    for requested in capture_times:
        value = float(requested)
        if not 0.0 < value < 1.0:
            raise ValueError("capture times must lie strictly between 0 and 1")
        index = min(
            range(len(grid) - 1),
            key=lambda candidate: abs(grid[candidate] - value),
        )
        capture_indices.setdefault(index, []).append(value)

    batch, height, width = (int(value) for value in shape)
    tokens = torch.full(
        (batch, height, width),
        MASK_TOKEN,
        dtype=torch.long,
        device=target_device,
    )
    traces: dict[float, dict[str, Any]] = {}
    was_training = model.training
    model.eval()
    try:
        for index, (current_t, next_t) in enumerate(
            zip(grid[:-1], grid[1:], strict=True)
        ):
            for requested in capture_indices.get(index, []):
                traces[requested] = {
                    "actual_t": float(current_t),
                    "tokens": tokens.clone(),
                }
            masked = tokens.eq(MASK_TOKEN)
            if not bool(masked.any()):
                break
            conditioning = torch.full(
                (batch,),
                current_t,
                dtype=torch.float32,
                device=target_device,
            )
            logits = model(tokens, mask_ratio=conditioning)
            if logits.shape != (batch, height, width, 2):
                raise ValueError("model must return logits with shape (B, H, W, 2)")
            sampled = _sample_binary_logits(
                logits,
                temperature=temperature,
                generator=generator,
            )
            if next_t == 0.0:
                reveal = masked
            else:
                reveal_probability = 1.0 - next_t / current_t
                reveal = (
                    torch.rand(
                        masked.shape,
                        device=target_device,
                        generator=generator,
                    )
                    < reveal_probability
                ) & masked
            tokens[reveal] = sampled[reveal]
    finally:
        if was_training:
            model.train()

    if bool(tokens.eq(MASK_TOKEN).any()):
        raise RuntimeError("absorbing reverse schedule ended with masked sites")
    return tokens, traces


def _masked_statistics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | int]:
    selected = mask.bool()
    count = int(selected.sum().item())
    if count < 1:
        return {"loss_sum": 0.0, "correct_sum": 0.0, "site_count": 0}
    losses = F.cross_entropy(
        logits.float().reshape(-1, 2),
        targets.long().reshape(-1),
        reduction="none",
    ).view_as(targets)
    correct = logits.argmax(dim=-1).eq(targets)
    return {
        "loss_sum": float(losses[selected].sum().item()),
        "correct_sum": float(correct[selected].sum().item()),
        "site_count": count,
    }


def _finish_statistics(parts: Sequence[Mapping[str, float | int]]) -> dict[str, Any]:
    count = sum(int(part["site_count"]) for part in parts)
    if count < 1:
        raise ValueError("diagnostic mask selected no sites")
    loss_sum = sum(float(part["loss_sum"]) for part in parts)
    correct_sum = sum(float(part["correct_sum"]) for part in parts)
    return {
        "masked_site_count": count,
        "masked_ce": loss_sum / count,
        "masked_accuracy": correct_sum / count,
    }


@torch.no_grad()
def conditional_absorbing_reconstruct(
    model: torch.nn.Module,
    clean_tokens: torch.Tensor,
    *,
    mask_ratio: float,
    steps: int,
    temperature: float = 1.0,
    schedule: str = "cosine",
    seed: int | None = None,
) -> dict[str, Any]:
    """Corrupt real clean fields once, then conditionally reconstruct them."""

    if not 0.0 < mask_ratio <= 1.0:
        raise ValueError("mask_ratio must lie in (0, 1]")
    device = clean_tokens.device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
    corrupted, initial_mask = corrupt_tokens(
        clean_tokens,
        mask_ratio,
        ensure_at_least_one=False,
        generator=generator,
    )
    conditioning = torch.full(
        (len(clean_tokens),),
        mask_ratio,
        dtype=torch.float32,
        device=device,
    )
    initial_logits = model(corrupted, mask_ratio=conditioning)
    denoising = _masked_statistics(
        initial_logits,
        clean_tokens,
        initial_mask,
    )

    tokens = corrupted.clone()
    unit_grid = _reverse_time_grid(steps, schedule)
    grid = [mask_ratio * value for value in unit_grid]
    for current_t, next_t in zip(grid[:-1], grid[1:], strict=True):
        masked = tokens.eq(MASK_TOKEN)
        if not bool(masked.any()):
            break
        conditioning = torch.full(
            (len(tokens),),
            current_t,
            dtype=torch.float32,
            device=device,
        )
        logits = model(tokens, mask_ratio=conditioning)
        sampled = _sample_binary_logits(
            logits,
            temperature=temperature,
            generator=generator,
        )
        if next_t == 0.0:
            reveal = masked
        else:
            reveal = (
                torch.rand(
                    masked.shape,
                    device=device,
                    generator=generator,
                )
                < (1.0 - next_t / current_t)
            ) & masked
        tokens[reveal] = sampled[reveal]

    if bool(tokens.eq(MASK_TOKEN).any()):
        raise RuntimeError("conditional reconstruction ended with masked sites")
    reconstruction_correct = int(tokens[initial_mask].eq(clean_tokens[initial_mask]).sum())
    reconstruction_count = int(initial_mask.sum())
    return {
        "tokens": tokens,
        "corrupted": corrupted,
        "initial_mask": initial_mask,
        "denoising": denoising,
        "reconstruction_correct": reconstruction_correct,
        "reconstruction_count": reconstruction_count,
    }


@torch.no_grad()
def random_remask_refine_trace(
    model: torch.nn.Module,
    initial_tokens: torch.Tensor,
    *,
    iterations: Sequence[int],
    remask_fraction: float,
    temperature: float = 1.0,
    seed: int | None = None,
) -> dict[int, torch.Tensor]:
    """Repeatedly remask and resample sites, allowing earlier spins to change."""

    requested = sorted({int(value) for value in iterations})
    if not requested or requested[0] < 0:
        raise ValueError("iterations must contain non-negative integers")
    if not 0.0 < remask_fraction < 1.0:
        raise ValueError("remask_fraction must lie strictly between 0 and 1")
    if bool(torch.any((initial_tokens < 0) | (initial_tokens > 1))):
        raise ValueError("initial_tokens must be binary and contain no MASK")
    device = initial_tokens.device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    tokens = initial_tokens.clone()
    captures: dict[int, torch.Tensor] = {}
    if 0 in requested:
        captures[0] = tokens.clone()
    maximum = requested[-1]
    for iteration in range(1, maximum + 1):
        corrupted, remasked = corrupt_tokens(
            tokens,
            remask_fraction,
            ensure_at_least_one=True,
            generator=generator,
        )
        conditioning = torch.full(
            (len(tokens),),
            remask_fraction,
            dtype=torch.float32,
            device=device,
        )
        logits = model(corrupted, mask_ratio=conditioning)
        sampled = _sample_binary_logits(
            logits,
            temperature=temperature,
            generator=generator,
        )
        tokens[remasked] = sampled[remasked]
        if iteration in requested:
            captures[iteration] = tokens.clone()
    return captures


def _generate_samples(
    model: torch.nn.Module,
    *,
    width: int,
    count: int,
    batch_size: int,
    steps: int,
    temperature: float,
    schedule: str,
    capture_times: Sequence[float],
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, dict[float, dict[str, Any]]]:
    generated: list[np.ndarray] = []
    traces: dict[float, dict[str, Any]] = {
        float(value): {"tokens": [], "actual_t": None}
        for value in capture_times
    }
    for start in range(0, count, batch_size):
        current = min(batch_size, count - start)
        with _autocast(device, amp_dtype):
            tokens, batch_traces = absorbing_sample_with_trace(
                model,
                (current, width, width),
                steps=steps,
                temperature=temperature,
                schedule=schedule,
                capture_times=capture_times,
                seed=seed + start,
                device=device,
            )
        generated.append(tokens.cpu().numpy().astype(np.uint8, copy=False))
        for requested, payload in batch_traces.items():
            traces[requested]["actual_t"] = payload["actual_t"]
            traces[requested]["tokens"].append(
                payload["tokens"].cpu().numpy().astype(np.uint8, copy=False)
            )
    trace_arrays: dict[float, dict[str, Any]] = {}
    for requested, payload in traces.items():
        if not payload["tokens"]:
            continue
        trace_arrays[requested] = {
            "actual_t": float(payload["actual_t"]),
            "tokens": np.concatenate(payload["tokens"], axis=0),
        }
    spin_samples = tokens_to_spins(np.concatenate(generated, axis=0))
    return spin_samples, trace_arrays


def _forward_probe(
    model: torch.nn.Module,
    samples: np.ndarray,
    *,
    mask_ratio: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    clean = spins_to_tokens(samples)
    parts: list[dict[str, float | int]] = []
    realized: list[float] = []
    for start in range(0, len(clean), batch_size):
        batch = torch.as_tensor(
            clean[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + start)
        corrupted, mask = corrupt_tokens(
            batch,
            mask_ratio,
            ensure_at_least_one=False,
            generator=generator,
        )
        conditioning = torch.full(
            (len(batch),),
            mask_ratio,
            dtype=torch.float32,
            device=device,
        )
        with _autocast(device, amp_dtype):
            logits = model(corrupted, mask_ratio=conditioning)
        parts.append(_masked_statistics(logits, batch, mask))
        realized.append(float(mask.float().mean().item()))
    result = _finish_statistics(parts)
    result["sampled_t"] = float(mask_ratio)
    result["realized_mask_fraction_mean"] = float(np.mean(realized))
    return result


def _conditional_reconstruction_batches(
    model: torch.nn.Module,
    reference: np.ndarray,
    *,
    mask_ratio: float,
    steps: int,
    batch_size: int,
    temperature: float,
    schedule: str,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    clean = spins_to_tokens(reference)
    reconstructions: list[np.ndarray] = []
    denoising_parts: list[dict[str, float | int]] = []
    correct = 0
    count = 0
    realized: list[float] = []
    for start in range(0, len(clean), batch_size):
        batch = torch.as_tensor(
            clean[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        with _autocast(device, amp_dtype):
            result = conditional_absorbing_reconstruct(
                model,
                batch,
                mask_ratio=mask_ratio,
                steps=steps,
                temperature=temperature,
                schedule=schedule,
                seed=seed + start,
            )
        reconstructions.append(
            result["tokens"].cpu().numpy().astype(np.uint8, copy=False)
        )
        denoising_parts.append(result["denoising"])
        correct += int(result["reconstruction_correct"])
        count += int(result["reconstruction_count"])
        realized.append(float(result["initial_mask"].float().mean().item()))
    metrics = _finish_statistics(denoising_parts)
    metrics.update(
        {
            "sampled_t": float(mask_ratio),
            "realized_mask_fraction_mean": float(np.mean(realized)),
            "reconstruction_masked_accuracy": correct / count,
        }
    )
    tokens = np.concatenate(reconstructions, axis=0)
    return tokens_to_spins(tokens), metrics


def _path_self_consistency(
    model: torch.nn.Module,
    final_samples: np.ndarray,
    trace: Mapping[str, Any],
    *,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    final_tokens = spins_to_tokens(final_samples)
    trace_tokens = np.asarray(trace["tokens"], dtype=np.uint8)
    actual_t = float(trace["actual_t"])
    parts: list[dict[str, float | int]] = []
    fractions: list[float] = []
    for start in range(0, len(final_tokens), batch_size):
        targets = torch.as_tensor(
            final_tokens[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        state = torch.as_tensor(
            trace_tokens[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        mask = state.eq(MASK_TOKEN)
        conditioning = torch.full(
            (len(state),),
            actual_t,
            dtype=torch.float32,
            device=device,
        )
        with _autocast(device, amp_dtype):
            logits = model(state, mask_ratio=conditioning)
        parts.append(_masked_statistics(logits, targets, mask))
        fractions.append(float(mask.float().mean().item()))
    result = _finish_statistics(parts)
    result.update(
        {
            "actual_t": actual_t,
            "realized_mask_fraction_mean": float(np.mean(fractions)),
            "target_semantics": "final sample from the same reverse path",
            "metric_semantics": "path self-consistency, not ground-truth denoising",
        }
    )
    return result


def _refine_batches(
    model: torch.nn.Module,
    initial_samples: np.ndarray,
    *,
    iterations: Sequence[int],
    remask_fraction: float,
    batch_size: int,
    temperature: float,
    seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[int, np.ndarray]:
    initial = spins_to_tokens(initial_samples)
    collected: dict[int, list[np.ndarray]] = {
        int(value): [] for value in iterations
    }
    for start in range(0, len(initial), batch_size):
        batch = torch.as_tensor(
            initial[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        with _autocast(device, amp_dtype):
            traces = random_remask_refine_trace(
                model,
                batch,
                iterations=iterations,
                remask_fraction=remask_fraction,
                temperature=temperature,
                seed=seed + start,
            )
        for iteration, tokens in traces.items():
            collected[iteration].append(
                tokens.cpu().numpy().astype(np.uint8, copy=False)
            )
    return {
        iteration: tokens_to_spins(np.concatenate(parts, axis=0))
        for iteration, parts in collected.items()
    }


def _comparison_row(
    *,
    family: str,
    condition: str,
    width: int,
    comparison: Mapping[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    keys = (
        "energy_wasserstein",
        "magnetization_wasserstein",
        "abs_magnetization_wasserstein",
        "binder_u4_absolute_error",
        "g_relative_l2",
        "g_connected_relative_l2",
        "g_axis_relative_l2",
        "g_diagonal_relative_l2",
    )
    row = {
        "family": family,
        "condition": condition,
        "width": int(width),
    }
    row.update(extra)
    row.update({key: comparison[key] for key in keys})
    return row


def _plot_sampler(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    widths = sorted({int(row["width"]) for row in rows})
    for width in widths:
        selected = sorted(
            (row for row in rows if int(row["width"]) == width),
            key=lambda row: int(row["steps"]),
        )
        steps = [int(row["steps"]) for row in selected]
        axes[0].plot(
            steps,
            [float(row["g_relative_l2"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
        axes[1].plot(
            steps,
            [float(row["energy_wasserstein"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
    axes[0].set_ylabel("relative error")
    axes[0].set_title("Raw correlation G(r)")
    axes[1].set_ylabel("Wasserstein distance")
    axes[1].set_title("Energy distribution")
    for axis in axes:
        axis.set_xlabel("absorbing reverse steps")
        axis.set_xscale("log", base=2)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("Stage 1.1 sampler-step diagnostic")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_conditional(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    widths = sorted({int(row["width"]) for row in rows})
    for width in widths:
        selected = sorted(
            (row for row in rows if int(row["width"]) == width),
            key=lambda row: float(row["mask_ratio"]),
        )
        ratios = [float(row["mask_ratio"]) for row in selected]
        axes[0].plot(
            ratios,
            [float(row["masked_ce"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
        axes[1].plot(
            ratios,
            [float(row["reconstruction_masked_accuracy"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
        axes[2].plot(
            ratios,
            [float(row["g_relative_l2"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
    titles = ("One-step denoising CE", "Masked-site recovery", "Recovered G(r)")
    ylabels = ("cross entropy", "accuracy", "relative error")
    for axis, title, ylabel in zip(axes, titles, ylabels, strict=True):
        axis.set_xlabel("forward mask ratio t")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("Stage 1.1 conditional reconstruction on real MC fields")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_refinement(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    widths = sorted({int(row["width"]) for row in rows})
    for width in widths:
        selected = sorted(
            (row for row in rows if int(row["width"]) == width),
            key=lambda row: int(row["iterations"]),
        )
        iterations = [int(row["iterations"]) for row in selected]
        axes[0].plot(
            iterations,
            [float(row["g_relative_l2"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
        axes[1].plot(
            iterations,
            [float(row["energy_wasserstein"]) for row in selected],
            marker="o",
            label=f"W={width}",
        )
    axes[0].set_title("Raw correlation G(r)")
    axes[0].set_ylabel("relative error")
    axes[1].set_title("Energy distribution")
    axes[1].set_ylabel("Wasserstein distance")
    for axis in axes:
        axis.set_xlabel("random-remasking iterations")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("Stage 1.1 revision-capable refinement diagnostic")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _assessment(
    sampler_rows: Sequence[Mapping[str, Any]],
    conditional_rows: Sequence[Mapping[str, Any]],
    refinement_rows: Sequence[Mapping[str, Any]],
    checkpoint_rows: Sequence[Mapping[str, Any]],
    *,
    primary_steps: int,
) -> dict[str, Any]:
    by_width: dict[str, Any] = {}
    for width in sorted({int(row["width"]) for row in sampler_rows}):
        step_rows = [row for row in sampler_rows if int(row["width"]) == width]
        baseline = next(
            float(row["g_relative_l2"])
            for row in step_rows
            if int(row["steps"]) == primary_steps
        )
        best_step = min(step_rows, key=lambda row: float(row["g_relative_l2"]))
        highest_t = max(
            (row for row in conditional_rows if int(row["width"]) == width),
            key=lambda row: float(row["mask_ratio"]),
        )
        best_refinement = min(
            (row for row in refinement_rows if int(row["width"]) == width),
            key=lambda row: float(row["g_relative_l2"]),
        )
        checkpoint_best = min(
            (row for row in checkpoint_rows if int(row["width"]) == width),
            key=lambda row: float(row["g_relative_l2"]),
        )
        checkpoint_metrics = (
            "g_relative_l2",
            "g_connected_relative_l2",
            "energy_wasserstein",
            "magnetization_wasserstein",
        )
        checkpoint_best_by_metric = {
            metric: min(
                (row for row in checkpoint_rows if int(row["width"]) == width),
                key=lambda row, metric=metric: float(row[metric]),
            )["checkpoint"]
            for metric in checkpoint_metrics
        }
        ratios = {
            "best_step_to_primary_g_ratio": (
                float(best_step["g_relative_l2"]) / baseline
            ),
            "highest_mask_conditional_to_primary_g_ratio": (
                float(highest_t["g_relative_l2"]) / baseline
            ),
            "best_refinement_to_primary_g_ratio": (
                float(best_refinement["g_relative_l2"]) / baseline
            ),
        }
        sampler_support = (
            ratios["best_step_to_primary_g_ratio"] <= 0.8
            or ratios["best_refinement_to_primary_g_ratio"] <= 0.8
        )
        conditional_support = (
            ratios["highest_mask_conditional_to_primary_g_ratio"] >= 0.8
        )
        if sampler_support and conditional_support:
            diagnosis = "mixed: sampler and conditional model both show limitations"
        elif sampler_support:
            diagnosis = "sampler bottleneck is supported"
        elif conditional_support:
            diagnosis = "conditional-model limitation is supported"
        else:
            diagnosis = "inconclusive or weak mixed evidence"
        by_width[str(width)] = {
            "primary_g_relative_l2": baseline,
            "best_sampler_steps": int(best_step["steps"]),
            "best_refinement_iterations": int(best_refinement["iterations"]),
            "raw_g_best_checkpoint": checkpoint_best["checkpoint"],
            "checkpoint_best_by_metric": checkpoint_best_by_metric,
            "checkpoint_metric_conflict": (
                len(set(checkpoint_best_by_metric.values())) > 1
            ),
            **ratios,
            "preliminary_diagnosis": diagnosis,
        }
    return {
        "heuristic_threshold": "a 20% relative G(r)-error reduction",
        "warning": (
            "This is a controlled diagnostic, not a formal significance test. "
            "Conditional reconstruction is easier than unconditional generation, "
            "and reverse-path scores are self-consistency scores."
        ),
        "by_width": by_width,
    }


def _render_report(result: Mapping[str, Any]) -> str:
    lines = [
        "# Stage 1.1 Sampler/Conditional Decomposition Diagnostic",
        "",
        "This report is generated from an existing Stage 1 checkpoint. The original training code, checkpoint, and baseline output directory were not modified.",
        "",
        "## Experimental controls",
        "",
        f"- Baseline output: `{result['baseline_output_dir']}`",
        f"- Sample count per condition and width: {result['config']['sample_count']}",
        f"- Widths: {result['config']['widths']}",
        f"- Sampler steps: {result['config']['sampler_steps']}",
        f"- Conditional mask ratios: {result['config']['capture_mask_ratios']}",
        f"- Refinement iterations: {result['config']['refinement_iterations']}",
        "- Reference crops and checkpoint weights are reused from the completed baseline.",
        "- Seeds are deterministic and condition-labelled.",
        "",
        "## Preliminary decomposition",
        "",
        "| Width | Primary G error | Best sampler steps | Best refinement | Raw-G-best checkpoint | Preliminary reading |",
        "|---:|---:|---:|---:|:---|:---|",
    ]
    for width, item in result["assessment"]["by_width"].items():
        lines.append(
            "| {width} | {error:.4f} | {steps} | {refine} | {checkpoint} | {reading} |".format(
                width=width,
                error=item["primary_g_relative_l2"],
                steps=item["best_sampler_steps"],
                refine=item["best_refinement_iterations"],
                checkpoint=item["raw_g_best_checkpoint"],
                reading=item["preliminary_diagnosis"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            "- If extra reverse steps or revision-capable refinement materially improve $G(r)$, the reverse sampler is implicated.",
            "- If reconstruction of heavily masked real Monte Carlo fields remains poor, the learned conditional distribution is implicated.",
            "- Real-forward and generated-forward denoising scores have clean targets and are directly interpretable.",
            "- Reverse-path scores use the final generated sample as their target. They measure internal path self-consistency, not ground-truth denoising accuracy.",
            "- Checkpoint selection by NELBO and by $G(r)$ are reported separately.",
            "",
            "## Files",
            "",
            "- `diagnostics_result.json`: complete machine-readable results",
            "- `sampler_steps.csv`: absorbing-step comparison",
            "- `conditional_reconstruction.csv`: reconstruction of real corrupted fields",
            "- `state_distribution_probe.csv`: real-forward, generated-forward, and reverse-path probes",
            "- `refinement.csv`: random-remasking refinement comparison",
            "- `checkpoint_comparison.csv`: validation-selected versus final checkpoint",
            "- PNG figures summarize the main comparisons.",
            "",
            "The assessment uses a descriptive 20% reduction rule and is not a formal hypothesis test.",
            "",
        ]
    )
    return "\n".join(lines)


def _validate_config(config: Mapping[str, Any]) -> None:
    required = {
        "baseline_output_dir",
        "output_dir",
        "widths",
        "sample_count",
        "batch_size_by_width",
        "sampler_steps",
        "primary_sampler_steps",
        "capture_mask_ratios",
        "conditional_reconstruction_steps",
        "refinement_iterations",
        "remask_fraction",
        "checkpoint_files",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"diagnostic config is missing: {missing}")
    widths = [int(value) for value in config["widths"]]
    if not widths or any(value < 2 for value in widths):
        raise ValueError("widths must contain positive lattice widths")
    steps = [int(value) for value in config["sampler_steps"]]
    if int(config["primary_sampler_steps"]) not in steps:
        raise ValueError("primary_sampler_steps must appear in sampler_steps")
    iterations = [int(value) for value in config["refinement_iterations"]]
    if 0 not in iterations:
        raise ValueError("refinement_iterations must include 0 as its control")
    if int(config["sample_count"]) < 1:
        raise ValueError("sample_count must be positive")
    for width in widths:
        if str(width) not in config["batch_size_by_width"]:
            raise ValueError(f"missing batch size for width {width}")


def run_stage1_diagnostics(
    config: dict[str, Any],
    project_root: str | Path,
) -> dict[str, Any]:
    """Run the isolated Stage 1.1 decomposition experiment."""

    _validate_config(config)
    root = Path(project_root).resolve()
    baseline_dir = _resolve_path(root, config["baseline_output_dir"])
    output_dir = _resolve_path(root, config["output_dir"])
    if output_dir == baseline_dir:
        raise ValueError("diagnostic output_dir must differ from baseline_output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(str(config.get("device", "auto")))
    amp_dtype = _amp_dtype(str(config.get("amp_dtype", "float32")), device)
    seed = int(config.get("seed", 271930))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    widths = [int(value) for value in config["widths"]]
    sample_count = int(config["sample_count"])
    batch_sizes = {
        width: int(config["batch_size_by_width"][str(width)])
        for width in widths
    }
    steps_grid = [int(value) for value in config["sampler_steps"]]
    primary_steps = int(config["primary_sampler_steps"])
    capture_times = [float(value) for value in config["capture_mask_ratios"]]
    reconstruction_steps = int(config["conditional_reconstruction_steps"])
    refinement_iterations = sorted(
        {int(value) for value in config["refinement_iterations"]}
    )
    schedule = str(config.get("schedule", "cosine"))
    temperature = float(config.get("temperature", 1.0))
    remask_fraction = float(config["remask_fraction"])
    r_min = float(config.get("r_min", 2.0))
    r_max_fraction = float(config.get("r_max_fraction", 0.25))
    save_samples = bool(config.get("save_samples", True))
    checkpoint_files = [str(value) for value in config["checkpoint_files"]]
    if "checkpoint_best.pt" not in checkpoint_files:
        raise ValueError("checkpoint_files must include checkpoint_best.pt")

    validation_loss_by_update = _validation_loss_by_update(baseline_dir)
    references: dict[int, np.ndarray] = {}
    for width in widths:
        reference_path = baseline_dir / f"reference_crops_W{width}.npz"
        if not reference_path.exists():
            raise FileNotFoundError(reference_path)
        with np.load(reference_path, allow_pickle=False) as archive:
            reference = np.asarray(archive["spins"], dtype=np.int8)
        if len(reference) < sample_count:
            raise ValueError(
                f"{reference_path} contains {len(reference)} samples; "
                f"{sample_count} requested"
            )
        references[width] = reference[:sample_count]

    best_model, best_metadata = _load_model(
        baseline_dir / "checkpoint_best.pt",
        device,
    )
    if best_metadata["update"] in validation_loss_by_update:
        best_metadata["val_loss"] = validation_loss_by_update[
            best_metadata["update"]
        ]
        best_metadata["val_loss_source"] = "training_history.csv"
    checkpoint_metadata: dict[str, Any] = {
        "checkpoint_best.pt": best_metadata
    }
    started = time.perf_counter()
    total_conditions = (
        len(widths) * len(steps_grid)
        + len(widths) * len(capture_times)
        + len(widths)
        + len(widths) * max(0, len(checkpoint_files) - 1)
    )
    progress = tqdm(
        total=total_conditions,
        desc="Stage 1.1 diagnostics",
        unit="condition",
        disable=not bool(config.get("progress_bar", True)),
        dynamic_ncols=True,
    )

    sampler_rows: list[dict[str, Any]] = []
    conditional_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    refinement_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    full_comparisons: dict[str, Any] = {
        "sampler_steps": {},
        "conditional_reconstruction": {},
        "refinement": {},
        "checkpoints": {},
    }
    primary_samples: dict[int, np.ndarray] = {}
    primary_traces: dict[int, dict[float, dict[str, Any]]] = {}

    try:
        for width in widths:
            reference = references[width]
            for steps in steps_grid:
                # Reuse the same condition-labelled RNG seed across step counts.
                # The schedules consume random numbers differently, but this is
                # still a stronger blocked comparison than unrelated seeds.
                label = f"sampler-step-common:best:W{width}"
                captures = capture_times if steps == primary_steps else ()
                generated, traces = _generate_samples(
                    best_model,
                    width=width,
                    count=sample_count,
                    batch_size=batch_sizes[width],
                    steps=steps,
                    temperature=temperature,
                    schedule=schedule,
                    capture_times=captures,
                    seed=_condition_seed(seed, label),
                    device=device,
                    amp_dtype=amp_dtype,
                )
                comparison = compare_ensembles(
                    generated,
                    reference,
                    r_min=r_min,
                    r_max=width * r_max_fraction,
                )
                full_comparisons["sampler_steps"][f"W{width}_steps{steps}"] = comparison
                sampler_rows.append(
                    _comparison_row(
                        family="sampler_steps",
                        condition=f"steps={steps}",
                        width=width,
                        comparison=comparison,
                        steps=steps,
                        checkpoint="checkpoint_best.pt",
                    )
                )
                if save_samples:
                    np.savez_compressed(
                        output_dir / f"samples_best_W{width}_steps{steps}.npz",
                        spins=generated,
                    )
                if steps == primary_steps:
                    primary_samples[width] = generated
                    primary_traces[width] = traces
                    checkpoint_rows.append(
                        _comparison_row(
                            family="checkpoint",
                            condition="checkpoint_best.pt",
                            width=width,
                            comparison=comparison,
                        checkpoint="checkpoint_best.pt",
                        checkpoint_update=best_metadata["update"],
                        checkpoint_val_loss=best_metadata["val_loss"],
                            steps=steps,
                        )
                    )
                    full_comparisons["checkpoints"][
                        f"checkpoint_best.pt_W{width}"
                    ] = comparison
                progress.update(1)

        for width in widths:
            reference = references[width]
            generated = primary_samples[width]
            for requested_t in capture_times:
                # Resetting the same seed makes masks nested across t because
                # every condition thresholds the same uniform random field.
                label = f"conditional-common:W{width}"
                reconstructed, reconstruction_metrics = (
                    _conditional_reconstruction_batches(
                        best_model,
                        reference,
                        mask_ratio=requested_t,
                        steps=reconstruction_steps,
                        batch_size=batch_sizes[width],
                        temperature=temperature,
                        schedule=schedule,
                        seed=_condition_seed(seed, label),
                        device=device,
                        amp_dtype=amp_dtype,
                    )
                )
                comparison = compare_ensembles(
                    reconstructed,
                    reference,
                    r_min=r_min,
                    r_max=width * r_max_fraction,
                )
                full_comparisons["conditional_reconstruction"][
                    f"W{width}_t{requested_t:.6f}"
                ] = comparison
                row = _comparison_row(
                    family="conditional_reconstruction",
                    condition=f"t={requested_t:.6f}",
                    width=width,
                    comparison=comparison,
                    mask_ratio=requested_t,
                    reconstruction_steps=reconstruction_steps,
                    **reconstruction_metrics,
                )
                conditional_rows.append(row)
                if save_samples:
                    np.savez_compressed(
                        output_dir
                        / f"conditional_W{width}_t{requested_t:.3f}.npz",
                        spins=reconstructed,
                    )

                trace = primary_traces[width][requested_t]
                actual_t = float(trace["actual_t"])
                common_probe_seed = _condition_seed(
                    seed,
                    f"state-probe:W{width}:t{actual_t:.9f}",
                )
                real_probe = _forward_probe(
                    best_model,
                    reference,
                    mask_ratio=actual_t,
                    batch_size=batch_sizes[width],
                    seed=common_probe_seed,
                    device=device,
                    amp_dtype=amp_dtype,
                )
                generated_probe = _forward_probe(
                    best_model,
                    generated,
                    mask_ratio=actual_t,
                    batch_size=batch_sizes[width],
                    seed=common_probe_seed,
                    device=device,
                    amp_dtype=amp_dtype,
                )
                path_probe = _path_self_consistency(
                    best_model,
                    generated,
                    trace,
                    batch_size=batch_sizes[width],
                    device=device,
                    amp_dtype=amp_dtype,
                )
                for state_type, payload in (
                    ("real_forward_corruption", real_probe),
                    ("generated_forward_corruption", generated_probe),
                    ("reverse_path_self_consistency", path_probe),
                ):
                    state_rows.append(
                        {
                            "width": width,
                            "requested_t": requested_t,
                            "actual_t": actual_t,
                            "state_type": state_type,
                            **payload,
                        }
                    )
                progress.update(1)

        for width in widths:
            reference = references[width]
            refined = _refine_batches(
                best_model,
                primary_samples[width],
                iterations=refinement_iterations,
                remask_fraction=remask_fraction,
                batch_size=batch_sizes[width],
                temperature=temperature,
                seed=_condition_seed(seed, f"refinement:W{width}"),
                device=device,
                amp_dtype=amp_dtype,
            )
            for iteration, samples in refined.items():
                comparison = compare_ensembles(
                    samples,
                    reference,
                    r_min=r_min,
                    r_max=width * r_max_fraction,
                )
                full_comparisons["refinement"][
                    f"W{width}_iterations{iteration}"
                ] = comparison
                refinement_rows.append(
                    _comparison_row(
                        family="refinement",
                        condition=f"iterations={iteration}",
                        width=width,
                        comparison=comparison,
                        iterations=iteration,
                        remask_fraction=remask_fraction,
                        base_sampler_steps=primary_steps,
                    )
                )
                if save_samples:
                    np.savez_compressed(
                        output_dir / f"refined_W{width}_iterations{iteration}.npz",
                        spins=samples,
                    )
            progress.update(1)

        for checkpoint_file in checkpoint_files:
            if checkpoint_file == "checkpoint_best.pt":
                continue
            model, metadata = _load_model(baseline_dir / checkpoint_file, device)
            if metadata["update"] in validation_loss_by_update:
                metadata["val_loss"] = validation_loss_by_update[
                    metadata["update"]
                ]
                metadata["val_loss_source"] = "training_history.csv"
            checkpoint_metadata[checkpoint_file] = metadata
            for width in widths:
                generated, _ = _generate_samples(
                    model,
                    width=width,
                    count=sample_count,
                    batch_size=batch_sizes[width],
                    steps=primary_steps,
                    temperature=temperature,
                    schedule=schedule,
                    capture_times=(),
                    seed=_condition_seed(
                        seed,
                        f"sampler-step-common:best:W{width}",
                    ),
                    device=device,
                    amp_dtype=amp_dtype,
                )
                comparison = compare_ensembles(
                    generated,
                    references[width],
                    r_min=r_min,
                    r_max=width * r_max_fraction,
                )
                checkpoint_rows.append(
                    _comparison_row(
                        family="checkpoint",
                        condition=checkpoint_file,
                        width=width,
                        comparison=comparison,
                        checkpoint=checkpoint_file,
                        checkpoint_update=metadata["update"],
                        checkpoint_val_loss=metadata["val_loss"],
                        steps=primary_steps,
                    )
                )
                full_comparisons["checkpoints"][
                    f"{checkpoint_file}_W{width}"
                ] = comparison
                if save_samples:
                    np.savez_compressed(
                        output_dir
                        / f"samples_{Path(checkpoint_file).stem}_W{width}.npz",
                        spins=generated,
                    )
                progress.update(1)
            del model
    finally:
        progress.close()

    assessment = _assessment(
        sampler_rows,
        conditional_rows,
        refinement_rows,
        checkpoint_rows,
        primary_steps=primary_steps,
    )
    result = {
        "status": "complete",
        "baseline_output_dir": str(baseline_dir),
        "output_dir": str(output_dir),
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "elapsed_seconds": time.perf_counter() - started,
        "config": config,
        "checkpoint_metadata": checkpoint_metadata,
        "sampler_steps": sampler_rows,
        "conditional_reconstruction": conditional_rows,
        "state_distribution_probe": state_rows,
        "refinement": refinement_rows,
        "checkpoint_comparison": checkpoint_rows,
        "full_comparisons": full_comparisons,
        "assessment": assessment,
    }
    _write_json(output_dir / "diagnostics_result.json", result)
    _write_csv(output_dir / "sampler_steps.csv", sampler_rows)
    _write_csv(
        output_dir / "conditional_reconstruction.csv",
        conditional_rows,
    )
    _write_csv(output_dir / "state_distribution_probe.csv", state_rows)
    _write_csv(output_dir / "refinement.csv", refinement_rows)
    _write_csv(output_dir / "checkpoint_comparison.csv", checkpoint_rows)
    _plot_sampler(sampler_rows, output_dir / "sampler_step_diagnostic.png")
    _plot_conditional(
        conditional_rows,
        output_dir / "conditional_reconstruction_diagnostic.png",
    )
    _plot_refinement(
        refinement_rows,
        output_dir / "refinement_diagnostic.png",
    )
    (output_dir / "STAGE1_1_DIAGNOSTICS_REPORT.md").write_text(
        _render_report(result),
        encoding="utf-8",
    )
    return result


__all__ = [
    "absorbing_sample_with_trace",
    "conditional_absorbing_reconstruct",
    "load_diagnostic_config",
    "random_remask_refine_trace",
    "run_stage1_diagnostics",
]
