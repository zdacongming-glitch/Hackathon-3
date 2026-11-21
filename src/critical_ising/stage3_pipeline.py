"""Train and evaluate the multi-width, spatial-RoPE Stage 3 experiment."""

from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from .masked_generation import _reverse_time_grid, absorbing_diffusion_sample, corrupt_tokens
from .masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
from .stage1_data import ParentPool, tokens_to_spins
from .stage1_metrics import compare_ensembles, open_two_point_correlation
from .stage1_pipeline import (
    _amp_dtype, _audit_train_source_ess, _autocast, _discover_stage1_sources,
    _parent_subset_manifest, _plot_training_loss, _resolve_device, _sampling_repeat_plan,
    _set_seed, _sha256_file, _source_manifest, _train, _write_history, _write_json,
    load_stage1_config, stage1_environment_report,
)
from .stage2_metrics import low_k_structure_metrics, tail_correlation_metrics
from .stage2_pipeline import _is_cuda_oom, _plot_configurations, _plot_correlations, _write_csv
from .stage3_attention import AttentionDistanceProbe, attention_decay_fits, plot_attention


def load_stage3_config(path: Path, root: Path) -> dict[str, Any]:
    """Apply Stage 3 overrides to the declared Stage 1 model/training recipe."""
    overrides = load_stage1_config(path)
    config = load_stage1_config(root / overrides["stage1_config"])
    # Only inherit the baseline sections actually reused by this protocol.
    for section in ("data", "model", "training", "sampling"):
        overrides[section] = {**config[section], **overrides.get(section, {})}
    return overrides


def evaluation_conditions(
    config: dict[str, Any], widths: list[int] | None, same_scale_control: bool
) -> list[tuple[int, float, str]]:
    trained = config["data"]["train_widths"]
    evaluation = config["evaluation"]
    unseen = evaluation["extrapolation_widths"]
    all_widths = trained + unseen
    if not trained or not unseen or len(set(all_widths)) != len(all_widths):
        raise ValueError("Stage 3 requires distinct training and extrapolation widths")
    if min(unseen) <= max(trained) or max(unseen) > config["data"]["parent_length"]:
        raise ValueError("extrapolation widths must exceed training widths and fit the parent")
    if widths is not None and set(widths).difference(all_widths):
        raise ValueError("requested evaluation widths must be in the Stage 3 protocol")
    validation_scale = float(config["model"]["rope_coordinate_scale"])
    test_scale = float(evaluation["extrapolation_scale"])
    if not math.isfinite(test_scale) or test_scale <= 0:
        raise ValueError("extrapolation_scale must be finite and positive")
    if evaluation["r_min"] < 1 or not 0 < evaluation["r_max_fraction"] <= 0.5:
        raise ValueError("invalid correlation distance window")
    if math.floor(min(trained) * evaluation["r_max_fraction"]) < evaluation["r_min"]:
        raise ValueError("the smallest training width has an empty correlation window")
    conditions = []
    for width in all_widths:
        if widths is not None and width not in widths:
            continue
        if width in trained:
            conditions.append((width, validation_scale, "val"))
        else:
            conditions.append((width, test_scale, "test"))
            if same_scale_control and validation_scale != test_scale:
                conditions.append((width, validation_scale, "test"))
    return conditions


def build_rope_scale_schedule(
    scales: list[float], n_widths: int, updates: int, accumulation_steps: int, seed: int,
) -> np.ndarray:
    """Randomize complete scale blocks separately for each round-robin width."""
    if min(n_widths, updates, accumulation_steps) < 1:
        raise ValueError("width count, updates and accumulation steps must be positive")
    if (not scales or len(set(scales)) != len(scales)
            or any(not math.isfinite(scale) or scale <= 0 for scale in scales)):
        raise ValueError("training RoPE scales must be unique, finite and positive")
    rng = np.random.default_rng(seed)
    total = updates * accumulation_steps
    rounds = math.ceil(total / n_widths)
    values = np.empty((rounds, n_widths), dtype=np.float64)
    for start in range(0, rounds, len(scales)):
        size = min(len(scales), rounds - start)
        for width_index in range(n_widths):
            values[start:start + size, width_index] = rng.permutation(scales)[:size]
    return values.ravel()[:total].reshape(updates, accumulation_steps)


def _train_stage3(model, sources, config, *, device, amp_dtype, root, output_dir):
    data = config["data"]
    seed = int(config["seed"])
    minimum_ess = data.get("minimum_train_slow_ess")
    if minimum_ess is not None:
        audit = _audit_train_source_ess(root, sources["train"])
        audit["minimum_required"] = minimum_ess
        audit["passed"] = audit["total_conservative_slow_ess"] >= minimum_ess
        _write_json(output_dir / "train_source_ess.json", audit)
        if not audit["passed"]:
            raise ValueError("Stage 3 training source ESS gate failed; see train_source_ess.json")
    train_pool = ParentPool(
        sources["train"], seed=seed, augment_d4=True, global_spin_flip=True,
        parent_limit=data.get("train_parent_limit"),
        parent_subset_seed=data.get("train_parent_subset_seed", seed + 17),
    )
    val_pool = ParentPool(sources["val"], seed=seed + 1)
    _write_json(output_dir / "train_parent_subset.json", _parent_subset_manifest(train_pool))
    training = config["training"]
    widths = data["train_widths"]
    scales = training.get("rope_coordinate_scales")
    schedule = None
    if scales is not None:
        schedule = build_rope_scale_schedule(
            scales, len(widths), training["max_updates"],
            training["gradient_accumulation_steps"], training["rope_scale_schedule_seed"],
        )
        _write_csv(output_dir / "rope_scale_group_counts.csv", [
            {
                "width": width,
                "rope_scale": scale,
                "microbatches": int(np.count_nonzero(schedule.ravel()[i::len(widths)] == scale)),
            }
            for i, width in enumerate(widths) for scale in scales
        ])
    history, summary = _train(
        model, train_pool, val_pool, config, device=device, amp_dtype=amp_dtype,
        output_dir=output_dir, seed=seed, stage_label="Stage 3", rope_scale_schedule=schedule,
    )
    _write_history(output_dir / "training_history.csv", history)
    _write_json(output_dir / "training_history.json", history)
    _plot_training_loss(
        history, output_dir / "figures" / "stage3_training_loss",
        objective=summary["loss_objective"], stage_label="Stage 3",
    )
    return summary


def _generate(model, *, width, config, probe, device, amp_dtype):
    sampling = config["sampling"]
    evaluation = config["evaluation"]
    seed = int(config["seed"]) + 10_000 + width
    count = int(evaluation["sample_count"])
    batch_size = int(evaluation["batch_size_by_width"][str(width)])
    if count < 2 or batch_size < 1:
        raise ValueError("generation needs at least two samples and a positive batch size")
    steps = int(sampling["steps"])
    schedule = sampling.get("time_schedule", "cosine")
    time_grid = sampling.get("time_grid")
    grid = _reverse_time_grid(steps, schedule=schedule, time_grid=time_grid)
    planned_times = sorted({
        min(grid[:-1], key=lambda t: abs(t - requested))
        for requested in config["attention"]["t_grid"]
    }, reverse=True)
    pending_times = {float(np.float32(t)): t for t in planned_times}

    def first_batch_model(tokens, mask_ratio):
        t = pending_times.pop(float(mask_ratio[0]), None) if pending_times else None
        if t is None:
            return model(tokens, mask_ratio=mask_ratio)
        # Probe one field from the first sample batch at each selected reverse time.
        with probe.capture(model, tokens[:1], source="reverse sampler", t=t):
            return model(tokens, mask_ratio=mask_ratio)

    repeats = _sampling_repeat_plan(
        total_count=count, repeat_count=int(sampling["seed_repeats"]), base_seed=seed,
        seed_stride=int(sampling.get("seed_stride", 1000003)),
    )
    parts = []
    with tqdm(total=count, desc=f"Stage 3 W={width}, scale={model.config.rope_coordinate_scale:g}",
              unit="sample", disable=None if evaluation.get("progress_bar", True) else True) as progress:
        for repeat in repeats:
            for start in range(0, repeat["count"], batch_size):
                size = min(batch_size, repeat["count"] - start)
                denoiser = first_batch_model if not parts and probe is not None else model
                with _autocast(device, amp_dtype):
                    tokens = absorbing_diffusion_sample(
                        denoiser, (size, width, width), steps=steps, schedule=schedule,
                        time_grid=time_grid, temperature=float(sampling["temperature"]),
                        seed=repeat["seed"] + start, device=device,
                    )
                parts.append(tokens.cpu().numpy().astype(np.uint8, copy=False))
                progress.update(size)
    return tokens_to_spins(np.concatenate(parts)), repeats, planned_times


@torch.inference_mode()
def _evaluate_condition(
    model, *, width, scale, split, target_pool, control_pool, config, out, device, amp_dtype
):
    started = time.perf_counter()
    seed = int(config["seed"])
    evaluation, attention = config["evaluation"], config["attention"]
    count = int(evaluation["sample_count"])
    target = target_pool.fixed_evaluation_crops(
        crop_size=width, seed=seed + 20_000 + width, max_parents=count,
    )
    control = control_pool.fixed_evaluation_crops(
        crop_size=width, seed=seed + 25_000 + width, max_parents=count,
    )
    if min(len(target), len(control)) < count:
        raise ValueError(f"W={width} requires {count} parent fields per reference ensemble")
    reference, independent_mc = map(tokens_to_spins, (target.tokens, control.tokens))
    probe = AttentionDistanceProbe(
        width=width, coordinate_scale=scale, seed=seed + 30_000 + width,
        queries=int(attention["queries_per_field"]), chunk_size=int(attention["query_chunk_size"]),
    ) if attention.get("enabled", True) else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    generated, repeats, planned_times = _generate(
        model, width=width, config=config, probe=probe, device=device, amp_dtype=amp_dtype,
    )

    r_min = int(evaluation["r_min"])
    r_max = math.floor(width * evaluation["r_max_fraction"])
    r_seen = max(config["data"]["train_widths"]) // 2
    curves = {
        name: open_two_point_correlation(samples) for name, samples in (
            ("model", generated), ("reference", reference), ("independent_mc", independent_mc)
        )
    }
    _plot_correlations(
        width=width, **curves, r_seen=r_seen, tail_r_max=r_max,
        model_label="Stage 3 generation", title=f"Stage 3 correlations | W={width} | RoPE scale={scale:g}",
        stem=out / "correlation",
    )
    _plot_configurations(
        generated, reference, width=width, count=int(evaluation["configuration_examples"]),
        stem=out / "configurations", model_label="Stage 3 generation",
    )
    np.savez_compressed(
        out / "samples.npz", generated=generated, reference=reference, independent_mc=independent_mc,
        target_parent_indices=target.parent_indices, target_source_keys=target.source_keys,
        target_top=target.top, target_left=target.left, control_parent_indices=control.parent_indices,
        control_source_keys=control.source_keys, control_top=control.top, control_left=control.left,
    )
    _write_csv(out / "correlation.csv", [
        {
            "r": int(r),
            **{f"{name}_{key}": curve[key][i] for name, curve in curves.items()
               for key in ("correlation_raw", "correlation_connected")},
        }
        for i, r in enumerate(curves["reference"]["r"])
    ])

    attention_rows = []
    if probe is not None:
        mc_indices = np.random.default_rng(seed + 33_000 + width).choice(
            count, min(count, int(attention["mc_fields"])), replace=False,
        )
        generator = torch.Generator(device=device).manual_seed(seed + 35_000 + width)
        for t in attention["t_grid"]:
            for index in mc_indices:
                clean = torch.from_numpy(target.tokens[index:index + 1]).long().to(device)
                corrupted, _ = corrupt_tokens(
                    clean, t, ensure_at_least_one=False, generator=generator,
                )
                with probe.capture(model, corrupted, source="masked MC", t=t), _autocast(device, amp_dtype):
                    model(corrupted, mask_ratio=t)
        attention_rows = probe.rows()
        fits = attention_decay_fits(attention_rows, int(attention["fit_r_min"]), r_max)
        _write_csv(out / "attention_by_distance.csv", attention_rows)
        _write_csv(out / "attention_decay_fits.csv", fits)
        plot_attention(attention_rows, width=width, scale=scale, r_max=r_max, stem=out / "attention")

    result = {
        "status": "completed", "width": width, "rope_scale": scale, "reference_split": split,
        "coordinate_span_per_axis": scale * (width - 1), "count_per_ensemble": count,
        "model_vs_mc": compare_ensembles(generated, reference, r_min=r_min, r_max=r_max),
        "mc_vs_mc": compare_ensembles(independent_mc, reference, r_min=r_min, r_max=r_max),
        "tail_model_vs_mc": tail_correlation_metrics(
            curves["model"], curves["reference"], r_seen=r_seen, r_max=r_max,
        ),
        "tail_mc_vs_mc": tail_correlation_metrics(
            curves["independent_mc"], curves["reference"], r_seen=r_seen, r_max=r_max,
        ),
        "low_k_model_vs_mc": low_k_structure_metrics(generated, reference, k_max_index=4),
        "low_k_mc_vs_mc": low_k_structure_metrics(independent_mc, reference, k_max_index=4),
        "sampling_repeats": repeats,
        "attention": {
            "enabled": probe is not None,
            "reverse_times_planned": planned_times if probe is not None else [],
            "reverse_times_observed": sorted(
                {row["t"] for row in attention_rows if row["source"] == "reverse sampler"}
            ),
        },
        "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda" else None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return result


def run_stage3(
    config: dict[str, Any], root: Path, *, phase: str, widths: list[int] | None = None,
    same_scale_control: bool = False,
) -> dict[str, Any]:
    conditions = evaluation_conditions(config, widths, same_scale_control)
    output = (root / config["output_dir"]).resolve()
    if output.parent != (root / "outputs").resolve() or not output.name.startswith("stage3_"):
        raise ValueError("Stage 3 output_dir must be an outputs/stage3_* directory")
    if (config["sampling"]["method"] != "absorbing_diffusion"
            or config["training"]["mask_conditioning"] != "sampled_t"):
        raise ValueError("Stage 3 requires the Stage 1 absorbing sampler and sampled_t conditioning")
    attention = config["attention"]
    if attention.get("enabled", True) and (
        not attention["t_grid"] or len(set(attention["t_grid"])) != len(attention["t_grid"])
        or any(not 0 < t <= 1 for t in attention["t_grid"])
        or min(attention[key] for key in ("mc_fields", "queries_per_field", "query_chunk_size",
                                         "fit_r_min")) < 1
    ):
        raise ValueError("invalid Stage 3 attention settings")
    (output / "figures").mkdir(parents=True, exist_ok=True)
    snapshot = output / "training_protocol.json"
    training_protocol = {key: config[key] for key in ("seed", "data", "model", "training")}
    if phase == "evaluate" and load_stage1_config(snapshot) != training_protocol:
        raise ValueError("current training settings differ from the saved Stage 3 protocol")
    seed = int(config["seed"])
    _set_seed(seed)
    device = _resolve_device(config["training"]["device"])
    amp_dtype = _amp_dtype(config["training"]["amp_dtype"], device)
    sources = _discover_stage1_sources(root, config["data"])
    if len(sources["test"]) < 4:
        raise ValueError("Stage 3 requires four independent test chains")
    model_config = MaskedTransformerConfig(**config["model"])
    train_scales = config["training"].get(
        "rope_coordinate_scales", [model_config.rope_coordinate_scale]
    )
    if not train_scales:
        raise ValueError("train_rope_scales must not be empty")
    model = MaskedSpinTransformer(model_config).to(device)
    result: dict[str, Any] = {
        "status": "running", "output_dir": str(output), "phase": phase,
        "trained_widths": config["data"]["train_widths"],
        "train_rope_scales": train_scales,
        "validation_rope_scale": model_config.rope_coordinate_scale,
        "train_max_coordinate_span": max(train_scales) * (
            max(config["data"]["train_widths"]) - 1
        ),
        "environment": stage1_environment_report(device, model), "conditions": {},
        "sampling_config": config["sampling"],
        "attention_config": attention,
        "evaluation_config": config["evaluation"],
    }
    if len(train_scales) == 1:
        result["train_rope_scale"] = train_scales[0]
    _write_json(output / "source_manifest.json", _source_manifest(sources, root))
    if phase != "evaluate":
        result["training"] = _train_stage3(
            model, sources, config, device=device, amp_dtype=amp_dtype, root=root, output_dir=output,
        )
        _write_json(output / "training_summary.json", result["training"])
        _write_json(snapshot, training_protocol)
    else:
        result["training"] = load_stage1_config(output / "training_summary.json")
    if phase == "train":
        result["status"] = "trained"
        _write_json(output / "stage3_result.json", result)
        return result

    checkpoint_path = output / "checkpoint_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model_config"] != asdict(model_config):
        raise ValueError("checkpoint model_config differs from the Stage 3 training protocol")
    result["checkpoint"] = {"update": checkpoint["update"], "sha256": _sha256_file(checkpoint_path)}
    result_path = output / "stage3_result.json"
    if phase == "evaluate" and result_path.is_file():
        previous = load_stage1_config(result_path)
        comparison_keys = ("checkpoint", "sampling_config", "attention_config", "evaluation_config")
        if all(previous.get(key) == result[key] for key in comparison_keys):
            result["conditions"] = previous["conditions"]
    result["requested_conditions"] = [f"W{width}_s{scale}" for width, scale, _ in conditions]
    val_pool = ParentPool(sources["val"], seed=seed + 1)
    test_pool = ParentPool(sources["test"][:2], seed=seed + 3000)
    control_pool = ParentPool(sources["test"][2:], seed=seed + 4000)
    del model
    for width, scale, split in conditions:
        name = f"W{width}_s{scale}"
        condition_dir = output / "evaluation" / name
        condition_dir.mkdir(parents=True, exist_ok=True)
        model = MaskedSpinTransformer(replace(model_config, rope_coordinate_scale=scale)).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval().requires_grad_(False)
        print(f"Stage 3 W={width}, RoPE scale={scale:g}, reference={split}", flush=True)
        try:
            item = _evaluate_condition(
                model, width=width, scale=scale, split=split,
                target_pool=val_pool if split == "val" else test_pool, control_pool=control_pool,
                config=config, out=condition_dir, device=device, amp_dtype=amp_dtype,
            )
        except RuntimeError as exc:
            if not _is_cuda_oom(exc, device):
                raise
            item = {"status": "oom", "width": width, "rope_scale": scale,
                    "reference_split": split, "error": str(exc)}
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        _write_json(condition_dir / "result.json", item)
        result["conditions"][name] = item
        _write_json(result_path, result)
    result["status"] = (
        "completed" if all(
            result["conditions"][name]["status"] == "completed"
            for name in result["requested_conditions"]
        )
        else "incomplete"
    )
    _write_json(result_path, result)
    _write_csv(output / "stage3_summary.csv", [
        {
            "width": item["width"], "rope_scale": item["rope_scale"], "status": item["status"],
            "reference_split": item["reference_split"],
            "g_rel_l2": item.get("model_vs_mc", {}).get("g_relative_l2"),
            "gc_rel_l2": item.get("model_vs_mc", {}).get("g_connected_relative_l2"),
            "mc_gc_rel_l2": item.get("mc_vs_mc", {}).get("g_connected_relative_l2"),
            "tail_gc_rel_l2": item.get("tail_model_vs_mc", {}).get("g_connected_relative_l2"),
            "model_tail_eta": (item.get("tail_model_vs_mc", {}).get("model_eta_fit") or {}).get("eta"),
        }
        for item in result["conditions"].values()
    ])
    return result
