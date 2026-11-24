#!/usr/bin/env python
"""Run Stage 3's frozen-width, fixed-multiplier and reverse-sampling controls."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".matplotlib"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from critical_ising.masked_transformer import MaskedSpinTransformer, MaskedTransformerConfig
from critical_ising.stage1_data import spins_to_tokens
from critical_ising.stage1_metrics import (
    binder_cumulant, normalized_relative_l2, open_boundary_energy, open_two_point_correlation,
)
from critical_ising.stage1_pipeline import _amp_dtype, _autocast, _resolve_device, _sha256_file, _write_json
from critical_ising.stage2_metrics import low_k_structure_metrics
from critical_ising.stage2_pipeline import _write_csv
from critical_ising.stage3_pipeline import _generate, load_stage3_config
from critical_ising.wolff import BETA_CRITICAL

MODELS = {
    "fixed_0.3": "stage3_multiscale",
    "fixed_1": "stage3_fixed_rope_1",
    "grouped": "stage3_rope_scale_groups",
}
TEMPERATURES = (0.025, 0.05, 0.1, 0.195, 0.2, 0.3, 0.5)


def center_crop(samples, width):
    start = (samples.shape[1] - width) // 2
    return samples[:, start:start + width, start:start + width]


def metrics(samples, reference, baseline_curve, windows):
    correlation = open_two_point_correlation(samples)
    magnetization = samples.mean(axis=(1, 2))
    energy = open_boundary_energy(samples)
    row = {
        "n": len(samples),
        "mean_m": magnetization.mean(),
        "mean_abs_m": np.abs(magnetization).mean(),
        "mean_m2": (magnetization**2).mean(),
        "mean_m4": (magnetization**4).mean(),
        "fraction_negative_m": (magnetization < 0).mean(),
        "mean_energy": energy.mean(),
        "binder": binder_cumulant(magnetization),
        "low_k_rel_l2": low_k_structure_metrics(samples, reference, k_max_index=4)["relative_l2"],
    }
    for name, lo, hi in windows:
        mask = (correlation["r"] >= lo) & (correlation["r"] <= hi)
        raw = correlation["correlation_raw"][mask]
        ref_raw = baseline_curve["correlation_raw"][mask]
        ref_connected = baseline_curve["correlation_connected"][mask]
        row[f"raw_error_{name}"] = normalized_relative_l2(raw, ref_raw)
        row[f"connected_error_{name}"] = normalized_relative_l2(
            correlation["correlation_connected"][mask], ref_connected,
        )
        row[f"flip_paired_error_{name}"] = normalized_relative_l2(raw, ref_connected)
    return row, correlation, magnetization, energy


def load_frozen(path, scale, device):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["update"] != 50_000:
        raise ValueError(f"Expected a 50k final checkpoint: {path}")
    architecture = replace(MaskedTransformerConfig(**payload["model_config"]), rope_coordinate_scale=scale)
    model = MaskedSpinTransformer(architecture).to(device)
    model.load_state_dict(payload["model_state"])
    return model.eval().requires_grad_(False)


def sample_condition(name, width, scale, count, steps, config, output, device, amp_dtype):
    run = ROOT / "outputs" / MODELS[name]
    checkpoint = run / "checkpoint_final.pt"
    destination = output / "samples" / f"{name}_W{width}_s{scale}_steps{steps}_n{count}.npz"
    manifest = {
        "checkpoint_sha256": _sha256_file(checkpoint),
        "width": width, "scale": scale, "count": count, "steps": steps,
        "seed": config["seed"], "sampler": config["sampling"],
        "batch_size": config["evaluation"]["batch_size_by_width"][str(width)],
    }
    encoded = json.dumps(manifest, sort_keys=True)
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as data:
            if str(data["manifest"]) != encoded:
                raise ValueError(f"Sample cache metadata differs: {destination}")
            return data["generated"]
    saved = run / "evaluation" / f"W{width}_s{scale}" / "samples.npz"
    saved_result = run / "stage3_result.json"
    generated = None
    if saved.is_file() and saved_result.is_file() and count == 256 and steps == 64:
        archived = json.loads(saved_result.read_text(encoding="utf-8"))
        old_protocol = json.loads((run / "training_protocol.json").read_text(encoding="utf-8"))
        if (
            archived["checkpoint"]["update"] == 50_000
            and archived["checkpoint"]["sha256"] == _sha256_file(run / "checkpoint_best.pt")
            and old_protocol["seed"] == config["seed"]
            and archived["sampling_config"] == config["sampling"]
            and archived["evaluation_config"]["batch_size_by_width"][str(width)] == manifest["batch_size"]
            and f"W{width}_s{scale}" in archived["conditions"]
        ):
            best = torch.load(run / "checkpoint_best.pt", weights_only=True, map_location="cpu")["model_state"]
            final = torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state"]
            if best.keys() == final.keys() and all(torch.equal(best[k], final[k]) for k in best):
                with np.load(saved, allow_pickle=False) as data:
                    if data["generated"].shape == (count, width, width):
                        generated = data["generated"]
    if generated is None:
        cfg = copy.deepcopy(config)
        cfg["sampling"]["steps"] = steps
        cfg["sampling"]["seed_repeats"] = min(count, cfg["sampling"]["seed_repeats"])
        cfg["evaluation"]["sample_count"] = count
        model = load_frozen(checkpoint, scale, device)
        started = time.perf_counter()
        print(f"Generating {name}, W={width}, s={scale}, steps={steps}, n={count}", flush=True)
        with torch.inference_mode():
            generated, _, _ = _generate(
                model, width=width, config=cfg, probe=None, device=device, amp_dtype=amp_dtype,
            )
        print(f"Generated {destination.stem} in {time.perf_counter() - started:.0f}s", flush=True)
    else:
        print(f"Reused verified samples for {destination.stem}", flush=True)
    np.savez_compressed(destination, generated=generated, manifest=encoded)
    return generated


@torch.inference_mode()
def gibbs_probe(name, width, scale, reference, device, amp_dtype):
    model = load_frozen(ROOT / "outputs" / MODELS[name] / "checkpoint_final.pt", scale, device)
    rng = torch.Generator(device=device).manual_seed(271829 + width)
    inputs = torch.from_numpy(spins_to_tokens(reference)).long().to(device)
    spins = (2 * inputs - 1).float()
    field = spins[:, :-2, 1:-1] + spins[:, 2:, 1:-1] + spins[:, 1:-1, :-2] + spins[:, 1:-1, 2:]
    exact = (2 * BETA_CRITICAL * field).sigmoid()
    # Nested, shared mask realizations across t, recipe and inference scale.
    uniforms = torch.rand(inputs.shape, generator=rng, device=device)
    rows = []
    for t in TEMPERATURES:
        mask = uniforms < t
        eligible = (
            mask[:, 1:-1, 1:-1] & ~mask[:, :-2, 1:-1] & ~mask[:, 2:, 1:-1]
            & ~mask[:, 1:-1, :-2] & ~mask[:, 1:-1, 2:]
        )
        observed = inputs.masked_fill(mask, model.config.mask_token)
        logits = []
        for sample in observed.split(1):
            with _autocast(device, amp_dtype):
                logits.append(model(sample, mask_ratio=t)[0, 1:-1, 1:-1].float())
        logits = torch.stack(logits)[eligible]
        probability = logits.softmax(-1)[:, 1]
        target = exact[eligible]
        targets = torch.stack((1 - target, target), dim=-1)
        kl = F.kl_div(logits.log_softmax(-1), targets, reduction="batchmean")
        rows.append({
            "recipe": name, "width": width, "scale": scale, "t": t, "sites": int(eligible.sum()),
            "fields": len(reference), "probability_mae": float((probability - target).abs().mean()),
            "kl_exact_to_model": float(kl),
        })
    return rows


def plot_comparison(output, curves, signed, probes):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    colors = {"fixed_0.3": "#8e44ad", "fixed_1": "#2271b3", "grouped": "#cc5500", "MC": "#222222"}
    for name, cor in curves.items():
        for ax, key in zip(axes[0], ("correlation_raw", "correlation_connected"), strict=True):
            radius = cor["r"][1:]
            ax.plot(radius, cor[key][1:], color=colors[name], label=name, linewidth=2)
    axes[0, 0].set_title("Raw two-point correlation")
    axes[0, 1].set_title("Connected two-point correlation")
    for ax in axes[0]:
        ax.axvline(32, color="0.8", linestyle=":", zorder=0)
        ax.set(xlabel="Lattice distance", xscale="log")
        ax.legend(frameon=False)
    for name, values in signed.items():
        axes[1, 0].hist(values, bins=np.linspace(-1, 1, 26), histtype="step", density=True,
                        color=colors[name], linewidth=2, label=name)
    axes[1, 0].set(xlabel="Configuration magnetization", ylabel="Density", title="Signed magnetization")
    for name in MODELS:
        subset = sorted((r for r in probes if r["recipe"] == name and r["width"] == 128 and r["scale"] == 1),
                        key=lambda r: r["t"])
        if subset:
            axes[1, 1].plot([r["t"] for r in subset], [r["probability_mae"] for r in subset],
                            "o-", color=colors[name], label=name)
    axes[1, 1].axvline(0.2, color="0.5", linestyle=":")
    axes[1, 1].set(xlabel="Mask probability t", ylabel="Mean absolute error", title="Exact local Gibbs probe")
    fig.suptitle("Stage 3 frozen controls | W=128, RoPE scale=1")
    fig.savefig(output / "W128_comparison.png", dpi=170)
    plt.close(fig)


def plot_steps(output, rows):
    rows = sorted(rows, key=lambda r: r["steps"])
    fig, ax = plt.subplots(figsize=(6.3, 3.6), constrained_layout=True)
    for key, name in (("raw_error_main", "Raw, r=2–32"), ("connected_error_main", "Connected, r=2–32"),
                      ("raw_error_far", "Raw, r=33–64")):
        ax.plot([r["steps"] for r in rows], [100 * r[key] for r in rows], "o-", label=name)
    ax.set(xlabel="Reverse sampling steps", ylabel="Relative L2 error (%)", title="Grouped model | W=128, s=1")
    ax.set_xticks([r["steps"] for r in rows])
    ax.legend(frameon=False)
    fig.savefig(output / "W128_sampler_steps.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/stage3_controls")
    parser.add_argument("--smoke", action="store_true", help="Check the probe and plots on small data.")
    args = parser.parse_args()
    output = (ROOT / args.run_dir).resolve()
    if output.parent != (ROOT / "outputs").resolve() or not output.name.startswith("stage3_controls"):
        parser.error("--run-dir must be a stage3_controls directory under outputs")
    (output / "samples").mkdir(parents=True, exist_ok=True)
    cfg = load_stage3_config(ROOT / "configs/stage3_multiscale.json", ROOT)
    device = _resolve_device(cfg["training"]["device"])
    amp_dtype = _amp_dtype(cfg["training"]["amp_dtype"], device)
    ref_file = ROOT / "outputs" / MODELS["grouped"] / "evaluation" / "W128_s1.0" / "samples.npz"
    with np.load(ref_file, allow_pickle=False) as data:
        test128, control128 = data["reference"], data["independent_mc"]
    if args.smoke:
        small = center_crop(test128[:4], 8)
        probes = gibbs_probe("grouped", 8, 1.0, small, device, amp_dtype)
        _write_csv(output / "gibbs_calibration.csv", probes)
        _, curve, signed, _ = metrics(small, small, open_two_point_correlation(small), [("main", 2, 4)])
        plot_comparison(output, {"MC": curve}, {"MC": signed}, probes)
        return

    refs = {96: center_crop(test128, 96), 128: test128}
    controls = {96: center_crop(control128, 96), 128: control128}
    np.savez_compressed(output / "matched_mc.npz", reference128=test128, independent128=control128)
    windows = {96: [("common", 2, 24), ("main", 2, 24), ("far", 25, 48)],
               128: [("common", 2, 24), ("main", 2, 32), ("far", 33, 64)]}
    ref_curves = {width: open_two_point_correlation(reference) for width, reference in refs.items()}
    main_rows, marginal_rows, probes, step_rows = [], [], [], []
    model_curves, model_signed, all_energy = {}, {}, {}
    seeds_per_repeat = 256 // cfg["sampling"]["seed_repeats"]
    # Same 16 seeds per repeat as this subset of the 256-sample run.
    paired_indices = np.concatenate([np.arange(i, i + 16) for i in range(0, 256, seeds_per_repeat)])
    for width in refs:
        item, *_ = metrics(controls[width], refs[width], ref_curves[width], windows[width])
        main_rows.append({"recipe": "MC", "width": width, "scale": "", "steps": "", **item})
    for name in MODELS:
        for scale in (1.0, 0.3):
            pair = {}
            for width in (128, 96):
                pair[width] = sample_condition(name, width, scale, 256, 64, cfg, output, device, amp_dtype)
                item, curve, signed, energy = metrics(pair[width], refs[width], ref_curves[width], windows[width])
                main_rows.append({"recipe": name, "width": width, "scale": scale, "steps": 64, **item})
                _write_csv(output / "width_scale_metrics.csv", main_rows)
                all_energy[f"{name}_W{width}_s{scale}"] = np.column_stack((signed, energy))
                if width == 128 and scale == 1:
                    model_curves[name], model_signed[name] = curve, signed
                probes.extend(gibbs_probe(name, width, scale, refs[width][:32], device, amp_dtype))
                _write_csv(output / "gibbs_calibration.csv", probes)
            cropped = center_crop(pair[128], 96)
            for label, dataset, truth in (("direct_96_vs_MC", pair[96], refs[96]),
                                          ("center_96_vs_MC", cropped, refs[96]),
                                          ("center_96_vs_direct", cropped, pair[96])):
                item, *_ = metrics(dataset, truth, open_two_point_correlation(truth), windows[96])
                marginal_rows.append({"recipe": name, "scale": scale, "comparison": label, **item})
            _write_csv(output / "center_crop_metrics.csv", marginal_rows)
            if name == "grouped" and scale == 1:
                reference = test128[paired_indices]
                for steps in (64, 128, 256):
                    generated = pair[128][paired_indices] if steps == 64 else sample_condition(
                        name, 128, scale, len(paired_indices), steps, cfg, output, device, amp_dtype,
                    )
                    item, *_ = metrics(generated, reference, open_two_point_correlation(reference), windows[128])
                    step_rows.append({"recipe": name, "width": 128, "scale": scale, "steps": steps, **item})
                    _write_csv(output / "sampler_step_metrics.csv", step_rows)
    model_curves["MC"], model_signed["MC"] = ref_curves[128], test128.mean(axis=(1, 2))
    np.savez_compressed(output / "magnetization_energy.npz", **all_energy)
    plot_comparison(output, model_curves, model_signed, probes)
    plot_steps(output, step_rows)
    _write_json(output / "status.json", {
        "status": "completed", "matched_final_update": 50_000, "widths": [96, 128],
        "model_conditions": len(main_rows) - 2, "marginal_comparisons": len(marginal_rows),
        "gibbs_conditions": len(probes), "sampler_steps": [64, 128, 256],
    })
    print(f"Stage 3 controls complete: {output}", flush=True)


if __name__ == "__main__":
    main()
