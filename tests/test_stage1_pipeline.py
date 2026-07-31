from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from critical_ising.stage1_data import ParentPool, inspect_parent_source
from critical_ising.stage1_metrics import compare_ensembles
from critical_ising.stage1_pipeline import (
    _evaluate_generation,
    _gate_checks,
    _masked_validation,
    _plot_correlation_diagnostic,
    _plot_configuration_examples,
    _plot_parent_crop_mask,
    _plot_training_loss,
    _prepare_validation_batches,
    _write_stage1_report,
)


def _thresholds(value: float) -> dict[str, float]:
    return {
        "max_energy_wasserstein": value,
        "max_magnetization_wasserstein": value,
        "max_abs_magnetization_wasserstein": value,
        "max_binder_absolute_error": value,
        "max_g_relative_l2": value,
        "max_g_connected_relative_l2": value,
        "max_g_axis_relative_l2": value,
        "max_g_diagonal_relative_l2": value,
    }


def test_gate_rejects_global_spin_sign_mode_collapse() -> None:
    rng = np.random.default_rng(71)
    reference = rng.choice((-1, 1), size=(32, 8, 8)).astype(np.int8)
    collapsed = reference.copy()
    magnetization = collapsed.mean(axis=(1, 2))
    collapsed[magnetization < 0] *= -1

    comparison = compare_ensembles(collapsed, reference, r_min=1, r_max=2)
    assert comparison["energy_wasserstein"] == 0.0
    assert comparison["abs_magnetization_wasserstein"] == 0.0
    assert comparison["binder_u4_absolute_error"] == 0.0
    assert comparison["g_relative_l2"] == 0.0

    gates = _gate_checks(comparison, _thresholds(0.05))
    assert not gates["magnetization_wasserstein"]
    assert not gates["g_connected_relative_l2"]
    assert not all(gates.values())


def test_validation_crops_and_masks_are_fixed(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    spins = rng.choice((-1, 1), size=(12, 10, 10)).astype(np.int8)
    path = tmp_path / "parent.npz"
    np.savez_compressed(
        path,
        spins=spins,
        beta=np.float64(0.44068679350977147),
        length=np.int32(10),
        chain=np.int32(0),
        seed=np.uint32(123),
    )
    source = inspect_parent_source(path, source_run="validation", split="val")
    pool = ParentPool([source], seed=999)
    arguments = {
        "widths": [4],
        "batch_sizes": {4: 2},
        "batches_per_width": 1,
        "mask_ratios": [0.25, 0.75, 1.0],
        "seed": 55,
    }
    first = _prepare_validation_batches(pool, **arguments)
    second = _prepare_validation_batches(pool, **arguments)

    assert len(first) == 3
    for left, right in zip(first, second, strict=True):
        for key in (
            "clean",
            "corrupted",
            "mask",
            "sampled_t",
            "realized_mask_ratio",
        ):
            assert torch.equal(left[key], right[key])
    assert torch.equal(first[0]["clean"], first[1]["clean"])
    assert torch.equal(first[1]["clean"], first[2]["clean"])
    assert torch.equal(
        torch.stack([batch["sampled_t"][0] for batch in first]),
        torch.tensor([0.25, 0.75, 1.0]),
    )
    assert first[-1]["mask"].all()


class _ValidationModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self,
        tokens: torch.Tensor,
        mask_ratio: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        del mask_ratio
        logits = torch.zeros(
            (*tokens.shape, 2),
            dtype=torch.float32,
            device=tokens.device,
        )
        return logits + self.anchor


def test_validation_reports_grid_nelbo_and_fixed_n_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    spins = rng.choice((-1, 1), size=(8, 8, 8)).astype(np.int8)
    path = tmp_path / "parent.npz"
    np.savez_compressed(
        path,
        spins=spins,
        beta=np.float64(0.44068679350977147),
        length=np.int32(8),
        chain=np.int32(0),
        seed=np.uint32(456),
    )
    source = inspect_parent_source(path, source_run="validation", split="val")
    batches = _prepare_validation_batches(
        ParentPool([source], seed=1),
        widths=[4],
        batch_sizes={4: 2},
        batches_per_width=1,
        mask_ratios=[0.5, 1.0],
        seed=77,
    )
    metrics = _masked_validation(
        _ValidationModel(),
        batches,
        device=torch.device("cpu"),
        amp_dtype=None,
        objective="nelbo",
        mask_conditioning="sampled_t",
    )
    expected = float(np.log(2.0))
    assert metrics["val_nelbo"] == pytest.approx(
        metrics["val_fixed_n_nelbo"]
    )
    assert metrics["val_loss"] == pytest.approx(metrics["val_nelbo"])
    assert metrics["val_upstream_grid_nelbo"] == pytest.approx(expected)
    assert metrics["val_nelbo"] == pytest.approx(
        expected,
        abs=0.2,
    )


def test_diffusion_sampler_requires_sampled_t_conditioning(
    tmp_path: Path,
) -> None:
    config = {
        "training": {"mask_conditioning": "realized_mask_ratio"},
        "sampling": {"method": "absorbing_diffusion"},
        "evaluation": {},
    }
    with pytest.raises(ValueError, match="conditioned on sampled_t"):
        _evaluate_generation(
            _ValidationModel(),
            {},
            config,
            output_dir=tmp_path,
            device=torch.device("cpu"),
            amp_dtype=None,
            seed=1,
        )


def test_nelbo_validation_accepts_an_all_empty_mask_batch() -> None:
    clean = torch.zeros((2, 2, 2), dtype=torch.long)
    empty = torch.zeros_like(clean, dtype=torch.bool)
    metrics = _masked_validation(
        _ValidationModel(),
        [
            {
                "width": 2,
                "clean": clean,
                "corrupted": clean.clone(),
                "mask": empty,
                "sampled_t": torch.full((2,), 0.5),
                "realized_mask_ratio": torch.zeros(2),
                "grid_index": 0,
            }
        ],
        device=torch.device("cpu"),
        amp_dtype=None,
        objective="nelbo",
        mask_conditioning="sampled_t",
    )
    assert metrics["val_nelbo"] == 0.0
    assert np.isnan(metrics["val_masked_mean_ce"])
    assert np.isnan(metrics["val_upstream_grid_nelbo"])
    assert np.isnan(metrics["val_accuracy"])


def test_report_uses_configured_probe_width(tmp_path: Path) -> None:
    comparison = {
        "energy_wasserstein": 0.1,
        "magnetization_wasserstein": 0.1,
        "abs_magnetization_wasserstein": 0.1,
        "binder_u4_absolute_error": 0.1,
        "g_relative_l2": 0.1,
        "g_connected_relative_l2": 0.1,
        "g_axis_relative_l2": 0.1,
        "g_diagonal_relative_l2": 0.1,
    }
    result = {
        "status": "engineering_gate_fail",
        "environment": {"selected_device": "cpu"},
        "training": {"elapsed_seconds": 1.0},
        "evaluation": {
            "trained_size_results": {
                "8": {
                    "comparison": comparison,
                    "independent_mc_noise_baseline": {"g_relative_l2": 0.01},
                    "gate_pass": False,
                }
            },
            "forward_size_probes": [
                {
                    "width": 16,
                    "status": "pass",
                    "elapsed_seconds": 0.1,
                    "peak_cuda_memory_mb": 1.0,
                }
            ],
        },
    }
    path = tmp_path / "report.md"
    _write_stage1_report(path, result, {"data": {"train_widths": [8]}})
    text = path.read_text(encoding="utf-8")
    assert "$W=16$" in text
    assert "$W=96" not in text


def test_stage1_visualizations_write_png_and_pdf(tmp_path: Path) -> None:
    rng = np.random.default_rng(91)
    reference = rng.choice((-1, 1), size=(8, 10, 10)).astype(np.int8)
    model = rng.choice((-1, 1), size=(8, 10, 10)).astype(np.int8)
    configuration_stem = tmp_path / "configuration_examples"
    _plot_configuration_examples(
        model,
        reference,
        configuration_stem,
        n_examples=3,
        seed=17,
    )

    history: list[dict[str, float | int]] = []
    for update in range(1, 31):
        row: dict[str, float | int] = {
            "update": update,
            "train_loss": 0.7 - 0.01 * update,
        }
        if update in {1, 10, 20, 30}:
            row["val_loss"] = 0.72 - 0.008 * update
        history.append(row)
    loss_stem = tmp_path / "training_loss"
    _plot_training_loss(
        history,
        loss_stem,
        objective="masked_mean",
        smoothing_window=5,
    )

    parent = rng.choice((-1, 1), size=(32, 32)).astype(np.int8)
    mask = rng.random((10, 10)) < 0.5
    parent_stem = tmp_path / "parent_crop_mask"
    _plot_parent_crop_mask(
        parent,
        mask,
        parent_stem,
        top=7,
        left=11,
        sampled_t=0.5,
    )

    correlation_stem = tmp_path / "correlation_diagnostic"
    correlation_reference = np.ones((8, 10, 10), dtype=np.int8)
    _plot_correlation_diagnostic(
        model,
        correlation_reference,
        correlation_stem,
        model_label="test model",
    )

    for stem in (
        configuration_stem,
        loss_stem,
        parent_stem,
        correlation_stem,
    ):
        for suffix in (".png", ".pdf"):
            path = stem.with_suffix(suffix)
            assert path.is_file()
            assert path.stat().st_size > 100
