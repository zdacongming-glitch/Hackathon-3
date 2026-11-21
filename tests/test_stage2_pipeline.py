from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from critical_ising.masked_transformer import MaskedTransformerConfig
from critical_ising.stage2_pipeline import _validate_checkpoint, validate_stage2_config


def _stage1_config() -> dict:
    return {
        "data": {
            "parent_length": 64,
            "train_widths": [8, 12],
        },
        "model": {
            "n_layer": 1,
            "n_head": 4,
            "n_embd": 32,
            "dropout": 0.0,
            "bias": True,
            "mlp_ratio": 4,
            "rope_base": 10000.0,
        },
        "training": {
            "loss_objective": "nelbo",
            "mask_conditioning": "sampled_t",
        },
        "sampling": {
            "method": "absorbing_diffusion",
            "steps": 8,
            "temperature": 1.0,
            "confidence_noise_scale": 1.0,
            "time_schedule": "cosine",
        },
    }


def _stage2_config() -> dict:
    return {
        "seed": 7,
        "output_dir": "outputs/test_stage2",
        "stage1_config": "configs/test_stage1.json",
        "evaluation": {
            "test_widths": [12, 16, 24],
            "n_generated_by_width": {"12": 4, "16": 4, "24": 4},
            "batch_size_by_width": {"12": 2, "16": 1, "24": 1},
            "reference_parent_count_by_width": {"12": 4, "16": 4, "24": 4},
            "r_min": 1,
            "r_seen": 3,
            "tail_max_fraction": 0.25,
            "low_k_max_index": 3,
            "seed_repeats": 2,
            "seed_stride": 101,
        },
    }


def test_stage2_config_requires_training_width_control_and_ood_width() -> None:
    normalized = validate_stage2_config(_stage2_config(), _stage1_config())
    assert normalized["maximum_train_width"] == 12
    assert normalized["widths"] == [12, 16, 24]
    assert normalized["continue_after_oom"] is False


def test_stage2_config_rejects_sampler_override() -> None:
    config = _stage2_config()
    config["sampling"] = {"steps": 1}
    with pytest.raises(ValueError, match="contain only"):
        validate_stage2_config(config, _stage1_config())


def test_stage2_config_rejects_nonconfirming_shape_list() -> None:
    config = _stage2_config()
    config["evaluation"]["test_widths"] = [8, 12]
    config["evaluation"]["n_generated_by_width"] = {"8": 4, "12": 4}
    config["evaluation"]["batch_size_by_width"] = {"8": 1, "12": 1}
    config["evaluation"]["reference_parent_count_by_width"] = {"8": 4, "12": 4}
    with pytest.raises(ValueError, match="above the training range"):
        validate_stage2_config(config, _stage1_config())


def test_checkpoint_must_match_declared_stage1_model() -> None:
    stage1 = _stage1_config()
    model_config = MaskedTransformerConfig(**stage1["model"])
    checkpoint = {
        "model_state": {"dummy": torch.tensor(1.0)},
        "model_config": asdict(model_config),
        "update": 42,
        "val_loss": 0.2,
        "loss_objective": "nelbo",
        "mask_conditioning": "sampled_t",
    }
    manifest = _validate_checkpoint(checkpoint, stage1)
    assert manifest["update"] == 42
    assert manifest["sampler"]["steps"] == 8

    del checkpoint["model_config"]["rope_coordinate_scale"]
    assert _validate_checkpoint(checkpoint, stage1)["model_config"]["rope_coordinate_scale"] == 1.0

    checkpoint["model_config"] = dict(checkpoint["model_config"])
    checkpoint["model_config"]["n_layer"] = 2
    with pytest.raises(ValueError, match="model_config differs"):
        _validate_checkpoint(checkpoint, stage1)


def test_absorbing_sampler_requires_sampled_t_checkpoint() -> None:
    stage1 = _stage1_config()
    stage1["training"]["mask_conditioning"] = "realized_mask_ratio"
    model_config = MaskedTransformerConfig(**stage1["model"])
    checkpoint = {
        "model_state": {},
        "model_config": asdict(model_config),
        "update": 1,
        "loss_objective": "nelbo",
        "mask_conditioning": "realized_mask_ratio",
    }
    with pytest.raises(ValueError, match="requires.*sampled_t"):
        _validate_checkpoint(checkpoint, stage1)
