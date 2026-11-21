from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from critical_ising.masked_transformer import (
    AxialRoPE2D, MaskedSpinTransformer, MaskedTransformerConfig,
)
from critical_ising.stage3_attention import attention_decay_fits, attention_shells
from critical_ising.stage3_pipeline import (
    build_rope_scale_schedule, evaluation_conditions, load_stage3_config,
)


def test_fractional_rope_applies_scale_to_both_axes():
    rope = AxialRoPE2D(head_dim=4, base=32.0, coordinate_scale=0.3)
    q = torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(1, 1, 4, 1)
    rotated_q, rotated_k = rope(q, q, 2, 2)
    row = torch.tensor([0.0, 0.0, 0.3, 0.3])
    col = torch.tensor([0.0, 0.3, 0.0, 0.3])
    expected = torch.stack((row.cos(), row.sin(), col.cos(), col.sin()), dim=-1)
    torch.testing.assert_close(rotated_q[0, 0], expected)
    torch.testing.assert_close(rotated_q, rotated_k)


def test_attention_shells_preserve_probability_and_uniform_per_key_weight():
    q = k = torch.zeros(2, 16, 4)
    mass, counts = attention_shells(q, k, torch.tensor([0, 5, 15]), width=4, chunk_size=2)
    assert counts.sum() == 3 * 16
    np.testing.assert_allclose(mass.sum(axis=1), [3, 3])
    np.testing.assert_allclose(mass[:, counts > 0] / counts[counts > 0], 1 / 16)


def test_attention_power_fit_recovers_known_exponent():
    rows = [
        {"source": "masked MC", "t": 0.7, "layer": 0, "head": 0,
         "r": r, "mean_weight_per_key": r ** -0.75}
        for r in range(1, 33)
    ]
    fit, = attention_decay_fits(rows, 2, 24)
    assert fit["power_exponent"] == pytest.approx(0.75)
    assert fit["power_rmse_log_weight"] < fit["exponential_rmse_log_weight"]


def test_multiscale_config_selects_the_requested_conditions():
    root = Path(__file__).resolve().parents[1]
    config = load_stage3_config(root / "configs/stage3_multiscale.json", root)
    assert evaluation_conditions(config, None, False) == [
        (32, 0.3, "val"), (48, 0.3, "val"), (64, 0.3, "val"),
        (80, 0.3, "val"), (96, 0.3, "val"), (128, 1.0, "test"),
    ]
    assert evaluation_conditions(config, [128], True) == [(128, 1.0, "test"), (128, 0.3, "test")]


def test_batch_rope_scale_matches_model_with_same_fixed_scale():
    config = MaskedTransformerConfig(n_layer=2, n_head=2, n_embd=16, rope_base=32)
    model = MaskedSpinTransformer(config).eval()
    fixed = MaskedSpinTransformer(replace(config, rope_coordinate_scale=0.3)).eval()
    fixed.load_state_dict(model.state_dict())
    tokens = torch.arange(18).view(2, 3, 3) % 3
    with torch.inference_mode():
        original = model(tokens)
        override = model(tokens, rope_scale=0.3)
        torch.testing.assert_close(override, fixed(tokens))
        torch.testing.assert_close(model(tokens), original)
        assert not torch.equal(override, original)


def test_grouped_config_balances_scales_separately_at_every_width():
    root = Path(__file__).resolve().parents[1]
    config = load_stage3_config(root / "configs/stage3_multiscale.json", root)
    scales = config["training"]["rope_coordinate_scales"]
    assert scales == [i / 10 for i in range(3, 31)]
    assert evaluation_conditions(config, None, False)[-1] == (128, 1.0, "test")
    assert all(width < 256 for width, _, _ in evaluation_conditions(config, None, False))
    n_widths = len(config["data"]["train_widths"])
    schedule = build_rope_scale_schedule(scales, n_widths, updates=145, accumulation_steps=2, seed=123)
    view = schedule.ravel().reshape(-1, n_widths)
    for width_scales in view.T:
        for start in (0, 28):
            assert sorted(width_scales[start:start + 28]) == scales
    np.testing.assert_array_equal(
        schedule, build_rope_scale_schedule(scales, n_widths, 145, 2, 123)
    )
