from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from critical_ising.stage1_diagnostics import (
    absorbing_sample_with_trace,
    conditional_absorbing_reconstruct,
    random_remask_refine_trace,
    run_stage1_diagnostics,
)
from critical_ising.masked_transformer import (
    MaskedSpinTransformer,
    MaskedTransformerConfig,
)


class ConstantZeroModel(torch.nn.Module):
    """A deterministic test double whose posterior favors token zero."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self,
        tokens: torch.Tensor,
        mask_ratio: torch.Tensor,
    ) -> torch.Tensor:
        del mask_ratio
        logits = torch.zeros((*tokens.shape, 2), device=tokens.device)
        logits[..., 0] = 80.0 + self.anchor
        logits[..., 1] = -80.0
        return logits


def test_absorbing_trace_has_intermediate_masks_and_binary_final() -> None:
    model = ConstantZeroModel()
    final, traces = absorbing_sample_with_trace(
        model,
        (3, 8, 8),
        steps=8,
        capture_times=(0.5, 0.9),
        seed=91,
    )
    assert set(torch.unique(final).tolist()) == {0}
    assert set(traces) == {0.5, 0.9}
    for payload in traces.values():
        assert 0.0 < payload["actual_t"] < 1.0
        assert torch.any(payload["tokens"] == 2)


def test_conditional_reconstruction_preserves_observed_sites() -> None:
    model = ConstantZeroModel()
    clean = torch.tensor(
        [
            [[0, 1, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]],
            [[1, 0, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]],
        ],
        dtype=torch.long,
    )
    result = conditional_absorbing_reconstruct(
        model,
        clean,
        mask_ratio=0.5,
        steps=4,
        seed=17,
    )
    observed = ~result["initial_mask"]
    assert torch.equal(result["tokens"][observed], clean[observed])
    assert not torch.any(result["tokens"] == 2)
    assert result["denoising"]["site_count"] > 0
    assert result["reconstruction_count"] > 0


def test_random_remasking_is_seeded_and_allows_revision() -> None:
    model = ConstantZeroModel()
    initial = torch.ones((4, 8, 8), dtype=torch.long)
    first = random_remask_refine_trace(
        model,
        initial,
        iterations=(0, 1, 4),
        remask_fraction=0.5,
        seed=123,
    )
    second = random_remask_refine_trace(
        model,
        initial,
        iterations=(0, 1, 4),
        remask_fraction=0.5,
        seed=123,
    )
    assert torch.equal(first[4], second[4])
    assert torch.equal(first[0], initial)
    assert torch.any(first[1] != initial)
    assert torch.sum(first[4] == 0) >= torch.sum(first[1] == 0)
    assert not torch.any(first[4] == 2)


def test_end_to_end_diagnostic_writes_isolated_outputs(tmp_path) -> None:
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    model_config = MaskedTransformerConfig(
        n_layer=1,
        n_head=1,
        n_embd=4,
        dropout=0.0,
        mlp_ratio=1,
    )
    model = MaskedSpinTransformer(model_config)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(model_config),
            "update": 10,
            "val_loss": 0.6,
        },
        baseline / "checkpoint_best.pt",
    )
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": asdict(model_config),
            "update": 12,
            "best_val_loss": 0.6,
            "best_update": 10,
        },
        baseline / "checkpoint_final.pt",
    )
    rng = np.random.default_rng(4)
    reference = rng.choice(
        np.array([-1, 1], dtype=np.int8),
        size=(4, 4, 4),
    )
    np.savez_compressed(baseline / "reference_crops_W4.npz", spins=reference)
    (baseline / "training_history.csv").write_text(
        "update,val_loss\n10,0.6\n12,0.61\n",
        encoding="utf-8",
    )
    output = tmp_path / "diagnostics"
    config = {
        "seed": 9,
        "baseline_output_dir": str(baseline),
        "output_dir": str(output),
        "device": "cpu",
        "amp_dtype": "float32",
        "widths": [4],
        "sample_count": 4,
        "batch_size_by_width": {"4": 4},
        "temperature": 1.0,
        "schedule": "cosine",
        "sampler_steps": [2, 3],
        "primary_sampler_steps": 2,
        "capture_mask_ratios": [0.5],
        "conditional_reconstruction_steps": 2,
        "refinement_iterations": [0, 1],
        "remask_fraction": 0.5,
        "checkpoint_files": ["checkpoint_best.pt", "checkpoint_final.pt"],
        "r_min": 1,
        "r_max_fraction": 0.5,
        "save_samples": False,
        "progress_bar": False,
    }
    result = run_stage1_diagnostics(config, tmp_path)
    assert result["status"] == "complete"
    assert result["baseline_output_dir"] != result["output_dir"]
    assert (output / "diagnostics_result.json").is_file()
    assert (output / "sampler_steps.csv").is_file()
    assert (output / "STAGE1_1_DIAGNOSTICS_REPORT.md").is_file()
    assert len(result["sampler_steps"]) == 2
    assert len(result["checkpoint_comparison"]) == 2
    assert len(result["state_distribution_probe"]) == 3
    final_row = next(
        row
        for row in result["checkpoint_comparison"]
        if row["checkpoint"] == "checkpoint_final.pt"
    )
    assert final_row["checkpoint_val_loss"] == 0.61
    assessment = result["assessment"]["by_width"]["4"]
    assert "raw_g_best_checkpoint" in assessment
    assert "checkpoint_best_by_metric" in assessment
