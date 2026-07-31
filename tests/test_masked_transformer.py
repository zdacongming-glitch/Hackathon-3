from __future__ import annotations

import pytest

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:  # pragma: no cover - optional Stage 1 extra.
    pytest.skip(f"PyTorch is unavailable: {exc}", allow_module_level=True)

from critical_ising.masked_generation import (
    absorbing_diffusion_sample,
    corrupt_tokens,
    masked_loss_and_accuracy,
    maskgit_sample,
    nelbo_loss_and_accuracy,
)
from critical_ising.masked_transformer import (
    AxialRoPE2D,
    MaskedSpinTransformer,
    MaskedTransformerConfig,
)


def _tiny_model() -> MaskedSpinTransformer:
    return MaskedSpinTransformer(
        MaskedTransformerConfig(
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
    )


def test_one_model_accepts_variable_lattice_sizes() -> None:
    torch.manual_seed(1)
    model = _tiny_model().eval()
    for height, width in ((2, 3), (3, 5), (4, 4)):
        tokens = torch.randint(0, 3, (2, height, width))
        logits = model(tokens)
        assert logits.shape == (2, height, width, 2)
        assert torch.isfinite(logits).all()


def test_invalid_rope_head_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        MaskedTransformerConfig(n_layer=1, n_head=4, n_embd=24)

    with pytest.raises(ValueError, match="mask_token must be 2"):
        MaskedTransformerConfig(mask_token=1)


def test_axial_rope_dot_products_depend_on_relative_displacement() -> None:
    torch.manual_seed(9)
    height, width, head_dim = 4, 5, 8
    q_base = torch.randn(1, 1, 1, head_dim)
    k_base = torch.randn(1, 1, 1, head_dim)
    q = q_base.expand(1, 1, height * width, head_dim).clone()
    k = k_base.expand(1, 1, height * width, head_dim).clone()
    rotated_q, rotated_k = AxialRoPE2D(head_dim, base=10_000.0)(
        q,
        k,
        height,
        width,
    )

    def dot(q_row: int, q_col: int, k_row: int, k_col: int) -> torch.Tensor:
        q_index = q_row * width + q_col
        k_index = k_row * width + k_col
        return (rotated_q[0, 0, q_index] * rotated_k[0, 0, k_index]).sum()

    assert torch.allclose(
        dot(0, 0, 1, 2),
        dot(1, 1, 2, 3),
        atol=1e-6,
        rtol=1e-6,
    )


def test_masked_metrics_ignore_unmasked_sites() -> None:
    targets = torch.tensor([[[0, 1], [1, 0]]])
    mask = torch.tensor([[[True, False], [False, True]]])
    logits = torch.tensor(
        [
            [
                [[8.0, -8.0], [8.0, -8.0]],
                [[8.0, -8.0], [8.0, -8.0]],
            ]
        ]
    )
    loss, accuracy = masked_loss_and_accuracy(logits, targets, mask)
    expected = F.cross_entropy(
        torch.stack((logits[0, 0, 0], logits[0, 1, 1])),
        torch.tensor([0, 0]),
    )
    assert torch.allclose(loss, expected)
    assert accuracy.item() == 1.0


def test_masked_loss_weights_samples_not_masked_token_counts() -> None:
    targets = torch.zeros((2, 1, 3), dtype=torch.long)
    mask = torch.tensor([[[True, False, False]], [[True, True, True]]])
    logits = torch.zeros((2, 1, 3, 2))
    logits[0, 0, 0] = torch.tensor([-4.0, 4.0])
    logits[1, 0, :, 0] = 4.0
    logits[1, 0, :, 1] = -4.0

    loss, accuracy = masked_loss_and_accuracy(logits, targets, mask)
    first_loss = F.cross_entropy(logits[0, 0, 0][None], torch.tensor([0]))
    second_loss = F.cross_entropy(logits[1, 0], torch.zeros(3, dtype=torch.long))

    assert torch.allclose(loss, 0.5 * (first_loss + second_loss))
    assert accuracy.item() == pytest.approx(0.5)


def test_masked_loss_ignores_empty_samples_in_reference_corruption() -> None:
    targets = torch.zeros((2, 1, 2), dtype=torch.long)
    mask = torch.tensor([[[False, False]], [[True, False]]])
    logits = torch.zeros((2, 1, 2, 2))
    logits[0, 0, :, 1] = 10.0
    logits[1, 0, 0] = torch.tensor([3.0, -3.0])

    loss, accuracy = masked_loss_and_accuracy(logits, targets, mask)
    expected = F.cross_entropy(logits[1, 0, 0][None], torch.tensor([0]))
    assert torch.allclose(loss, expected)
    assert accuracy.item() == 1.0


def test_later_flattened_token_can_influence_first_token() -> None:
    torch.manual_seed(17)
    model = _tiny_model().eval()
    first = torch.tensor([[[2, 0, 0, 0]]])
    changed_future = first.clone()
    changed_future[0, 0, -1] = 1
    first_logits = model(first, mask_ratio=0.25)[0, 0, 0]
    changed_logits = model(changed_future, mask_ratio=0.25)[0, 0, 0]
    assert not torch.allclose(first_logits, changed_logits, atol=1e-8, rtol=1e-6)


def test_corruption_guarantees_supervision_and_can_force_all_masked() -> None:
    clean = torch.zeros((3, 2, 4), dtype=torch.long)
    generator = torch.Generator().manual_seed(4)
    corrupted, mask = corrupt_tokens(
        clean,
        mask_ratio=0.0,
        generator=generator,
    )
    assert mask.flatten(1).sum(dim=1).min().item() == 1
    assert torch.equal(corrupted.eq(2), mask)

    fully_corrupted, full_mask = corrupt_tokens(
        clean,
        mask_ratio=0.0,
        force_all_mask_probability=1.0,
        generator=generator,
    )
    assert full_mask.all()
    assert fully_corrupted.eq(2).all()


def test_reference_corruption_can_preserve_empty_bernoulli_mask() -> None:
    clean = torch.zeros((2, 2, 3), dtype=torch.long)
    corrupted, mask = corrupt_tokens(
        clean,
        mask_ratio=0.0,
        ensure_at_least_one=False,
        generator=torch.Generator().manual_seed(7),
    )
    assert not mask.any()
    assert torch.equal(corrupted, clean)


def test_nelbo_uses_sampled_t_and_fixed_site_count() -> None:
    targets = torch.zeros((2, 1, 4), dtype=torch.long)
    mask = torch.tensor(
        [
            [[True, False, False, False]],
            [[True, True, False, False]],
        ]
    )
    logits = torch.tensor(
        [
            [[[0.0, 0.0], [1.0, -1.0], [1.0, -1.0], [1.0, -1.0]]],
            [[[0.0, 0.0], [0.0, 0.0], [1.0, -1.0], [1.0, -1.0]]],
        ]
    )
    sampled_t = torch.tensor([0.25, 0.5])
    loss, accuracy = nelbo_loss_and_accuracy(
        logits,
        targets,
        mask,
        sampled_t,
    )
    ce = torch.log(torch.tensor(2.0))
    expected_per_sample = torch.tensor(
        [
            ce / (4 * 0.25),
            2 * ce / (4 * 0.5),
        ]
    )
    assert torch.allclose(loss, expected_per_sample.mean())
    assert accuracy.item() == pytest.approx(1.0)

    with pytest.raises(ValueError, match="sampled_t"):
        nelbo_loss_and_accuracy(
            logits[:1],
            targets[:1],
            mask[:1],
            sampled_t=torch.tensor([0.0]),
        )


class _ToyDenoiser(nn.Module):
    def __init__(self, *, record_inputs: bool = False) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.record_inputs = record_inputs
        self.input_history: list[torch.Tensor] = []
        self.time_history: list[torch.Tensor] = []

    def forward(
        self,
        tokens: torch.Tensor,
        mask_ratio: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        if self.record_inputs:
            self.input_history.append(tokens.detach().cpu().clone())
            self.time_history.append(
                torch.as_tensor(mask_ratio).detach().cpu().clone()
            )
        batch, height, width = tokens.shape
        row = torch.linspace(-0.3, 0.3, height, device=tokens.device)
        col = torch.linspace(-0.2, 0.2, width, device=tokens.device)
        field = row[:, None] + col[None, :] + self.anchor
        logits = torch.stack((-field, field), dim=-1)
        return logits.expand(batch, -1, -1, -1)


def test_maskgit_sampler_is_valid_and_reproducible() -> None:
    model = _ToyDenoiser()
    kwargs = dict(shape=(2, 3, 5), steps=5, temperature=0.9, seed=123)
    first = maskgit_sample(model, **kwargs)
    second = maskgit_sample(model, **kwargs)
    assert torch.equal(first, second)
    assert first.shape == (2, 3, 5)
    assert set(first.unique().tolist()).issubset({0, 1})
    assert not first.eq(2).any()

    with pytest.raises(ValueError, match="confidence_noise_scale"):
        maskgit_sample(model, shape=(1, 2, 2), confidence_noise_scale=-0.1)


def test_absorbing_sampler_follows_schedule_and_is_reproducible() -> None:
    first_model = _ToyDenoiser(record_inputs=True)
    kwargs = dict(
        shape=(64, 8, 8),
        steps=4,
        temperature=1.0,
        schedule="linear",
        seed=321,
    )
    first = absorbing_diffusion_sample(first_model, **kwargs)
    second = absorbing_diffusion_sample(_ToyDenoiser(), **kwargs)
    assert torch.equal(first, second)
    assert set(first.unique().tolist()).issubset({0, 1})
    assert not first.eq(2).any()

    expected_times = [1.0, 0.75, 0.5, 0.25]
    assert len(first_model.input_history) == len(expected_times)
    for tokens, times, expected_t in zip(
        first_model.input_history,
        first_model.time_history,
        expected_times,
        strict=True,
    ):
        assert torch.allclose(times, torch.full_like(times, expected_t))
        realized = float(tokens.eq(2).float().mean())
        assert realized == pytest.approx(expected_t, abs=0.03)
    for previous, current in zip(
        first_model.input_history[:-1],
        first_model.input_history[1:],
        strict=True,
    ):
        already_revealed = previous.ne(2)
        assert torch.equal(current[already_revealed], previous[already_revealed])


def test_absorbing_sampler_rejects_invalid_time_grid() -> None:
    model = _ToyDenoiser()
    with pytest.raises(ValueError, match="strictly decreasing"):
        absorbing_diffusion_sample(
            model,
            shape=(1, 2, 2),
            steps=2,
            time_grid=[1.0, 1.0, 0.0],
        )
    one_step = absorbing_diffusion_sample(
        model,
        shape=(2, 2, 2),
        steps=1,
        seed=12,
    )
    assert not one_step.eq(2).any()


def test_absorbing_sampler_supports_cosine_and_custom_time_grids() -> None:
    cosine_model = _ToyDenoiser(record_inputs=True)
    absorbing_diffusion_sample(
        cosine_model,
        shape=(2, 3, 3),
        steps=4,
        schedule="cosine",
        seed=81,
    )
    expected_cosine = [
        1.0,
        torch.cos(torch.tensor(torch.pi / 8)).item(),
        torch.cos(torch.tensor(torch.pi / 4)).item(),
        torch.cos(torch.tensor(3 * torch.pi / 8)).item(),
    ]
    observed_cosine = [
        float(times[0]) for times in cosine_model.time_history
    ]
    assert observed_cosine == pytest.approx(expected_cosine)

    custom_model = _ToyDenoiser(record_inputs=True)
    absorbing_diffusion_sample(
        custom_model,
        shape=(2, 3, 3),
        steps=3,
        time_grid=[1.0, 0.8, 0.2, 0.0],
        seed=82,
    )
    observed_custom = [float(times[0]) for times in custom_model.time_history]
    assert observed_custom == pytest.approx([1.0, 0.8, 0.2])
