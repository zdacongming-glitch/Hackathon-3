"""Masked corruption, reconstruction objectives, and discrete samplers."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch.nn import functional as F

MASK_TOKEN = 2


def _batch_ratios(
    mask_ratio: torch.Tensor | float | Sequence[float],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    ratios = torch.as_tensor(mask_ratio, dtype=torch.float32, device=device)
    if ratios.ndim == 0:
        ratios = ratios.expand(batch_size)
    elif ratios.shape == (batch_size, 1):
        ratios = ratios[:, 0]
    elif ratios.shape != (batch_size,):
        raise ValueError("mask_ratio must be scalar, (B,), or (B, 1)")
    if bool(torch.any((ratios < 0.0) | (ratios > 1.0))):
        raise ValueError("mask_ratio values must lie in [0, 1]")
    return ratios


def corrupt_tokens(
    clean_tokens: torch.Tensor,
    mask_ratio: torch.Tensor | float | Sequence[float],
    *,
    mask_token: int = MASK_TOKEN,
    force_all_mask_probability: float = 0.0,
    ensure_at_least_one: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bernoulli-mask each sample.

    ``ensure_at_least_one=True`` preserves the original Stage 1 reconstruction
    behavior. Reference-aligned absorbing diffusion uses ``False`` so the
    forward corruption remains an unmodified Bernoulli process.
    """

    if clean_tokens.ndim != 3:
        raise ValueError("clean_tokens must have shape (B, H, W)")
    if clean_tokens.shape[0] < 1 or clean_tokens.shape[1] < 1 or clean_tokens.shape[2] < 1:
        raise ValueError("all clean_tokens dimensions must be positive")
    if clean_tokens.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("clean_tokens must have an integer dtype")
    if bool(torch.any((clean_tokens < 0) | (clean_tokens > 1))):
        raise ValueError("clean_tokens must contain only binary spin classes 0 and 1")
    if not 0.0 <= force_all_mask_probability <= 1.0:
        raise ValueError("force_all_mask_probability must lie in [0, 1]")
    if not isinstance(ensure_at_least_one, bool):
        raise TypeError("ensure_at_least_one must be a bool")

    batch = clean_tokens.shape[0]
    n_sites = clean_tokens.shape[1] * clean_tokens.shape[2]
    ratios = _batch_ratios(mask_ratio, batch, clean_tokens.device)
    random_values = torch.rand(
        (batch, n_sites),
        device=clean_tokens.device,
        generator=generator,
    )
    mask_flat = random_values < ratios[:, None]

    if force_all_mask_probability > 0.0:
        force_all = torch.rand(
            batch,
            device=clean_tokens.device,
            generator=generator,
        ) < force_all_mask_probability
        mask_flat[force_all] = True

    empty_rows = ~mask_flat.any(dim=1)
    if ensure_at_least_one and bool(empty_rows.any()):
        rows = empty_rows.nonzero(as_tuple=False)[:, 0]
        columns = torch.randint(
            n_sites,
            (rows.numel(),),
            device=clean_tokens.device,
            generator=generator,
        )
        mask_flat[rows, columns] = True

    mask = mask_flat.view_as(clean_tokens)
    corrupted = clean_tokens.clone()
    corrupted[mask] = mask_token
    return corrupted, mask


def _masked_site_terms(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.ndim != 4 or logits.shape[-1] != 2:
        raise ValueError("logits must have shape (B, H, W, 2)")
    if targets.shape != logits.shape[:-1] or mask.shape != targets.shape:
        raise ValueError("targets and mask must match logits' spatial shape")
    selected = mask.bool()
    per_site_loss = F.cross_entropy(
        logits.float().reshape(-1, 2),
        targets.long().reshape(-1),
        reduction="none",
    ).view_as(targets)
    per_site_correct = logits.argmax(dim=-1).eq(targets).float()
    return per_site_loss, per_site_correct, selected


def masked_loss_and_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Original Stage 1 objective: equal-weighted per-sample masked CE."""

    per_site_loss, per_site_correct, selected = _masked_site_terms(
        logits,
        targets,
        mask,
    )
    selected_float = selected.float()
    selected_per_sample = selected_float.flatten(1).sum(dim=1)
    valid = selected_per_sample > 0
    if not bool(valid.any()):
        raise ValueError("at least one sample must contain a masked site")
    loss = (
        (per_site_loss * selected_float).flatten(1).sum(dim=1)[valid]
        / selected_per_sample[valid]
    ).mean()
    accuracy = (
        (per_site_correct * selected_float).flatten(1).sum(dim=1)[valid]
        / selected_per_sample[valid]
    ).mean()
    return loss, accuracy


def nelbo_loss_and_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    sampled_t: torch.Tensor | float | Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference-aligned fixed-site-count, ``1/t`` weighted masked NELBO."""

    per_site_loss, per_site_correct, selected = _masked_site_terms(
        logits,
        targets,
        mask,
    )
    batch = targets.shape[0]
    times = _batch_ratios(sampled_t, batch, targets.device)
    if bool(torch.any(times <= 0.0)):
        raise ValueError("sampled_t must lie in (0, 1] for the NELBO")
    selected_float = selected.float()
    n_sites = targets[0].numel()
    per_sample_loss = (
        (per_site_loss * selected_float).flatten(1).sum(dim=1)
        / (float(n_sites) * times)
    )
    selected_per_sample = selected_float.flatten(1).sum(dim=1)
    valid = selected_per_sample > 0
    if bool(valid.any()):
        per_sample_accuracy = (
            (per_site_correct * selected_float).flatten(1).sum(dim=1)[valid]
            / selected_per_sample[valid]
        )
        accuracy = per_sample_accuracy.mean()
    else:
        accuracy = torch.full(
            (),
            float("nan"),
            dtype=torch.float32,
            device=targets.device,
        )
    return per_sample_loss.mean(), accuracy


def objective_loss_and_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    objective: str,
    sampled_t: torch.Tensor | float | Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch between the historical masked mean and reference NELBO."""

    if objective == "masked_mean":
        return masked_loss_and_accuracy(logits, targets, mask)
    if objective == "nelbo":
        return nelbo_loss_and_accuracy(logits, targets, mask, sampled_t)
    raise ValueError("objective must be 'masked_mean' or 'nelbo'")


def masked_site_sums(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CE sum, correct count, and masked count for pooled validation."""

    per_site_loss, per_site_correct, selected = _masked_site_terms(
        logits,
        targets,
        mask,
    )
    selected_float = selected.float()
    return (
        (per_site_loss * selected_float).sum(),
        (per_site_correct * selected_float).sum(),
        selected_float.sum(),
    )


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


@torch.no_grad()
def maskgit_sample(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    *,
    steps: int = 12,
    temperature: float = 1.0,
    confidence_noise_scale: float = 1.0,
    seed: int | None = None,
    device: torch.device | str | None = None,
    mask_token: int = MASK_TOKEN,
) -> torch.Tensor:
    """Generate binary lattices by repeatedly locking confident predictions.

    Token values are sampled stochastically at every iteration.  Among the
    currently masked sites, the highest-confidence sampled values are locked in
    according to a cosine remaining-mask schedule.
    """

    if len(shape) != 3 or any(int(value) < 1 for value in shape):
        raise ValueError("shape must be a positive (B, H, W) tuple")
    if steps < 1:
        raise ValueError("steps must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if confidence_noise_scale < 0.0:
        raise ValueError("confidence_noise_scale must be non-negative")
    if seed is not None and not isinstance(seed, int):
        raise TypeError("seed must be an integer or None")

    target_device = torch.device(device) if device is not None else _model_device(model)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=target_device)
        generator.manual_seed(seed)

    batch, height, width = (int(value) for value in shape)
    n_sites = height * width
    tokens = torch.full(
        (batch, height, width),
        mask_token,
        dtype=torch.long,
        device=target_device,
    )
    was_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()

    try:
        for step_index in range(steps):
            masked = tokens.eq(mask_token)
            if not bool(masked.any()):
                break

            mask_ratio = masked.flatten(1).float().mean(dim=1)
            logits = model(tokens, mask_ratio=mask_ratio)
            if logits.shape != (batch, height, width, 2):
                raise ValueError("model must return logits with shape (B, H, W, 2)")

            probabilities = torch.softmax(
                logits.float() / temperature,
                dim=-1,
            )
            sampled = torch.multinomial(
                probabilities.reshape(-1, 2),
                num_samples=1,
                generator=generator,
            ).reshape(batch, height, width)
            confidence = probabilities.gather(
                dim=-1,
                index=sampled.unsqueeze(-1),
            ).squeeze(-1)

            progress = (step_index + 1) / steps
            if confidence_noise_scale > 0.0 and progress < 1.0:
                uniform = torch.rand(
                    confidence.shape,
                    device=target_device,
                    generator=generator,
                ).clamp_(min=1e-6, max=1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(uniform))
                ranking_score = (
                    torch.log(confidence.clamp_min(1e-8))
                    + confidence_noise_scale * (1.0 - progress) * gumbel
                )
            else:
                ranking_score = confidence
            scheduled_remaining = math.ceil(
                n_sites * math.cos(0.5 * math.pi * progress)
            )
            if step_index == steps - 1:
                scheduled_remaining = 0

            token_flat = tokens.view(batch, n_sites)
            sampled_flat = sampled.view(batch, n_sites)
            masked_flat = masked.view(batch, n_sites)
            ranking_flat = ranking_score.view(batch, n_sites)
            for batch_index in range(batch):
                masked_indices = masked_flat[batch_index].nonzero(
                    as_tuple=False
                )[:, 0]
                current_remaining = masked_indices.numel()
                if current_remaining == 0:
                    continue
                target_remaining = min(scheduled_remaining, current_remaining)
                if target_remaining == current_remaining:
                    target_remaining -= 1
                reveal_count = current_remaining - target_remaining
                reveal_local = torch.topk(
                    ranking_flat[batch_index, masked_indices],
                    k=reveal_count,
                    largest=True,
                    sorted=False,
                ).indices
                reveal_indices = masked_indices[reveal_local]
                token_flat[batch_index, reveal_indices] = sampled_flat[
                    batch_index,
                    reveal_indices,
                ]
    finally:
        if was_training is True and hasattr(model, "train"):
            model.train()

    if bool(tokens.eq(mask_token).any()):
        raise RuntimeError("MaskGIT schedule ended with masked sites")
    return tokens


def _reverse_time_grid(
    steps: int,
    *,
    schedule: str,
    time_grid: Sequence[float] | None,
) -> list[float]:
    if steps < 1:
        raise ValueError("steps must be positive")
    if time_grid is None:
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
    else:
        grid = [float(value) for value in time_grid]
        if len(grid) != steps + 1:
            raise ValueError("time_grid must contain steps + 1 entries")
    if any(not math.isfinite(value) for value in grid):
        raise ValueError("time_grid values must be finite")
    if not math.isclose(grid[0], 1.0, abs_tol=1e-8):
        raise ValueError("time_grid must start at 1")
    if not math.isclose(grid[-1], 0.0, abs_tol=1e-8):
        raise ValueError("time_grid must end at 0")
    if any(value < 0.0 or value > 1.0 for value in grid):
        raise ValueError("time_grid values must lie in [0, 1]")
    if any(
        right >= left
        for left, right in zip(grid[:-1], grid[1:], strict=True)
    ):
        raise ValueError("time_grid must be strictly decreasing")
    return grid


@torch.no_grad()
def absorbing_diffusion_sample(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    *,
    steps: int = 12,
    temperature: float = 1.0,
    schedule: str = "cosine",
    time_grid: Sequence[float] | None = None,
    seed: int | None = None,
    device: torch.device | str | None = None,
    mask_token: int = MASK_TOKEN,
) -> torch.Tensor:
    """Sample with the schedule-derived reverse of absorbing MASK corruption.

    Moving from ``t`` to ``s < t``, each currently masked site is independently
    revealed with probability ``1 - s/t``. Revealed values are drawn from the
    model's clean-token posterior and then remain fixed.
    """

    if len(shape) != 3 or any(int(value) < 1 for value in shape):
        raise ValueError("shape must be a positive (B, H, W) tuple")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if seed is not None and not isinstance(seed, int):
        raise TypeError("seed must be an integer or None")
    grid = _reverse_time_grid(
        steps,
        schedule=schedule,
        time_grid=time_grid,
    )
    target_device = torch.device(device) if device is not None else _model_device(model)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=target_device)
        generator.manual_seed(seed)

    batch, height, width = (int(value) for value in shape)
    tokens = torch.full(
        (batch, height, width),
        mask_token,
        dtype=torch.long,
        device=target_device,
    )
    was_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()

    try:
        for current_t, next_t in zip(grid[:-1], grid[1:], strict=True):
            masked = tokens.eq(mask_token)
            if not bool(masked.any()):
                break
            conditioning_t = torch.full(
                (batch,),
                current_t,
                dtype=torch.float32,
                device=target_device,
            )
            logits = model(tokens, mask_ratio=conditioning_t)
            if logits.shape != (batch, height, width, 2):
                raise ValueError("model must return logits with shape (B, H, W, 2)")
            probabilities = torch.softmax(
                logits.float() / temperature,
                dim=-1,
            )
            sampled = torch.multinomial(
                probabilities.reshape(-1, 2),
                num_samples=1,
                generator=generator,
            ).reshape(batch, height, width)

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
        if was_training is True and hasattr(model, "train"):
            model.train()

    if bool(tokens.eq(mask_token).any()):
        raise RuntimeError("absorbing reverse schedule ended with masked sites")
    return tokens


__all__ = [
    "MASK_TOKEN",
    "absorbing_diffusion_sample",
    "corrupt_tokens",
    "masked_loss_and_accuracy",
    "masked_site_sums",
    "maskgit_sample",
    "nelbo_loss_and_accuracy",
    "objective_loss_and_accuracy",
]
