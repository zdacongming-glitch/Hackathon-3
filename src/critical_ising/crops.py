"""Open-window crop extraction and non-wrapping correlation estimators."""

from __future__ import annotations

import numpy as np


def extract_one_random_crop_per_sample(
    samples: np.ndarray,
    crop_size: int,
    seed: int,
) -> np.ndarray:
    """Extract one reproducible, non-wrapping crop from every parent sample."""
    parents = np.asarray(samples, dtype=np.int8)
    if parents.ndim != 3 or parents.shape[1] != parents.shape[2]:
        raise ValueError("samples must have shape (n, L, L)")
    parent_size = parents.shape[1]
    if crop_size < 4 or crop_size > parent_size:
        raise ValueError("crop_size must satisfy 4 <= crop_size <= parent size")
    rng = np.random.default_rng(seed)
    maximum_start = parent_size - crop_size
    top = rng.integers(0, maximum_start + 1, size=len(parents))
    left = rng.integers(0, maximum_start + 1, size=len(parents))
    crops = np.empty((len(parents), crop_size, crop_size), dtype=np.int8)
    for index in range(len(parents)):
        crops[index] = parents[
            index,
            top[index] : top[index] + crop_size,
            left[index] : left[index] + crop_size,
        ]
    return crops


def open_window_correlation(
    crops: np.ndarray,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Estimate G(r) without treating crop edges as periodic neighbors.

    The zero-padded FFT accumulates the numerator for every signed displacement.
    Each displacement is divided by its exact number of valid pairs before radial
    pooling, so pairs crossing the crop boundary are never introduced.
    """
    spins = np.asarray(crops, dtype=np.int8)
    if spins.ndim != 3 or spins.shape[1] != spins.shape[2]:
        raise ValueError("crops must have shape (n, W, W)")
    n_samples, width, _ = spins.shape
    padded = 2 * width
    power_sum = np.zeros((padded, padded), dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        batch = spins[start : start + batch_size].astype(np.float64, copy=False)
        transformed = np.fft.fft2(
            batch,
            s=(padded, padded),
            axes=(-2, -1),
        )
        power_sum += np.sum(np.abs(transformed) ** 2, axis=0)
    autocorrelation_sum = np.fft.ifft2(power_sum).real

    displacement = np.arange(-(width - 1), width, dtype=np.int32)
    fft_indices = np.mod(displacement, padded)
    signed_numerator = autocorrelation_sum[np.ix_(fft_indices, fft_indices)]
    one_axis_pairs = width - np.abs(displacement)
    pair_count = np.outer(one_axis_pairs, one_axis_pairs).astype(np.float64)
    signed_denominator = n_samples * pair_count

    dx, dy = np.meshgrid(displacement, displacement, indexing="ij")
    radius_bin = np.rint(np.sqrt(dx * dx + dy * dy)).astype(np.int32)
    valid = radius_bin <= width // 2
    bins = radius_bin[valid].ravel()
    numerator = np.bincount(
        bins,
        weights=signed_numerator[valid].ravel(),
    )
    denominator = np.bincount(
        bins,
        weights=signed_denominator[valid].ravel(),
    )
    nonzero = denominator > 0.0
    radius = np.arange(len(denominator), dtype=np.float64)[nonzero]
    correlation = numerator[nonzero] / denominator[nonzero]
    return {
        "r": radius,
        "correlation_raw": correlation,
        "pair_count": denominator[nonzero],
    }


def curve_standard_error(curves: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(curves, axis=0)
    if len(stacked) < 2:
        return np.zeros_like(stacked[0])
    return np.std(stacked, axis=0, ddof=1) / np.sqrt(len(stacked))


def normalized_curve_discrepancy(
    first: np.ndarray,
    second: np.ndarray,
    first_se: np.ndarray,
    second_se: np.ndarray,
    selected: np.ndarray,
) -> tuple[float, float]:
    """Return relative L2 curve discrepancy and its chain-SE noise scale."""
    denominator = float(np.sum(second[selected] ** 2))
    if denominator <= 0.0:
        return float("nan"), float("nan")
    discrepancy = float(
        np.sqrt(np.sum((first[selected] - second[selected]) ** 2) / denominator)
    )
    noise = float(
        np.sqrt(
            np.sum(first_se[selected] ** 2 + second_se[selected] ** 2)
            / denominator
        )
    )
    return discrepancy, noise

