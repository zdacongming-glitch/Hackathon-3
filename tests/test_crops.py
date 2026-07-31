from __future__ import annotations

import numpy as np

from critical_ising.crops import (
    extract_one_random_crop_per_sample,
    open_window_correlation,
)


def test_random_crop_is_reproducible() -> None:
    parents = np.arange(4 * 16 * 16, dtype=np.int32).reshape(4, 16, 16)
    first = extract_one_random_crop_per_sample(parents, crop_size=8, seed=42)
    second = extract_one_random_crop_per_sample(parents, crop_size=8, seed=42)
    np.testing.assert_array_equal(first, second)


def test_open_correlation_of_ordered_crops_is_one() -> None:
    crops = np.ones((5, 12, 12), dtype=np.int8)
    result = open_window_correlation(crops, batch_size=2)
    np.testing.assert_allclose(result["correlation_raw"], 1.0, atol=1e-12)


def test_open_random_correlation_has_exact_g_zero() -> None:
    rng = np.random.default_rng(7)
    crops = rng.choice(np.array([-1, 1], dtype=np.int8), size=(32, 10, 10))
    result = open_window_correlation(crops, batch_size=8)
    assert abs(float(result["correlation_raw"][0]) - 1.0) < 1e-12


def test_open_fft_correlation_matches_brute_force() -> None:
    rng = np.random.default_rng(19)
    crops = rng.choice(np.array([-1, 1], dtype=np.int8), size=(3, 6, 6))
    result = open_window_correlation(crops, batch_size=2)
    numerator: dict[int, float] = {}
    denominator: dict[int, int] = {}
    width = crops.shape[-1]
    for dx in range(-(width - 1), width):
        for dy in range(-(width - 1), width):
            radius = int(np.rint(np.sqrt(dx * dx + dy * dy)))
            if radius > width // 2:
                continue
            x_first = slice(max(0, -dx), min(width, width - dx))
            x_second = slice(max(0, dx), min(width, width + dx))
            y_first = slice(max(0, -dy), min(width, width - dy))
            y_second = slice(max(0, dy), min(width, width + dy))
            products = (
                crops[:, x_first, y_first] * crops[:, x_second, y_second]
            )
            numerator[radius] = numerator.get(radius, 0.0) + float(
                np.sum(products)
            )
            denominator[radius] = denominator.get(radius, 0) + int(
                products.size
            )
    expected = np.array(
        [numerator[r] / denominator[r] for r in sorted(numerator)]
    )
    np.testing.assert_allclose(
        result["correlation_raw"],
        expected,
        atol=1e-12,
    )
