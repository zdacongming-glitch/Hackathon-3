import json

import numpy as np
import pytest

from critical_ising.stage1_metrics import (
    compare_ensembles,
    json_safe_ensemble_summary,
    open_boundary_energy,
    open_directional_correlations,
    open_two_point_correlation,
    patch_shuffle,
)


def _tiles(sample: np.ndarray, tile_size: int) -> list[tuple[int, ...]]:
    width = sample.shape[0]
    return sorted(
        tuple(
            sample[
                row : row + tile_size,
                column : column + tile_size,
            ].ravel()
        )
        for row in range(0, width, tile_size)
        for column in range(0, width, tile_size)
    )


def test_open_boundary_energy_extremes() -> None:
    aligned = np.ones((2, 6, 6), dtype=np.int8)
    coordinates = np.indices((6, 6)).sum(axis=0)
    checkerboard = np.where(coordinates % 2 == 0, 1, -1).astype(np.int8)[None]

    np.testing.assert_allclose(open_boundary_energy(aligned), -2.0)
    np.testing.assert_allclose(open_boundary_energy(checkerboard), 2.0)


def test_connected_correlation_subtracts_ensemble_mean_squared() -> None:
    aligned = np.ones((3, 6, 6), dtype=np.int8)
    correlation = open_two_point_correlation(aligned)

    np.testing.assert_allclose(correlation["correlation_raw"], 1.0)
    np.testing.assert_allclose(
        correlation["correlation_connected"], 0.0, atol=1e-14
    )
    assert correlation["mean_spin"] == 1.0

    directional = open_directional_correlations(aligned)
    np.testing.assert_allclose(directional["correlation_axis"], 1.0)
    np.testing.assert_allclose(directional["correlation_diagonal"], 1.0)
    np.testing.assert_allclose(
        directional["correlation_axis_connected"],
        0.0,
        atol=1e-14,
    )


def test_connected_correlation_does_not_subtract_per_sample_m_squared() -> None:
    positive = np.ones((2, 6, 6), dtype=np.int8)
    symmetric_ensemble = np.concatenate((positive, -positive), axis=0)

    radial = open_two_point_correlation(symmetric_ensemble)
    directional = open_directional_correlations(symmetric_ensemble)

    np.testing.assert_allclose(radial["correlation_raw"], 1.0)
    np.testing.assert_allclose(radial["correlation_connected"], 1.0)
    np.testing.assert_allclose(
        directional["correlation_axis_connected"],
        1.0,
    )
    assert radial["ensemble_mean_spin"] == 0.0
    assert radial["connected_offset"] == 0.0
    assert radial["n_configurations"] == 4


def test_connected_correlation_rejects_single_configuration() -> None:
    single = np.ones((1, 6, 6), dtype=np.int8)
    with pytest.raises(ValueError, match="at least two configurations"):
        open_two_point_correlation(single)
    with pytest.raises(ValueError, match="at least two configurations"):
        open_directional_correlations(single)


def test_identical_ensemble_has_zero_discrepancies() -> None:
    rng = np.random.default_rng(12)
    samples = rng.choice((-1, 1), size=(12, 8, 8)).astype(np.int8)
    comparison = compare_ensembles(samples, samples.copy(), r_min=1, r_max=4)

    for key in (
        "energy_mean_error",
        "energy_wasserstein",
        "magnetization_mean_error",
        "magnetization_wasserstein",
        "abs_magnetization_mean_error",
        "abs_magnetization_wasserstein",
        "binder_u4_error",
        "g_relative_l2",
        "g_connected_relative_l2",
        "g_axis_relative_l2",
        "g_diagonal_relative_l2",
    ):
        assert comparison[key] == pytest.approx(0.0, abs=1e-14)

    json.dumps(comparison, allow_nan=False)
    json.dumps(json_safe_ensemble_summary(samples), allow_nan=False)


def test_patch_shuffle_is_reproducible_and_preserves_each_tile_multiset() -> None:
    first = np.block(
        [
            [np.ones((2, 2), dtype=np.int8), -np.ones((2, 2), dtype=np.int8)],
            [
                np.array([[1, -1], [-1, 1]], dtype=np.int8),
                np.array([[-1, 1], [1, -1]], dtype=np.int8),
            ],
        ]
    )
    second = -first
    samples = np.stack((first, second))

    shuffled_a = patch_shuffle(samples, tile_size=2, seed=37)
    shuffled_b = patch_shuffle(samples, tile_size=2, seed=37)

    np.testing.assert_array_equal(shuffled_a, shuffled_b)
    for original, shuffled in zip(samples, shuffled_a, strict=True):
        assert _tiles(original, tile_size=2) == _tiles(shuffled, tile_size=2)

    with pytest.raises(ValueError, match="divide"):
        patch_shuffle(samples, tile_size=3, seed=37)
