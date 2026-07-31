from __future__ import annotations

import numpy as np
import pytest

from critical_ising.observables import (
    chain_bootstrap_correlation,
    correlation_and_structure,
    energy_per_spin,
    thermodynamic_summary,
)


def test_energy_of_ordered_and_checkerboard_states() -> None:
    ordered = np.ones((1, 8, 8), dtype=np.int8)
    rows, cols = np.indices((8, 8))
    checkerboard = ((rows + cols) % 2) * 2 - 1
    checkerboard = checkerboard.astype(np.int8)[None, :, :]
    assert energy_per_spin(ordered)[0] == -2.0
    assert energy_per_spin(checkerboard)[0] == 2.0


def test_ordered_state_correlation_and_binder() -> None:
    ordered = np.ones((4, 8, 8), dtype=np.int8)
    correlation = correlation_and_structure(ordered, batch_size=2)
    thermo = thermodynamic_summary(ordered, beta=0.4)
    np.testing.assert_allclose(correlation["correlation_raw"], 1.0, atol=1e-12)
    assert abs(float(thermo["binder_u4"]) - 2.0 / 3.0) < 1e-12


def test_connected_correlation_uses_pooled_ensemble_mean() -> None:
    positive = np.ones((2, 8, 8), dtype=np.int8)
    samples = np.concatenate((positive, -positive), axis=0)
    correlation = correlation_and_structure(samples, batch_size=2)

    np.testing.assert_allclose(correlation["correlation_raw"], 1.0)
    np.testing.assert_allclose(correlation["correlation_connected"], 1.0)
    assert correlation["ensemble_mean_spin"] == 0.0
    assert correlation["connected_offset"] == 0.0
    assert correlation["n_configurations"] == 4


def test_connected_correlation_rejects_one_configuration() -> None:
    with pytest.raises(ValueError, match="at least two configurations"):
        correlation_and_structure(np.ones((1, 8, 8), dtype=np.int8))


def test_chain_bootstrap_is_reproducible_and_uses_pooled_point_estimate() -> None:
    rng = np.random.default_rng(193)
    samples = rng.choice((-1, 1), size=(8, 8, 8)).astype(np.int8)
    chain_ids = np.repeat(np.arange(4), 2)

    first = chain_bootstrap_correlation(
        samples,
        chain_ids,
        n_resamples=40,
        seed=71,
        batch_size=2,
    )
    second = chain_bootstrap_correlation(
        samples,
        chain_ids,
        n_resamples=40,
        seed=71,
        batch_size=2,
    )
    point = correlation_and_structure(samples, batch_size=2)

    np.testing.assert_allclose(
        first["correlation_connected"],
        point["correlation_connected"],
    )
    np.testing.assert_array_equal(
        first["correlation_connected_ci_lower"],
        second["correlation_connected_ci_lower"],
    )
    np.testing.assert_array_equal(
        first["correlation_connected_ci_upper"],
        second["correlation_connected_ci_upper"],
    )
    assert first["n_chains"] == 4
    assert first["n_resamples"] == 40


def test_random_spin_g_zero_is_one() -> None:
    rng = np.random.default_rng(123)
    samples = rng.choice(
        np.array([-1, 1], dtype=np.int8), size=(16, 12, 12)
    )
    correlation = correlation_and_structure(samples, batch_size=4)
    assert abs(float(correlation["correlation_raw"][0]) - 1.0) < 1e-12
    assert abs(float(correlation["structure_sum_rule"]) - 1.0) < 1e-12
    observed_energy = float(np.mean(energy_per_spin(samples)))
    assert abs(float(correlation["energy_from_correlation"]) - observed_energy) < 1e-12
    assert (
        abs(
            float(correlation["s_zero"])
            - float(correlation["s_zero_from_magnetization"])
        )
        < 1e-12
    )
