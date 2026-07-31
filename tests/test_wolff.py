from __future__ import annotations

import numpy as np

from critical_ising.observables import energy_per_spin, magnetization_per_spin
from critical_ising.wolff import simulate_wolff_chain


def test_wolff_is_reproducible_by_seed() -> None:
    kwargs = dict(
        length=8,
        beta=0.3,
        burnin_sweeps=2.0,
        sweeps_between_samples=0.5,
        n_samples=8,
        seed=42,
    )
    first, first_metadata = simulate_wolff_chain(**kwargs)
    second, second_metadata = simulate_wolff_chain(**kwargs)
    np.testing.assert_array_equal(first, second)
    assert first_metadata == second_metadata


def test_beta_zero_has_single_spin_clusters_and_uniform_moments() -> None:
    samples, metadata = simulate_wolff_chain(
        length=12,
        beta=0.0,
        burnin_sweeps=20.0,
        sweeps_between_samples=1.0,
        n_samples=200,
        seed=7,
    )
    assert metadata["mean_cluster_size"] == 1.0
    assert abs(float(np.mean(energy_per_spin(samples)))) < 0.12
    assert abs(float(np.mean(magnetization_per_spin(samples)))) < 0.08


def test_invalid_arguments_are_rejected() -> None:
    try:
        simulate_wolff_chain(
            length=2,
            beta=0.3,
            burnin_sweeps=1.0,
            sweeps_between_samples=1.0,
            n_samples=4,
            seed=1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for length < 4")

