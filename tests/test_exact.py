from __future__ import annotations

import numpy as np

from critical_ising.exact import enumerate_periodic_ising_l4
from critical_ising.observables import thermodynamic_summary
from critical_ising.wolff import simulate_wolff_chain


def test_l4_exact_enumeration_at_beta_zero() -> None:
    exact = enumerate_periodic_ising_l4(beta=0.0)
    n_sites = 16
    assert abs(exact["energy_mean"]) < 1e-14
    assert abs(exact["magnetization_mean"]) < 1e-14
    assert abs(exact["m2"] - 1.0 / n_sites) < 1e-14
    assert abs(exact["binder_u4"] - 2.0 / (3.0 * n_sites)) < 1e-14


def test_wolff_matches_l4_exact_reference() -> None:
    beta = 0.3
    exact = enumerate_periodic_ising_l4(beta)
    samples, _ = simulate_wolff_chain(
        length=4,
        beta=beta,
        adaptation_sweeps=4.0,
        pilot_cluster_steps=128,
        burnin_sweeps=30.0,
        sweeps_between_samples=1.0,
        n_samples=5000,
        seed=20260731,
        initial_state="plus",
    )
    observed = thermodynamic_summary(samples, beta)
    assert abs(observed["energy_mean"] - exact["energy_mean"]) < 0.03
    observed_m2 = float(np.mean(observed["magnetization"] ** 2))
    assert abs(observed_m2 - exact["m2"]) < 0.03

