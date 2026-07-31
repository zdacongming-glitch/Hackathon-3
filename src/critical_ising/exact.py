"""Exact enumeration benchmarks for the periodic 4x4 Ising model."""

from __future__ import annotations

from typing import Any

import numpy as np

from .observables import energy_per_spin, magnetization_per_spin


def enumerate_periodic_ising_l4(beta: float) -> dict[str, Any]:
    """Enumerate all 2^16 spin states and return exact Gibbs expectations."""
    if beta < 0.0:
        raise ValueError("beta must be non-negative")
    length = 4
    n_sites = length * length
    state_ids = np.arange(1 << n_sites, dtype=np.uint32)
    bit_positions = np.arange(n_sites, dtype=np.uint32)
    bits = ((state_ids[:, None] >> bit_positions[None, :]) & 1).astype(np.int8)
    spins = (2 * bits - 1).reshape(-1, length, length)
    energy_density = energy_per_spin(spins)
    energy_total = energy_density * n_sites
    magnetization = magnetization_per_spin(spins)

    log_weight = -beta * energy_total
    log_weight -= np.max(log_weight)
    weights = np.exp(log_weight)
    weights /= np.sum(weights)

    m2 = float(np.sum(weights * magnetization**2))
    m4 = float(np.sum(weights * magnetization**4))
    binder = 1.0 - m4 / (3.0 * m2 * m2)
    return {
        "length": length,
        "beta": float(beta),
        "partition_log_shifted": float(np.log(np.sum(np.exp(log_weight)))),
        "energy_mean": float(np.sum(weights * energy_density)),
        "energy_second_moment": float(np.sum(weights * energy_density**2)),
        "magnetization_mean": float(np.sum(weights * magnetization)),
        "abs_magnetization_mean": float(
            np.sum(weights * np.abs(magnetization))
        ),
        "m2": m2,
        "m4": m4,
        "binder_u4": float(binder),
    }

