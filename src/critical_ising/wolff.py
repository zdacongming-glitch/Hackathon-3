"""Numba implementation of the periodic 2D Ising Wolff cluster sampler."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

BETA_CRITICAL = 0.5 * math.log(1.0 + math.sqrt(2.0))


@njit(cache=True, nogil=True)
def _wolff_cluster_flip(
    spins: np.ndarray,
    beta: float,
    marks: np.ndarray,
    stack: np.ndarray,
    cluster_sites: np.ndarray,
    marker: int,
) -> int:
    """Flip one Wolff cluster and return its size."""
    length = spins.shape[0]
    n_sites = length * length
    p_add = 1.0 - math.exp(-2.0 * beta)

    seed = np.random.randint(0, n_sites)
    seed_row = seed // length
    seed_col = seed - seed_row * length
    target_spin = spins[seed_row, seed_col]

    stack_size = 1
    cluster_size = 1
    stack[0] = seed
    cluster_sites[0] = seed
    marks[seed] = marker

    while stack_size > 0:
        stack_size -= 1
        site = stack[stack_size]
        row = site // length
        col = site - row * length

        up = ((row - 1) % length) * length + col
        down = ((row + 1) % length) * length + col
        left = row * length + ((col - 1) % length)
        right = row * length + ((col + 1) % length)

        neighbors = (up, down, left, right)
        for neighbor in neighbors:
            if marks[neighbor] == marker:
                continue
            n_row = neighbor // length
            n_col = neighbor - n_row * length
            if spins[n_row, n_col] != target_spin:
                continue
            if np.random.random() >= p_add:
                continue
            marks[neighbor] = marker
            stack[stack_size] = neighbor
            stack_size += 1
            cluster_sites[cluster_size] = neighbor
            cluster_size += 1

    for index in range(cluster_size):
        site = cluster_sites[index]
        row = site // length
        col = site - row * length
        spins[row, col] = -spins[row, col]

    return cluster_size


@njit(cache=True, nogil=True)
def _simulate_wolff_chain_numba(
    length: int,
    beta: float,
    adaptation_sweeps: float,
    pilot_cluster_steps: int,
    pilot_rounds: int,
    burnin_sweeps: float,
    sweeps_between_samples: float,
    n_samples: int,
    seed: int,
    initial_state_code: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one chain with a fixed production interval chosen before sampling."""
    np.random.seed(seed)
    n_sites = length * length
    spins = np.empty((length, length), dtype=np.int8)
    for row in range(length):
        for col in range(length):
            if initial_state_code == 1:
                spins[row, col] = 1
            elif initial_state_code == -1:
                spins[row, col] = -1
            else:
                spins[row, col] = 1 if np.random.random() < 0.5 else -1

    marks = np.zeros(n_sites, dtype=np.int32)
    stack = np.empty(n_sites, dtype=np.int32)
    cluster_sites = np.empty(n_sites, dtype=np.int32)
    marker = 1

    # Adaptation samples are never retained. The state-dependent stopping rule is
    # confined to this pre-burn-in phase, after which all counts are fixed.
    adaptation_target = max(1, int(math.ceil(adaptation_sweeps * n_sites)))
    adaptation_updated = 0
    adaptation_steps = 0
    while adaptation_updated < adaptation_target:
        cluster_size = _wolff_cluster_flip(
            spins, beta, marks, stack, cluster_sites, marker
        )
        marker += 1
        adaptation_updated += cluster_size
        adaptation_steps += 1

    pilot_mean_cluster_size = 0.0
    for _ in range(pilot_rounds):
        pilot_cluster_sum = 0.0
        for _ in range(pilot_cluster_steps):
            cluster_size = _wolff_cluster_flip(
                spins, beta, marks, stack, cluster_sites, marker
            )
            marker += 1
            pilot_cluster_sum += cluster_size
        pilot_mean_cluster_size = pilot_cluster_sum / pilot_cluster_steps

    steps_per_sweep = n_sites / pilot_mean_cluster_size
    burnin_steps = max(1, int(math.ceil(burnin_sweeps * steps_per_sweep)))
    burnin_cluster_sum = 0.0
    for _ in range(burnin_steps):
        cluster_size = _wolff_cluster_flip(
            spins, beta, marks, stack, cluster_sites, marker
        )
        marker += 1
        burnin_cluster_sum += cluster_size

    # A second fixed-length pilot is taken only after burn-in. It prevents a hot
    # random start at criticality from locking in an excessively conservative
    # production interval while remaining outside the retained sample.
    production_pilot_cluster_sum = 0.0
    for _ in range(pilot_cluster_steps):
        cluster_size = _wolff_cluster_flip(
            spins, beta, marks, stack, cluster_sites, marker
        )
        marker += 1
        production_pilot_cluster_sum += cluster_size
    production_pilot_mean_cluster_size = (
        production_pilot_cluster_sum / pilot_cluster_steps
    )
    production_steps_per_sweep = (
        n_sites / production_pilot_mean_cluster_size
    )
    gap_cluster_steps = max(
        1, int(math.ceil(sweeps_between_samples * production_steps_per_sweep))
    )

    samples = np.empty((n_samples, length, length), dtype=np.int8)
    gap_updated = np.empty(n_samples, dtype=np.int64)

    production_cluster_count = 0
    production_cluster_sum = 0.0
    production_cluster_sq_sum = 0.0
    production_cluster_max = 0
    for sample_index in range(n_samples):
        updated = 0
        for _ in range(gap_cluster_steps):
            cluster_size = _wolff_cluster_flip(
                spins, beta, marks, stack, cluster_sites, marker
            )
            marker += 1
            updated += cluster_size
            production_cluster_count += 1
            production_cluster_sum += cluster_size
            production_cluster_sq_sum += cluster_size * cluster_size
            if cluster_size > production_cluster_max:
                production_cluster_max = cluster_size

        gap_updated[sample_index] = updated
        samples[sample_index, :, :] = spins

    metadata = np.array(
        [
            float(adaptation_updated),
            float(adaptation_steps),
            float(pilot_mean_cluster_size),
            float(burnin_steps),
            float(burnin_cluster_sum),
            float(production_pilot_mean_cluster_size),
            float(gap_cluster_steps),
            float(production_cluster_count),
            production_cluster_sum,
            production_cluster_sq_sum,
            float(production_cluster_max),
        ],
        dtype=np.float64,
    )
    return samples, gap_updated, metadata


def simulate_wolff_chain(
    length: int,
    beta: float,
    burnin_sweeps: float,
    sweeps_between_samples: float,
    n_samples: int,
    seed: int,
    adaptation_sweeps: float = 3.0,
    pilot_cluster_steps: int = 128,
    pilot_rounds: int = 2,
    initial_state: str = "random",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate one deterministic-by-seed Wolff chain.

    A short, unrecorded adaptation phase estimates the equilibrium mean cluster
    size. The production interval is then frozen to a fixed number of cluster
    steps. This avoids sampling at state-dependent stopping times.
    """
    if length < 4:
        raise ValueError("length must be at least 4")
    if beta < 0.0:
        raise ValueError("beta must be non-negative")
    if burnin_sweeps <= 0.0 or sweeps_between_samples <= 0.0:
        raise ValueError("sweep counts must be positive")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if (
        adaptation_sweeps <= 0.0
        or pilot_cluster_steps < 16
        or pilot_rounds < 1
    ):
        raise ValueError(
            "adaptation_sweeps must be positive, pilot >= 16, and rounds >= 1"
        )
    initial_codes = {"minus": -1, "random": 0, "plus": 1}
    if initial_state not in initial_codes:
        raise ValueError("initial_state must be 'minus', 'random', or 'plus'")

    samples, gap_updated, raw = _simulate_wolff_chain_numba(
        int(length),
        float(beta),
        float(adaptation_sweeps),
        int(pilot_cluster_steps),
        int(pilot_rounds),
        float(burnin_sweeps),
        float(sweeps_between_samples),
        int(n_samples),
        int(seed),
        int(initial_codes[initial_state]),
    )
    cluster_count = int(raw[7])
    cluster_mean = float(raw[8] / cluster_count)
    cluster_variance = max(float(raw[9] / cluster_count - cluster_mean**2), 0.0)
    metadata: dict[str, Any] = {
        "length": int(length),
        "beta": float(beta),
        "seed": int(seed),
        "initial_state": initial_state,
        "n_samples": int(n_samples),
        "adaptation_updated_spins": int(raw[0]),
        "adaptation_cluster_steps": int(raw[1]),
        "initial_pilot_mean_cluster_size": float(raw[2]),
        "initial_pilot_rounds": int(pilot_rounds),
        "initial_pilot_cluster_steps_total": int(
            pilot_rounds * pilot_cluster_steps
        ),
        "burnin_cluster_steps": int(raw[3]),
        "burnin_mean_cluster_size": float(raw[4] / raw[3]),
        "pilot_mean_cluster_size": float(raw[5]),
        "fixed_cluster_steps_per_gap": int(raw[6]),
        "production_cluster_flips": cluster_count,
        "mean_cluster_size": cluster_mean,
        "std_cluster_size": math.sqrt(cluster_variance),
        "max_cluster_size": int(raw[10]),
        "mean_cluster_fraction": cluster_mean / (length * length),
        "mean_realized_gap_sweeps": float(
            np.mean(gap_updated) / (length * length)
        ),
        "mean_cluster_flips_per_gap": float(raw[6]),
    }
    return samples, metadata


def warm_up_numba() -> None:
    """Compile the kernels with a tiny deterministic run."""
    simulate_wolff_chain(
        length=4,
        beta=0.2,
        burnin_sweeps=1.0,
        sweeps_between_samples=0.5,
        n_samples=2,
        seed=1,
        adaptation_sweeps=1.0,
        pilot_cluster_steps=16,
        pilot_rounds=1,
    )
