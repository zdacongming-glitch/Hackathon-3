"""Thermodynamic, correlation, and local-calibration observables."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def energy_per_spin(samples: np.ndarray) -> np.ndarray:
    """Periodic nearest-neighbor energy per spin for J=1 and h=0."""
    spins = np.asarray(samples, dtype=np.int8)
    horizontal = spins * np.roll(spins, shift=-1, axis=-1)
    vertical = spins * np.roll(spins, shift=-1, axis=-2)
    return -(horizontal + vertical).mean(axis=(-2, -1), dtype=np.float64)


def magnetization_per_spin(samples: np.ndarray) -> np.ndarray:
    """Signed magnetization per spin."""
    return np.asarray(samples).mean(axis=(-2, -1), dtype=np.float64)


def thermodynamic_summary(samples: np.ndarray, beta: float) -> dict[str, Any]:
    """Compute scalar observables and retain their per-sample series."""
    energy = energy_per_spin(samples)
    magnetization = magnetization_per_spin(samples)
    abs_magnetization = np.abs(magnetization)
    m2 = float(np.mean(magnetization**2))
    m4 = float(np.mean(magnetization**4))
    binder = float(1.0 - m4 / (3.0 * m2 * m2)) if m2 > 0.0 else float("nan")
    n_sites = samples.shape[-1] * samples.shape[-2]
    susceptibility = float(
        beta
        * n_sites
        * (np.mean(magnetization**2) - np.mean(magnetization) ** 2)
    )
    return {
        "energy": energy,
        "magnetization": magnetization,
        "abs_magnetization": abs_magnetization,
        "energy_mean": float(np.mean(energy)),
        "energy_sd": float(np.std(energy, ddof=1)),
        "magnetization_mean": float(np.mean(magnetization)),
        "abs_magnetization_mean": float(np.mean(abs_magnetization)),
        "binder_u4": binder,
        "susceptibility": susceptibility,
    }


def mean_structure_factor(
    samples: np.ndarray,
    batch_size: int = 32,
) -> np.ndarray:
    """Return S(k)=E[|FFT(s)|^2]/N without storing all complex FFTs."""
    spins = np.asarray(samples)
    n_samples, length, width = spins.shape
    if length != width:
        raise ValueError("samples must be square lattices")
    power_sum = np.zeros((length, length), dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        batch = spins[start : start + batch_size].astype(np.float64, copy=False)
        transformed = np.fft.fft2(batch, axes=(-2, -1))
        power_sum += np.sum(np.abs(transformed) ** 2, axis=0)
    return power_sum / (n_samples * length * length)


def _radial_bin_map(length: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.arange(length)
    displacement = np.minimum(coords, length - coords)
    dx, dy = np.meshgrid(displacement, displacement, indexing="ij")
    radius_bins = np.rint(np.sqrt(dx * dx + dy * dy)).astype(np.int32)
    valid = radius_bins <= length // 2
    return radius_bins, valid


def radial_average(field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radially average a periodic 2D field using rounded integer distance bins."""
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("field must be a square 2D array")
    bins, valid = _radial_bin_map(values.shape[0])
    bin_ids = bins[valid].ravel()
    weights = values[valid].ravel()
    counts = np.bincount(bin_ids)
    sums = np.bincount(bin_ids, weights=weights)
    nonzero = counts > 0
    radii = np.arange(len(counts))[nonzero]
    averages = sums[nonzero] / counts[nonzero]
    return radii.astype(np.float64), averages, counts[nonzero]


def correlation_and_structure(
    samples: np.ndarray,
    batch_size: int = 32,
) -> dict[str, np.ndarray | float]:
    """Compute periodic ensemble correlation and structure-factor summaries.

    The connected estimator subtracts the square of one pooled mean over every
    configuration and lattice site.  It deliberately does not subtract each
    configuration's squared magnetization, which would remove the critical
    zero mode and force single-field long-distance correlations toward zero.
    """
    spins = np.asarray(samples)
    if spins.ndim != 3 or spins.shape[1] != spins.shape[2]:
        raise ValueError("samples must have shape (n, L, L)")
    if spins.shape[0] < 2:
        raise ValueError(
            "connected correlation requires at least two configurations; "
            "use mean_structure_factor for a single-field raw correlation"
        )
    structure = mean_structure_factor(spins, batch_size=batch_size)
    correlation_2d = np.fft.ifft2(structure).real
    ensemble_mean_spin = float(np.mean(spins, dtype=np.float64))
    connected_offset = ensemble_mean_spin**2
    connected_2d = correlation_2d - connected_offset
    radii, correlation_raw, radial_counts = radial_average(correlation_2d)
    _, correlation_connected, _ = radial_average(connected_2d)

    length = samples.shape[-1]
    axis_distance = np.arange(length // 2 + 1)
    correlation_axis = np.array(
        [
            np.mean(
                [
                    correlation_2d[r % length, 0],
                    correlation_2d[-r % length, 0],
                    correlation_2d[0, r % length],
                    correlation_2d[0, -r % length],
                ]
            )
            for r in axis_distance
        ],
        dtype=np.float64,
    )
    correlation_diagonal = np.array(
        [
            np.mean(
                [
                    correlation_2d[r % length, r % length],
                    correlation_2d[r % length, -r % length],
                    correlation_2d[-r % length, r % length],
                    correlation_2d[-r % length, -r % length],
                ]
            )
            for r in axis_distance
        ],
        dtype=np.float64,
    )
    s_zero = float(structure[0, 0])
    s_min = float(
        np.mean(
            [
                structure[1, 0],
                structure[-1, 0],
                structure[0, 1],
                structure[0, -1],
            ]
        )
    )
    ratio = s_zero / s_min - 1.0 if s_min > 0.0 else float("nan")
    xi_second_moment = (
        float(math.sqrt(ratio) / (2.0 * math.sin(math.pi / length)))
        if np.isfinite(ratio) and ratio > 0.0
        else float("nan")
    )
    structure_sum_rule = float(np.sum(structure) / (length * length))
    energy_from_correlation = float(
        -(correlation_2d[1, 0] + correlation_2d[0, 1])
    )
    magnetization = magnetization_per_spin(spins)
    s_zero_from_magnetization = float(
        length * length * np.mean(magnetization**2)
    )
    return {
        "r": radii,
        "correlation_raw": correlation_raw,
        "correlation_connected": correlation_connected,
        "radial_counts": radial_counts,
        "structure_factor": structure,
        "correlation_2d": correlation_2d,
        "axis_distance": axis_distance,
        "correlation_axis": correlation_axis,
        "correlation_diagonal": correlation_diagonal,
        "mean_spin": ensemble_mean_spin,
        "ensemble_mean_spin": ensemble_mean_spin,
        "connected_offset": connected_offset,
        "n_configurations": int(spins.shape[0]),
        "s_zero": s_zero,
        "s_min": s_min,
        "xi_second_moment": xi_second_moment,
        "xi_over_l": xi_second_moment / length,
        "structure_sum_rule": structure_sum_rule,
        "energy_from_correlation": energy_from_correlation,
        "s_zero_from_magnetization": s_zero_from_magnetization,
    }


def chain_bootstrap_correlation(
    samples: np.ndarray,
    chain_ids: np.ndarray,
    *,
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    seed: int = 0,
    batch_size: int = 32,
) -> dict[str, np.ndarray | float | int]:
    """Return periodic ensemble G(r) with independent-chain bootstrap bands.

    Whole chains, rather than individual configurations, are sampled with
    replacement.  For every bootstrap replicate the raw curve is pooled first,
    the pooled spin mean is computed second, and only then is its square
    subtracted to form the connected curve.
    """
    spins = np.asarray(samples)
    labels = np.asarray(chain_ids)
    if spins.ndim != 3 or spins.shape[1] != spins.shape[2]:
        raise ValueError("samples must have shape (n, L, L)")
    if labels.ndim != 1 or labels.shape[0] != spins.shape[0]:
        raise ValueError("chain_ids must have shape (n_configurations,)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1")

    unique_chains = np.unique(labels)
    if unique_chains.size < 2:
        raise ValueError("chain bootstrap requires at least two independent chains")

    point = correlation_and_structure(spins, batch_size=batch_size)
    chain_curves: list[np.ndarray] = []
    chain_means: list[float] = []
    chain_sizes: list[int] = []
    for chain in unique_chains:
        selected = spins[labels == chain]
        if selected.shape[0] < 2:
            raise ValueError(
                "each chain must contain at least two configurations"
            )
        chain_result = correlation_and_structure(
            selected,
            batch_size=batch_size,
        )
        chain_curves.append(
            np.asarray(chain_result["correlation_raw"], dtype=np.float64)
        )
        chain_means.append(float(chain_result["ensemble_mean_spin"]))
        chain_sizes.append(int(selected.shape[0]))

    raw_by_chain = np.stack(chain_curves, axis=0)
    mean_by_chain = np.asarray(chain_means, dtype=np.float64)
    size_by_chain = np.asarray(chain_sizes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    raw_replicates = np.empty(
        (n_resamples, raw_by_chain.shape[1]),
        dtype=np.float64,
    )
    connected_replicates = np.empty_like(raw_replicates)
    for replicate in range(n_resamples):
        draw = rng.integers(0, unique_chains.size, size=unique_chains.size)
        weights = size_by_chain[draw]
        pooled_raw = np.average(
            raw_by_chain[draw],
            axis=0,
            weights=weights,
        )
        pooled_mean = float(np.average(mean_by_chain[draw], weights=weights))
        raw_replicates[replicate] = pooled_raw
        connected_replicates[replicate] = pooled_raw - pooled_mean**2

    tail = 0.5 * (1.0 - confidence_level)
    lower_quantile, upper_quantile = tail, 1.0 - tail
    return {
        "r": np.asarray(point["r"], dtype=np.float64),
        "correlation_raw": np.asarray(
            point["correlation_raw"],
            dtype=np.float64,
        ),
        "correlation_connected": np.asarray(
            point["correlation_connected"],
            dtype=np.float64,
        ),
        "ensemble_mean_spin": float(point["ensemble_mean_spin"]),
        "connected_offset": float(point["connected_offset"]),
        "correlation_raw_ci_lower": np.quantile(
            raw_replicates,
            lower_quantile,
            axis=0,
        ),
        "correlation_raw_ci_upper": np.quantile(
            raw_replicates,
            upper_quantile,
            axis=0,
        ),
        "correlation_connected_ci_lower": np.quantile(
            connected_replicates,
            lower_quantile,
            axis=0,
        ),
        "correlation_connected_ci_upper": np.quantile(
            connected_replicates,
            upper_quantile,
            axis=0,
        ),
        "confidence_level": float(confidence_level),
        "n_chains": int(unique_chains.size),
        "n_resamples": int(n_resamples),
    }


def low_mode_structure_series(samples: np.ndarray) -> np.ndarray:
    """Per-sample average S(k_min) over the two positive lattice axes."""
    spins = np.asarray(samples, dtype=np.float64)
    length = spins.shape[-1]
    coordinates = np.arange(length, dtype=np.float64)
    phase = np.exp(-2j * np.pi * coordinates / length)
    mode_x = np.einsum("nxy,x->n", spins, phase, optimize=True)
    mode_y = np.einsum("nxy,y->n", spins, phase, optimize=True)
    return (np.abs(mode_x) ** 2 + np.abs(mode_y) ** 2) / (
        2.0 * length * length
    )


def fit_eta(
    radii: np.ndarray,
    correlation: np.ndarray,
    r_min: int,
    r_max: int,
) -> dict[str, float]:
    """Fit log G(r) = intercept - eta log r on a declared window."""
    r = np.asarray(radii, dtype=np.float64)
    g = np.asarray(correlation, dtype=np.float64)
    valid = (r >= r_min) & (r <= r_max) & np.isfinite(g) & (g > 0.0)
    if np.count_nonzero(valid) < 3:
        return {
            "eta_hat": float("nan"),
            "eta_intercept": float("nan"),
            "eta_r_squared": float("nan"),
            "eta_n_points": float(np.count_nonzero(valid)),
        }
    x = np.log(r[valid])
    y = np.log(g[valid])
    slope, intercept = np.polyfit(x, y, deg=1)
    predicted = intercept + slope * x
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0.0 else float("nan")
    return {
        "eta_hat": float(-slope),
        "eta_intercept": float(intercept),
        "eta_r_squared": float(r_squared),
        "eta_n_points": float(np.count_nonzero(valid)),
    }


def local_gibbs_calibration(samples: np.ndarray, beta: float) -> list[dict[str, float]]:
    """Compare empirical local conditionals with the exact Ising logistic rule."""
    spins = np.asarray(samples, dtype=np.int8)
    neighbor_sum = (
        np.roll(spins, 1, axis=-2)
        + np.roll(spins, -1, axis=-2)
        + np.roll(spins, 1, axis=-1)
        + np.roll(spins, -1, axis=-1)
    )
    rows: list[dict[str, float]] = []
    for value in (-4, -2, 0, 2, 4):
        selected = neighbor_sum == value
        count = int(np.count_nonzero(selected))
        positive = int(np.count_nonzero(spins[selected] == 1))
        empirical = positive / count if count > 0 else float("nan")
        exact = 1.0 / (1.0 + math.exp(-2.0 * beta * value))
        standard_error = (
            math.sqrt(max(empirical * (1.0 - empirical), 0.0) / count)
            if count > 0 and np.isfinite(empirical)
            else float("nan")
        )
        rows.append(
            {
                "neighbor_sum": float(value),
                "count": float(count),
                "empirical_p_plus": float(empirical),
                "exact_p_plus": float(exact),
                "absolute_error": float(abs(empirical - exact)),
                "binomial_se": float(standard_error),
            }
        )
    return rows
