"""Physical diagnostics for Stage 1 open-window model samples.

The Stage 1 model generates finite crops rather than periodic Monte Carlo
lattices.  Every spatial statistic in this module therefore uses open
boundaries: no bond or spin pair is allowed to wrap across a crop edge.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .crops import open_window_correlation


def _validate_spins(samples: np.ndarray) -> np.ndarray:
    """Return a validated ``(n, W, W)`` spin array without changing its values."""
    spins = np.asarray(samples)
    if spins.ndim != 3 or spins.shape[0] < 1 or spins.shape[1] != spins.shape[2]:
        raise ValueError("samples must have non-empty shape (n, W, W)")
    if spins.shape[1] < 2:
        raise ValueError("open-boundary observables require W >= 2")
    if not np.all((spins == -1) | (spins == 1)):
        raise ValueError("samples must contain only Ising spins {-1, +1}")
    return spins


def open_boundary_energy(samples: np.ndarray) -> np.ndarray:
    """Return per-sample open-boundary energy on the Stage 0 scale.

    Horizontal and vertical bonds are averaged separately, so a perfectly
    aligned crop has energy ``-2`` and a checkerboard has energy ``+2``.  This
    matches the scale of the Stage 0 periodic energy while never adding
    wraparound bonds.
    """
    spins = _validate_spins(samples).astype(np.float64, copy=False)
    horizontal = np.mean(spins[:, :, :-1] * spins[:, :, 1:], axis=(1, 2))
    vertical = np.mean(spins[:, :-1, :] * spins[:, 1:, :], axis=(1, 2))
    return -(horizontal + vertical)


def magnetization_distributions(
    samples: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed and absolute per-sample magnetization distributions."""
    spins = _validate_spins(samples)
    signed = np.mean(spins, axis=(1, 2), dtype=np.float64)
    return signed, np.abs(signed)


def binder_cumulant(magnetization: np.ndarray) -> float:
    """Compute the fourth-order Binder cumulant from per-sample magnetization."""
    values = np.asarray(magnetization, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("magnetization must be a non-empty one-dimensional array")
    second = float(np.mean(values**2))
    fourth = float(np.mean(values**4))
    return float(1.0 - fourth / (3.0 * second * second)) if second > 0.0 else float("nan")


def open_two_point_correlation(
    samples: np.ndarray,
    batch_size: int = 16,
) -> dict[str, np.ndarray | float | int]:
    """Return raw and connected radial two-point correlations.

    The connected curve subtracts the square of one pooled mean over all
    configurations and sites.  Per-configuration squared magnetizations are
    never subtracted, because doing so removes the critical zero mode.
    """
    spins = _validate_spins(samples)
    if spins.shape[0] < 2:
        raise ValueError(
            "connected correlation requires at least two configurations; "
            "use open_window_correlation for a single-field raw correlation"
        )
    result = open_window_correlation(spins, batch_size=batch_size)
    ensemble_mean_spin = float(np.mean(spins, dtype=np.float64))
    connected_offset = ensemble_mean_spin**2
    raw = np.asarray(result["correlation_raw"], dtype=np.float64)
    return {
        "r": np.asarray(result["r"], dtype=np.float64),
        "correlation_raw": raw,
        "correlation_connected": raw - connected_offset,
        "pair_count": np.asarray(result["pair_count"], dtype=np.float64),
        "mean_spin": ensemble_mean_spin,
        "ensemble_mean_spin": ensemble_mean_spin,
        "connected_offset": connected_offset,
        "n_configurations": int(spins.shape[0]),
    }


def open_directional_correlations(
    samples: np.ndarray,
) -> dict[str, np.ndarray | float | int]:
    """Return non-wrapping axis and diagonal correlations.

    These curves retain directional information that radial averaging can hide,
    which makes them useful for detecting raster or row/column artifacts.
    """
    spins = _validate_spins(samples).astype(np.float64, copy=False)
    if spins.shape[0] < 2:
        raise ValueError(
            "connected correlation requires at least two configurations"
        )
    width = spins.shape[1]
    maximum = width // 2
    distances = np.arange(maximum + 1, dtype=np.float64)
    axis = np.empty(maximum + 1, dtype=np.float64)
    diagonal = np.empty(maximum + 1, dtype=np.float64)
    axis[0] = 1.0
    diagonal[0] = 1.0
    for distance in range(1, maximum + 1):
        horizontal = spins[:, :, :-distance] * spins[:, :, distance:]
        vertical = spins[:, :-distance, :] * spins[:, distance:, :]
        main_diagonal = (
            spins[:, :-distance, :-distance]
            * spins[:, distance:, distance:]
        )
        anti_diagonal = (
            spins[:, :-distance, distance:]
            * spins[:, distance:, :-distance]
        )
        axis[distance] = 0.5 * (
            float(np.mean(horizontal)) + float(np.mean(vertical))
        )
        diagonal[distance] = 0.5 * (
            float(np.mean(main_diagonal)) + float(np.mean(anti_diagonal))
        )
    ensemble_mean_spin = float(np.mean(spins))
    connected_offset = ensemble_mean_spin**2
    return {
        "r": distances,
        "correlation_axis": axis,
        "correlation_diagonal": diagonal,
        "correlation_axis_connected": axis - connected_offset,
        "correlation_diagonal_connected": diagonal - connected_offset,
        "mean_spin": ensemble_mean_spin,
        "ensemble_mean_spin": ensemble_mean_spin,
        "connected_offset": connected_offset,
        "n_configurations": int(spins.shape[0]),
    }


def empirical_wasserstein_1d(first: np.ndarray, second: np.ndarray) -> float:
    """Compute the exact empirical one-dimensional Wasserstein-1 distance."""
    left = np.sort(np.asarray(first, dtype=np.float64).ravel())
    right = np.sort(np.asarray(second, dtype=np.float64).ravel())
    if left.size < 1 or right.size < 1:
        raise ValueError("both empirical distributions must be non-empty")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("empirical distributions must contain finite values")

    support = np.sort(np.concatenate((left, right)))
    if support.size < 2:
        return 0.0
    intervals = np.diff(support)
    left_cdf = np.searchsorted(left, support[:-1], side="right") / left.size
    right_cdf = np.searchsorted(right, support[:-1], side="right") / right.size
    return float(np.sum(np.abs(left_cdf - right_cdf) * intervals))


def normalized_relative_l2(
    candidate: np.ndarray,
    reference: np.ndarray,
) -> float:
    """Return ``||candidate-reference||_2 / ||reference||_2``."""
    first = np.asarray(candidate, dtype=np.float64)
    second = np.asarray(reference, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 1 or first.size < 1:
        raise ValueError("candidate and reference must be non-empty matching vectors")
    denominator = float(np.linalg.norm(second))
    numerator = float(np.linalg.norm(first - second))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def ensemble_observables(
    samples: np.ndarray,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compute Stage 1 distributions, scalar summaries, and open-window G(r)."""
    spins = _validate_spins(samples)
    energy = open_boundary_energy(spins)
    signed, absolute = magnetization_distributions(spins)
    correlation = open_two_point_correlation(spins, batch_size=batch_size)
    directional = open_directional_correlations(spins)
    position_mean = np.mean(spins, axis=0, dtype=np.float64)
    return {
        "n_samples": int(spins.shape[0]),
        "window_size": int(spins.shape[1]),
        "energy": energy,
        "magnetization": signed,
        "abs_magnetization": absolute,
        "energy_mean": float(np.mean(energy)),
        "energy_sd": _sample_sd(energy),
        "magnetization_mean": float(np.mean(signed)),
        "magnetization_sd": _sample_sd(signed),
        "abs_magnetization_mean": float(np.mean(absolute)),
        "abs_magnetization_sd": _sample_sd(absolute),
        "binder_u4": binder_cumulant(signed),
        "correlation": correlation,
        "directional_correlation": directional,
        "position_mean_rms": float(np.sqrt(np.mean(position_mean**2))),
    }


def _sample_sd(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _aligned_correlation_window(
    model: Mapping[str, Any],
    reference: Mapping[str, Any],
    r_min: float,
    r_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model_r = np.asarray(model["r"], dtype=np.float64)
    reference_r = np.asarray(reference["r"], dtype=np.float64)
    common_r, model_index, reference_index = np.intersect1d(
        model_r,
        reference_r,
        assume_unique=True,
        return_indices=True,
    )
    selected = (common_r >= r_min) & (common_r <= r_max)
    if not np.any(selected):
        raise ValueError("declared r window contains no common correlation bins")
    raw_model = np.asarray(model["correlation_raw"])[model_index][selected]
    raw_reference = np.asarray(reference["correlation_raw"])[reference_index][selected]
    connected_model = np.asarray(model["correlation_connected"])[model_index][selected]
    connected_reference = np.asarray(reference["correlation_connected"])[
        reference_index
    ][selected]
    return (
        common_r[selected],
        raw_model,
        raw_reference,
        connected_model,
        connected_reference,
    )


def compare_ensembles(
    model_samples: np.ndarray,
    reference_samples: np.ndarray,
    r_min: float = 1.0,
    r_max: float | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare generated and reference crops using declared Stage 1 metrics."""
    model = ensemble_observables(model_samples, batch_size=batch_size)
    reference = ensemble_observables(reference_samples, batch_size=batch_size)
    maximum_common_r = min(
        float(np.max(model["correlation"]["r"])),
        float(np.max(reference["correlation"]["r"])),
    )
    declared_r_max = maximum_common_r if r_max is None else float(r_max)
    if r_min < 0.0 or declared_r_max < r_min:
        raise ValueError("r window must satisfy 0 <= r_min <= r_max")

    r, raw_model, raw_reference, conn_model, conn_reference = (
        _aligned_correlation_window(
            model["correlation"],
            reference["correlation"],
            float(r_min),
            declared_r_max,
        )
    )
    directional_model = model["directional_correlation"]
    directional_reference = reference["directional_correlation"]
    directional_r = np.asarray(directional_model["r"], dtype=np.float64)
    directional_selected = (
        (directional_r >= float(r_min))
        & (directional_r <= declared_r_max)
    )
    if not np.any(directional_selected):
        raise ValueError("declared r window contains no directional bins")
    axis_model = np.asarray(
        directional_model["correlation_axis"],
        dtype=np.float64,
    )[directional_selected]
    axis_reference = np.asarray(
        directional_reference["correlation_axis"],
        dtype=np.float64,
    )[directional_selected]
    diagonal_model = np.asarray(
        directional_model["correlation_diagonal"],
        dtype=np.float64,
    )[directional_selected]
    diagonal_reference = np.asarray(
        directional_reference["correlation_diagonal"],
        dtype=np.float64,
    )[directional_selected]

    energy_mean_error = float(model["energy_mean"] - reference["energy_mean"])
    magnetization_mean_error = float(
        model["magnetization_mean"] - reference["magnetization_mean"]
    )
    abs_magnetization_mean_error = float(
        model["abs_magnetization_mean"] - reference["abs_magnetization_mean"]
    )
    binder_error = float(model["binder_u4"] - reference["binder_u4"])
    result = {
        "n_model": model["n_samples"],
        "n_reference": reference["n_samples"],
        "model_window_size": model["window_size"],
        "reference_window_size": reference["window_size"],
        "r_window": {
            "r_min": float(r_min),
            "r_max": declared_r_max,
            "r": r,
        },
        "energy_mean_error": energy_mean_error,
        "energy_mean_absolute_error": abs(energy_mean_error),
        "energy_wasserstein": empirical_wasserstein_1d(
            model["energy"], reference["energy"]
        ),
        "magnetization_mean_error": magnetization_mean_error,
        "magnetization_mean_absolute_error": abs(magnetization_mean_error),
        "magnetization_wasserstein": empirical_wasserstein_1d(
            model["magnetization"], reference["magnetization"]
        ),
        "abs_magnetization_mean_error": abs_magnetization_mean_error,
        "abs_magnetization_mean_absolute_error": abs(abs_magnetization_mean_error),
        "abs_magnetization_wasserstein": empirical_wasserstein_1d(
            model["abs_magnetization"], reference["abs_magnetization"]
        ),
        "binder_u4_error": binder_error,
        "binder_u4_absolute_error": abs(binder_error),
        "g_relative_l2": normalized_relative_l2(raw_model, raw_reference),
        "g_connected_relative_l2": normalized_relative_l2(
            conn_model, conn_reference
        ),
        "g_axis_relative_l2": normalized_relative_l2(
            axis_model,
            axis_reference,
        ),
        "g_diagonal_relative_l2": normalized_relative_l2(
            diagonal_model,
            diagonal_reference,
        ),
        "directional_anisotropy_rms_model": float(
            np.sqrt(np.mean((axis_model - diagonal_model) ** 2))
        ),
        "directional_anisotropy_rms_reference": float(
            np.sqrt(np.mean((axis_reference - diagonal_reference) ** 2))
        ),
        "position_mean_rms_model": model["position_mean_rms"],
        "position_mean_rms_reference": reference["position_mean_rms"],
    }
    return to_json_safe(result)


def patch_shuffle(
    samples: np.ndarray,
    tile_size: int,
    seed: int,
) -> np.ndarray:
    """Shuffle non-overlapping tiles independently within each sample.

    This negative control preserves the exact tile multiset of every crop while
    disrupting correlations extending across tile boundaries.
    """
    spins = _validate_spins(samples)
    width = spins.shape[1]
    if tile_size < 1 or width % tile_size != 0:
        raise ValueError("tile_size must be positive and divide the window size")

    tiles_per_axis = width // tile_size
    tile_count = tiles_per_axis * tiles_per_axis
    tiles = (
        spins.reshape(
            len(spins),
            tiles_per_axis,
            tile_size,
            tiles_per_axis,
            tile_size,
        )
        .transpose(0, 1, 3, 2, 4)
        .reshape(len(spins), tile_count, tile_size, tile_size)
    )
    shuffled = np.empty_like(tiles)
    rng = np.random.default_rng(seed)
    for sample_index in range(len(spins)):
        shuffled[sample_index] = tiles[sample_index, rng.permutation(tile_count)]
    return (
        shuffled.reshape(
            len(spins),
            tiles_per_axis,
            tiles_per_axis,
            tile_size,
            tile_size,
        )
        .transpose(0, 1, 3, 2, 4)
        .reshape(spins.shape)
    )


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy objects and non-finite floats for strict JSON."""
    if isinstance(value, np.ndarray):
        return [to_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return to_json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Sequence):
        return [to_json_safe(item) for item in value]
    raise TypeError(f"cannot convert {type(value).__name__} to JSON-safe data")


def json_safe_ensemble_summary(
    samples: np.ndarray,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Return a strict-JSON-safe Stage 1 physical summary."""
    return to_json_safe(ensemble_observables(samples, batch_size=batch_size))


__all__ = [
    "binder_cumulant",
    "compare_ensembles",
    "empirical_wasserstein_1d",
    "ensemble_observables",
    "json_safe_ensemble_summary",
    "magnetization_distributions",
    "normalized_relative_l2",
    "open_boundary_energy",
    "open_directional_correlations",
    "open_two_point_correlation",
    "patch_shuffle",
    "to_json_safe",
]
