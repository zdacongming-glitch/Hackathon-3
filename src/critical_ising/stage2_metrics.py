"""Metrics for the frozen-checkpoint Stage 2 context extrapolation test.

Stage 2 evaluates open windows cropped from larger periodic Monte Carlo parent
fields.  Correlations therefore reuse the open-window estimator from Stage 1,
while the low-frequency spectrum uses a Hann taper instead of implicitly
wrapping the crop at its boundary.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .stage1_metrics import normalized_relative_l2


def _validate_spins(samples: np.ndarray) -> np.ndarray:
    spins = np.asarray(samples)
    if spins.ndim != 3 or spins.shape[1] != spins.shape[2]:
        raise ValueError("samples must have shape (n, width, width)")
    if spins.shape[0] < 1 or spins.shape[1] < 4:
        raise ValueError("samples require at least one field of width >= 4")
    if not np.all((spins == -1) | (spins == 1)):
        raise ValueError("samples must contain only -1 and +1")
    return spins


def fit_power_law(
    r: np.ndarray,
    values: np.ndarray,
    *,
    r_min: float,
    r_max: float,
) -> dict[str, Any]:
    """Fit ``values = amplitude * r**(-eta)`` in a declared interval."""

    radius = np.asarray(r, dtype=np.float64)
    correlation = np.asarray(values, dtype=np.float64)
    if radius.shape != correlation.shape or radius.ndim != 1:
        raise ValueError("r and values must be matching one-dimensional arrays")
    selected = (
        np.isfinite(radius)
        & np.isfinite(correlation)
        & (radius >= float(r_min))
        & (radius <= float(r_max))
        & (radius > 0.0)
        & (correlation > 0.0)
    )
    if int(np.sum(selected)) < 3:
        return {
            "available": False,
            "reason": "fewer than three positive finite bins in the fit window",
            "n_bins": int(np.sum(selected)),
            "r_min": float(r_min),
            "r_max": float(r_max),
        }

    x = np.log(radius[selected])
    y = np.log(correlation[selected])
    slope, intercept = np.polyfit(x, y, deg=1)
    fitted = slope * x + intercept
    residual_sum = float(np.sum((y - fitted) ** 2))
    total_sum = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 if total_sum == 0.0 else 1.0 - residual_sum / total_sum
    return {
        "available": True,
        "n_bins": int(len(x)),
        "r_min": float(np.min(radius[selected])),
        "r_max": float(np.max(radius[selected])),
        "eta": float(-slope),
        "amplitude": float(np.exp(intercept)),
        "r_squared": float(r_squared),
    }


def effective_eta(r: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    """Return adjacent-bin log slopes for positive correlation values."""

    radius = np.asarray(r, dtype=np.float64)
    correlation = np.asarray(values, dtype=np.float64)
    if radius.shape != correlation.shape or radius.ndim != 1:
        raise ValueError("r and values must be matching one-dimensional arrays")
    selected = (
        np.isfinite(radius)
        & np.isfinite(correlation)
        & (radius > 0.0)
        & (correlation > 0.0)
    )
    radius = radius[selected]
    correlation = correlation[selected]
    if len(radius) < 2:
        return {
            "available": False,
            "reason": "fewer than two positive finite bins",
            "r": [],
            "eta": [],
        }
    log_r = np.log(radius)
    eta = -np.diff(np.log(correlation)) / np.diff(log_r)
    return {
        "available": True,
        "r": np.sqrt(radius[:-1] * radius[1:]),
        "eta": eta,
    }


def _aligned_correlations(
    model: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model_r = np.asarray(model["r"], dtype=np.float64)
    reference_r = np.asarray(reference["r"], dtype=np.float64)
    common_r, model_index, reference_index = np.intersect1d(
        model_r,
        reference_r,
        assume_unique=True,
        return_indices=True,
    )
    return (
        common_r,
        np.asarray(model["correlation_raw"], dtype=np.float64)[model_index],
        np.asarray(reference["correlation_raw"], dtype=np.float64)[reference_index],
        np.asarray(model["correlation_connected"], dtype=np.float64)[model_index],
        np.asarray(reference["correlation_connected"], dtype=np.float64)[
            reference_index
        ],
    )


def tail_correlation_metrics(
    model: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    r_seen: float,
    r_max: float,
) -> dict[str, Any]:
    """Compare correlations strictly beyond the predeclared seen radius."""

    if r_seen < 0.0 or r_max <= r_seen:
        return {
            "available": False,
            "reason": "the declared tail interval is empty",
            "r_seen": float(r_seen),
            "r_max": float(r_max),
            "n_bins": 0,
        }
    r, raw_model, raw_reference, connected_model, connected_reference = (
        _aligned_correlations(model, reference)
    )
    selected = (r > float(r_seen)) & (r <= float(r_max))
    if not np.any(selected):
        return {
            "available": False,
            "reason": "no common correlation bins lie in the declared tail",
            "r_seen": float(r_seen),
            "r_max": float(r_max),
            "n_bins": 0,
        }

    r = r[selected]
    raw_model = raw_model[selected]
    raw_reference = raw_reference[selected]
    connected_model = connected_model[selected]
    connected_reference = connected_reference[selected]
    model_fit = fit_power_law(
        r,
        connected_model,
        r_min=float(np.min(r)),
        r_max=float(np.max(r)),
    )
    reference_fit = fit_power_law(
        r,
        connected_reference,
        r_min=float(np.min(r)),
        r_max=float(np.max(r)),
    )
    eta_error = None
    if model_fit["available"] and reference_fit["available"]:
        eta_error = float(model_fit["eta"] - reference_fit["eta"])
    return {
        "available": True,
        "r_seen": float(r_seen),
        "r_min": float(np.min(r)),
        "r_max": float(np.max(r)),
        "n_bins": int(len(r)),
        "r": r,
        "raw_model": raw_model,
        "raw_reference": raw_reference,
        "connected_model": connected_model,
        "connected_reference": connected_reference,
        "g_relative_l2": normalized_relative_l2(raw_model, raw_reference),
        "g_connected_relative_l2": normalized_relative_l2(
            connected_model,
            connected_reference,
        ),
        "model_eta_fit": model_fit,
        "reference_eta_fit": reference_fit,
        "eta_error": eta_error,
        "model_effective_eta": effective_eta(r, connected_model),
        "reference_effective_eta": effective_eta(r, connected_reference),
    }


def windowed_structure_factor(
    samples: np.ndarray,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Estimate an open-window structure factor with a separable Hann taper."""

    spins = _validate_spins(samples)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    width = spins.shape[1]
    taper_1d = np.hanning(width)
    taper = np.outer(taper_1d, taper_1d)
    normalization = float(np.sum(taper**2))
    if normalization <= 0.0:
        raise ValueError("the Hann taper has zero normalization")

    ensemble_mean = float(np.mean(spins, dtype=np.float64))
    accumulated = np.zeros((width, width), dtype=np.float64)
    for start in range(0, len(spins), batch_size):
        current = spins[start : start + batch_size].astype(np.float64, copy=False)
        transformed = np.fft.fft2(
            (current - ensemble_mean) * taper[None, :, :],
            axes=(-2, -1),
        )
        accumulated += np.sum(np.abs(transformed) ** 2, axis=0)
    return np.fft.fftshift(accumulated / (len(spins) * normalization))


def radial_windowed_structure_factor(
    samples: np.ndarray,
    *,
    max_index: int | None = None,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Radially average the tapered spectrum in integer frequency-index bins."""

    spectrum = windowed_structure_factor(samples, batch_size=batch_size)
    width = spectrum.shape[0]
    frequency = np.fft.fftshift(np.fft.fftfreq(width) * width)
    kx, ky = np.meshgrid(frequency, frequency, indexing="xy")
    radius = np.sqrt(kx**2 + ky**2)
    upper = width // 2 if max_index is None else min(int(max_index), width // 2)
    if upper < 0:
        raise ValueError("max_index must be non-negative")
    indices: list[int] = []
    values: list[float] = []
    counts: list[int] = []
    for index in range(upper + 1):
        selected = (radius >= index - 0.5) & (radius < index + 0.5)
        if not np.any(selected):
            continue
        indices.append(index)
        values.append(float(np.mean(spectrum[selected])))
        counts.append(int(np.sum(selected)))
    return {
        "k_index": np.asarray(indices, dtype=np.int64),
        "structure_factor": np.asarray(values, dtype=np.float64),
        "n_modes": np.asarray(counts, dtype=np.int64),
    }


def low_k_structure_metrics(
    model_samples: np.ndarray,
    reference_samples: np.ndarray,
    *,
    k_max_index: int,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare nonzero low-frequency tapered structure-factor bins."""

    if k_max_index < 1:
        raise ValueError("k_max_index must be at least one")
    model = radial_windowed_structure_factor(
        model_samples,
        max_index=k_max_index,
        batch_size=batch_size,
    )
    reference = radial_windowed_structure_factor(
        reference_samples,
        max_index=k_max_index,
        batch_size=batch_size,
    )
    common, model_index, reference_index = np.intersect1d(
        model["k_index"],
        reference["k_index"],
        assume_unique=True,
        return_indices=True,
    )
    selected = (common >= 1) & (common <= int(k_max_index))
    if not np.any(selected):
        return {
            "available": False,
            "reason": "no common nonzero low-frequency bins",
            "k_max_index": int(k_max_index),
        }
    common = common[selected]
    model_values = model["structure_factor"][model_index][selected]
    reference_values = reference["structure_factor"][reference_index][selected]
    return {
        "available": True,
        "k_index": common,
        "model": model_values,
        "reference": reference_values,
        "relative_l2": normalized_relative_l2(model_values, reference_values),
        "k_max_index": int(k_max_index),
    }


__all__ = [
    "effective_eta",
    "fit_power_law",
    "low_k_structure_metrics",
    "radial_windowed_structure_factor",
    "tail_correlation_metrics",
    "windowed_structure_factor",
]
