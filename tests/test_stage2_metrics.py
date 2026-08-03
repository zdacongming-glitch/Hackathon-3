from __future__ import annotations

import numpy as np
import pytest

from critical_ising.stage2_metrics import (
    effective_eta,
    fit_power_law,
    low_k_structure_metrics,
    tail_correlation_metrics,
    windowed_structure_factor,
)


def _correlation_payload(r: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "r": r,
        "correlation_raw": values,
        "correlation_connected": values,
    }


def test_power_law_fit_recovers_eta() -> None:
    r = np.arange(2.0, 34.0)
    values = 1.7 * r ** (-0.25)
    fit = fit_power_law(r, values, r_min=4.0, r_max=30.0)

    assert fit["available"] is True
    assert fit["eta"] == pytest.approx(0.25, abs=1e-12)
    assert fit["amplitude"] == pytest.approx(1.7, rel=1e-12)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-12)


def test_effective_eta_recovers_adjacent_power_law_slopes() -> None:
    r = np.arange(1.0, 12.0)
    result = effective_eta(r, 2.0 * r ** (-0.25))

    assert result["available"] is True
    np.testing.assert_allclose(result["eta"], 0.25, atol=1e-12)


def test_tail_metrics_are_strictly_beyond_seen_radius() -> None:
    r = np.arange(0.0, 21.0)
    reference = np.ones_like(r)
    model = reference.copy()
    model[r > 8.0] *= 0.5
    result = tail_correlation_metrics(
        _correlation_payload(r, model),
        _correlation_payload(r, reference),
        r_seen=8.0,
        r_max=12.0,
    )

    assert result["available"] is True
    assert result["r_min"] == 9.0
    assert result["r_max"] == 12.0
    assert result["n_bins"] == 4
    assert result["g_relative_l2"] == pytest.approx(0.5)


def test_empty_tail_is_reported_not_raised() -> None:
    r = np.arange(0.0, 8.0)
    payload = _correlation_payload(r, np.ones_like(r))
    result = tail_correlation_metrics(payload, payload, r_seen=8.0, r_max=8.0)

    assert result["available"] is False
    assert result["n_bins"] == 0


def test_windowed_structure_factor_and_identical_comparison() -> None:
    rng = np.random.default_rng(11)
    samples = rng.choice(np.array([-1, 1], dtype=np.int8), size=(6, 12, 12))
    spectrum = windowed_structure_factor(samples, batch_size=2)
    comparison = low_k_structure_metrics(samples, samples.copy(), k_max_index=3)

    assert spectrum.shape == (12, 12)
    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum >= 0.0)
    assert comparison["available"] is True
    assert comparison["relative_l2"] == pytest.approx(0.0, abs=1e-14)


def test_structure_factor_rejects_non_ising_values() -> None:
    samples = np.ones((2, 8, 8), dtype=np.int8)
    samples[0, 0, 0] = 0
    with pytest.raises(ValueError, match="only -1 and \\+1"):
        windowed_structure_factor(samples)
