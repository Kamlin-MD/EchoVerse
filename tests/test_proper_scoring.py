"""Proper scoring rules must import and compute on the installed NumPy.

CRPS is the checkpoint selection metric for every fine-tuning stage, so if it
raises, training selects nothing and evaluation writes no metrics. It reached the
end-to-end suite only, which meant a NumPy incompatibility surfaced as thirteen
errors in a slow job rather than one fast, legible failure. These tests pin both
the numerics and the import-time API resolution.
"""
from __future__ import annotations

import numpy as np
import pytest

from echoverse_mae.metrics.proper_scoring import (
    crps_from_quantiles,
    wis_from_quantiles,
)

TAUS = np.array([0.05, 0.25, 0.50, 0.75, 0.95])


def test_trapezoid_resolves_on_this_numpy():
    """The NumPy 1.x/2.x integration alias must resolve without raising.

    np.trapz was removed in NumPy 2.0; a getattr default would evaluate it
    eagerly and blow up on precisely the versions needing the fallback.
    """
    from echoverse_mae.metrics import proper_scoring

    assert callable(proper_scoring._TRAPEZOID)
    got = proper_scoring._TRAPEZOID(np.array([0.0, 1.0, 2.0]), x=np.array([0.0, 1.0, 2.0]))
    assert got == pytest.approx(2.0)


def test_crps_is_zero_for_a_perfect_point_forecast():
    """Every quantile on the truth means no probabilistic penalty."""
    y = np.array([100.0, 50.0])
    q = np.repeat(y[:, None], len(TAUS), axis=1)
    assert crps_from_quantiles(y, q, TAUS) == pytest.approx(0.0, abs=1e-9)


def test_crps_penalises_a_biased_forecast_more_than_an_unbiased_one():
    y = np.array([100.0, 100.0, 100.0])
    tight = np.tile(np.array([95.0, 98.0, 100.0, 102.0, 105.0]), (3, 1))
    shifted = tight + 30.0
    assert crps_from_quantiles(y, shifted, TAUS) > crps_from_quantiles(y, tight, TAUS)


def test_crps_penalises_a_wider_forecast_when_both_are_centred():
    y = np.array([100.0, 100.0])
    tight = np.tile(np.array([95.0, 98.0, 100.0, 102.0, 105.0]), (2, 1))
    wide = np.tile(np.array([60.0, 85.0, 100.0, 115.0, 140.0]), (2, 1))
    assert crps_from_quantiles(y, wide, TAUS) > crps_from_quantiles(y, tight, TAUS)


def test_crps_and_wis_are_finite_and_non_negative():
    rng = np.random.default_rng(0)
    y = rng.uniform(40.0, 200.0, size=32)
    centre = y + rng.normal(0.0, 10.0, size=32)
    spread = rng.uniform(5.0, 30.0, size=32)
    offsets = np.array([-1.645, -0.674, 0.0, 0.674, 1.645])
    q = centre[:, None] + spread[:, None] * offsets[None, :]

    for name, value in (("crps", crps_from_quantiles(y, q, TAUS)),
                        ("wis", wis_from_quantiles(y, q, TAUS))):
        assert np.isfinite(value), name
        assert value >= 0.0, name
