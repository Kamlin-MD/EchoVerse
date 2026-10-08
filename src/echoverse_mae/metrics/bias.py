"""Signed bias with bootstrap confidence intervals.

Absolute error cannot distinguish a model that systematically underestimates from
one that systematically overestimates, and under distribution shift that
distinction is the finding rather than a detail. These helpers report the signed
quantity alongside a percentile bootstrap interval.

Sign convention, used everywhere in this repository:

    bias = mean(prediction - reference)

A negative bias is underestimation relative to the reference. The reference is
whichever labels the evaluated manifest carries, which for an external cohort is
not necessarily the same reference the model was trained against; state which one
was used when reporting the number. See docs/distribution_shift_bias.md.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

# Percentile bootstrap defaults. Fixed so a rerun on the same predictions
# reproduces the interval exactly.
DEFAULT_N_BOOTSTRAP = 5000
DEFAULT_BOOTSTRAP_SEED = 42


def signed_bias(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean signed error, ``mean(prediction - reference)``."""
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    if pred.shape != ref.shape:
        raise ValueError(f"pred and ref must have the same shape, got {pred.shape} and {ref.shape}")
    if pred.size == 0:
        raise ValueError("pred and ref must be non-empty")
    return float(np.mean(pred - ref))


def bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of ``values``.

    Resamples records with replacement, so the interval reflects sampling
    variation in the evaluated cohort. Records are the resampling unit: a cohort
    with repeat studies from one patient is not accounted for here, matching how
    the study-level folds are defined (see REPRODUCIBILITY.md).
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    n = values.size
    if n == 0:
        raise ValueError("values must be non-empty")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def bias_with_ci(
    pred: np.ndarray,
    ref: np.ndarray,
    scale: float = 1.0,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Signed bias and its bootstrap CI.

    Args:
        pred: Predictions, (N,)
        ref: Reference values in the same units, (N,)
        scale: Multiplier applied to the differences before averaging. Used to
            express EF, which the model produces as a fraction, in percentage
            points (``scale=100.0``).
        n_bootstrap: Bootstrap resamples
        seed: Bootstrap seed
        alpha: Two-sided miscoverage; 0.05 gives a 95% interval

    Returns:
        ``{"bias", "ci95_lo", "ci95_hi", "n", "n_bootstrap", "seed"}``
    """
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    if pred.shape != ref.shape:
        raise ValueError(f"pred and ref must have the same shape, got {pred.shape} and {ref.shape}")

    diffs = (pred - ref) * float(scale)
    lo, hi = bootstrap_mean_ci(diffs, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha)
    return {
        "bias": float(np.mean(diffs)),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "n": int(diffs.size),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
