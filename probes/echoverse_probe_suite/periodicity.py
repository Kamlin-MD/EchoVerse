"""Period estimation from a similarity sequence, shared by pixels and embeddings.

The cyclicality question compares a period measured in pixel space against one
measured in embedding space. If the two sides estimated their periods by
different means, a difference between them would be uninterpretable — it could
be the estimator rather than the representation. So both call this module, and
the only thing that varies is what went into the similarity matrix.

The estimator is autocorrelation of a similarity matrix: entry (i, j) is how
alike positions i and j are, so the mean k-th off-diagonal is how alike things
are k apart, and a sequence that returns to itself every P steps peaks at
multiples of P.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# Physiological bounds on the search, deliberately wider than the resting range
# validation checks against: the estimator should be free to return an
# implausible period so that we can see it, rather than being clipped into
# looking right.
MIN_BPM, MAX_BPM = 30.0, 200.0

# A peak this close to twice another is treated as that one's harmonic. An
# autocorrelation peaks at every multiple of the period, and the global maximum
# is not reliably the fundamental.
SUBHARMONIC_TOLERANCE = 0.15
SUBHARMONIC_ACCEPT = 0.85


def cosine_similarity_matrix(seq: np.ndarray) -> np.ndarray:
    """Cosine similarity between mean-centred rows of *seq*, as one matmul.

    *seq* is (N, ...) — frames, or chunk embeddings. Centring each row removes
    its overall level, so what is left is structure. One matmul rather than N^2
    pairwise calls is what makes a full-recording estimate affordable.
    """
    x = seq.reshape(len(seq), -1).astype(np.float32).copy()
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    # A constant row has no structure to correlate; leave it at zero rather than
    # dividing by zero and propagating NaN through every lag it touches.
    np.divide(x, norms, out=x, where=norms > 0)
    return x @ x.T


def autocorrelation(sim: np.ndarray, max_lag: int) -> np.ndarray:
    """Mean k-th off-diagonal of *sim*, for k = 0..max_lag."""
    return np.array([np.mean(np.diagonal(sim, offset=k))
                     for k in range(max_lag + 1)], dtype=float)


def _local_maxima(acf: np.ndarray, lo: int, hi: int) -> List[int]:
    """Lags that rise above both neighbours and strictly above at least one.

    The strictness matters: with ``>=`` on both sides every point of a flat
    autocorrelation qualifies, and a study with no detectable cardiac motion
    then reports a confident period at the shortest allowed lag.
    """
    return [k for k in range(max(lo, 1), min(hi, len(acf) - 1))
            if acf[k] >= acf[k - 1] and acf[k] >= acf[k + 1]
            and (acf[k] > acf[k - 1] or acf[k] > acf[k + 1])]


def estimate_period(acf: np.ndarray, lo: int,
                    hi: int) -> Tuple[Optional[float], Optional[float]]:
    """The fundamental period in *acf* within [lo, hi], and its prominence.

    The strongest peak is taken, then demoted to its own sub-harmonic when one
    exists and is nearly as strong — an autocorrelation peaks at every multiple
    of the period, so the tallest peak is not reliably the first.

    Returns ``(None, prominence)`` for a peak that fails to clear its
    surroundings and ``(None, None)`` where nothing peaked at all, so the two
    are countable apart.
    """
    peaks = _local_maxima(acf, lo, hi)
    if not peaks:
        return None, None

    best = max(peaks, key=lambda k: acf[k])
    for k in peaks:
        if k >= best:
            continue
        if abs(best - 2 * k) <= SUBHARMONIC_TOLERANCE * best and \
                acf[k] >= SUBHARMONIC_ACCEPT * acf[best]:
            best = k

    window = acf[max(lo, 1):hi + 1]
    if not window.size:
        return None, None
    prominence = float(acf[best] - window.mean())
    # A "peak" at or below the window average is a plateau artefact, not a
    # cycle. Observed on real studies, where it tracks acquisition quality.
    if prominence <= 0:
        return None, prominence
    return float(best), prominence


def acf_at(acf: np.ndarray, lag: float) -> float:
    """Autocorrelation at a fractional *lag*, linearly interpolated.

    A cardiac period is not a whole number of chunks, and rounding it to one
    would quantise the very quantity the cyclicality test is keyed on.
    """
    if lag <= 0 or lag > len(acf) - 1:
        return float("nan")
    lo = int(np.floor(lag))
    frac = lag - lo
    if lo + 1 >= len(acf):
        return float(acf[lo])
    return float((1.0 - frac) * acf[lo] + frac * acf[lo + 1])
