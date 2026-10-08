"""Measures of whether an encoder's chunk sequence follows the cardiac cycle.

Positional-code confound
------------------------
The encoder receives a fixed sinusoidal positional code, and sinusoids are
cyclic. A ring in embedding space, or a period recovered from chunk embeddings,
is therefore not evidence of cardiac structure on its own: the positional code
alone produces both, identically in every study.

The cardiac period varies between studies and the positional code does not.
Every measure here is therefore keyed on a per-study period measured in pixel
space (`scripts/build_ssim_reference.py`), not only on a period estimated from
the embeddings.

Measures
--------
``free_period`` (primary measure)
    The period at which the embedding sequence peaks, estimated without
    reference to pixels and correlated across studies with the pixel period.
    It is robust because similarity decay cannot produce a peak at the correct
    lag, and an untrained encoder does not produce a resolvable period.

``cycle_return`` (tested only against a permutation null)
    Given the study's pixel-derived period P, the difference in similarity
    between chunk embeddings P apart and P/2 apart. A representation that
    tracks the cardiac cycle returns towards itself after a full cycle and is
    furthest away at half a cycle, when the ventricle is at the opposite
    extreme. Its level is informative; its correlation with P is not (see
    below).

``winding`` / ``reversal_frac`` / ``net_frac`` (trajectory shape)
    The shape shown in the ring plots. Planarity does not capture it: it was
    0.44-0.47 for every arm, including the untrained one, because it measures
    whether the path is flat rather than its shape. The shape statistics
    separate the arms, and the across-study spread of ``winding`` is the most
    discriminating single number in the suite: an untrained encoder traces the
    same arc in every study.

**Not used: correlation of cycle_return with the period.** The positional code
has no access to heart rate, which suggests that a cycle_return varying with P
must be cardiac. It is not. Chunk similarity falls steeply over the first few
lags and then plateaus. For a short period both P and P/2 lie on the steep
part, so ``sim(P) - sim(P/2)`` is strongly negative; for a long period both lie
on the plateau and the difference approaches zero. cycle_return is therefore an
increasing function of P without any cycle. Its sign is also unstable: where
the plateau falls outside the range of periods present, the correlation
inverts. On real data ``echoverse_random`` scored rho +0.79, against +0.23 and
-0.17 for the two pretrained arms. :func:`permutation_test` is used instead:
shuffling which period belongs to which study keeps the shared decay and
removes only the pairing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .periodicity import (
    acf_at,
    autocorrelation,
    cosine_similarity_matrix,
    estimate_period,
)

# Half a cardiac cycle is where the ventricle is at the opposite extreme, so it
# is the natural comparison point for a full cycle's return.
HALF = 0.5


@dataclass
class CyclicalityResult:
    stem: str
    period_pixels: Optional[float]
    cycle_return: Optional[float]
    sim_at_period: Optional[float]
    sim_at_half_period: Optional[float]
    free_period: Optional[float]
    free_prominence: Optional[float]
    ring_planarity: Optional[float]
    winding: Optional[float]
    reversal_frac: Optional[float]
    net_frac: Optional[float]
    status: str


def chunk_similarity(z: np.ndarray) -> np.ndarray:
    """(T, T) cosine similarity between a study's chunk embeddings."""
    return cosine_similarity_matrix(z)


def trajectory_shape(z: np.ndarray) -> dict:
    """Geometry of the chunk trajectory in its leading plane.

    Planarity, the share of variance in the first two components, does not
    discriminate between arms (0.44-0.47 for pretrained and untrained arms
    alike), because it measures whether the path is flat rather than its shape.
    The following measures describe the shape and separate the arms:

    ``winding``
        Net laps around the centroid. A representation going round the cardiac
        cycle accumulates laps; one that sweeps back and forth does not. Angles
        are taken about the centroid, which for an open arc sits off the centre
        of curvature, so a partial lap reads slightly high; the value is exact
        once the path closes. All arms use the same convention, so comparisons
        between them are unaffected.

    ``reversal_frac``
        Share of consecutive steps where the angular direction reverses, which
        detects back-and-forth motion. A local turning-angle cosine does not:
        the motion consists of long smooth sweeps that reverse only at their
        ends, so chunk-to-chunk smoothness does not register it.

    ``net_frac``
        Net angular travel over total angular travel, in [0, 1]. 1.0 is
        monotone progress around the centroid; 0.5 means half the motion is
        cancelled by backtracking.

    The across-study spread of ``winding`` is informative as well as its mean.
    On real data ``echoverse_random`` wound 0.74 laps with a standard deviation
    of 0.0009: the same arc in every study, reflecting the fixed positional
    code.
    """
    x = z.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(x, full_matrices=False)
    plane = u[:, :2] * sv[:2]

    angle = np.unwrap(np.arctan2(plane[:, 1], plane[:, 0]))
    step = np.diff(angle)
    total = float(np.abs(step).sum())
    return {
        "winding": float(abs(angle[-1] - angle[0]) / (2 * np.pi)),
        "reversal_frac": float(np.mean(np.sign(step[:-1]) * np.sign(step[1:]) < 0))
                         if len(step) > 1 else float("nan"),
        "net_frac": float(abs(step.sum()) / total) if total > 0 else float("nan"),
        "planarity": ring_planarity(z),
    }


def ring_planarity(z: np.ndarray) -> float:
    """Share of variance in the leading two principal components.

    A sequence tracing a loop lives mostly in a plane, so this is high; one that
    ramps monotonically also concentrates in few components, which is why this
    is reported as a descriptor and never as evidence on its own. It is the
    quantity the ring plots show, made comparable across studies.
    """
    x = z.astype(np.float64) - z.astype(np.float64).mean(axis=0, keepdims=True)
    sv = np.linalg.svd(x, compute_uv=False)
    total = float((sv ** 2).sum())
    return float((sv[:2] ** 2).sum() / total) if total > 0 else float("nan")


def analyse_study(stem: str, z: np.ndarray,
                  period_pixels: Optional[float]) -> CyclicalityResult:
    """Both cyclicality measures for one study's chunk embeddings.

    *z* is (T, D); *period_pixels* is that study's period in chunk units, or
    None where the pixel reference could not resolve one.
    """
    t = len(z)
    blank = CyclicalityResult(stem, period_pixels, None, None, None, None, None,
                              None, None, None, None, "ok")

    sim = chunk_similarity(z)
    acf = autocorrelation(sim, max_lag=t - 1)
    shape = trajectory_shape(z)
    blank.ring_planarity = shape["planarity"]
    blank.winding = shape["winding"]
    blank.reversal_frac = shape["reversal_frac"]
    blank.net_frac = shape["net_frac"]

    # The free estimate needs room for a peak with a neighbour on each side.
    free, prominence = estimate_period(acf, lo=2, hi=t - 2)
    blank.free_period, blank.free_prominence = free, prominence

    if period_pixels is None or not np.isfinite(period_pixels):
        blank.status = "no_pixel_period"
        return blank
    # A period the clip cannot contain leaves no lag to measure the return at,
    # and a half-period below one chunk is not resolvable by 16 samples.
    if period_pixels > t - 1 or period_pixels * HALF < 1.0:
        blank.status = "period_outside_clip"
        return blank

    at_period = acf_at(acf, period_pixels)
    at_half = acf_at(acf, period_pixels * HALF)
    blank.sim_at_period, blank.sim_at_half_period = at_period, at_half
    if np.isfinite(at_period) and np.isfinite(at_half):
        blank.cycle_return = float(at_period - at_half)
    else:
        blank.status = "lag_out_of_range"
    return blank


def analyse_arm(stems, z_all: np.ndarray, periods) -> "list[CyclicalityResult]":
    """Every study for one encoder. *z_all* is (B, T, D), *periods* aligned to it."""
    return [analyse_study(s, z_all[i], periods[i]) for i, s in enumerate(stems)]


def study_acfs(z_all: np.ndarray) -> np.ndarray:
    """(B, T) autocorrelation per study, so a permutation can reuse them."""
    t = z_all.shape[1]
    return np.stack([autocorrelation(chunk_similarity(z), max_lag=t - 1)
                     for z in z_all])


def cycle_return_at(acf: np.ndarray, period: float) -> float:
    """``sim(period) - sim(period/2)`` for one study at one period."""
    t = len(acf)
    if not np.isfinite(period) or period > t - 1 or period * HALF < 1.0:
        return float("nan")
    return acf_at(acf, period) - acf_at(acf, period * HALF)


def _cycle_return_vec(acfs: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """:func:`cycle_return_at` for every study at once.

    The permutation null needs thousands of re-pairings, which a Python loop
    over studies would make slow; vectorising keeps the test fast.
    """
    t = acfs.shape[1]
    out = np.full(len(acfs), np.nan)
    ok = np.isfinite(periods) & (periods <= t - 1) & (periods * HALF >= 1.0)
    if not ok.any():
        return out

    def gather(lags: np.ndarray) -> np.ndarray:
        lo = np.floor(lags).astype(int)
        hi = np.minimum(lo + 1, t - 1)
        frac = lags - lo
        rows = np.arange(len(acfs))[ok]
        return ((1 - frac) * acfs[rows, lo] + frac * acfs[rows, hi])

    p_ok = periods[ok]
    out[ok] = gather(p_ok) - gather(p_ok * HALF)
    return out


def permutation_test(acfs: np.ndarray, periods: np.ndarray, n_perm: int = 10000,
                     seed: int = 0) -> dict:
    """Test whether keying each study to its own period beats a shuffled pairing.

    This replaces correlating cycle_return with the period, which does not
    measure cyclicality. ``sim(P) - sim(P/2)`` depends on P through the ordinary
    decay of similarity with lag (both lags scale with P, and similarity falls
    with lag for almost any sequence), so the correlation is large even for a
    representation with no cycle. On real data the untrained arm had the
    highest such correlation of the three arms (rho +0.79).

    Permuting which period goes with which study keeps the shared decay and
    removes only the pairing, so the difference between the observed value and
    the null measures the contribution of the pairing. The two-sided p counts
    the observed value as part of the null, so it is never zero.
    """
    rng = np.random.default_rng(seed)
    periods = np.asarray(periods, dtype=float)
    usable = np.isfinite(periods)
    acfs, periods = acfs[usable], periods[usable]

    observed = float(np.nanmean(_cycle_return_vec(acfs, periods)))
    null = np.array([np.nanmean(_cycle_return_vec(acfs, rng.permutation(periods)))
                     for _ in range(n_perm)])
    centred = np.abs(null - null.mean())
    p_two = (1 + int((centred >= abs(observed - null.mean())).sum())) / (n_perm + 1)
    sd = float(null.std())
    return {
        "n": int(usable.sum()),
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_sd": sd,
        "effect": observed - float(null.mean()),
        "z": (observed - float(null.mean())) / sd if sd > 0 else float("nan"),
        "p_permutation": p_two,
    }
