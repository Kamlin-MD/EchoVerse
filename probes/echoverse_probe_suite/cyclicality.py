"""Does an encoder's chunk sequence trace the cardiac cycle?

The confound this module is built around
----------------------------------------
The encoder is handed a fixed sinusoidal positional code, and sinusoids are
cyclic. So a ring in embedding space, or a period recovered from chunk
embeddings, is not by itself evidence of anything cardiac — the positional code
alone would produce both, in every study identically.

What breaks the tie is that **the cardiac period varies between studies and the
positional code does not**. Every measure here is therefore keyed on a
per-study period measured in pixel space (`scripts/build_ssim_reference.py`),
never on the embeddings' own idea of a period alone.

Three measures, and one that had to be retired
----------------------------------------------
``free_period`` (**the one to lead with**)
    The period the embedding sequence peaks at, estimated with no reference to
    pixels, correlated across studies against the pixel period. This is the
    robust measure: an artefact of decay cannot manufacture a *peak* at the
    right lag, and an untrained encoder does not produce a resolvable period at
    all.

``cycle_return`` (targeted, but only against a permutation null)
    Given the study's pixel-derived period P, how much more alike are chunk
    embeddings P apart than P/2 apart? A representation tracking the cardiac
    cycle returns toward itself after a full cycle and is furthest away at half
    a cycle, when the ventricle is at the opposite extreme. Read as a level it
    is informative; read as a correlation against P it is not — see below.

``winding`` / ``reversal_frac`` / ``net_frac`` (trajectory shape)
    What the ring plots actually show. Planarity does not: it was 0.44-0.47 for
    every arm including the untrained one, because it asks whether the path is
    flat rather than what shape it makes. The shape statistics separate the arms
    cleanly, and the spread of ``winding`` across studies is the sharpest single
    number in the suite — an untrained encoder traces the *same* arc every time.

**Retired: correlating cycle_return against the period.** The original design
argued that the positional code has no access to heart rate, so a cycle_return
varying with P had to be cardiac. That was wrong, and the untrained control
caught it. Chunk similarity falls steeply over the first few lags and then
**plateaus**. For a short period both P and P/2 straddle the steep part, so
``sim(P) - sim(P/2)`` is strongly negative; for a long period both sit on the
plateau and the difference approaches zero. That makes cycle_return an
increasing function of P with no cycle involved anywhere. Worse than biased,
its *sign* is not stable: where the plateau falls outside the range of periods
in play the correlation inverts, so the statistic cannot even be read with a
fixed expectation. On real data
``echoverse_random`` scored rho +0.79 against +0.23 and -0.17 for the two
pretrained arms — the untrained encoder tracked the period best. Use
:func:`permutation_test` instead: shuffling which period belongs to which study
leaves the shared decay intact and destroys only the pairing.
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

    Planarity — the share of variance in the first two components — turned out
    to discriminate nothing (0.44-0.47 for pretrained and untrained arms alike),
    because it asks whether the path is flat and not what shape it makes. These
    do ask about the shape, and they separate the arms cleanly:

    ``winding``
        Net laps around the centroid. A representation going round the cardiac
        cycle accumulates laps; one that sweeps back and forth does not. Angles
        are taken about the centroid, which for an open arc sits off the centre
        of curvature, so a partial lap reads slightly high — exact once the path
        closes. The convention is shared by every arm, so comparisons hold.

    ``reversal_frac``
        Share of consecutive steps where the angular direction flips. The
        zigzag detector. Note that a *local* turning-angle cosine does not work
        here: the zigzag is made of long smooth sweeps that reverse only at
        their ends, so chunk-to-chunk smoothness misses it entirely.

    ``net_frac``
        Net angular travel over total angular travel, in [0, 1]. 1.0 is
        monotone progress around the centroid; 0.5 means half the motion is
        cancelled by backtracking.

    Read the spread of ``winding`` across studies, not only its mean. On real
    data ``echoverse_random`` wound 0.74 laps with a standard deviation of
    0.0009 — the same arc in every study, which is the fixed positional code
    made visible.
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
    over studies makes unaffordable; this keeps the whole test interactive.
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
    """Does keying each study to *its own* period beat keying it to another's?

    This replaces correlating cycle_return against the period, which turned out
    to measure the wrong thing. ``sim(P) - sim(P/2)`` depends on P through the
    ordinary decay of similarity with lag — both lags scale with P, and
    similarity falls with lag for essentially any sequence — so the correlation
    is large for a representation with *no* cycle at all. On real data the
    untrained arm scored the highest such correlation of the three (rho +0.79),
    which is how the artefact was caught.

    Permuting which period goes with which study leaves that shared decay intact
    and destroys only the pairing, so the gap between observed and null isolates
    what the pairing is worth. A two-sided p is reported with the observed value
    counted into the null, so it can never be zero.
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
