"""The embedding-side cyclicality measures.

Every measure here is keyed on a period measured in *pixel* space, because the
encoder's positional code is itself sinusoidal and would otherwise supply the
cycle. The tests fix that keying: a sequence built to cycle must score, a
sequence built to ramp must not, and a constant positional contribution must not
be able to fake a study-varying result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "probes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite import cyclicality as cyc  # noqa: E402
from echoverse_probe_suite import periodicity as per  # noqa: E402

T, D = 16, 32


def _orthonormal(dim: int, seed: int) -> np.ndarray:
    """Two orthonormal directions.

    The basis has to be orthonormal or the loop projects to an ellipse, which
    distorts angle and so distorts winding — a fixture artefact, not a property
    of the measure.
    """
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, 2)))
    return q.T


def _cyclic(period: float, dim: int = D, t: int = T, seed: int = 0) -> np.ndarray:
    """Chunk embeddings that genuinely loop with *period*."""
    basis = _orthonormal(dim, seed)
    phase = 2 * np.pi * np.arange(t) / period
    return (np.cos(phase)[:, None] * basis[0] + np.sin(phase)[:, None] * basis[1])


def _ramp(dim: int = D, t: int = T, seed: int = 1) -> np.ndarray:
    """A monotone drift — what a positional ramp alone would look like."""
    rng = np.random.default_rng(seed)
    return np.arange(t)[:, None] * rng.normal(size=(1, dim))


def test_a_cycling_sequence_returns_after_one_period():
    r = cyc.analyse_study("s", _cyclic(8.0), period_pixels=8.0)
    assert r.status == "ok"
    assert r.cycle_return > 0.5
    assert r.sim_at_period > r.sim_at_half_period


def test_a_monotone_ramp_does_not():
    """A ramp never comes back, so a full cycle is no more alike than a half."""
    r = cyc.analyse_study("s", _ramp(), period_pixels=8.0)
    assert r.cycle_return < 0


def test_cycle_return_peaks_at_the_true_period():
    """Keyed on the wrong period, the measure must fall off."""
    z = _cyclic(8.0)
    scored = {p: cyc.analyse_study("s", z, period_pixels=p).cycle_return
              for p in (4.0, 6.0, 8.0, 10.0, 12.0)}
    assert max(scored, key=scored.get) == 8.0


def test_a_fixed_period_cannot_track_a_varying_one():
    """The confound, made concrete.

    An encoder contributing one constant period regardless of the study — which
    is what the positional code does — must not produce a cycle_return that
    follows each study's own period.
    """
    fixed = _cyclic(8.0)
    varied = [cyc.analyse_study("s", fixed, period_pixels=p).cycle_return
              for p in (5.0, 6.0, 7.0, 9.0, 10.0, 11.0)]
    true = cyc.analyse_study("s", fixed, period_pixels=8.0).cycle_return
    assert all(v < true for v in varied)


def test_the_free_estimate_finds_the_period_without_being_told():
    r = cyc.analyse_study("s", _cyclic(6.0), period_pixels=6.0)
    assert r.free_period == pytest.approx(6.0, abs=1)


def test_a_period_the_clip_cannot_hold_is_refused():
    r = cyc.analyse_study("s", _cyclic(8.0), period_pixels=40.0)
    assert r.status == "period_outside_clip" and r.cycle_return is None


def test_a_missing_pixel_period_is_reported_not_guessed():
    r = cyc.analyse_study("s", _cyclic(8.0), period_pixels=None)
    assert r.status == "no_pixel_period" and r.cycle_return is None
    # The free estimate does not depend on pixels, so it still comes back.
    assert r.free_period is not None


def test_a_loop_is_more_planar_than_noise():
    loop = cyc.ring_planarity(_cyclic(6.0))
    noise = cyc.ring_planarity(np.random.default_rng(3).normal(size=(T, D)))
    assert loop > 0.95 > noise


def test_fractional_lags_are_interpolated_not_rounded():
    """Cardiac periods are not whole chunks; rounding would quantise the key."""
    acf = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
    assert per.acf_at(acf, 1.5) == pytest.approx(0.7)
    assert np.isnan(per.acf_at(acf, 9.0))


def test_analyse_arm_keeps_studies_aligned_to_their_own_periods():
    z = np.stack([_cyclic(6.0), _cyclic(10.0)])
    rows = cyc.analyse_arm(["a", "b"], z, [6.0, 10.0])
    assert [r.stem for r in rows] == ["a", "b"]
    assert all(r.cycle_return > 0.5 for r in rows)
    # Swapped periods must score worse — the pairing is what carries the claim.
    swapped = cyc.analyse_arm(["a", "b"], z, [10.0, 6.0])
    assert all(s.cycle_return < r.cycle_return for s, r in zip(swapped, rows))


# ── The permutation control ───────────────────────────────────────────────
#
# Correlating cycle_return against the period measures the decay of similarity
# with lag, not cardiac tracking, and scores *highest* where there is no cycle at
# all; the untrained arm showed this. These tests check the permutation control
# that replaces that statistic.


def _plateauing(period_unused: float, t: int = T, dim: int = 128,
                rho_ar: float = 0.7, seed: int = 0) -> np.ndarray:
    """No cycle, but the decay shape observed in the real encoders.

    An AR(1) sequence has autocorrelation ``rho^k``: steep at first, then flat
    near zero. A random walk is not a suitable null here: its similarity keeps
    falling across the whole lag range, which flips the artefact's sign and
    would make the retired statistic appear harmless. The sign depends on where
    the plateau falls relative to the periods in play: at rho_ar 0.7 the acf is
    flat by lag ~6 and the artefact is strongly positive, as in the real data;
    by 0.9 it is still descending and the sign inverts.
    """
    rng = np.random.default_rng(seed)
    z = np.empty((t, dim))
    z[0] = rng.normal(size=dim)
    for i in range(1, t):
        z[i] = rho_ar * z[i - 1] + np.sqrt(1 - rho_ar ** 2) * rng.normal(size=dim)
    return z


def test_cycle_return_tracks_period_without_a_cycle():
    """Without a cycle, cycle_return correlates with the period *more* strongly.

    A drifting sequence has no cardiac structure, yet cycle_return tracks the
    period strongly because both lags scale with it. The suite therefore does
    not use cycle_return as a cyclicality measure.
    """
    from scipy.stats import spearmanr
    rng = np.random.default_rng(5)
    periods = rng.uniform(4.0, 12.0, 60)

    drift = np.stack([_plateauing(p, seed=i) for i, p in enumerate(periods)])
    cyclic = np.stack([_cyclic(p, seed=i) for i, p in enumerate(periods)])

    def rho(z_all):
        acfs = cyc.study_acfs(z_all)
        cr = [cyc.cycle_return_at(a, p) for a, p in zip(acfs, periods)]
        return spearmanr(periods, cr).statistic

    assert rho(drift) > 0.5, "the artefact should be present in the null"
    # The cyclic set need not correlate at all. The real data showed the same
    # pattern: untrained +0.79, pretrained +0.23/-0.17.
    assert rho(drift) > rho(cyclic)


def test_the_permutation_null_separates_cycle_from_drift():
    rng = np.random.default_rng(7)
    periods = rng.uniform(4.0, 11.0, 40)
    cyclic = cyc.study_acfs(np.stack([_cyclic(p, seed=i)
                                      for i, p in enumerate(periods)]))
    drift = cyc.study_acfs(np.stack([_plateauing(p, seed=i)
                                     for i, p in enumerate(periods)]))

    hit = cyc.permutation_test(cyclic, periods, n_perm=500, seed=0)
    miss = cyc.permutation_test(drift, periods, n_perm=500, seed=0)

    assert hit["effect"] > 0 and hit["p_permutation"] < 0.01
    # Drift has no pairing to find, so observed sits inside its own null.
    assert abs(miss["z"]) < abs(hit["z"])


def test_the_permutation_p_is_never_zero():
    """The observed value is counted into the null, so p >= 1/(n_perm+1)."""
    rng = np.random.default_rng(11)
    periods = rng.uniform(4.0, 11.0, 25)
    acfs = cyc.study_acfs(np.stack([_cyclic(p, seed=i)
                                    for i, p in enumerate(periods)]))
    out = cyc.permutation_test(acfs, periods, n_perm=100, seed=0)
    assert out["p_permutation"] >= 1 / 101


def test_studies_without_a_period_are_dropped_not_imputed():
    periods = np.array([6.0, np.nan, 8.0, np.nan])
    acfs = cyc.study_acfs(np.stack([_cyclic(p if np.isfinite(p) else 7.0, seed=i)
                                    for i, p in enumerate(periods)]))
    assert cyc.permutation_test(acfs, periods, n_perm=50)["n"] == 2


def test_the_vectorised_path_matches_the_scalar_one():
    """The permutation null uses the fast path; it must compute the same thing."""
    rng = np.random.default_rng(2)
    periods = rng.uniform(3.0, 14.0, 30)
    periods[::7] = np.nan          # unresolved studies
    periods[1] = 40.0              # a period the clip cannot hold
    acfs = cyc.study_acfs(rng.normal(size=(30, T, D)))
    scalar = np.array([cyc.cycle_return_at(a, p) for a, p in zip(acfs, periods)])
    assert np.allclose(cyc._cycle_return_vec(acfs, periods), scalar, equal_nan=True)


# ── Trajectory shape ──────────────────────────────────────────────────────
#
# In the ring plots, flow zigzagged while uniform and random traced arcs, yet
# planarity reported all three as identical. The shape measures tested below
# separate these cases.


def _zigzag(t: int = T, dim: int = D, sweeps: int = 3, seed: int = 0) -> np.ndarray:
    """Long smooth sweeps that reverse at their ends — the flow_90 signature."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(2, dim))
    xs, ys = [], []
    per = t // sweeps + 1
    for i in range(t):
        leg, pos = divmod(i, per)
        frac = pos / max(per - 1, 1)
        xs.append(frac if leg % 2 == 0 else 1 - frac)
        ys.append(leg / max(sweeps - 1, 1))
    return np.array(xs)[:, None] * basis[0] + np.array(ys)[:, None] * basis[1]


def _arc(t: int = T, dim: int = D, laps: float = 0.7, seed: int = 0) -> np.ndarray:
    """An open arc that never closes — what the untrained arm traced."""
    basis = _orthonormal(dim, seed)
    phase = 2 * np.pi * laps * np.arange(t) / (t - 1)
    return np.cos(phase)[:, None] * basis[0] + np.sin(phase)[:, None] * basis[1]


def test_a_closed_loop_accumulates_laps():
    # 16 samples at period 8 spans t-1 = 15 steps, so 15/8 laps, not 2.
    out = cyc.trajectory_shape(_cyclic(8.0))
    assert out["winding"] == pytest.approx(15 / 8, abs=0.02)
    assert out["reversal_frac"] == 0.0
    assert out["net_frac"] == pytest.approx(1.0, abs=0.01)


def test_a_zigzag_backtracks_and_does_not_wind():
    out = cyc.trajectory_shape(_zigzag())
    assert out["winding"] < 1.0
    assert out["net_frac"] < 0.7, "over a third of the travel should be cancelled"
    assert out["reversal_frac"] > 0.0


def test_an_open_arc_is_smooth_but_does_not_close():
    out = cyc.trajectory_shape(_arc(laps=0.7))
    assert out["winding"] < 1.0
    assert out["reversal_frac"] == 0.0
    assert out["net_frac"] == pytest.approx(1.0, abs=0.01)


def test_winding_is_exact_on_whole_laps_and_ordered_on_partial_ones():
    """Angles are taken about the centroid, which sits off-centre for an open
    arc, so a partial lap reads slightly high. Exact once the path closes."""
    assert cyc.trajectory_shape(_arc(laps=1.0))["winding"] == pytest.approx(1.0, abs=0.02)
    got = [cyc.trajectory_shape(_arc(laps=l))["winding"] for l in (0.5, 0.7, 1.0, 1.5)]
    assert got == sorted(got)
    assert got[0] < 1.0 < got[-1]


def test_planarity_cannot_tell_these_apart():
    """Planarity measures whether the path is flat, not what shape it has."""
    shapes = {n: cyc.trajectory_shape(z)
              for n, z in (("loop", _cyclic(8.0)), ("zigzag", _zigzag()),
                           ("arc", _arc()))}
    planarity = [s["planarity"] for s in shapes.values()]
    assert max(planarity) - min(planarity) < 0.15, "planarity is near-constant"
    winding = [s["winding"] for s in shapes.values()]
    assert max(winding) - min(winding) > 1.0, "winding separates them"


def test_a_local_turning_cosine_would_miss_the_zigzag():
    """reversal_frac is angular rather than step-to-step, for this reason.

    The zigzag is built from long smooth sweeps, so consecutive steps point the
    same way almost everywhere and a lag-1 direction cosine reads as smooth. On
    real data, a lag-1 cosine scored the zigzagging arm *higher* than the
    looping one.
    """
    def turning_cos(z):
        x = z - z.mean(0, keepdims=True)
        u, sv, _ = np.linalg.svd(x, full_matrices=False)
        d = np.diff(u[:, :2] * sv[:2], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return float(np.mean(np.sum(d[:-1] * d[1:], axis=1)))

    assert turning_cos(_zigzag()) > 0.5, "reads as smooth despite the reversals"


def test_shape_fields_reach_the_per_study_result():
    r = cyc.analyse_study("s", _cyclic(8.0), period_pixels=8.0)
    assert r.winding == pytest.approx(15 / 8, abs=0.02)
    assert r.net_frac is not None and r.reversal_frac is not None
