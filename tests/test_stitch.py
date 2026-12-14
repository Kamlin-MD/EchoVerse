"""Stitching window curves onto the clip frame axis (inference/stitch.py)."""
import numpy as np
import pytest

from echoverse_mae.inference.stitch import (
    best_lag_correlation,
    dense_starts,
    local_extremum_offset,
    pearson,
    spearman,
    stitch,
    subsample_starts,
    value_at,
    window_midpoints,
)


def _windows_of(signal, s, starts):
    """Sample a frame-level signal at each window's tubelet midpoints."""
    frames = np.arange(signal.size)
    return np.stack([np.interp(window_midpoints(st, s), frames, signal) for st in starts])


def test_dense_starts_and_span():
    assert dense_starts(31, 1) == []
    assert dense_starts(32, 1) == [0]
    assert dense_starts(130, 4) == list(range(0, 130 - 125 + 1))


def test_subsample_keeps_last_start():
    assert subsample_starts(range(0, 11), 4) == [0, 4, 8, 10]
    assert subsample_starts(range(0, 9), 4) == [0, 4, 8]
    with pytest.raises(ValueError):
        subsample_starts([0, 1], 0)


def test_midpoints_follow_tubelet_convention():
    mid = window_midpoints(10, 3)
    assert mid[0] == pytest.approx(11.5)          # frames 10 and 13
    assert np.allclose(np.diff(mid), 6.0)         # 2 * stride apart


@pytest.mark.parametrize("aggregation", ["mean", "taper", "median"])
def test_agreeing_windows_reconstruct_signal(aggregation):
    T, s = 200, 2
    signal = 60 + 25 * np.sin(2 * np.pi * np.arange(T) / 45.0)
    starts = dense_starts(T, s)
    out = stitch(_windows_of(signal, s, starts), starts, s, T, aggregation)
    ok = np.isfinite(out["v"])
    # interior is covered; edges within half a tubelet are not
    assert not ok[0] and ok[s:T - s].all()
    assert np.nanmax(np.abs(out["v"][ok] - signal[ok])) < 1.0
    # windows sampling the same signal agree up to interpolation error
    assert np.nanmax(out["spread"]) < 1.0


def test_coverage_counts_and_spread_detect_disagreement():
    T, s = 80, 1
    starts = [0, 10]
    curves = np.stack([np.full(16, 50.0), np.full(16, 70.0)])
    out = stitch(curves, starts, s, T, "mean")
    overlap = (out["n_cover"] == 2)
    assert overlap.any()
    assert np.allclose(out["v"][overlap], 60.0)
    assert np.allclose(out["spread"][overlap], np.std([50, 70], ddof=1))


def test_taper_prefers_window_centre():
    T, s = 80, 1
    starts = [0, 16]
    curves = np.stack([np.full(16, 0.0), np.full(16, 100.0)])
    out = stitch(curves, starts, s, T, "taper")
    # frame 30 is near window 0's edge (mid range 0.5..30.5) and window 1's centre
    assert out["v"][30] > 50.0


def test_value_at_flags_extrapolation():
    curve = np.array([np.nan, 1.0, 2.0, np.nan])
    assert value_at(curve, 2) == (2.0, False)
    assert value_at(curve, 0) == (1.0, True)
    assert value_at(curve, 3) == (2.0, True)


def test_best_lag_recovers_shift():
    t = np.arange(300)
    x = np.sin(2 * np.pi * t / 40.0)
    y = np.roll(x, 3)   # y trails x by 3
    lag, r = best_lag_correlation(x, y, 8)
    assert lag == 3 and r > 0.99


def test_correlations_handle_nan_and_monotone():
    a = np.array([1, 2, 3, np.nan, 5, 6] * 4, dtype=float)
    assert pearson(a, 2 * a) == pytest.approx(1.0)
    assert spearman(a, a ** 3) == pytest.approx(1.0)
    assert np.isnan(pearson(a[:5], a[:5]))        # below min_overlap


def test_local_extremum_offset():
    curve = np.array([0, 1, 5, 2, 0, -3, 0], dtype=float)
    assert local_extremum_offset(curve, 1, 2, "max") == 1
    assert local_extremum_offset(curve, 3, 2, "min") == 2
