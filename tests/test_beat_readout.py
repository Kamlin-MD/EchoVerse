"""Beat-constrained read-out: limb choice, fallback and window-policy isolation."""
import numpy as np
import pytest

from echoverse_mae.inference.beat_readout import (
    ARMS, study_arms, window_readout, _nanmean)

TAUS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def curve_to_quantiles(curve, spread=2.0):
    """Five non-crossing quantile curves centred on ``curve``."""
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * spread
    return np.asarray(curve, float)[None, :] + offsets[:, None]


def test_two_beats_unequal_depth_picks_the_deeper_limb():
    # Beat one drops 100->40, beat two drops 90->20: the deeper limb is second.
    curve = [100, 70, 40, 65, 90, 55, 20, 60]
    v_q = curve_to_quantiles(curve)
    ed, es, info = window_readout(v_q, None, None, TAUS, "amplitude",
                                  min_prominence_ml=1.0, min_prominence_frac=0.0)
    assert info["n_limbs"] == 2 and not info["fell_back"]
    assert ed[2] == pytest.approx(90.0) and es[2] == pytest.approx(20.0)


def test_global_arm_may_straddle_two_beats():
    # Highest ED is in beat one, lowest ES in beat two: global pairs across them.
    curve = [100, 70, 40, 65, 90, 55, 20, 60]
    v_q = curve_to_quantiles(curve)
    ed, es, _ = window_readout(v_q, None, None, TAUS, "global")
    assert ed[2] == pytest.approx(100.0) and es[2] == pytest.approx(20.0)
    # The single-beat read never spans that pair.
    ed_limb, es_limb, _ = window_readout(v_q, None, None, TAUS, "amplitude",
                                         min_prominence_ml=1.0, min_prominence_frac=0.0)
    assert not (ed_limb[2] == pytest.approx(100.0) and es_limb[2] == pytest.approx(20.0))


def test_amp_prom_breaks_an_amplitude_tie_on_prominence():
    # Two limbs of identical 60 mL drop; the second is the better defined turn.
    curve = [100, 40, 70, 100, 40, 95]
    v_q = curve_to_quantiles(curve)
    ed, es, info = window_readout(v_q, None, None, TAUS, "amp_prom",
                                  min_prominence_ml=1.0, min_prominence_frac=0.0)
    assert info["n_limbs"] >= 2
    assert ed[2] == pytest.approx(100.0) and es[2] == pytest.approx(40.0)


def test_flat_curve_falls_back_to_the_selector_and_is_counted():
    v_q = curve_to_quantiles(np.full(8, 50.0))
    edv_q, esv_q = np.arange(5.0) + 80, np.arange(5.0) + 30
    ed, es, info = window_readout(v_q, edv_q, esv_q, TAUS, "amplitude")
    assert info["fell_back"] and info["n_limbs"] == 0
    assert np.allclose(ed, edv_q) and np.allclose(es, esv_q)


def test_mean_arm_averages_every_limb():
    curve = [100, 70, 40, 65, 90, 55, 20, 60]
    v_q = curve_to_quantiles(curve)
    ed, es, _ = window_readout(v_q, None, None, TAUS, "mean",
                               min_prominence_ml=1.0, min_prominence_frac=0.0)
    assert ed[2] == pytest.approx((100 + 90) / 2)
    assert es[2] == pytest.approx((40 + 20) / 2)


def test_no_arm_reads_labels():
    """Changing the reference volumes must not change any arm's prediction."""
    rng = np.random.default_rng(0)
    curve = np.array([100, 70, 40, 65, 90, 55, 20, 60], float)
    v_q = np.stack([curve_to_quantiles(curve) for _ in range(3)])
    edv = np.stack([np.arange(5.0) + 90] * 3)
    esv = np.stack([np.arange(5.0) + 35] * 3)
    starts, scores = np.array([0, 16, 32]), rng.random(3)
    common = dict(v_q=v_q, edv=edv, esv=esv, starts=starts, scores=scores, taus=TAUS,
                  policy="min_sigma", arms=ARMS)
    a = study_arms("s", "g", edv_true=120.0, esv_true=50.0, **common)
    b = study_arms("s", "g", edv_true=95.0, esv_true=61.0, **common)
    np.testing.assert_allclose(a.ef_pred_pct.to_numpy(), b.ef_pred_pct.to_numpy())


def test_every_arm_sees_the_same_windows():
    rng = np.random.default_rng(1)
    v_q = rng.random((4, 5, 8)) * 20 + 60
    v_q.sort(axis=1)
    edv, esv = v_q[:, :, 0] + 20, v_q[:, :, 0] - 20
    frame = study_arms("s", "g", v_q, edv, esv, np.array([0, 16, 32, 48]),
                       rng.random(4), TAUS, 110.0, 45.0, policy="entropy_top3")
    assert set(frame.policy) == set(ARMS)
    assert frame.n_selected.nunique() == 1 and frame.n_selected.iloc[0] == 3


def test_nanmean_of_all_nan_is_nan_not_an_error():
    assert np.isnan(_nanmean([float("nan"), float("nan")]))
    assert _nanmean([1.0, float("nan"), 3.0]) == pytest.approx(2.0)


def test_mean_ef_averages_ratios_not_volumes():
    """mean_ef and mean are different estimators when the beats differ in EF."""
    # Beat one: 100 -> 40 (EF 60%). Beat two: 90 -> 63 (EF 30%).
    curve = [100, 70, 40, 65, 90, 75, 63, 80]
    v_q = curve_to_quantiles(curve, spread=0.0)
    _, _, info = window_readout(v_q, None, None, TAUS, "mean_ef",
                                min_prominence_ml=1.0, min_prominence_frac=0.0)
    assert info["limb_efs"] == pytest.approx([60.0, 30.0], abs=1e-6)

    common = dict(starts=np.array([0]), scores=np.array([0.5]), taus=TAUS,
                  edv_true=100.0, esv_true=45.0, policy="min_sigma")
    frame = study_arms("s", "g", v_q[None], np.array([[100.0] * 5]),
                       np.array([[45.0] * 5]), arms=("mean", "mean_ef"), **common)
    by_arm = frame.set_index("policy").ef_pred_pct
    # Mean of the ratios is 45.0; the ratio of the mean volumes is not.
    assert by_arm["mean_ef"] == pytest.approx(45.0, abs=1e-6)
    assert by_arm["mean"] != pytest.approx(by_arm["mean_ef"], abs=1e-3)
