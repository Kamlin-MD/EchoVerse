"""Regression tests: signed bias must carry the direction of the error.

The distribution-shift analysis rests on a signed quantity. MAE is invariant to
the sign of the error, so a model that underestimates every volume by 20 mL and
one that overestimates every volume by 20 mL are indistinguishable by MAE and
opposite by bias. These tests pin the convention (``prediction - reference``),
the millilitre/percentage-point units, the bootstrap's reproducibility, and the
evaluator's metric keys.

Everything here is synthetic. Nothing reads EchoNet-Dynamic, MIMIC-IV-ECHO or a
trained checkpoint.
"""
from __future__ import annotations

import numpy as np
import pytest

from echoverse_mae.metrics.bias import (
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_BOOTSTRAP,
    bias_with_ci,
    bootstrap_mean_ci,
    signed_bias,
)


@pytest.fixture
def reference_volumes() -> np.ndarray:
    """A plausible spread of EDV values, in millilitres."""
    rng = np.random.default_rng(0)
    return rng.uniform(60.0, 220.0, size=400)


# --------------------------------------------------------------------------
# Sign convention
# --------------------------------------------------------------------------

def test_underestimation_is_negative(reference_volumes):
    pred = reference_volumes - 20.0
    assert signed_bias(pred, reference_volumes) == pytest.approx(-20.0)


def test_overestimation_is_positive(reference_volumes):
    pred = reference_volumes + 20.0
    assert signed_bias(pred, reference_volumes) == pytest.approx(+20.0)


def test_mae_cannot_distinguish_what_bias_does(reference_volumes):
    """Equal MAE, opposite bias: signed bias separates what MAE cannot."""
    under = reference_volumes - 20.0
    over = reference_volumes + 20.0

    mae_under = float(np.mean(np.abs(under - reference_volumes)))
    mae_over = float(np.mean(np.abs(over - reference_volumes)))
    assert mae_under == pytest.approx(mae_over)

    assert signed_bias(under, reference_volumes) < 0.0
    assert signed_bias(over, reference_volumes) > 0.0


def test_symmetric_error_has_near_zero_bias():
    """Scatter without a systematic offset must not read as bias."""
    rng = np.random.default_rng(1)
    ref = rng.uniform(60.0, 220.0, size=5000)
    pred = ref + rng.normal(0.0, 15.0, size=ref.size)

    result = bias_with_ci(pred, ref, n_bootstrap=2000, seed=DEFAULT_BOOTSTRAP_SEED)
    assert abs(result["bias"]) < 1.0
    assert result["ci95_lo"] < 0.0 < result["ci95_hi"]


# --------------------------------------------------------------------------
# Confidence intervals
# --------------------------------------------------------------------------

def test_ci_brackets_the_point_estimate(reference_volumes):
    rng = np.random.default_rng(2)
    pred = reference_volumes - 12.0 + rng.normal(0.0, 10.0, size=reference_volumes.size)

    result = bias_with_ci(pred, reference_volumes)
    assert result["ci95_lo"] < result["bias"] < result["ci95_hi"]
    assert result["ci95_hi"] < 0.0, "a 12 mL systematic offset must exclude zero"
    assert result["n"] == reference_volumes.size
    assert result["n_bootstrap"] == DEFAULT_N_BOOTSTRAP
    assert result["seed"] == DEFAULT_BOOTSTRAP_SEED


def test_ci_is_reproducible_for_a_fixed_seed(reference_volumes):
    rng = np.random.default_rng(4)
    pred = reference_volumes - 7.5 + rng.normal(0.0, 10.0, size=reference_volumes.size)
    a = bias_with_ci(pred, reference_volumes, n_bootstrap=500, seed=7)
    b = bias_with_ci(pred, reference_volumes, n_bootstrap=500, seed=7)
    c = bias_with_ci(pred, reference_volumes, n_bootstrap=500, seed=8)

    assert (a["ci95_lo"], a["ci95_hi"]) == (b["ci95_lo"], b["ci95_hi"])
    assert (a["ci95_lo"], a["ci95_hi"]) != (c["ci95_lo"], c["ci95_hi"])


def test_ci_narrows_with_sample_size():
    rng = np.random.default_rng(3)
    widths = []
    for n in (100, 10_000):
        ref = rng.uniform(60.0, 220.0, size=n)
        pred = ref - 10.0 + rng.normal(0.0, 20.0, size=n)
        r = bias_with_ci(pred, ref, n_bootstrap=1000, seed=11)
        widths.append(r["ci95_hi"] - r["ci95_lo"])
    assert widths[1] < widths[0]


def test_bootstrap_ci_covers_a_known_mean():
    values = np.full(200, 3.0)
    lo, hi = bootstrap_mean_ci(values, n_bootstrap=200, seed=0)
    assert lo == pytest.approx(3.0)
    assert hi == pytest.approx(3.0)


# --------------------------------------------------------------------------
# Units and derived EF
# --------------------------------------------------------------------------

def test_ef_bias_is_in_percentage_points():
    """EF is produced as a fraction; the reported bias is in points."""
    ref_ef = np.full(200, 0.60)
    pred_ef = np.full(200, 0.55)

    result = bias_with_ci(pred_ef, ref_ef, scale=100.0, n_bootstrap=200, seed=0)
    assert result["bias"] == pytest.approx(-5.0)


def test_ef_bias_direction_follows_volume_bias():
    """Underestimating ESV alone raises predicted EF, so EF bias is positive."""
    edv = np.full(300, 150.0)
    esv = np.full(300, 60.0)
    esv_pred = esv - 15.0

    ef_true = (edv - esv) / edv
    ef_pred = (edv - esv_pred) / edv

    assert signed_bias(esv_pred, esv) < 0.0
    assert bias_with_ci(ef_pred, ef_true, scale=100.0, n_bootstrap=200, seed=0)["bias"] > 0.0


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------

def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError):
        signed_bias(np.zeros(5), np.zeros(6))
    with pytest.raises(ValueError):
        bias_with_ci(np.zeros(5), np.zeros(6))


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        signed_bias(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        bootstrap_mean_ci(np.array([]))


# --------------------------------------------------------------------------
# Evaluator wiring
# --------------------------------------------------------------------------

def test_evaluator_records_bias_metrics():
    """The evaluator's helper must write the documented keys into metrics.json."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_curve_mil.py"
    spec = importlib.util.spec_from_file_location("eval_curve_mil", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rng = np.random.default_rng(5)
    edv_true = np.linspace(80.0, 200.0, 250)
    esv_true = edv_true * 0.4
    # A systematic offset plus scatter, so the intervals are non-degenerate.
    edv_pred = edv_true - 25.0 + rng.normal(0.0, 8.0, size=edv_true.size)
    esv_pred = esv_true - 5.0 + rng.normal(0.0, 4.0, size=esv_true.size)

    metrics: dict = {}
    module.add_signed_bias_metrics(
        metrics,
        edv_pred=edv_pred, edv_true=edv_true,
        esv_pred=esv_pred, esv_true=esv_true,
        n_bootstrap=200, seed=DEFAULT_BOOTSTRAP_SEED,
    )

    assert metrics["bias_sign_convention"] == "prediction - reference"
    assert metrics["bias_bootstrap_resamples"] == 200
    assert metrics["bias_bootstrap_seed"] == DEFAULT_BOOTSTRAP_SEED

    for key in ("edv_bias_ml", "esv_bias_ml", "ef_bias_pp"):
        assert key in metrics
        assert metrics[f"{key}_ci95_lo"] < metrics[key] < metrics[f"{key}_ci95_hi"]

    # EDV underestimated by 25 mL, ESV by only 5 mL: predicted EF must fall.
    assert metrics["edv_bias_ml"] == pytest.approx(-25.0, abs=1.5)
    assert metrics["esv_bias_ml"] == pytest.approx(-5.0, abs=1.0)
    assert metrics["ef_bias_pp"] < 0.0


def test_bias_bootstrap_zero_reports_point_estimates_only():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_curve_mil.py"
    spec = importlib.util.spec_from_file_location("eval_curve_mil", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    edv_true = np.linspace(80.0, 200.0, 50)
    esv_true = edv_true * 0.4
    metrics: dict = {}
    module.add_signed_bias_metrics(
        metrics,
        edv_pred=edv_true + 3.0, edv_true=edv_true,
        esv_pred=esv_true, esv_true=esv_true,
        n_bootstrap=0, seed=0,
    )

    assert metrics["edv_bias_ml"] == pytest.approx(3.0)
    assert "edv_bias_ml_ci95_lo" not in metrics
