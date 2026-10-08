"""EF-uncertainty derivation: the estimator, and the discipline around it.

The escalation threshold is the only number in this repository that is meant to
be read as an operating point for clinical triage. Two things therefore have to
hold: sigma(EF) must be the stated delta-method quantity, and the threshold must
be derived on validation data and applied elsewhere without refitting. A
threshold fitted on the cohort it is reported against is not a result, so that is
enforced rather than documented.

Runs on prediction tables built in the test: no model, no imaging data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import run_script

TAUS = (0.05, 0.25, 0.50, 0.75, 0.95)
# PI50 = 2 * 0.6745 * sigma for a normal.
IQR_HALF = 0.6745


def write_predictions(path, edv_true, esv_true, edv_med, esv_med,
                      pi50_edv, pi50_esv, split="VAL"):
    """A predictions.csv with the columns eval_curve_mil.py writes."""
    n = len(edv_true)
    data = {
        "stem": [f"{split}{i:04d}" for i in range(n)],
        "edv_true_ml": edv_true, "esv_true_ml": esv_true,
        "prov_split": [split] * n,
    }
    for name, med, pi50 in (("edv", edv_med, pi50_edv), ("esv", esv_med, pi50_esv)):
        med, pi50 = np.asarray(med, float), np.asarray(pi50, float)
        data[f"{name}_q0.25_ml"] = med - pi50 / 2
        data[f"{name}_q0.50_ml"] = med
        data[f"{name}_q0.75_ml"] = med + pi50 / 2
        data[f"{name}_q0.05_ml"] = med - pi50 * 1.6
        data[f"{name}_q0.95_ml"] = med + pi50 * 1.6
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)
    return path


@pytest.fixture
def discriminating_cohort(tmp_path):
    """Wider intervals go with larger EF errors, so the signal has signal."""
    rng = np.random.default_rng(0)
    n = 300
    edv_true = rng.uniform(70.0, 210.0, n)
    ef_true = rng.uniform(20.0, 70.0, n)
    esv_true = edv_true * (1.0 - ef_true / 100.0)
    spread = rng.gamma(2.0, 6.0, n)
    edv_med = edv_true + rng.normal(0.0, spread * 0.5, n)
    esv_med = esv_true + rng.normal(0.0, spread * 0.5, n)
    return write_predictions(
        tmp_path / "val" / "predictions.csv",
        edv_true, esv_true, edv_med, esv_med, spread * 1.2, spread * 0.8,
    )


def _run(*args):
    return run_script("derive_ef_uncertainty.py", *[str(a) for a in args])


def test_sigma_ef_matches_the_delta_method_by_hand(tmp_path):
    """One study, exact arithmetic, no estimation involved."""
    edv_med, esv_med, sigma_edv, sigma_esv = 100.0, 40.0, 8.0, 5.0
    preds = write_predictions(
        tmp_path / "val" / "predictions.csv",
        edv_true=[100.0], esv_true=[40.0], edv_med=[edv_med], esv_med=[esv_med],
        pi50_edv=[2 * IQR_HALF * sigma_edv], pi50_esv=[2 * IQR_HALF * sigma_esv],
    )
    out = tmp_path / "out"
    result = _run("--predictions", preds, "--out_dir", out, "--bootstrap", 0)
    assert result.returncode == 0, result.stdout + result.stderr

    row = pd.read_csv(out / "ef_uncertainty.csv").iloc[0]
    expected = 100.0 * np.sqrt(
        (sigma_esv / edv_med) ** 2 + (esv_med * sigma_edv / edv_med ** 2) ** 2
    )
    assert row["sigma_ef_pp"] == pytest.approx(expected, rel=1e-9)
    assert row["ef_pred_pct"] == pytest.approx(60.0, rel=1e-9)
    assert row["ef_error_pp"] == pytest.approx(0.0, abs=1e-9)


def test_deriving_on_a_non_validation_split_is_refused(tmp_path):
    """A threshold fitted on the reported cohort is not an operating point."""
    preds = write_predictions(
        tmp_path / "test" / "predictions.csv",
        edv_true=[100.0] * 20, esv_true=[40.0] * 20,
        edv_med=np.linspace(90, 110, 20), esv_med=np.linspace(30, 50, 20),
        pi50_edv=np.linspace(5, 40, 20), pi50_esv=np.linspace(4, 30, 20),
        split="TEST",
    )
    refused = _run("--predictions", preds, "--out_dir", tmp_path / "a", "--bootstrap", 0)
    assert refused.returncode != 0
    assert "refused" in (refused.stdout + refused.stderr).lower()

    allowed = _run("--predictions", preds, "--out_dir", tmp_path / "b",
                   "--bootstrap", 0, "--allow_any_split")
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
    record = json.loads((tmp_path / "b" / "ef_uncertainty_metrics.json").read_text())
    assert record["derivation"]["split_override"] is True


def test_signal_discriminates_and_beats_the_size_confounded_baseline(discriminating_cohort, tmp_path):
    out = tmp_path / "out"
    result = _run("--predictions", discriminating_cohort, "--out_dir", out, "--bootstrap", 200)
    assert result.returncode == 0, result.stdout + result.stderr

    record = json.loads((out / "ef_uncertainty_metrics.json").read_text())
    signals = {s["signal"]: s for s in record["derivation"]["signals"]}

    ef_sigma = signals["sigma_ef_pp"]
    assert ef_sigma["auroc"] > 0.7, "constructed cohort should be discriminable"
    lo, hi = ef_sigma["auroc_ci95"]
    assert lo < ef_sigma["auroc"] < hi
    assert ef_sigma["spearman_rho_vs_abs_error"] > 0

    # Dividing by EDV is the point: it removes the ventricular-size confound that
    # a raw millilitre interval carries.
    assert ef_sigma["auroc"] > signals["esv_pi90_ml"]["auroc"]

    youden = ef_sigma["youden"]
    assert 0.0 < youden["escalation_rate"] < 1.0
    assert youden["youden_j"] == pytest.approx(
        youden["sensitivity"] + youden["specificity"] - 1.0, abs=1e-9)
    assert record["derivation"]["locked_threshold_pp"] == youden["threshold"]


def test_threshold_is_locked_not_refitted_on_applied_cohorts(discriminating_cohort, tmp_path):
    """The applied cohort is scored at the derivation threshold, whatever suits it."""
    rng = np.random.default_rng(1)
    n = 200
    edv_true = rng.uniform(90.0, 260.0, n)
    esv_true = edv_true * (1.0 - rng.uniform(0.15, 0.65, n))
    spread = rng.gamma(2.0, 11.0, n)   # deliberately wider than derivation
    external = write_predictions(
        tmp_path / "ext" / "predictions.csv", edv_true, esv_true,
        edv_true + rng.normal(0, spread, n), esv_true + rng.normal(0, spread, n),
        spread * 1.2, spread * 0.8, split="TEST",
    )
    out = tmp_path / "out"
    result = _run("--predictions", discriminating_cohort, "--apply_to", external,
                  "--out_dir", out, "--bootstrap", 0)
    assert result.returncode == 0, result.stdout + result.stderr

    record = json.loads((out / "ef_uncertainty_metrics.json").read_text())
    locked = record["derivation"]["locked_threshold_pp"]
    assert len(record["applied_cohorts"]) == 1
    applied = record["applied_cohorts"][0]
    assert applied["at_locked_threshold"]["threshold"] == pytest.approx(locked)
    assert applied["split"] == ["TEST"]

    # Per-study output carries both cohorts, flagged against the same threshold.
    df = pd.read_csv(out / "ef_uncertainty.csv")
    assert set(df["cohort"]) == {"derivation", "ext"}
    for _, row in df.iterrows():
        assert bool(row["escalate_at_locked_threshold"]) == (row["sigma_ef_pp"] >= locked)


def test_conformal_threshold_meets_its_sensitivity_target(discriminating_cohort, tmp_path):
    """Escalating at the conformal threshold catches >= 1 - alpha of erring studies."""
    out = tmp_path / "out"
    alpha = 0.10
    result = _run("--predictions", discriminating_cohort, "--out_dir", out,
                  "--bootstrap", 0, "--conformal_alpha", alpha,
                  "--conformal_sizes", 50, 100, "--conformal_repeats", 25)
    assert result.returncode == 0, result.stdout + result.stderr

    record = json.loads((out / "ef_uncertainty_metrics.json").read_text())
    conf = record["split_conformal"]
    assert conf["target_sensitivity"] == pytest.approx(1.0 - alpha)

    df = pd.read_csv(out / "ef_uncertainty.csv")
    positive = df["abs_ef_error_pp"] > record["outcome_definition"].count("10") * 10.0
    sensitivity = ((df["sigma_ef_pp"] >= conf["threshold_full_cohort"]) & positive).sum() / positive.sum()
    assert sensitivity >= 1.0 - alpha - 1e-9

    assert [r["n_cal"] for r in conf["sweep"]] == [50, 100]
    for row in conf["sweep"]:
        assert row["threshold_iqr"][0] <= row["threshold_median"] <= row["threshold_iqr"][1]


def test_provenance_is_written(discriminating_cohort, tmp_path):
    out = tmp_path / "out"
    assert _run("--predictions", discriminating_cohort, "--out_dir", out,
                "--bootstrap", 0).returncode == 0
    record = json.loads((out / "run_provenance.json").read_text())
    assert record["stage"] == "derive_ef_uncertainty"
    assert record["effective_config"]["error_threshold_pp"] == 10.0
