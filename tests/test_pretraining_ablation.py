"""Guards for the pretraining-ablation tooling.

The ablation is valid only if its arms differ only in the encoder weights and
the differences it reports match those the evaluator would report. These tests
check the two places where this could fail without an error: the per-study
reconstruction of the metrics, and the shared cohort definition that keeps two
runners evaluating the same studies.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echoverse_mae.metrics.proper_scoring import crps_from_quantiles

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def summarise():
    return _load("_summarise_ablation", "scripts/summarise_pretraining_ablation.py")


def _predictions_frame(rng: np.random.Generator, n: int = 40) -> pd.DataFrame:
    """A predictions.csv in the shape scripts/eval_curve_mil.py writes."""
    edv_true = rng.uniform(60, 200, n)
    esv_true = edv_true * rng.uniform(0.2, 0.7, n)
    edv_med = edv_true + rng.normal(0, 10, n)
    esv_med = esv_true + rng.normal(0, 6, n)
    frame = {
        "stem": [f"study_{i:03d}" for i in range(n)],
        "edv_true_ml": edv_true,
        "esv_true_ml": esv_true,
        "has_gt": True,
    }
    # A monotone quantile fan around each median, as the model emits.
    for tau, spread in zip((0.05, 0.25, 0.50, 0.75, 0.95), (-20, -8, 0, 8, 20)):
        frame[f"edv_q{tau:.2f}_ml"] = edv_med + spread
        frame[f"esv_q{tau:.2f}_ml"] = esv_med + spread * 0.6
    return pd.DataFrame(frame)


def test_per_study_crps_averages_to_the_project_definition(summarise):
    """The bootstrap's per-study CRPS must mean to the evaluator's scalar CRPS."""
    rng = np.random.default_rng(0)
    df = _predictions_frame(rng)
    taus = summarise.TAUS
    q = df[[f"edv_q{t:.2f}_ml" for t in taus]].to_numpy(float)
    y = df["edv_true_ml"].to_numpy(float)

    per_study = summarise._per_study_crps(y, q)
    assert per_study.shape == (len(df),)
    assert np.isclose(per_study.mean(), crps_from_quantiles(y, q, taus))


def test_per_study_scores_reproduce_reported_means(summarise, tmp_path):
    """check_against_reported passes on a self-consistent evaluation directory."""
    rng = np.random.default_rng(1)
    df = _predictions_frame(rng)
    eval_dir = tmp_path / "echonet_test_entropy"
    eval_dir.mkdir()
    df.to_csv(eval_dir / "predictions.csv", index=False)

    scores = summarise.per_study_scores(eval_dir)
    assert list(scores.index) == list(df["stem"])

    reported = {m: float(scores[m].mean()) for m in summarise.PAIRED_METRICS}
    (eval_dir / "metrics.json").write_text(json.dumps(reported))
    assert summarise.check_against_reported(scores, eval_dir) == []


def test_reconstruction_mismatch_is_reported_not_swallowed(summarise, tmp_path):
    """A metrics.json that disagrees must surface, since the CIs depend on it."""
    rng = np.random.default_rng(2)
    df = _predictions_frame(rng)
    eval_dir = tmp_path / "echonet_test_middle"
    eval_dir.mkdir()
    df.to_csv(eval_dir / "predictions.csv", index=False)

    scores = summarise.per_study_scores(eval_dir)
    wrong = {m: float(scores[m].mean()) * 1.5 for m in summarise.PAIRED_METRICS}
    (eval_dir / "metrics.json").write_text(json.dumps(wrong))

    problems = summarise.check_against_reported(scores, eval_dir)
    assert len(problems) == len(summarise.PAIRED_METRICS)
    assert all("recomputed" in p for p in problems)


def test_rows_without_ground_truth_are_dropped(summarise, tmp_path):
    rng = np.random.default_rng(3)
    df = _predictions_frame(rng, n=20)
    df.loc[:4, "has_gt"] = False
    eval_dir = tmp_path / "mimic_a4c_entropy"
    eval_dir.mkdir()
    df.to_csv(eval_dir / "predictions.csv", index=False)

    assert len(summarise.per_study_scores(eval_dir)) == 15


def test_paired_bootstrap_sign_and_coverage(summarise):
    """Negative favours the arm, and the interval brackets the observed delta."""
    rng = np.random.default_rng(4)
    index = pd.Index([f"s{i}" for i in range(300)], name="stem")
    ref = pd.Series(rng.normal(10.0, 3.0, 300), index=index)
    better = ref - 1.0 + rng.normal(0, 0.1, 300)

    res = summarise.paired_bootstrap(ref, better, n_boot=2000, seed=0, alpha=0.05)
    assert res["n_paired"] == 300
    assert res["favours"] == "arm"
    assert res["delta"] < 0
    assert res["ci95_lo"] <= res["delta"] <= res["ci95_hi"]
    assert res["ci95_hi"] < 0  # a 1.0 shift on 300 studies is resolvable
    assert res["p_two_sided"] < 0.05


def test_paired_bootstrap_reports_an_unresolved_difference_as_unresolved(summarise):
    rng = np.random.default_rng(5)
    index = pd.Index([f"s{i}" for i in range(300)], name="stem")
    ref = pd.Series(rng.normal(10.0, 3.0, 300), index=index)
    same = pd.Series(rng.normal(10.0, 3.0, 300), index=index)

    res = summarise.paired_bootstrap(ref, same, n_boot=2000, seed=0, alpha=0.05)
    assert res["ci95_lo"] < 0 < res["ci95_hi"]
    assert res["p_two_sided"] > 0.05


def test_paired_bootstrap_pairs_on_the_shared_studies_only(summarise):
    """Only studies both arms scored may enter the comparison."""
    ref = pd.Series([1.0, 2.0, 3.0], index=pd.Index(["a", "b", "c"], name="stem"))
    arm = pd.Series([1.0, 2.0, 9.0], index=pd.Index(["a", "b", "d"], name="stem"))
    res = summarise.paired_bootstrap(arm=arm, ref=ref, n_boot=200, seed=0, alpha=0.05)
    assert res["n_paired"] == 2
    assert res["delta"] == pytest.approx(0.0)


def test_bootstrap_is_deterministic_under_its_seed(summarise):
    rng = np.random.default_rng(6)
    index = pd.Index([f"s{i}" for i in range(100)], name="stem")
    ref = pd.Series(rng.normal(10.0, 3.0, 100), index=index)
    arm = pd.Series(rng.normal(10.5, 3.0, 100), index=index)
    a = summarise.paired_bootstrap(ref, arm, n_boot=500, seed=7, alpha=0.05)
    b = summarise.paired_bootstrap(ref, arm, n_boot=500, seed=7, alpha=0.05)
    assert a == b


def test_reference_arm_is_the_reported_encoder(summarise):
    """Differences are measured against uniform_90 as re-run in this environment."""
    assert summarise.REFERENCE_ARM == "uniform_90"
    assert set(summarise.ARM_LABEL) == set(summarise.ARM_ORDER)
    # crps_norm cannot be rebuilt from millilitre predictions, so it must not be
    # among the metrics the paired bootstrap claims to recompute.
    assert "crps_norm" not in summarise.PAIRED_METRICS


def test_published_run_is_a_separate_arm_from_the_rerun_reference(summarise):
    """The published run (nightly torch build) is kept separate from the reference.

    The difference between them reflects the software environment and the
    training session. Merging the two would hide that difference, which is the
    scale against which small differences between encoders are judged.
    """
    assert summarise.PUBLISHED_ARM != summarise.REFERENCE_ARM
    assert summarise.PUBLISHED_ARM in summarise.ARM_ORDER
    assert summarise.REFERENCE_ARM in summarise.ARM_ORDER
    # The published row is last, as an addendum to the table.
    assert summarise.ARM_ORDER[-1] == summarise.PUBLISHED_ARM
    assert summarise.ARM_ORDER[-2] == summarise.REFERENCE_ARM
    # Its label must name the torch build it was trained with.
    assert "nightly" in summarise.ARM_LABEL[summarise.PUBLISHED_ARM].lower()


def test_cross_environment_fallback_is_announced(summarise, tmp_path):
    """Using the published run in place of the reference is reported with a warning."""
    ft = pd.DataFrame([{"arm": summarise.REFERENCE_ARM, "phase": "phase1",
                        "val/crps_norm": 0.19}])
    empty = pd.DataFrame()
    warned = summarise.build_report(ft, empty, empty, [], fallback=True)
    quiet = summarise.build_report(ft, empty, empty, [], fallback=False)
    assert "has not been re-run in this environment" in warned
    assert "REPRODUCIBILITY.md" in warned
    assert "has not been re-run in this environment" not in quiet


# ── the shared evaluation protocol ───────────────────────────────────────────

def _sourced_cohorts(script: str) -> dict:
    """Run a runner's --list and read back the cohorts and windows it will use."""
    out = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / script), "--list"],
        capture_output=True, text=True, check=True,
    ).stdout
    cohorts = set(re.findall(r"^\s{2}(echonet_test|mimic_a4c|mimic_bp)\s", out, re.M))
    windows = set()
    for line in out.splitlines():
        if line.startswith("windows:"):
            windows = set(line.split(":", 1)[1].split("(")[0].split())
    return {"cohorts": cohorts, "windows": windows}


def test_both_runners_evaluate_the_same_cohorts_and_windows():
    """Both runners take their cohorts and windows from scripts/lib/eval_cohorts.sh.

    If the two diverged, the ablation's arms and the reference arm would be
    scored on different data, and every difference in the table would be
    confounded.
    """
    pair = _sourced_cohorts("run_eval_pair.sh")
    ablation = _sourced_cohorts("run_pretraining_ablation.sh")
    assert pair["cohorts"] == ablation["cohorts"] == {
        "echonet_test", "mimic_a4c", "mimic_bp"}
    assert pair["windows"] == ablation["windows"] == {"entropy", "middle"}


def test_shared_cohort_file_is_the_only_definition():
    """Neither runner may reintroduce its own copy of the cohort table."""
    shared = (REPO_ROOT / "scripts/lib/eval_cohorts.sh").read_text()
    assert "declare -A COHORT=(" in shared
    for script in ("run_eval_pair.sh", "run_pretraining_ablation.sh"):
        body = (REPO_ROOT / "scripts" / script).read_text()
        assert "declare -A COHORT=(" not in body, f"{script} redeclares COHORT"
        assert "declare -A WINDOW=(" not in body, f"{script} redeclares WINDOW"
        assert "lib/eval_cohorts.sh" in body


# ── the exported baseline encoders ───────────────────────────────────────────

@pytest.fixture(scope="module")
def exporter():
    return _load("_export_baselines", "scripts/export_baseline_encoders.py")


def test_baseline_arms_cover_both_contrasts(exporter):
    arms = exporter.ARMS
    assert arms["random_init"]["source"] is None
    assert arms["random_init"]["transfer_mode"] == "random"
    external = [a for a in arms if a.startswith("videomae_")]
    assert len(external) == 2
    for name in external:
        # `full`, not `blocks_only`: a random tubelet embedding would confound
        # "general video does not transfer" with "the tokeniser was discarded".
        assert arms[name]["transfer_mode"] == "full"
        assert arms[name]["state_key"] == "encoder_full"
        assert arms[name]["source"].endswith(f"{name}.pt")


def test_exporter_and_summariser_agree_on_the_arm_names(exporter, summarise):
    """A typo in either list would silently drop an arm from the comparison."""
    expected = set(exporter.ARMS) | {summarise.REFERENCE_ARM, summarise.PUBLISHED_ARM}
    assert expected == set(summarise.ARM_ORDER)


def test_runner_runs_every_arm_the_summariser_tabulates(summarise):
    """The runner and the summariser must list the same arms.

    An arm the runner trains but the summariser ignores is never reported; an
    arm the summariser expects but the runner never trains leaves an empty row.
    """
    body = (REPO_ROOT / "scripts/run_pretraining_ablation.sh").read_text()
    listed = re.search(r"^ARMS_DEFAULT=\((.*?)\)", body, re.M).group(1).split()
    tabulated = [a for a in summarise.ARM_ORDER if a != summarise.PUBLISHED_ARM]
    assert set(listed) == set(tabulated)
    # Reference first: an interrupted queue holding it plus one arm still gives
    # a complete contrast.
    assert listed[0] == summarise.REFERENCE_ARM


def test_runner_refuses_to_overwrite_the_published_run():
    """The published uniform_90 output must be read-only to this runner."""
    body = (REPO_ROOT / "scripts/run_pretraining_ablation.sh").read_text()
    assert "refusing to write into the published" in body
    assert 'PUBLISHED_FT="$REPO/outputs/finetune_prediction_test' in body


def test_runner_preflights_the_torch_build():
    """One torch build for all arms, checked before any training starts."""
    body = (REPO_ROOT / "scripts/run_pretraining_ablation.sh").read_text()
    assert "TORCH MISMATCH" in body
    assert "ECHOVERSE_EXPECT_TORCH" in body
    assert "import torchvision.transforms.functional" in body


def test_converted_checkpoint_missing_its_state_dict_raises(exporter, tmp_path):
    import torch

    bad = tmp_path / "videomae_base_k400_full.pt"
    torch.save({"encoder_blocks": {}}, bad)
    with pytest.raises(ValueError, match="encoder_full"):
        exporter.read_converted(bad, "encoder_full")
