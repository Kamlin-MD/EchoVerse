"""The read-out ablation end to end on synthetic data, for three arms.

Trains a Phase-1 run and scores it through ``scripts/eval_readout_arms.py`` for
the proposed head, an independent-head arm and an EF-only arm, on generated
geometry with no licensed data and no GPU. Nothing here asserts anything about
model quality: one epoch of a tiny model on synthetic shapes carries no such
information. What it asserts is that the three arms run through one trainer and
one evaluator, that each produces the outputs its structure implies, and that
the EF-only arm's missing component metrics are missing rather than filled in
with something.

The default arm is included on purpose. The ablation's changes to the trainer
are additive, and a config that names no head must still train exactly the
reported model; this is where that is checked.

Marked ``slow``: run with ``pytest -m slow``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tests.conftest import REPO_ROOT, run_script

pytestmark = pytest.mark.slow

ARMS = ["shared_mil", "independent_cls", "ef_cls"]


def _write_cfg(base: Path, out: Path, overrides: dict) -> Path:
    cfg = yaml.safe_load(base.read_text())
    for dotted, value in overrides.items():
        node = cfg
        parts = dotted.split(".")
        for key in parts[:-1]:
            node = node.setdefault(key, {})
        node[parts[-1]] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


@pytest.fixture(scope="module")
def arms(tmp_path_factory):
    """Train and evaluate each arm once; the tests assert on the artefacts."""
    work = tmp_path_factory.mktemp("readout")
    link_name = f".pytest_readout_{work.name}"
    link = REPO_ROOT / link_name
    link.symlink_to(work, target_is_directory=True)
    try:
        rel = link_name
        gen = run_script("make_synthetic_dataset.py",
                         "--out_dir", str(work / "data"), "--n_records", "8", "--seed", "0")
        assert gen.returncode == 0, gen.stdout + gen.stderr

        results = {}
        for arm in ARMS:
            overrides = {
                "data.npz_dir": f"{rel}/data/npz",
                "data.manifest": f"{rel}/data/manifests/synthetic_labelled.csv",
                "run.out_dir": f"{rel}/outputs/{arm}/phase1",
                # Trained from initialisation: the encoder is not what this
                # test is about, and pretraining first would triple its runtime.
                "run.pretrained_encoder_ckpt": None,
                # Off for every arm. The perturbation kernel is defined on the
                # volume pair, so an EF arm cannot receive a matched version of
                # it, and an ablation in which one arm is regularised
                # differently is not an ablation.
                "labels.noise.level": "off",
                "labels.noise.enable": False,
            }
            # The default arm gets no model.head key at all, which is the case
            # the reported configuration exercises.
            if arm != "shared_mil":
                overrides["model.head"] = arm
                overrides["train.selection_metric"] = (
                    "val/crps_ef" if arm.startswith("ef_") else "val/crps_vol_ml"
                )
            cfg = _write_cfg(
                REPO_ROOT / "configs" / "smoke" / "finetune_synthetic.yaml",
                work / "configs" / f"{arm}.yaml", overrides,
            )
            train = run_script("train_finetune_curve_mil.py",
                               "--config", f"{rel}/configs/{cfg.name}")
            assert train.returncode == 0, f"{arm} training failed:\n{train.stdout}\n{train.stderr}"

            phase_dir = work / "outputs" / arm / "phase1"
            select = run_script("select_best_trial.py", "--phase_dir", str(phase_dir))
            assert select.returncode == 0, select.stdout + select.stderr
            selected = json.loads((phase_dir / "selected_trial.json").read_text())

            out_dir = work / "outputs" / arm / "eval_test"
            evaluation = run_script(
                "eval_readout_arms.py",
                "--ckpt", selected["checkpoint"],
                "--norms", selected["norms"],
                "--npz_dir", f"{rel}/data/npz",
                "--manifest", f"{rel}/data/manifests/synthetic_labelled.csv",
                "--split", "TEST", "--window", "middle",
                "--out_dir", str(out_dir),
                "--batch_size", "2", "--num_workers", "0",
                "--bias_bootstrap", "50", "--ef_samples", "100",
                "--rho_sweep", "0.0,0.8",
            )
            assert evaluation.returncode == 0, (
                f"{arm} evaluation failed:\n{evaluation.stdout}\n{evaluation.stderr}"
            )
            results[arm] = {
                "selected": selected,
                "train_stdout": train.stdout,
                "metrics": json.loads((out_dir / "metrics.json").read_text()),
                "predictions": pd.read_csv(out_dir / "predictions.csv"),
                "provenance": json.loads(
                    (phase_dir / "checkpoints" / selected["selected_run_id"]
                     / "run_provenance.json").read_text()
                ),
            }
        yield results
    finally:
        link.unlink(missing_ok=True)


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_trains_and_scores(arm, arms):
    metrics = arms[arm]["metrics"]
    assert metrics["readout"] == arm
    assert metrics["n_valid"] > 0
    # EF is the one quantity defined identically for every arm, so it must be
    # present whatever the read-out.
    assert "ef_mae" in metrics


def test_default_config_still_trains_the_reported_head(arms):
    """No model.head key means the reported shared-volume MIL, unchanged."""
    prov = arms["shared_mil"]["provenance"]
    assert prov["readout"]["head"] == "shared_mil"
    assert prov["readout"]["ordering_guaranteed"] is True
    assert prov["readout"]["normalisation"] == "shared"
    assert prov["best_selection_metric"] == "val/crps_norm"
    # The historical field name survives for the default selection metric, so
    # records from before and after this change read the same way.
    assert "best_val_crps_norm" in prov


def test_shared_head_emits_no_inadmissible_pair(arms):
    """The structural claim, on real predictions from a real checkpoint."""
    metrics = arms["shared_mil"]["metrics"]
    assert metrics["ordering_guaranteed_by_construction"] is True
    assert metrics["ordering_violation_rate_studies"] == 0.0
    assert metrics["ordering_violation_rate_levels"] == 0.0
    assert metrics["ordering_gap_min_ml"] >= 0.0


def test_independent_arm_is_checked_for_ordering_and_not_guaranteed(arms):
    metrics = arms["independent_cls"]["metrics"]
    assert metrics["ordering_guaranteed_by_construction"] is False
    # Measured either way: an untrained arm may or may not invert on eight
    # synthetic clips, and the rate is the reported quantity.
    assert "ordering_violation_rate_studies" in metrics
    assert metrics["normalisation"] == "independent"
    prov = arms["independent_cls"]["provenance"]
    assert prov["target_norms"]["mode"] == "independent"
    assert prov["target_norms"]["edv"]["mean"] != prov["target_norms"]["esv"]["mean"]


def test_ef_arm_reports_no_components_rather_than_zeros(arms):
    metrics = arms["ef_cls"]["metrics"]
    assert metrics["reports_components"] is False
    assert metrics["ordering_checkable"] is False
    for key in ("edv_mae_ml", "esv_mae_ml", "crps_vol_ml",
                "ordering_violation_rate_studies", "edv_bias_ml"):
        assert key not in metrics, f"{key} should be absent for an EF-only arm"
    assert "ef_crps" in metrics


def test_ef_distribution_source_is_recorded_per_arm(arms):
    """A fitted EF interval and a propagated one must not be confused."""
    assert "fitted" in arms["ef_cls"]["metrics"]["ef_distribution_source"]
    for arm in ("shared_mil", "independent_cls"):
        source = arms[arm]["metrics"]["ef_distribution_source"]
        assert "copula" in source and "rho" in source
        assert arms[arm]["predictions"]["ef_quantiles_are"].iloc[0].startswith("propagated")
    assert arms["ef_cls"]["predictions"]["ef_quantiles_are"].iloc[0] == "fitted"


def test_correlation_sweep_is_reported_for_volume_arms_only(arms):
    for arm in ("shared_mil", "independent_cls"):
        sweep = arms[arm]["metrics"]["ef_rho_sweep"]
        assert [row["rho"] for row in sweep] == [0.0, 0.8]
        assert all("ef_cov90" in row for row in sweep)
    assert "ef_rho_sweep" not in arms["ef_cls"]["metrics"]


@pytest.mark.parametrize("arm", ARMS)
def test_predictions_carry_one_schema(arm, arms):
    df = arms[arm]["predictions"]
    for col in ("stem", "ef_true", "ef_pred", "ef_crps_study", "has_gt",
                "readout", "window", "prov_split", "prov_checkpoint_sha256"):
        assert col in df.columns, f"{arm} predictions missing {col}"
    assert (df["prov_split"] == "TEST").all()
    has_volumes = "edv_q0.50_ml" in df.columns
    assert has_volumes == (arm != "ef_cls")


@pytest.mark.parametrize("arm", ARMS)
def test_split_isolation_is_verified(arm, arms):
    isolation = arms[arm]["metrics"]["provenance"]["split_isolation"]
    assert isolation["split_isolation_checked"] is True


def test_norms_file_is_refused_when_it_belongs_to_another_arm(arms, tmp_path):
    """Decoding with the wrong normaliser would rescale every prediction.

    An independent-mode norms file applied to a shared-mode checkpoint produces
    plausible millilitres that are silently wrong, so it is a hard error rather
    than a warning.
    """
    shared = arms["shared_mil"]["selected"]
    other = arms["independent_cls"]["selected"]
    result = run_script(
        "eval_readout_arms.py",
        "--ckpt", shared["checkpoint"], "--norms", other["norms"],
        "--npz_dir", str(Path(shared["checkpoint"]).parents[4] / "data" / "npz"),
        "--manifest", str(Path(shared["checkpoint"]).parents[4] / "data"
                          / "manifests" / "synthetic_labelled.csv"),
        "--split", "TEST", "--out_dir", str(tmp_path / "mismatch"),
        "--window", "middle", "--batch_size", "2", "--num_workers", "0",
    )
    assert result.returncode != 0
    assert "does not belong to this checkpoint" in (result.stdout + result.stderr)
