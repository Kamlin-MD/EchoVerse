"""Nested cross-validation: the scored fold must not choose the checkpoint.

The external adaptation originally trained with ``data.fold=k``, which makes
``load_manifest`` derive VAL = fold k. The training loop then selected its
epoch on fold k and the evaluation scored fold k. Patient-disjoint folds meant
no gradient ever saw those patients, and the old isolation check passed --
which is exactly why the defect survived: the check asked whether the scored
records were trained on, not whether they were selected on.

These tests cover the two halves of the repair: manifests that carry a third
partition, and an isolation check that fails the old arrangement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echoverse_mae.data.manifest import (
    assert_disjoint_from_training,
    assert_untouched_by_selection,
    load_manifest,
)

from tests.conftest import REPO_ROOT, run_script

sys.path.insert(0, str(REPO_ROOT / "scripts"))


N_PATIENTS = 60
N_FOLDS = 5


@pytest.fixture
def fold_manifest(tmp_path: Path) -> Path:
    """A patient-grouped manifest with five folds, as generate_cv_folds writes."""
    rng = np.random.default_rng(0)
    rows = []
    for patient in range(N_PATIENTS):
        for study in range(rng.integers(1, 4)):
            edv = float(rng.uniform(50, 200))
            rows.append({
                "stem": f"p{patient:03d}s{study}",
                "edv_ml": edv,
                "esv_ml": edv * float(rng.uniform(0.3, 0.7)),
                "group_id": f"g{patient:03d}",
                "fold": patient % N_FOLDS,
            })
    path = tmp_path / "folds.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def nested_dir(fold_manifest: Path, tmp_path: Path) -> Path:
    out = tmp_path / "nested"
    result = run_script(
        "generate_nested_cv_manifests.py",
        "--manifest", str(fold_manifest),
        "--out_dir", str(out),
        "--val_frac", "0.2",
        "--n_bins", "5",
        "--seed", "42",
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return out


# --------------------------------------------------------------------------
# The manifests
# --------------------------------------------------------------------------

def test_nested_manifests_partition_the_cohort(nested_dir, fold_manifest):
    source = pd.read_csv(fold_manifest, dtype={"stem": str})
    for k in range(N_FOLDS):
        frame = pd.read_csv(nested_dir / f"outer{k}.csv", dtype={"stem": str})
        assert set(frame.stem) == set(source.stem)
        assert set(frame.split) == {"TRAIN", "VAL", "TEST"}
        assert not frame.stem.duplicated().any()


def test_three_splits_are_patient_disjoint(nested_dir):
    for k in range(N_FOLDS):
        frame = pd.read_csv(nested_dir / f"outer{k}.csv", dtype={"stem": str, "group_id": str})
        groups = {s: set(frame.loc[frame.split == s, "group_id"]) for s in ("TRAIN", "VAL", "TEST")}
        assert not groups["TRAIN"] & groups["VAL"]
        assert not groups["TRAIN"] & groups["TEST"]
        assert not groups["VAL"] & groups["TEST"]


def test_test_partition_is_the_outer_fold(nested_dir, fold_manifest):
    source = pd.read_csv(fold_manifest, dtype={"stem": str})
    for k in range(N_FOLDS):
        frame = pd.read_csv(nested_dir / f"outer{k}.csv", dtype={"stem": str})
        expected = set(source.loc[source.fold == k, "stem"])
        assert set(frame.loc[frame.split == "TEST", "stem"]) == expected, (
            "TEST must be the original fold unchanged, so the nested and "
            "fold-selected results are paired on the same records"
        )


def test_fold_column_is_not_carried_into_the_output(nested_dir):
    """A nested manifest that still had a fold column could be read either way."""
    for k in range(N_FOLDS):
        frame = pd.read_csv(nested_dir / f"outer{k}.csv")
        assert "fold" not in frame.columns
        assert frame["outer_fold"].eq(k).all()
        with pytest.raises(ValueError, match="no 'fold' column"):
            load_manifest(nested_dir / f"outer{k}.csv", split="VAL", fold=k)


def test_sidecar_records_the_disjointness_it_claims(nested_dir):
    for k in range(N_FOLDS):
        side = json.loads((nested_dir / f"outer{k}.nested.json").read_text())
        assert side["outer_fold"] == k
        assert side["split_level"] == "group"
        assert set(side["partitions"]["patient_overlap"].values()) == {0}
        assert 0.1 < side["val_frac_realised_studies"] < 0.35


def test_generator_refuses_a_manifest_without_groups(tmp_path):
    frame = pd.DataFrame({
        "stem": [f"s{i}" for i in range(20)],
        "edv_ml": np.linspace(60, 180, 20),
        "esv_ml": np.linspace(30, 90, 20),
        "fold": [i % 5 for i in range(20)],
    })
    path = tmp_path / "nogroups.csv"
    frame.to_csv(path, index=False)
    result = run_script("generate_nested_cv_manifests.py", "--manifest", str(path),
                        "--out_dir", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "group_id" in result.stdout + result.stderr


# --------------------------------------------------------------------------
# The isolation check
# --------------------------------------------------------------------------

def test_nested_test_split_passes_the_selection_check(nested_dir):
    for k in range(N_FOLDS):
        manifest = load_manifest(nested_dir / f"outer{k}.csv", split="TEST", require_labels=True)
        record = assert_untouched_by_selection(manifest, manifest.stems)
        assert record["selection_isolation_checked"]
        assert record["patient_isolation_checked"]
        assert record["n_patients_in_both"] == 0


def test_selection_check_catches_the_original_defect(fold_manifest):
    """The old arrangement: scored records are VAL, so they chose the epoch.

    ``assert_disjoint_from_training`` passes it -- that is the bug -- and
    ``assert_untouched_by_selection`` does not.
    """
    manifest = load_manifest(fold_manifest, split="VAL", fold=0, require_labels=True)
    assert assert_disjoint_from_training(manifest, manifest.stems)["split_isolation_checked"]
    with pytest.raises(RuntimeError, match="Selection isolation violated"):
        assert_untouched_by_selection(manifest, manifest.stems)


def test_selection_check_catches_a_training_record(nested_dir):
    manifest = load_manifest(nested_dir / "outer0.csv", split="TEST", require_labels=True)
    intruder = manifest.stems_for_split("TRAIN")[0]
    with pytest.raises(RuntimeError, match="Selection isolation violated"):
        assert_untouched_by_selection(manifest, [*manifest.stems, intruder])


def test_selection_check_catches_a_repeat_study_of_a_fitted_patient(tmp_path):
    """Study-level disjointness is not enough when one patient has two studies."""
    frame = pd.DataFrame([
        {"stem": "a1", "edv_ml": 100.0, "esv_ml": 40.0, "group_id": "gA", "split": "TRAIN"},
        {"stem": "b1", "edv_ml": 110.0, "esv_ml": 45.0, "group_id": "gB", "split": "VAL"},
        {"stem": "a2", "edv_ml": 105.0, "esv_ml": 42.0, "group_id": "gA", "split": "TEST"},
        {"stem": "c1", "edv_ml": 120.0, "esv_ml": 50.0, "group_id": "gC", "split": "TEST"},
    ])
    path = tmp_path / "repeat.csv"
    frame.to_csv(path, index=False)
    manifest = load_manifest(path, split="TEST", require_labels=True)
    assert assert_disjoint_from_training(manifest, manifest.stems)["split_isolation_checked"]
    with pytest.raises(RuntimeError, match="Patient isolation violated"):
        assert_untouched_by_selection(manifest, manifest.stems)


def test_patient_overlap_is_recorded_when_not_required(tmp_path):
    """Study-level splits stay usable; the overlap just has to reach provenance."""
    frame = pd.DataFrame([
        {"stem": "a1", "edv_ml": 100.0, "esv_ml": 40.0, "group_id": "gA", "split": "TRAIN"},
        {"stem": "a2", "edv_ml": 105.0, "esv_ml": 42.0, "group_id": "gA", "split": "TEST"},
        {"stem": "c1", "edv_ml": 120.0, "esv_ml": 50.0, "group_id": "gC", "split": "TEST"},
    ])
    path = tmp_path / "studylevel.csv"
    frame.to_csv(path, index=False)
    manifest = load_manifest(path, split="TEST", require_labels=True)
    record = assert_untouched_by_selection(manifest, manifest.stems,
                                           require_patient_isolation=False)
    assert record["n_patients_in_both"] == 1
    assert record["patient_isolation_checked"] is False
    assert "study-level" in record["patient_isolation_note"]


def test_selection_check_without_groups_says_so(tmp_path):
    frame = pd.DataFrame([
        {"stem": "a1", "edv_ml": 100.0, "esv_ml": 40.0, "split": "TRAIN"},
        {"stem": "b1", "edv_ml": 110.0, "esv_ml": 45.0, "split": "VAL"},
        {"stem": "c1", "edv_ml": 120.0, "esv_ml": 50.0, "split": "TEST"},
    ])
    path = tmp_path / "nogroups.csv"
    frame.to_csv(path, index=False)
    manifest = load_manifest(path, split="TEST", require_labels=True)
    record = assert_untouched_by_selection(manifest, manifest.stems)
    assert record["selection_isolation_checked"]
    assert record["patient_isolation_checked"] is False


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------

def test_phase3_nested_config_keeps_fold_null():
    import yaml

    cfg = yaml.safe_load(
        (REPO_ROOT / "configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml").read_text())
    assert cfg["data"]["fold"] is None, (
        "a fold here would make load_manifest derive TRAIN/VAL from a fold column "
        "and reinstate the coupling the nested manifests remove"
    )
    assert "mimic_bp_nested" in cfg["data"]["manifest"]
    baseline = yaml.safe_load(
        (REPO_ROOT / "configs/finetune_curve_mil_phase3_mimic_bp.yaml").read_text())
    for key in ("epochs", "batch_size", "phase"):
        assert cfg["train"][key] == baseline["train"][key], (
            f"train.{key} must match the superseded protocol; only the selection "
            "set is supposed to differ"
        )
    for key in ("lr", "llrd_decay", "weight_decay"):
        assert cfg["optim"][key] == baseline["optim"][key]


def test_nested_runner_scores_the_test_split():
    script = (REPO_ROOT / "scripts/run_mimic_adapt_nested.sh").read_text()
    assert "--split TEST" in script
    assert "--require_patient_isolation" in script, (
        "the pooled result is reported as patient-independent, so the evaluator "
        "has to be told to refuse rather than merely record an overlap"
    )
    assert "--fold" not in script, "a fold argument would re-derive the leaky split"
    assert "mimic_bp_nested/outer" in script or "outer${fold}.csv" in script


# --------------------------------------------------------------------------
# A4C-target control arm: same partitions, different labels
# --------------------------------------------------------------------------

@pytest.fixture
def relabel_source(fold_manifest: Path, tmp_path: Path) -> Path:
    """The same studies and patients with a second label set, as the A4C manifest is."""
    frame = pd.read_csv(fold_manifest, dtype={"stem": str})
    frame["edv_ml"] = frame["edv_ml"] + 7.0
    frame["esv_ml"] = frame["esv_ml"] - 3.0
    frame["fold"] = (frame["fold"] + 2) % N_FOLDS   # its own folds must be ignored
    path = tmp_path / "other_labels.csv"
    frame.to_csv(path, index=False)
    return path


def _relabel(source: Path, template: Path, out: Path):
    return run_script("generate_nested_cv_manifests.py", "--manifest", str(source),
                      "--out_dir", str(out), "--partitions_from", str(template))


def test_relabelled_manifests_copy_partitions_and_swap_only_labels(nested_dir, relabel_source, tmp_path):
    out = tmp_path / "relabelled"
    result = _relabel(relabel_source, nested_dir, out)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    labels = pd.read_csv(relabel_source, dtype={"stem": str}).set_index("stem")
    for k in range(N_FOLDS):
        tpl = pd.read_csv(nested_dir / f"outer{k}.csv", dtype={"stem": str, "group_id": str})
        new = pd.read_csv(out / f"outer{k}.csv", dtype={"stem": str, "group_id": str})
        for col in ("stem", "group_id", "split", "outer_fold"):
            assert new[col].tolist() == tpl[col].tolist(), col
        assert np.allclose(new.edv_ml, labels.loc[new.stem, "edv_ml"])
        assert np.allclose(new.esv_ml, labels.loc[new.stem, "esv_ml"])
        assert "fold" not in new.columns
        side = json.loads((out / f"outer{k}.nested.json").read_text())
        assert side["partitions_identical_to_template"] is True
        assert set(side["partitions"]["patient_overlap"].values()) == {0}


def test_relabel_refuses_a_study_without_a_label(nested_dir, relabel_source, tmp_path):
    frame = pd.read_csv(relabel_source, dtype={"stem": str}).iloc[1:]
    frame.to_csv(relabel_source, index=False)
    result = _relabel(relabel_source, nested_dir, tmp_path / "out")
    assert result.returncode != 0
    assert "no label" in result.stdout + result.stderr


def test_relabel_refuses_mismatched_patient_keys(nested_dir, relabel_source, tmp_path):
    frame = pd.read_csv(relabel_source, dtype={"stem": str})
    frame.loc[0, "group_id"] = "g_other"
    frame.to_csv(relabel_source, index=False)
    result = _relabel(relabel_source, nested_dir, tmp_path / "out")
    assert result.returncode != 0
    assert "patient keys disagree" in result.stdout + result.stderr


def test_a4c_nested_config_differs_from_bp_only_in_target():
    """The A4C-vs-BP comparison is only controlled if nothing but the target changes."""
    import yaml

    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
        return out

    bp = flat(yaml.safe_load((REPO_ROOT / "configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml").read_text()))
    a4c = flat(yaml.safe_load((REPO_ROOT / "configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml").read_text()))
    differ = {k for k in set(bp) | set(a4c) if bp.get(k) != a4c.get(k)}
    assert differ <= {"run.name", "run.out_dir", "data.manifest",
                      "wandb.job_type", "wandb.name", "wandb.tags"}, differ
    assert "mimic_a4c_nested" in a4c["data.manifest"]
    assert a4c["data.fold"] is None


def test_nested_runner_does_not_retrain_a_slimmed_run():
    """slim_finetune_checkpoints.py --drop_final removes final_finetune.pt, so that
    file alone cannot be the completion marker or the reported run is overwritten."""
    script = (REPO_ROOT / "scripts/run_mimic_adapt_nested.sh").read_text()
    assert "'\"final_checkpoint\"'" in script and "run_provenance.json" in script
