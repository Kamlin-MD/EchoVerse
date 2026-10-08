"""Manifest semantics and evaluation split selection.

The evaluator scores only the manifest rows of the requested ``--split``, so a
held-out metric can be verified. Loading every CSV row that has a matching NPZ
would not allow this. These tests cover manifest loading, split selection and
split isolation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from echoverse_mae.data.eval_dataset import NPZEvalDataset, NPZWindowedEvalDataset
from echoverse_mae.data.manifest import (
    assert_disjoint_from_training,
    check_group_disjoint,
    load_manifest,
    read_manifest_frame,
    sha256_file,
)


# --------------------------------------------------------------------------
# Loading and selection
# --------------------------------------------------------------------------

def test_split_selection_returns_only_that_split(labelled_manifest):
    full = read_manifest_frame(labelled_manifest)
    for split in ("TRAIN", "VAL", "TEST"):
        m = load_manifest(labelled_manifest, split=split, require_labels=True)
        assert m.split == split
        assert m.n_rows == int((full["split"].str.upper() == split).sum())
        assert set(m.rows["split"].str.upper()) == {split}


def test_splits_are_mutually_disjoint(labelled_manifest):
    stems = {
        split: set(load_manifest(labelled_manifest, split=split).stems)
        for split in ("TRAIN", "VAL", "TEST")
    }
    assert not stems["TRAIN"] & stems["VAL"]
    assert not stems["TRAIN"] & stems["TEST"]
    assert not stems["VAL"] & stems["TEST"]


def test_unknown_split_is_rejected(labelled_manifest):
    with pytest.raises(ValueError, match="Unknown split"):
        load_manifest(labelled_manifest, split="HOLDOUT")


def test_manifest_hash_is_content_sensitive(labelled_manifest, tmp_path):
    original = load_manifest(labelled_manifest, split="TEST")
    assert original.sha256 == sha256_file(labelled_manifest)

    # A single changed label must change the hash.
    df = read_manifest_frame(labelled_manifest)
    df.loc[0, "edv_ml"] = float(df.loc[0, "edv_ml"]) + 1.0
    altered = tmp_path / "altered.csv"
    df.to_csv(altered, index=False)
    assert load_manifest(altered, split="TEST").sha256 != original.sha256


def test_duplicate_stems_are_rejected(labelled_manifest, tmp_path):
    df = read_manifest_frame(labelled_manifest)
    dupe = tmp_path / "dupe.csv"
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(dupe, index=False)
    with pytest.raises(ValueError, match="duplicate stems"):
        read_manifest_frame(dupe)


def test_missing_manifest_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_manifest"):
        load_manifest(tmp_path / "nope.csv", split="TEST")


def test_split_request_without_split_column_is_rejected(tmp_path):
    """Raise rather than fall back to selecting all rows."""
    m = tmp_path / "nosplit.csv"
    pd.DataFrame({"stem": ["A", "B"], "edv_ml": [100.0, 110.0], "esv_ml": [40.0, 45.0]}).to_csv(m, index=False)
    with pytest.raises(ValueError, match="no\n?.*'split' column|'split' column"):
        load_manifest(m, split="TEST", require_labels=True)


def test_max_rows_truncation_is_recorded(labelled_manifest):
    m = load_manifest(labelled_manifest, split="TRAIN", max_rows=2)
    assert m.n_rows == 2
    assert m.rows.attrs["truncated_to"] == 2


# --------------------------------------------------------------------------
# Fold-derived splits
# --------------------------------------------------------------------------

def _fold_manifest(labelled_manifest: Path, tmp_path: Path, n_folds: int = 2) -> Path:
    df = read_manifest_frame(labelled_manifest)
    df["fold"] = [i % n_folds for i in range(len(df))]
    out = tmp_path / "folds.csv"
    df.to_csv(out, index=False)
    return out


def test_fold_derived_split_partitions_every_row(labelled_manifest, tmp_path):
    folds = _fold_manifest(labelled_manifest, tmp_path, n_folds=2)
    total = len(read_manifest_frame(folds))
    for k in (0, 1):
        train = load_manifest(folds, split="TRAIN", fold=k, require_labels=True)
        val = load_manifest(folds, split="VAL", fold=k, require_labels=True)
        assert train.n_rows + val.n_rows == total
        assert not set(train.stems) & set(val.stems)


def test_unknown_fold_is_rejected(labelled_manifest, tmp_path):
    folds = _fold_manifest(labelled_manifest, tmp_path, n_folds=2)
    with pytest.raises(ValueError, match="Fold 7 not present"):
        load_manifest(folds, split="VAL", fold=7)


def test_fold_without_fold_column_is_rejected(labelled_manifest):
    with pytest.raises(ValueError, match="no 'fold' column"):
        load_manifest(labelled_manifest, split="VAL", fold=0)


def test_fold_derived_test_split_is_refused(labelled_manifest, tmp_path):
    """A TEST split must sit outside the folds, not be derived from one."""
    folds = _fold_manifest(labelled_manifest, tmp_path)
    with pytest.raises(ValueError, match="TRAIN and VAL only"):
        load_manifest(folds, split="TEST", fold=0)


# --------------------------------------------------------------------------
# Split isolation
# --------------------------------------------------------------------------

def test_isolation_passes_for_a_clean_test_split(labelled_manifest):
    m = load_manifest(labelled_manifest, split="TEST", require_labels=True)
    result = assert_disjoint_from_training(m, m.stems)
    assert result["split_isolation_checked"] is True
    assert result["n_evaluated_rows_also_in_train"] == 0


def test_isolation_fails_when_training_rows_are_evaluated(labelled_manifest):
    test_m = load_manifest(labelled_manifest, split="TEST", require_labels=True)
    train_m = load_manifest(labelled_manifest, split="TRAIN", require_labels=True)
    with pytest.raises(RuntimeError, match="Split isolation violated"):
        assert_disjoint_from_training(test_m, test_m.stems + train_m.stems[:1])


def test_isolation_fails_for_fold_leakage(labelled_manifest, tmp_path):
    folds = _fold_manifest(labelled_manifest, tmp_path, n_folds=2)
    val = load_manifest(folds, split="VAL", fold=0, require_labels=True)
    train = load_manifest(folds, split="TRAIN", fold=0, require_labels=True)
    assert_disjoint_from_training(val, val.stems)  # clean
    with pytest.raises(RuntimeError, match="Split isolation violated"):
        assert_disjoint_from_training(val, val.stems + train.stems[:1])


# --------------------------------------------------------------------------
# Group level
# --------------------------------------------------------------------------

def test_group_level_is_reported(labelled_manifest, tmp_path):
    m = load_manifest(labelled_manifest, split="TEST")
    assert m.provenance()["group_level"] == "grouped"  # fixture manifest has group_id

    df = read_manifest_frame(labelled_manifest).drop(columns=["group_id"])
    no_groups = tmp_path / "nogroups.csv"
    df.to_csv(no_groups, index=False)
    prov = load_manifest(no_groups, split="TEST").provenance()
    assert prov["n_groups"] is None
    assert "study-level" in prov["group_level"]


def test_check_group_disjoint_detects_shared_groups(labelled_manifest, tmp_path):
    df = read_manifest_frame(labelled_manifest)
    # Force every group to straddle two folds.
    df["fold"] = [i % 2 for i in range(len(df))]
    df["group_id"] = ["shared"] * len(df)
    overlaps = check_group_disjoint(df)
    assert all(v > 0 for v in overlaps.values())


def test_check_group_disjoint_requires_group_column(labelled_manifest):
    df = read_manifest_frame(labelled_manifest).drop(columns=["group_id"])
    df["fold"] = 0
    with pytest.raises(ValueError, match="no 'group_id'"):
        check_group_disjoint(df)


# --------------------------------------------------------------------------
# Eval datasets
# --------------------------------------------------------------------------

def test_labelled_eval_dataset_requires_a_split(synthetic_dataset, labelled_manifest):
    with pytest.raises(ValueError, match="requires an explicit split"):
        NPZEvalDataset(npz_dir=synthetic_dataset / "npz", manifest=labelled_manifest)


def test_labelled_windowed_eval_dataset_requires_a_split(synthetic_dataset, labelled_manifest):
    with pytest.raises(ValueError, match="requires an explicit split"):
        NPZWindowedEvalDataset(
            npz_dir=synthetic_dataset / "npz", manifest=labelled_manifest, window="middle"
        )


def test_label_free_inference_may_omit_the_split(synthetic_dataset, labelled_manifest):
    ds = NPZEvalDataset(
        npz_dir=synthetic_dataset / "npz", manifest=labelled_manifest, require_labels=False
    )
    assert len(ds) == len(read_manifest_frame(labelled_manifest))


def test_eval_dataset_row_count_equals_manifest_selection(synthetic_dataset, labelled_manifest):
    m = load_manifest(labelled_manifest, split="TEST", require_labels=True)
    ds = NPZEvalDataset(npz_dir=synthetic_dataset / "npz", manifest=m)
    assert len(ds) == m.n_rows


def test_eval_dataset_fails_on_missing_npz(synthetic_dataset, labelled_manifest, tmp_path):
    """A manifest record with no NPZ must raise, not reduce the denominator."""
    df = read_manifest_frame(labelled_manifest)
    df.loc[len(df)] = {**df.iloc[0].to_dict(), "stem": "GHOST_RECORD"}
    ghost = tmp_path / "ghost.csv"
    df.to_csv(ghost, index=False)
    with pytest.raises(FileNotFoundError, match="GHOST_RECORD|no NPZ"):
        NPZEvalDataset(
            npz_dir=synthetic_dataset / "npz",
            manifest=load_manifest(ghost, split=str(df.iloc[0]["split"]).upper(), require_labels=True),
        )


def test_fold_selection_excludes_rows_held_out_of_cross_validation(labelled_manifest, tmp_path):
    """Rows with no fold must not enter a fold's TRAIN or VAL partition."""
    df = read_manifest_frame(labelled_manifest)
    is_test = df["split"].str.upper() == "TEST"
    df.loc[~is_test, "fold"] = [i % 2 for i in range(int((~is_test).sum()))]
    df.loc[is_test, "fold"] = pd.NA
    manifest_path = tmp_path / "folds_with_holdout.csv"
    df.to_csv(manifest_path, index=False)

    held_out = set(df.loc[is_test, "stem"])
    assert held_out, "fixture should contain a TEST split"

    for k in (0, 1):
        train = load_manifest(manifest_path, split="TRAIN", fold=k, require_labels=True)
        val = load_manifest(manifest_path, split="VAL", fold=k, require_labels=True)
        assert not held_out & set(train.stems), "holdout row entered fold TRAIN"
        assert not held_out & set(val.stems), "holdout row entered fold VAL"
        assert train.n_rows + val.n_rows == int((~is_test).sum())
        # The isolation check must still read the fold's own TRAIN membership.
        assert_disjoint_from_training(val, val.stems)
        with pytest.raises(RuntimeError, match="Split isolation violated"):
            assert_disjoint_from_training(val, val.stems + train.stems[:1])


def test_stem_only_manifest_is_readable(tmp_path):
    """A manifest with no label columns is the documented label-free path.

    It is also the case a delimiter sniffer cannot handle: one column means no
    delimiter to find, and csv.Sniffer answers with a character taken from the
    data, which splits the header incorrectly.
    """
    path = tmp_path / "stem_only.csv"
    pd.DataFrame({"stem": ["study_a", "study_b", "study_c"]}).to_csv(path, index=False)

    df = read_manifest_frame(path)

    assert list(df.columns) == ["stem"]
    assert df["stem"].tolist() == ["study_a", "study_b", "study_c"]


def test_semicolon_separated_manifest_is_readable(tmp_path):
    path = tmp_path / "semicolons.csv"
    path.write_text("stem;edv_ml;esv_ml\nstudy_a;120.0;50.0\nstudy_b;90.0;40.0\n")

    df = read_manifest_frame(path)

    assert list(df.columns) == ["stem", "edv_ml", "esv_ml"]
    assert df["edv_ml"].tolist() == [120.0, 90.0]
