"""Explicit dataset manifests.

Data-consuming entry points read a manifest file rather than enumerating a
directory. The manifest SHA-256 pins the record set used by a run, and the split,
fold and grouping columns let the evaluator verify which rows it scored.

Manifest format
---------------
CSV (or TSV) with a header. Column names are matched case-insensitively and the
following aliases are accepted, so existing EchoNet/MIMIC file lists work
unchanged:

===============  =========================================  ==========
Canonical        Accepted aliases                           Required
===============  =========================================  ==========
``stem``         ``FileName``, ``filename``, ``file_name``   yes
``split``        ``Split``, ``SPLIT``                        for labelled splits
``edv_ml``       ``EDV``, ``edv``                            for labelled use
``esv_ml``       ``ESV``, ``esv``                            for labelled use
``fold``         ``Fold``, ``FOLD``                          only for CV
``group_id``     ``patient_id``, ``PatientID``, ``subject_id``  optional
===============  =========================================  ==========

``stem`` is the record key: the manifest resolves to ``<data_root>/<stem>.npz``.
Manifests contain no pixel data, clinical text, or absolute file-system paths.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

# Labelled evaluation must name one of these; there is no all-rows mode.
VALID_SPLITS = ("TRAIN", "VAL", "TEST")

_COLUMN_ALIASES: Dict[str, str] = {
    "stem": "stem",
    "filename": "stem",
    "file_name": "stem",
    "split": "split",
    "fold": "fold",
    "edv": "edv_ml",
    "edv_ml": "edv_ml",
    "esv": "esv_ml",
    "esv_ml": "esv_ml",
    "group_id": "group_id",
    "patient_id": "group_id",
    "patientid": "group_id",
    "subject_id": "group_id",
    "subjectid": "group_id",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _fold_series(df: pd.DataFrame) -> "pd.Series":
    """Fold column as a nullable integer series.

    Rows with no fold (a cross-validation holdout, see
    ``generate_cv_folds.py --holdout_split``) are NA and are excluded from
    fold-derived selections.
    """
    return pd.to_numeric(df["fold"], errors="coerce").astype("Int64")


def canonicalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known column aliases to canonical names, leaving others intact."""
    renames = {}
    for col in df.columns:
        canon = _COLUMN_ALIASES.get(str(col).strip().lower())
        if canon is not None and canon != col:
            renames[col] = canon
    return df.rename(columns=renames)


@dataclass
class DatasetManifest:
    """A resolved view of one manifest selection.

    Attributes
    ----------
    path
        Manifest file on disk.
    sha256
        SHA-256 of the manifest file's bytes, recorded in run outputs.
    rows
        The selected rows, filtered to ``split``/``fold``.
    split
        Split name selected, or ``None`` for unlabelled selections.
    fold
        Fold index defining the split, for cross-validation selections.
    """

    path: Path
    sha256: str
    rows: pd.DataFrame
    split: Optional[str] = None
    fold: Optional[int] = None
    all_rows: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    @property
    def n_rows(self) -> int:
        return int(len(self.rows))

    @property
    def stems(self) -> List[str]:
        return self.rows["stem"].astype(str).tolist()

    @property
    def n_groups(self) -> Optional[int]:
        """Number of distinct grouping keys, or None if the manifest has no group column."""
        if "group_id" not in self.rows.columns:
            return None
        return int(self.rows["group_id"].nunique())

    def stems_for_split(self, split: str) -> List[str]:
        """Stems belonging to ``split`` in the full manifest, not the selection.

        For fold-based selections the fold column defines TRAIN and VAL, taking
        precedence over any ``split`` column (which may mark rows held out of
        cross-validation entirely).
        """
        split = split.upper()
        if self.fold is not None and "fold" in self.all_rows.columns:
            in_cv = _fold_series(self.all_rows).notna()
            fold_col = _fold_series(self.all_rows)
            if split == "VAL":
                sel = self.all_rows[in_cv & (fold_col == self.fold)]
            elif split == "TRAIN":
                sel = self.all_rows[in_cv & (fold_col != self.fold)]
            else:
                # Rows excluded from cross-validation, identified by the split column.
                if "split" not in self.all_rows.columns:
                    return []
                sel = self.all_rows[
                    (~in_cv) & (self.all_rows["split"].astype(str).str.upper() == split)
                ]
            return sel["stem"].astype(str).tolist()
        if "split" in self.all_rows.columns:
            sel = self.all_rows[self.all_rows["split"].astype(str).str.upper() == split]
            return sel["stem"].astype(str).tolist()
        return []

    def provenance(self) -> Dict[str, object]:
        """Manifest fields for the run provenance record."""
        out: Dict[str, object] = {
            "manifest_path": self.path.name,
            "manifest_sha256": self.sha256,
            "manifest_rows_total": int(len(self.all_rows)) if len(self.all_rows) else self.n_rows,
            "split": self.split,
            "fold": self.fold,
            "n_rows": self.n_rows,
        }
        if self.n_groups is not None:
            out["n_groups"] = self.n_groups
            out["group_level"] = "grouped"
        else:
            out["n_groups"] = None
            out["group_level"] = "row/study-level (no group column in manifest)"
        return out


# Manifests are written by scripts/build_manifest.py, which always emits commas.
# The delimiter is still detected so a hand-edited or exported manifest is read,
# but only over this closed set: csv.Sniffer given a single-column file has no
# delimiter to find and returns a character from the data itself, which silently
# shreds a header. A stem-only manifest -- the documented label-free path -- is
# exactly that case.
_MANIFEST_DELIMITERS = (",", ";", "\t", "|")


def _manifest_delimiter(path: Path, default: str = ",") -> str:
    """Delimiter of a manifest, from the header line, defaulting to a comma."""
    with open(path, "r", newline="") as fh:
        header = fh.readline()
    counts = {d: header.count(d) for d in _MANIFEST_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else default


def read_manifest_frame(path: Path) -> pd.DataFrame:
    """Read a manifest file into a canonicalised DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {path}\n"
            "Manifests are explicit and must be built first; see "
            "scripts/build_manifest.py and DATA_AND_MODEL_AVAILABILITY.md."
        )
    df = pd.read_csv(path, sep=_manifest_delimiter(path), engine="python")
    df = canonicalise_columns(df)
    if "stem" not in df.columns:
        raise ValueError(
            f"Manifest {path} has no record-key column. Expected one of "
            f"'stem'/'FileName'. Found: {list(df.columns)}"
        )
    df["stem"] = df["stem"].astype(str)
    if df["stem"].duplicated().any():
        dupes = df.loc[df["stem"].duplicated(), "stem"].unique()[:5].tolist()
        raise ValueError(
            f"Manifest {path} contains duplicate stems (e.g. {dupes}). "
            "Duplicate records make row counts and split membership ambiguous."
        )
    return df


def load_manifest(
    path: Path,
    split: Optional[str] = None,
    fold: Optional[int] = None,
    require_labels: bool = False,
    max_rows: Optional[int] = None,
) -> DatasetManifest:
    """Load a manifest and select ``split`` (optionally via ``fold``).

    Parameters
    ----------
    split
        ``TRAIN``/``VAL``/``TEST``. ``None`` selects every row, for unlabelled
        work such as self-supervised pretraining or label-free inference.
    fold
        Requires a ``fold`` column. The split is derived: rows with
        ``fold == fold`` are ``VAL``, all others ``TRAIN``.
    require_labels
        Fail if EDV/ESV columns are missing or hold no finite values.
    max_rows
        Truncate the selection, for debugging. Recorded in provenance.
    """
    path = Path(path)
    df = read_manifest_frame(path)
    digest = sha256_file(path)

    if fold is not None:
        if "fold" not in df.columns:
            raise ValueError(
                f"--fold {fold} requested but manifest {path.name} has no 'fold' column. "
                "Build fold manifests with scripts/generate_cv_folds.py."
            )
        folds_present = sorted(int(x) for x in pd.unique(_fold_series(df).dropna()))
        if int(fold) not in folds_present:
            raise ValueError(
                f"Fold {fold} not present in {path.name}. Folds available: {folds_present}"
            )

    selection = df
    resolved_split = None
    if split is not None:
        resolved_split = str(split).upper()
        if resolved_split not in VALID_SPLITS:
            raise ValueError(
                f"Unknown split {split!r}. Choose one of {list(VALID_SPLITS)}."
            )
        if fold is not None:
            fold_col = _fold_series(df)
            in_cv = fold_col.notna()
            if resolved_split == "VAL":
                selection = df[in_cv & (fold_col == int(fold))]
            elif resolved_split == "TRAIN":
                selection = df[in_cv & (fold_col != int(fold))]
            else:
                raise ValueError(
                    "Fold-derived splits define TRAIN and VAL only. A TEST split "
                    "must be held out in the manifest's own 'split' column, "
                    "outside the cross-validation folds."
                )
        else:
            if "split" not in df.columns:
                raise ValueError(
                    f"Split {resolved_split!r} requested but manifest {path.name} has no "
                    "'split' column and no --fold was given. Labelled evaluation cannot "
                    "proceed without an explicit, checkable split definition."
                )
            selection = df[df["split"].astype(str).str.upper() == resolved_split]
        if len(selection) == 0:
            raise ValueError(
                f"Split {resolved_split!r}"
                + (f" (fold {fold})" if fold is not None else "")
                + f" selects 0 rows from {path.name}."
            )

    selection = selection.reset_index(drop=True)

    if require_labels:
        missing = [c for c in ("edv_ml", "esv_ml") if c not in selection.columns]
        if missing:
            raise ValueError(
                f"Manifest {path.name} lacks label column(s) {missing}; required for "
                "labelled training/evaluation."
            )
        finite = selection[["edv_ml", "esv_ml"]].apply(
            pd.to_numeric, errors="coerce"
        ).notna().all(axis=1)
        if not finite.any():
            raise ValueError(
                f"Manifest {path.name} split={resolved_split} has no rows with finite "
                "EDV and ESV labels."
            )

    truncated_to = None
    if max_rows is not None and int(max_rows) < len(selection):
        truncated_to = int(max_rows)
        selection = selection.iloc[:truncated_to].reset_index(drop=True)

    manifest = DatasetManifest(
        path=path,
        sha256=digest,
        rows=selection,
        split=resolved_split,
        fold=None if fold is None else int(fold),
        all_rows=df,
    )
    if truncated_to is not None:
        manifest.rows.attrs["truncated_to"] = truncated_to
    return manifest


def assert_disjoint_from_training(
    manifest: DatasetManifest,
    evaluated_stems: Sequence[str],
) -> Dict[str, object]:
    """Raise if any evaluated record appears in the manifest's TRAIN split.

    TRAIN membership is re-derived from the manifest and intersected with the
    records actually scored. Returns fields for the provenance record.
    """
    train_stems = set(manifest.stems_for_split("TRAIN"))
    evaluated = [str(s) for s in evaluated_stems]
    leaked = sorted(set(evaluated) & train_stems)
    if leaked:
        raise RuntimeError(
            f"Split isolation violated: {len(leaked)} of {len(evaluated)} evaluated "
            f"records are in the TRAIN split of {manifest.path.name} "
            f"(e.g. {leaked[:5]}). Refusing to write metrics. "
            "Check --split/--fold and the manifest's split column."
        )
    return {
        "split_isolation_checked": True,
        "n_train_rows_in_manifest": len(train_stems),
        "n_evaluated_rows_also_in_train": 0,
    }


def assert_untouched_by_selection(
    manifest: DatasetManifest,
    evaluated_stems: Sequence[str],
    require_patient_isolation: bool = True,
) -> Dict[str, object]:
    """Raise if evaluated records were seen by training *or* by checkpoint selection.

    ``assert_disjoint_from_training`` checks TRAIN only, which is the right
    question for a validation score but not for a held-out test estimate: a
    record can be absent from TRAIN and still have chosen the epoch. This
    checks TRAIN and VAL.

    Where the manifest carries ``group_id`` the same question is asked at
    patient level, since a repeat study from a fitted patient is not an
    independent test record either. That is a stronger claim than a split
    column alone makes — plenty of published splits are study-level by design
    — so ``require_patient_isolation=False`` records the overlap in the
    returned fields instead of raising. Callers that mean to assert patient
    independence should leave it on; the default here is strict because a
    function with this name should not quietly pass a study-level split.

    Returns fields for the provenance record.
    """
    train_stems = set(manifest.stems_for_split("TRAIN"))
    val_stems = set(manifest.stems_for_split("VAL"))
    evaluated = [str(s) for s in evaluated_stems]

    leaked = {
        "TRAIN": sorted(set(evaluated) & train_stems),
        "VAL": sorted(set(evaluated) & val_stems),
    }
    offenders = {k: v for k, v in leaked.items() if v}
    if offenders:
        detail = "; ".join(
            f"{len(v)} in {k} (e.g. {v[:5]})" for k, v in offenders.items()
        )
        raise RuntimeError(
            f"Selection isolation violated: {detail}, out of {len(evaluated)} "
            f"evaluated records in {manifest.path.name}. Refusing to write metrics. "
            "A test estimate must exclude the scored records from gradient training "
            "and from checkpoint selection."
        )

    result: Dict[str, object] = {
        "split_isolation_checked": True,
        "selection_isolation_checked": True,
        "n_train_rows_in_manifest": len(train_stems),
        "n_val_rows_in_manifest": len(val_stems),
        "n_evaluated_rows_also_in_train": 0,
        "n_evaluated_rows_also_in_val": 0,
    }

    if "group_id" in manifest.all_rows.columns:
        by_stem = dict(
            zip(
                manifest.all_rows["stem"].astype(str),
                manifest.all_rows["group_id"].astype(str),
            )
        )
        fitted_groups = {by_stem[s] for s in (train_stems | val_stems) if s in by_stem}
        evaluated_groups = {by_stem[s] for s in evaluated if s in by_stem}
        shared = sorted(fitted_groups & evaluated_groups)
        if shared and require_patient_isolation:
            raise RuntimeError(
                f"Patient isolation violated: {len(shared)} patient(s) appear both in "
                f"the scored records and in TRAIN/VAL of {manifest.path.name} "
                f"(e.g. {shared[:5]}). Refusing to write metrics. The estimate would "
                "be study-level, not patient-independent."
            )
        result.update(
            patient_isolation_checked=bool(require_patient_isolation),
            n_evaluated_patients=len(evaluated_groups),
            n_fitted_patients=len(fitted_groups),
            n_patients_in_both=len(shared),
        )
        if shared:
            # Not raising, so the number has to survive into the record: a
            # study-level estimate reported as patient-independent is the
            # failure this field exists to make visible.
            result["patient_isolation_note"] = (
                f"{len(shared)} patient(s) appear in both the scored records and "
                "TRAIN/VAL; this is a study-level estimate. Pass "
                "require_patient_isolation=True to refuse instead."
            )
    else:
        result.update(patient_isolation_checked=False)

    return result


def check_group_disjoint(manifest_df: pd.DataFrame, fold_col: str = "fold") -> Dict[int, int]:
    """Return, per fold, how many grouping keys it shares with any other fold.

    All-zero means the folds are group-disjoint.
    """
    if "group_id" not in manifest_df.columns:
        raise ValueError(
            "Cannot check group disjointness: manifest has no 'group_id' "
            "(or patient_id/subject_id) column."
        )
    overlaps: Dict[int, int] = {}
    for k in sorted(int(x) for x in pd.unique(manifest_df[fold_col].dropna())):
        in_fold = set(manifest_df.loc[manifest_df[fold_col] == k, "group_id"])
        out_fold = set(manifest_df.loc[manifest_df[fold_col] != k, "group_id"])
        overlaps[k] = len(in_fold & out_fold)
    return overlaps
