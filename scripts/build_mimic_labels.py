#!/usr/bin/env python3
"""Attach the MIMIC-IV-ECHO patient identifier to a LV-volume label file.

Why this exists
---------------
``FileList_BP.csv`` and ``FileList_A4C.csv`` are keyed by DICOM study identifier
and carry no patient key, so folds built from them are *study*-level: two studies
from one patient can land on opposite sides of a split, and the resulting
out-of-fold estimate is optimistic. This script joins the official MIMIC-IV-ECHO
record list, whose ``subject_id``/``study_id`` pairing is the authoritative
patient mapping, and emits a label file that ``build_manifest.py --group_col
subject_id`` can turn into a patient-grouped manifest.

The record list is the released index of MIMIC-IV-ECHO (``echo-record-list.csv``,
one row per DICOM). It is used here only for the identifier pairing; no pixel
data or clinical text is read.

Usage
-----
    python scripts/build_mimic_labels.py \
        --filelist     data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/FileList_BP.csv \
        --record_list  data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/echo-record-list.csv \
        --out          data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/FileList_BP_subject.csv

Then::

    python scripts/build_manifest.py \
        --npz_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz \
        --labels  data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/FileList_BP_subject.csv \
        --group_col subject_id --hash_group_ids --group_salt <salt> \
        --assign_split TRAIN --require_labels --min_frames 32 \
        --out manifests/mimic_bp_labelled.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def read_filelist(path: Path) -> pd.DataFrame:
    """Read a LV-volume label file, tolerating ';' or ',' separators."""
    df = pd.read_csv(path, sep=None, engine="python")
    if "FileName" not in df.columns:
        raise ValueError(f"{path.name} has no FileName column. Columns: {list(df.columns)}")
    df["FileName"] = df["FileName"].astype(str).str.strip()
    return df


def study_to_subject(record_list: Path) -> pd.DataFrame:
    """Unique study_id -> subject_id pairs from the MIMIC-IV-ECHO record list."""
    idx = pd.read_csv(record_list, usecols=["subject_id", "study_id"])
    pairs = idx.drop_duplicates().copy()
    multi = pairs.groupby("study_id").size()
    ambiguous = multi[multi > 1]
    if len(ambiguous):
        raise ValueError(
            f"{len(ambiguous)} study_id(s) map to more than one subject_id in "
            f"{record_list.name}, e.g. {list(ambiguous.index[:5])}. The record list "
            "should pair each study with exactly one patient."
        )
    pairs["study_id"] = pairs["study_id"].astype(str)
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--filelist", required=True, type=Path,
                    help="LV-volume label file keyed by study id (FileName, EDV, ESV).")
    ap.add_argument("--record_list", required=True, type=Path,
                    help="MIMIC-IV-ECHO echo-record-list.csv.")
    ap.add_argument("--out", required=True, type=Path,
                    help="Destination CSV: the label file plus a subject_id column.")
    ap.add_argument("--allow_unmatched", action="store_true",
                    help="Keep label rows with no record-list match. Off by default, "
                         "since an unmatched row cannot be grouped by patient and "
                         "would silently become its own group.")
    args = ap.parse_args()

    for p in (args.filelist, args.record_list):
        if not p.exists():
            ap.error(f"missing input: {p}")

    labels = read_filelist(args.filelist)
    pairs = study_to_subject(args.record_list)
    print(f"Label rows: {len(labels)} ({labels['FileName'].nunique()} distinct study ids)")
    print(f"Record list: {len(pairs)} study/patient pairs, "
          f"{pairs['subject_id'].nunique()} patients")

    merged = labels.merge(pairs, left_on="FileName", right_on="study_id", how="left")
    merged = merged.drop(columns=["study_id"])

    unmatched = merged["subject_id"].isna()
    if unmatched.any():
        examples = merged.loc[unmatched, "FileName"].head(5).tolist()
        msg = (f"{int(unmatched.sum())} label row(s) have no record-list entry "
               f"(e.g. {examples}).")
        if not args.allow_unmatched:
            raise SystemExit(
                msg + " Pass --allow_unmatched to keep them, but note that folds "
                "will then treat each as a separate patient."
            )
        print(f"[warn] {msg} Kept (--allow_unmatched).")
    else:
        merged["subject_id"] = merged["subject_id"].astype("int64")

    n_patients = merged["subject_id"].nunique(dropna=True)
    per_patient = merged.groupby("subject_id").size().value_counts().sort_index()
    repeated = int(merged.duplicated("subject_id", keep=False).sum())
    print(f"\nMatched: {int((~unmatched).sum())} of {len(merged)} rows -> "
          f"{n_patients} distinct patients")
    print(f"  studies per patient: {per_patient.to_dict()}")
    print(f"  rows sharing a patient with another row: {repeated} "
          f"({repeated / max(len(merged), 1):.1%})")
    if repeated:
        print("  -> study-level folds would leak these across splits; "
              "build the manifest with --group_col subject_id.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)

    provenance = {
        "stage": "build_mimic_labels",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filelist": str(args.filelist),
        "record_list": str(args.record_list),
        "n_rows": int(len(merged)),
        "n_matched": int((~unmatched).sum()),
        "n_patients": int(n_patients),
        "n_rows_sharing_a_patient": repeated,
        "studies_per_patient": {int(k): int(v) for k, v in per_patient.items()},
    }
    Path(f"{args.out}.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"\nWrote {args.out} and {args.out}.provenance.json")


if __name__ == "__main__":
    main()
