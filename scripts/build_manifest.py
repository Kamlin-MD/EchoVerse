#!/usr/bin/env python3
"""Build a dataset manifest.

Training and evaluation entry points consume a manifest rather than enumerating a
data directory (see ``echoverse_mae.data.manifest``).

A manifest is a CSV with one row per record: the record key (``stem``), optional
labels, an optional split, and an optional grouping key such as a de-identified
patient identifier. It contains no pixel data and no clinical text.

Typical uses
------------
Self-supervised pretraining set (no labels needed)::

    python scripts/build_manifest.py \
        --npz_dir data/echonet_dynamic_npz \
        --out manifests/echonet_pretrain_all.csv

Train-only pretraining set::

    python scripts/build_manifest.py \
        --npz_dir data/echonet_dynamic_npz \
        --labels data/echonet_dynamic/FileList.csv \
        --keep_splits TRAIN \
        --out manifests/echonet_pretrain_trainonly.csv

Labelled downstream manifest with the official EchoNet splits::

    python scripts/build_manifest.py \
        --npz_dir data/echonet_dynamic_npz \
        --labels data/echonet_dynamic/FileList.csv \
        --out manifests/echonet_labelled.csv

MIMIC manifest carrying a grouping key so folds can be made patient-disjoint::

    python scripts/build_manifest.py \
        --npz_dir <your MIMIC npz dir> \
        --labels <your MIMIC filelist.csv> \
        --group_col subject_id --hash_group_ids \
        --out manifests/mimic_bp_labelled.csv

Group identifiers
-----------------
``--hash_group_ids`` replaces the grouping key with a salted one-way hash, so the
manifest records that two studies share a patient without recording which
patient. Manifests derived from restricted data must not be redistributed; see
DATA_AND_MODEL_AVAILABILITY.md.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import canonicalise_columns, sha256_file  # noqa: E402


def hash_group_id(value: object, salt: str) -> str:
    """Salted one-way hash of a grouping key, truncated to 16 hex characters.

    The salt is not written into the manifest; retain it separately if the mapping
    needs to be recreated.
    """
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return f"g{digest[:16]}"


def discover_stems(npz_dir: Path) -> pd.DataFrame:
    """List preprocessed records present on disk."""
    stems = sorted(p.stem for p in npz_dir.glob("*.npz"))
    if not stems:
        raise FileNotFoundError(
            f"No .npz files under {npz_dir}. Preprocess the data first "
            "(scripts/preprocess_to_npz.py)."
        )
    return pd.DataFrame({"stem": stems})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz_dir", type=Path, required=True,
                    help="Directory of preprocessed <stem>.npz records.")
    ap.add_argument("--out", type=Path, required=True, help="Output manifest CSV.")
    ap.add_argument("--labels", type=Path, default=None,
                    help="Optional CSV of labels/splits to join on the record key. "
                         "Accepts FileName/stem, EDV/edv_ml, ESV/esv_ml, Split/split.")
    ap.add_argument("--labels_sep", type=str, default=None,
                    help="Delimiter for --labels (default: sniff). Use ';' for semicolon CSVs.")
    ap.add_argument("--group_col", type=str, default=None,
                    help="Column in --labels holding a grouping key (e.g. subject_id). "
                         "Written as 'group_id'; enables group-disjoint folds.")
    ap.add_argument("--hash_group_ids", action="store_true",
                    help="Replace group ids with salted one-way hashes.")
    ap.add_argument("--group_salt", type=str, default=None,
                    help="Salt for --hash_group_ids. Required when hashing.")
    ap.add_argument("--keep_splits", type=str, nargs="*", default=None,
                    help="Keep only these splits (e.g. TRAIN, or TRAIN VAL).")
    ap.add_argument("--assign_split", type=str, default=None,
                    help="Assign this split name to every row (for manifests with no "
                         "upstream split column).")
    ap.add_argument("--require_labels", action="store_true",
                    help="Drop rows without finite EDV and ESV, and fail if none remain.")
    ap.add_argument("--min_frames", type=int, default=None,
                    help="Exclude records with fewer than this many frames. The datasets "
                         "zero-pad short clips to the 32-frame model input, which feeds "
                         "blank frames to the encoder; excluding them here makes the "
                         "criterion explicit and part of the manifest hash.")
    ap.add_argument("--preserve_order", action="store_true",
                    help="Keep the row order of --labels instead of sorting by stem. "
                         "Row order determines batch composition under a seeded shuffle, "
                         "so preserving it matters when reproducing an existing run.")
    ap.add_argument("--allow_missing_npz", action="store_true",
                    help="Keep label rows whose NPZ is absent. Off by default, since a "
                         "manifest naming unloadable records fails at training time.")
    args = ap.parse_args()

    npz_dir: Path = args.npz_dir
    if not npz_dir.exists():
        raise FileNotFoundError(f"npz_dir not found: {npz_dir}")

    if args.hash_group_ids and not args.group_salt:
        ap.error("--hash_group_ids requires --group_salt")
    if args.hash_group_ids and not args.group_col:
        ap.error("--hash_group_ids requires --group_col")

    df = discover_stems(npz_dir)
    print(f"Found {len(df)} preprocessed records under {npz_dir}")

    if args.labels is not None:
        if not args.labels.exists():
            raise FileNotFoundError(f"labels CSV not found: {args.labels}")
        sep = args.labels_sep if args.labels_sep else None
        labels = pd.read_csv(args.labels, sep=sep, engine="python")
        group_source: Optional[str] = args.group_col
        labels = canonicalise_columns(labels)
        if "stem" not in labels.columns:
            raise ValueError(
                f"{args.labels} has no record-key column (stem/FileName). "
                f"Columns: {list(labels.columns)}"
            )
        labels["stem"] = labels["stem"].astype(str)

        keep = ["stem"] + [c for c in ("edv_ml", "esv_ml", "split", "fold") if c in labels.columns]
        if group_source and group_source in labels.columns:
            keep.append(group_source)
        elif group_source and "group_id" in labels.columns:
            group_source = "group_id"
            keep.append("group_id")
        elif group_source:
            raise ValueError(
                f"--group_col {group_source!r} not found in {args.labels}. "
                f"Columns: {list(labels.columns)}"
            )

        labels = labels[keep].drop_duplicates(subset=["stem"])
        before = len(df)
        how = "left" if args.allow_missing_npz else "inner"
        # merge(how="inner") preserves left-frame order in pandas; with
        # --preserve_order the left frame is the label file, so its order wins.
        if args.preserve_order:
            merged = labels.merge(df, on="stem", how="inner" if how == "inner" else "left")
        else:
            merged = df.merge(labels, on="stem", how=how)
        orphan_labels = set(labels["stem"]) - set(df["stem"])
        if orphan_labels:
            print(
                f"[warn] {len(orphan_labels)} label row(s) have no preprocessed NPZ "
                f"(e.g. {sorted(orphan_labels)[:5]}). "
                + ("Kept (--allow_missing_npz)." if args.allow_missing_npz
                   else "Excluded from the manifest.")
            )
        unlabelled = merged["stem"].isin(set(df["stem"]) - set(labels["stem"])).sum()
        if unlabelled:
            print(f"[warn] {unlabelled} record(s) on disk have no label row.")
        df = merged
        print(f"Joined labels: {before} records -> {len(df)} manifest rows")

        if group_source:
            if args.hash_group_ids:
                df["group_id"] = df[group_source].map(
                    lambda v: hash_group_id(v, args.group_salt)
                )
                print(f"Grouping key from {group_source!r}, salted-hashed to 'group_id'")
            elif group_source != "group_id":
                df["group_id"] = df[group_source]
            if group_source != "group_id" and group_source in df.columns:
                df = df.drop(columns=[group_source])
            print(f"Distinct groups: {df['group_id'].nunique()} across {len(df)} rows")

    if args.assign_split:
        df["split"] = str(args.assign_split).upper()

    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.upper()

    if args.keep_splits:
        if "split" not in df.columns:
            raise ValueError("--keep_splits requires a split column (from --labels or --assign_split).")
        wanted = {s.upper() for s in args.keep_splits}
        before = len(df)
        df = df[df["split"].isin(wanted)]
        print(f"Split filter {sorted(wanted)}: {before} -> {len(df)} rows")

    if args.min_frames is not None:
        before = len(df)
        keep, dropped = [], []
        for stem in df["stem"].astype(str):
            path = npz_dir / f"{stem}.npz"
            if not path.exists():
                keep.append(True)
                continue
            with np.load(path) as z:
                key = "video" if "video" in z else ("frames" if "frames" in z else None)
                n_frames = int(z[key].shape[0]) if key else None
            ok = n_frames is None or n_frames >= int(args.min_frames)
            keep.append(ok)
            if not ok:
                dropped.append((stem, n_frames))
        df = df[keep]
        print(f"Frame filter (>= {args.min_frames}): {before} -> {len(df)} rows")
        if dropped:
            print(f"  excluded {len(dropped)} record(s) with frame counts: "
                  f"{sorted(n for _, n in dropped)}")

    if args.require_labels:
        if not {"edv_ml", "esv_ml"} <= set(df.columns):
            raise ValueError("--require_labels needs EDV/ESV columns from --labels.")
        before = len(df)
        finite = (
            df[["edv_ml", "esv_ml"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        )
        df = df[finite]
        print(f"Label filter: {before} -> {len(df)} rows with finite EDV and ESV")

    if len(df) == 0:
        raise ValueError("Manifest is empty after filtering; nothing written.")

    ordered = [c for c in ("stem", "edv_ml", "esv_ml", "split", "fold", "group_id") if c in df.columns]
    ordered += [c for c in df.columns if c not in ordered]
    df = df[ordered]
    if args.preserve_order:
        print("Row order: preserved from the source (--preserve_order)")
    else:
        df = df.sort_values("stem")
        print("Row order: sorted by stem (pass --preserve_order to keep the source order)")
    df = df.reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\nWrote manifest: {args.out}")
    print(f"  rows   : {len(df)}")
    print(f"  columns: {list(df.columns)}")
    if "split" in df.columns:
        print("  splits :")
        for name, count in df["split"].value_counts().sort_index().items():
            print(f"    {name}: {count}")
    if "group_id" in df.columns:
        print(f"  groups : {df['group_id'].nunique()}")
    print(f"  sha256 : {sha256_file(args.out)}")
    print("\nThis SHA-256 is recorded in the provenance of every run using this manifest.")


if __name__ == "__main__":
    main()
