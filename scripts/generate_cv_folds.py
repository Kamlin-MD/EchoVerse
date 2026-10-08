#!/usr/bin/env python3
"""Add cross-validation folds to a manifest.

Writes one manifest with a ``fold`` column rather than a directory of per-fold
CSVs, so the fold definition is pinned by a single manifest hash. Training and
evaluation then select ``--fold k``.

Grouping
--------
``--group_disjoint``, the default when the manifest has a ``group_id`` column,
uses ``StratifiedGroupKFold`` so no grouping key appears in more than one fold.
Disjointness is asserted on the output and recorded in the sidecar.

Without a ``group_id`` column the folds are row/study-level: repeat studies from
one patient can land in different folds, so out-of-fold performance is not a
patient-independent estimate. The sidecar records ``fold_level: study``. Rebuild
the manifest with ``build_manifest.py --group_col ...`` for patient-level folds.

Usage
-----
    python scripts/generate_cv_folds.py \
        --manifest manifests/mimic_bp_labelled.csv \
        --out manifests/mimic_bp_folds.csv \
        --n_folds 5 --n_bins 10 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import (  # noqa: E402
    check_group_disjoint,
    read_manifest_frame,
    sha256_file,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="Input manifest CSV.")
    ap.add_argument("--out", type=Path, required=True, help="Output manifest CSV with a fold column.")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_bins", type=int, default=10,
                    help="EDV quantile bins used to stratify folds.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group_disjoint", dest="group_disjoint", action="store_true", default=None,
                    help="Force group-disjoint folds (requires a group_id column).")
    ap.add_argument("--no_group_disjoint", dest="group_disjoint", action="store_false",
                    help="Use row-level folds even when group_id is present. Results are "
                         "then study-level, not patient-level.")
    ap.add_argument("--holdout_split", type=str, default=None,
                    help="Exclude rows with this split value from cross-validation and carry "
                         "them through untouched (e.g. TEST). Their fold is left empty.")
    args = ap.parse_args()

    df = read_manifest_frame(args.manifest)
    if "edv_ml" not in df.columns:
        raise ValueError(
            f"{args.manifest.name} has no EDV column; stratified folds need labels. "
            "Rebuild it with build_manifest.py --labels ..."
        )

    has_groups = "group_id" in df.columns
    group_disjoint = has_groups if args.group_disjoint is None else bool(args.group_disjoint)
    if group_disjoint and not has_groups:
        raise ValueError(
            "--group_disjoint requires a 'group_id' column. Rebuild the manifest with "
            "scripts/build_manifest.py --group_col <patient/subject column> "
            "[--hash_group_ids --group_salt ...]."
        )

    holdout = pd.DataFrame(columns=df.columns)
    if args.holdout_split:
        if "split" not in df.columns:
            raise ValueError("--holdout_split requires a 'split' column in the manifest.")
        mask = df["split"].astype(str).str.upper() == args.holdout_split.upper()
        holdout = df[mask].copy()
        df = df[~mask].copy().reset_index(drop=True)
        print(f"Held out {len(holdout)} row(s) with split={args.holdout_split.upper()} "
              "from cross-validation")

    n = len(df)
    print(f"Cross-validating {n} rows from {args.manifest.name}")
    if has_groups:
        print(f"  group_id column present: {df['group_id'].nunique()} distinct groups")

    # Stratify on binned EDV for comparable volume distributions across folds.
    edv = pd.to_numeric(df["edv_ml"], errors="coerce")
    if edv.isna().any():
        raise ValueError(f"{int(edv.isna().sum())} row(s) have non-numeric EDV; cannot stratify.")
    strata = pd.qcut(edv, q=args.n_bins, labels=False, duplicates="drop")
    print(f"  EDV stratification: {int(strata.nunique())} bins")

    df["fold"] = -1
    if group_disjoint:
        from sklearn.model_selection import StratifiedGroupKFold

        # StratifiedGroupKFold has no shuffle parameter, so the seed feeds a
        # pre-shuffle to decouple the assignment from input order.
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(n)
        df_shuffled = df.iloc[order].reset_index(drop=True)
        strata_shuffled = strata.iloc[order].reset_index(drop=True)

        splitter = StratifiedGroupKFold(n_splits=args.n_folds)
        for fold_idx, (_, val_idx) in enumerate(
            splitter.split(df_shuffled, strata_shuffled, groups=df_shuffled["group_id"])
        ):
            df_shuffled.loc[df_shuffled.index[val_idx], "fold"] = fold_idx
        df = df_shuffled
        fold_level = "group (patient-disjoint)"
    else:
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        for fold_idx, (_, val_idx) in enumerate(splitter.split(df, strata)):
            df.loc[df.index[val_idx], "fold"] = fold_idx
        fold_level = "row/study"

    if (df["fold"] < 0).any():
        raise RuntimeError(f"{int((df['fold'] < 0).sum())} row(s) were not assigned a fold.")

    overlaps = None
    if has_groups:
        overlaps = check_group_disjoint(df)
        worst = max(overlaps.values())
        if group_disjoint and worst > 0:
            raise RuntimeError(
                f"Group-disjoint folds requested but fold/group overlap detected: {overlaps}"
            )
        if not group_disjoint and worst > 0:
            print(
                f"\n[!] Row-level folds share groups across folds: {overlaps}\n"
                "    Out-of-fold performance from these folds is a study-level estimate: "
                "repeat studies from one patient appear in both a fold's train and "
                "validation partitions."
            )

    out = pd.concat([df, holdout], ignore_index=True) if len(holdout) else df
    out = out.sort_values("stem").reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\nWrote {args.out}  ({len(out)} rows)")
    print(f"  fold level: {fold_level}")
    print("  fold sizes:")
    for k in range(args.n_folds):
        sel = df[df["fold"] == k]
        line = f"    fold {k}: {len(sel)} rows"
        if has_groups:
            line += f", {sel['group_id'].nunique()} groups"
        line += f", EDV {sel['edv_ml'].mean():.1f} +/- {sel['edv_ml'].std():.1f} mL"
        print(line)

    sidecar = args.out.with_suffix(".folds.json")
    sidecar.write_text(json.dumps({
        "source_manifest": args.manifest.name,
        "source_manifest_sha256": sha256_file(args.manifest),
        "output_manifest_sha256": sha256_file(args.out),
        "n_folds": int(args.n_folds),
        "n_bins": int(args.n_bins),
        "seed": int(args.seed),
        "fold_level": "group" if group_disjoint else "study",
        "fold_level_description": fold_level,
        "group_column_present": bool(has_groups),
        "group_overlap_per_fold": overlaps,
        "holdout_split": args.holdout_split,
        "n_holdout_rows": int(len(holdout)),
        "reporting_note": (
            "Patient-independent claims require fold_level == 'group' and every "
            "group_overlap_per_fold value equal to 0."
        ),
    }, indent=2, default=str))
    print(f"  sidecar: {sidecar}")
    print(f"  sha256 : {sha256_file(args.out)}")


if __name__ == "__main__":
    main()
