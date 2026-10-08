#!/usr/bin/env python3
"""Split a cross-validation manifest into nested per-outer-fold manifests.

Why this exists
---------------
``generate_cv_folds.py`` writes one manifest with a ``fold`` column, and
``load_manifest(..., fold=k)`` derives TRAIN = every other fold, VAL = fold k.
That is a correct *cross-validation* split, but it makes the scored fold the
selection set: the training loop picks its epoch by minimum validation score on
fold k, and the out-of-fold evaluation then scores fold k. The scored patients
contribute no gradients, yet their labels choose the checkpoint, so the result
is not a clean held-out estimate.

This script removes that coupling by carving a third partition. For each outer
fold k it writes one manifest whose ``split`` column reads:

    TEST   fold k                        scored once, never seen again
    VAL    a slice of the other folds    selects the epoch
    TRAIN  the rest of the other folds   receives gradients

Nothing downstream needs a new code path: with ``data.fold: null`` the training
script and the evaluator already read a ``split`` column, so the nested
manifests drop in where the fold manifest went.

The inner TRAIN/VAL division is patient-disjoint and EDV-stratified, cut by the
same ``StratifiedGroupKFold`` used for the outer folds. Taking the first of
``round(1/val_frac)`` partitions as VAL makes the fraction exact-ish and the
assignment deterministic in ``--seed``.

What is checked, not assumed
----------------------------
Every emitted manifest is verified before it is written: the three splits
partition the outer cohort exactly, and no ``group_id`` appears in more than one
of them. Both facts go into the per-fold sidecar, because the whole claim this
manifest supports is that the TEST patients were untouched by training *and* by
selection. ``assert_untouched_by_selection`` re-derives the same property at
scoring time from the manifest itself.

The ``fold`` column is deliberately *not* carried into the output. A nested
manifest carrying both ``fold`` and ``split`` could be read either way, and
``--fold k`` would silently reinstate the defect this script exists to remove.
The outer fold travels in ``outer_fold`` (not a recognised alias) and in the
sidecar.

Same partitions, different labels
---------------------------------
``--partitions_from DIR`` cuts nothing. It copies ``stem``, ``group_id``,
``split`` and ``outer_fold`` from ``DIR/outer{k}.csv`` and takes only the
labels from ``--manifest``. It exists for the A4C-vs-BP target experiment
(``docs/phase3_adaptation.md``), where the two adapted arms must share
every TRAIN, VAL and TEST patient so that the label definition is the only
thing that differs. Re-cutting the inner split on A4C labels would not do: the
split is EDV-stratified, so different labels would give different partitions.
Every template study must have a label in ``--manifest`` under the same
patient key, or nothing is written.

Usage
-----
    python scripts/generate_nested_cv_manifests.py \
        --manifest manifests/mimic_bp_folds.csv \
        --out_dir manifests/mimic_bp_nested \
        --val_frac 0.2 --n_bins 10 --seed 42

    python scripts/generate_nested_cv_manifests.py \
        --manifest manifests/mimic_a4c_folds.csv \
        --out_dir manifests/mimic_a4c_nested \
        --partitions_from manifests/mimic_bp_nested
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import (  # noqa: E402
    read_manifest_frame,
    sha256_file,
)


def inner_split(
    remainder: pd.DataFrame,
    val_frac: float,
    n_bins: int,
    seed: int,
) -> pd.DataFrame:
    """Label ``remainder`` rows TRAIN/VAL, patient-disjoint and EDV-stratified.

    Returns a copy with a ``split`` column. ``val_frac`` is approximate: the
    partition is cut by group, so the realised fraction follows the patients'
    study counts rather than the requested number exactly.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_splits = int(round(1.0 / val_frac))
    if n_splits < 2:
        raise ValueError(f"--val_frac {val_frac} is too large; it must be below 0.5.")

    edv = pd.to_numeric(remainder["edv_ml"], errors="coerce")
    if edv.isna().any():
        raise ValueError(f"{int(edv.isna().sum())} row(s) have non-numeric EDV; cannot stratify.")
    strata = pd.qcut(edv, q=n_bins, labels=False, duplicates="drop")

    # StratifiedGroupKFold has no shuffle parameter, so — as in
    # generate_cv_folds.py — the seed feeds a pre-shuffle instead, which is what
    # decouples the assignment from input order.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(remainder))
    shuffled = remainder.iloc[order].reset_index(drop=True)
    strata = strata.iloc[order].reset_index(drop=True)

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    _, val_idx = next(iter(splitter.split(shuffled, strata, groups=shuffled["group_id"])))

    shuffled["split"] = "TRAIN"
    shuffled.loc[shuffled.index[val_idx], "split"] = "VAL"
    return shuffled


def partition_report(frame: pd.DataFrame) -> Dict[str, object]:
    """Per-split sizes, patient counts and EDV summary, plus pairwise overlaps."""
    report: Dict[str, object] = {}
    for name in ("TRAIN", "VAL", "TEST"):
        sel = frame[frame["split"] == name]
        report[name.lower()] = {
            "n_studies": int(len(sel)),
            "n_patients": int(sel["group_id"].nunique()),
            "edv_mean_ml": round(float(sel["edv_ml"].mean()), 2),
            "edv_sd_ml": round(float(sel["edv_ml"].std()), 2),
        }
    groups = {n: set(frame.loc[frame["split"] == n, "group_id"]) for n in ("TRAIN", "VAL", "TEST")}
    report["patient_overlap"] = {
        "train_val": len(groups["TRAIN"] & groups["VAL"]),
        "train_test": len(groups["TRAIN"] & groups["TEST"]),
        "val_test": len(groups["VAL"] & groups["TEST"]),
    }
    return report


def relabel_partitions(labels: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    """``template``'s partitions with ``labels``' volumes, checked study by study."""
    keep = ["stem", "group_id", "split", "outer_fold"]
    missing = [c for c in keep if c not in template.columns]
    if missing:
        raise ValueError(f"template manifest lacks {missing}; it must be a nested manifest.")
    lab = labels.drop_duplicates("stem").set_index("stem")
    if len(lab) != len(labels):
        raise ValueError("label manifest has duplicate stems.")
    absent = template.loc[~template["stem"].isin(lab.index), "stem"]
    if len(absent):
        raise ValueError(f"{len(absent)} template studies have no label, e.g. {absent.iloc[0]}.")
    lab = lab.loc[template["stem"]]
    if not (lab["group_id"].astype(str).to_numpy() == template["group_id"].astype(str).to_numpy()).all():
        raise ValueError("patient keys disagree between the label manifest and the template.")
    out = template[keep].copy()
    out.insert(1, "edv_ml", lab["edv_ml"].to_numpy(float))
    out.insert(2, "esv_ml", lab["esv_ml"].to_numpy(float))
    if out[["edv_ml", "esv_ml"]].isna().any().any():
        raise ValueError("label manifest has missing volumes for template studies.")
    return out


def main_relabel(args: argparse.Namespace) -> None:
    labels = read_manifest_frame(args.manifest)
    templates = sorted(args.partitions_from.glob("outer*.csv"))
    if not templates:
        raise FileNotFoundError(f"no outer*.csv in {args.partitions_from}")
    print(f"Relabelling {len(templates)} nested manifests from {args.partitions_from} "
          f"with labels from {args.manifest.name}; partitions are copied, not cut")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for tpath in templates:
        template = read_manifest_frame(tpath)
        k = int(template["outer_fold"].iloc[0])
        out = relabel_partitions(labels, template)
        report = partition_report(out)
        if max(report["patient_overlap"].values()) > 0:
            raise RuntimeError(f"outer fold {k}: template is not patient-disjoint; refusing to write.")
        path = args.out_dir / tpath.name
        out.to_csv(path, index=False)
        # Re-read and compare: what was written must carry the template's
        # partitions exactly, since that identity is the experiment's control.
        back = read_manifest_frame(path)
        for col in ("stem", "group_id", "split", "outer_fold"):
            if not (back[col].astype(str).to_numpy() == template[col].astype(str).to_numpy()).all():
                raise RuntimeError(f"outer fold {k}: column {col} differs from the template after writing.")
        tside = json.loads(tpath.with_suffix(".nested.json").read_text())
        side = {key: tside[key] for key in ("outer_fold", "n_outer_folds", "val_frac_requested",
                                             "val_frac_realised_studies", "n_bins", "seed")}
        path.with_suffix(".nested.json").write_text(json.dumps({
            "source_manifest": args.manifest.name,
            "source_manifest_sha256": sha256_file(args.manifest),
            "output_manifest_sha256": sha256_file(path),
            **side,
            "partitions_from": str(tpath),
            "partitions_from_sha256": sha256_file(tpath),
            "partitions_identical_to_template": True,
            "split_level": "group",
            "split_level_description": "group (patient-disjoint across TRAIN, VAL and TEST)",
            "partitions": report,
            "reporting_note": (
                "Partitions copied from the template; only edv_ml/esv_ml come from "
                "source_manifest. TEST is disjoint from TRAIN and VAL at patient level."
            ),
        }, indent=2, default=str))
        tr, va, te = report["train"], report["val"], report["test"]
        print(f"  outer {k}: TRAIN {tr['n_studies']} / VAL {va['n_studies']} / TEST {te['n_studies']}"
              f" | EDV {tr['edv_mean_ml']:.1f}/{va['edv_mean_ml']:.1f}/{te['edv_mean_ml']:.1f} mL")
        index.append({"outer_fold": k, "manifest": str(path), "sha256": sha256_file(path),
                      "partitions_from_sha256": sha256_file(tpath), "partitions": report})
    (args.out_dir / "index.json").write_text(json.dumps({
        "source_manifest": args.manifest.name,
        "source_manifest_sha256": sha256_file(args.manifest),
        "partitions_from": str(args.partitions_from),
        "folds": index,
    }, indent=2, default=str))
    print(f"\nWrote {len(index)} relabelled manifests to {args.out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True,
                    help="Manifest with a 'fold' column, from generate_cv_folds.py.")
    ap.add_argument("--out_dir", type=Path, required=True,
                    help="Directory for outer{k}.csv and their sidecars.")
    ap.add_argument("--val_frac", type=float, default=0.2,
                    help="Approximate share of the non-test patients used for checkpoint "
                         "selection. Cut group-wise, so the realised share varies slightly.")
    ap.add_argument("--n_bins", type=int, default=10, help="EDV quantile bins used to stratify.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--partitions_from", type=Path, default=None,
                    help="Existing nested-manifest directory whose partitions are copied "
                         "unchanged; --manifest then supplies only the labels.")
    args = ap.parse_args()
    if args.partitions_from is not None:
        main_relabel(args)
        return

    df = read_manifest_frame(args.manifest)
    for col in ("fold", "group_id", "edv_ml"):
        if col not in df.columns:
            raise ValueError(
                f"{args.manifest.name} has no '{col}' column. Nested manifests need "
                "patient-disjoint outer folds with labels; build the input with "
                "scripts/generate_cv_folds.py on a manifest that has group_id."
            )

    folds = sorted(int(x) for x in pd.unique(pd.to_numeric(df["fold"], errors="coerce").dropna()))
    print(f"Nesting {len(df)} rows / {df['group_id'].nunique()} patients "
          f"from {args.manifest.name} over {len(folds)} outer folds")
    print(f"  inner validation: ~{args.val_frac:.0%} of the non-test patients, "
          f"EDV-stratified, patient-disjoint, seed {args.seed}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = []

    for k in folds:
        fold_col = pd.to_numeric(df["fold"], errors="coerce")
        test = df[fold_col == k].copy()
        remainder = df[fold_col != k].copy().reset_index(drop=True)

        inner = inner_split(remainder, args.val_frac, args.n_bins, args.seed + k)
        test["split"] = "TEST"
        out = pd.concat([inner, test], ignore_index=True)
        out["outer_fold"] = k

        # The fold column would let --fold k re-derive the leaky split from this
        # file, so it does not survive into the output. See the module docstring.
        out = out.drop(columns=["fold"]).sort_values("stem").reset_index(drop=True)

        report = partition_report(out)
        if len(out) != len(df):
            raise RuntimeError(
                f"outer fold {k}: the three splits hold {len(out)} rows, not {len(df)}."
            )
        worst = max(report["patient_overlap"].values())
        if worst > 0:
            raise RuntimeError(
                f"outer fold {k}: patients appear in more than one split "
                f"({report['patient_overlap']}). Refusing to write."
            )

        path = args.out_dir / f"outer{k}.csv"
        out.to_csv(path, index=False)

        sidecar = path.with_suffix(".nested.json")
        sidecar.write_text(json.dumps({
            "source_manifest": args.manifest.name,
            "source_manifest_sha256": sha256_file(args.manifest),
            "output_manifest_sha256": sha256_file(path),
            "outer_fold": int(k),
            "n_outer_folds": len(folds),
            "val_frac_requested": float(args.val_frac),
            "val_frac_realised_studies": round(report["val"]["n_studies"] / len(out), 4),
            "n_bins": int(args.n_bins),
            "seed": int(args.seed + k),
            "split_level": "group",
            "split_level_description": "group (patient-disjoint across TRAIN, VAL and TEST)",
            "partitions": report,
            "reporting_note": (
                "TEST is scored once and is disjoint from TRAIN and VAL at patient level, "
                "so it informs neither gradients nor checkpoint selection. Claims of a "
                "clean held-out estimate require every patient_overlap value to be 0."
            ),
        }, indent=2, default=str))

        tr, va, te = report["train"], report["val"], report["test"]
        print(f"  outer {k}: TRAIN {tr['n_studies']:>4} studies / {tr['n_patients']:>3} patients"
              f" | VAL {va['n_studies']:>4} / {va['n_patients']:>3}"
              f" | TEST {te['n_studies']:>4} / {te['n_patients']:>3}"
              f" | EDV {tr['edv_mean_ml']:.1f}/{va['edv_mean_ml']:.1f}/{te['edv_mean_ml']:.1f} mL"
              f" | overlap {max(report['patient_overlap'].values())}")
        index.append({
            "outer_fold": int(k),
            "manifest": str(path.relative_to(args.out_dir.parent.parent))
            if args.out_dir.is_absolute() else str(path),
            "sha256": sha256_file(path),
            "partitions": report,
        })

    index_path = args.out_dir / "index.json"
    index_path.write_text(json.dumps({
        "source_manifest": args.manifest.name,
        "source_manifest_sha256": sha256_file(args.manifest),
        "val_frac_requested": float(args.val_frac),
        "seed": int(args.seed),
        "folds": index,
    }, indent=2, default=str))
    print(f"\nWrote {len(index)} nested manifests to {args.out_dir}")
    print(f"  index: {index_path}")


if __name__ == "__main__":
    main()
