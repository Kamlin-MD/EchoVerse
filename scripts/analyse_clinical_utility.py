#!/usr/bin/env python3
"""Additive EF offset diagnostic for the read-out ablation.

For each arm, the mean EF error (prediction minus reference) is fitted on the
validation cohort and subtracted, unchanged, from that arm's predictions on
every other cohort. The script reports EF MAE and EF bias before and after the
offset, per arm and cohort.

The offset separates systematic bias from the remaining error: the reduction
in EF MAE it produces is the part of the error a single constant explains. It
is a diagnostic only and is not part of the principal model, whose reported
predictions carry no offset.

Inputs are the evaluator outputs of the read-out ablation,
``<eval_root>/<arm>/<cohort>_<window>/predictions.csv``.

Usage
-----
    python scripts/analyse_clinical_utility.py \\
        --eval_root outputs/eval_readout_ablation \\
        --out outputs/paper/readout_clinical
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from echoverse_mae.models.readout_ablation import ARM_ORDER  # noqa: E402


def load_ef(eval_root: Path, arm: str, cohort: str, window: str) -> Optional[pd.DataFrame]:
    """Labelled studies with finite predicted and reference EF, in percentage points."""
    path = eval_root / arm / f"{cohort}_{window}" / "predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["has_gt"].astype(bool)]
    df = df[np.isfinite(df["ef_pred"]) & np.isfinite(df["ef_true"])]
    if df.empty:
        return None
    return pd.DataFrame({
        "stem": df["stem"].astype(str).to_numpy(),
        "ef_pred": 100.0 * df["ef_pred"].to_numpy(float),
        "ef_true": 100.0 * df["ef_true"].to_numpy(float),
    })


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--eval_root", type=Path,
                    default=REPO_ROOT / "outputs/eval_readout_ablation")
    ap.add_argument("--window", default="middle",
                    help="Window suffix of the evaluation directories to read.")
    ap.add_argument("--cohorts", nargs="*",
                    default=["echonet_test", "mimic_a4c", "mimic_bp"])
    ap.add_argument("--val_cohort", default="echonet_val",
                    help="Cohort the offset is fitted on. It is not scored itself.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/paper/readout_clinical")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # The offset is fitted on the validation cohort only.
    offsets: Dict[str, float] = {}
    for arm in ARM_ORDER:
        val = load_ef(args.eval_root, arm, args.val_cohort, args.window)
        if val is not None:
            offsets[arm] = float((val.ef_pred - val.ef_true).mean())
    if not offsets:
        raise SystemExit(f"no predictions found for {args.val_cohort} under {args.eval_root}")

    rows: List[Dict] = []
    for cohort in args.cohorts:
        for arm, offset in offsets.items():
            df = load_ef(args.eval_root, arm, cohort, args.window)
            if df is None:
                continue
            err = df.ef_pred - df.ef_true
            err_adj = err - offset
            rows.append({
                "arm": arm, "cohort": cohort, "n": int(len(df)),
                "ef_offset_pp": offset,
                "ef_mae_pp": float(err.abs().mean()),
                "ef_bias_pp": float(err.mean()),
                "ef_mae_offset_pp": float(err_adj.abs().mean()),
                "ef_bias_offset_pp": float(err_adj.mean()),
            })
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "ef_offset.csv", index=False)

    lines = ["# Additive EF offset (diagnostic)\n",
             f"Offset per arm: mean EF error on `{args.val_cohort}`, subtracted "
             "unchanged on every other cohort. Not part of the principal model.\n"]
    for cohort in args.cohorts:
        sub = table[table.cohort == cohort] if not table.empty else table
        if sub.empty:
            continue
        lines.append(f"\n## {cohort}\n")
        lines.append(sub.drop(columns="cohort").to_markdown(index=False, floatfmt=".2f"))
    report = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(report)
    (args.out / "summary.json").write_text(json.dumps({
        "val_cohort": args.val_cohort,
        "window": args.window,
        "ef_offsets_pp": offsets,
        "rows": table.to_dict("records"),
    }, indent=2, default=str))
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
