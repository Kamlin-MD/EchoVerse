#!/usr/bin/env python3
"""Collect the two arms' held-out and OOD metrics into one table.

Reads the ``metrics.json`` written under each evaluation directory by
``scripts/eval_curve_mil.py`` and prints one row per (arm, cohort, window),
plus the arm-versus-arm difference on each cohort.

Deliberately prints both window protocols side by side. `entropy` is the
reported one and `middle` the compute-matched baseline; showing only whichever
looks better after the fact is the freedom a held-out evaluation exists to
remove.

    python scripts/summarise_eval_pair.py --root outputs/eval_prediction_test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Lower is better for all of these; they are the quantities the manuscript
# reports. Anything absent from a metrics.json is simply left blank rather than
# defaulted, so a partial run is visibly partial.
METRICS = ["crps_norm", "crps_edv_ml", "crps_esv_ml", "edv_mae_ml", "esv_mae_ml",
           "ef_mae"]


def _find(blob: Dict, name: str) -> Optional[float]:
    """Pull *name* from a metrics.json, tolerating a val/ or test/ prefix."""
    for key in (name, f"test/{name}", f"val/{name}", name.replace("_ml", "")):
        if key in blob and isinstance(blob[key], (int, float)):
            return float(blob[key])
    return None


def collect(root: Path) -> pd.DataFrame:
    rows: List[Dict] = []
    for path in sorted(root.glob("*/*/metrics.json")):
        arm = path.parent.parent.name
        cohort_window = path.parent.name
        cohort, _, window = cohort_window.rpartition("_")
        blob = json.loads(path.read_text())
        row = {"arm": arm, "cohort": cohort, "window": window}
        row.update({m: _find(blob, m) for m in METRICS})
        prov = blob.get("provenance", {})
        iso = prov.get("split_isolation", {})
        row["split_checked"] = iso.get("split_isolation_checked")
        row["n"] = blob.get("n_evaluated_rows") or prov.get("n_evaluated_rows")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--metric", default="crps_norm",
                    help="Metric used for the arm-versus-arm difference.")
    args = ap.parse_args()

    df = collect(args.root)
    if df.empty:
        raise SystemExit(f"no metrics.json found under {args.root}")

    cols = ["arm", "cohort", "window", "n"] + METRICS
    print("\n=== all evaluations (lower is better throughout) ===")
    print(df[[c for c in cols if c in df]].to_string(index=False))

    unchecked = df[df["split_checked"] != True]  # noqa: E712
    if not unchecked.empty:
        print("\n!! split isolation was NOT verified for:")
        print(unchecked[["arm", "cohort", "window"]].to_string(index=False))

    m = args.metric
    if m not in df or df[m].isna().all():
        return
    print(f"\n=== arm difference on {m} (negative favours uniform_90) ===")
    wide = df.pivot_table(index=["cohort", "window"], columns="arm", values=m)
    if {"uniform_90", "flow_75"} <= set(wide.columns):
        wide["diff"] = wide["uniform_90"] - wide["flow_75"]
        wide["pct"] = 100 * wide["diff"] / wide["flow_75"]
    print(wide.round(4).to_string())

    print("\nPer-study predictions are in predictions.csv beside each metrics.json,")
    print("so a paired interval on the difference can be computed from them —")
    print("these point estimates are not one.")


if __name__ == "__main__":
    main()
