"""Pool per-fold window-policy predictions into one out-of-fold summary.

Each nested fold is scored by a model that never trained on it, so the five
held-out folds concatenate into a single out-of-fold cohort -- the same pooling
`docs/phase3_adaptation.md` uses for the reported Phase-3 numbers. Pooling the
*predictions* and bootstrapping once is not the same as averaging five per-fold
summaries: the patient-clustered interval has to see the whole cohort.

    python scripts/pool_window_policies.py \
        --inputs outputs/paper/window_policies_external/bp_llrd/fold*/ \
        --out_dir outputs/paper/window_policies_external/bp_llrd/pooled
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echoverse_mae.inference.window_policy import paired_summary, risk_coverage  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True,
                    help="fold directories, each holding policy_predictions.csv")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--baseline", default="entropy_top3")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    frames, sources = [], []
    for folder in args.inputs:
        path = folder / "policy_predictions.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        provenance = folder / "run_provenance.json"
        if provenance.exists():
            record = json.loads(provenance.read_text())
            if not record.get("complete", False):
                raise SystemExit(f"{folder} is not a completed run; refusing to pool it")
            sources.append({"path": str(folder), "n_completed": record.get("n_completed"),
                            "split": record.get("dataset", {}).get("split"),
                            "manifest": record.get("dataset", {}).get("manifest_path"),
                            "checkpoint_sha256": record.get("checkpoint", {})
                                                       .get("model", {}).get("checkpoint_sha256")})
        frames.append(pd.read_csv(path))

    pooled = pd.concat(frames, ignore_index=True)
    if pooled.duplicated(["stem", "policy"]).any():
        raise SystemExit("a study appears in two folds; the outer splits are not disjoint")

    summary = paired_summary(pooled, args.bootstrap, args.seed, baseline=args.baseline)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(args.out_dir / "policy_predictions.csv", index=False)
    summary.to_csv(args.out_dir / "policy_summary.csv", index=False)
    risk_coverage(pooled).to_csv(args.out_dir / "risk_coverage.csv", index=False)

    n_studies = pooled.stem.nunique()
    (args.out_dir / "analysis_provenance.json").write_text(json.dumps({
        "schema_version": "1.0", "stage": "pool_window_policies",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "code": {"python": platform.python_version(), "platform": platform.platform()},
        "effective_config": {"baseline": args.baseline, "bootstrap_resamples": args.bootstrap},
        "n_studies": int(n_studies), "n_groups": int(pooled.group_id.nunique()),
        "n_folds": len(frames), "sources": sources,
        "pooling": "held-out fold predictions concatenated; one patient-clustered "
                   "bootstrap over the whole cohort, not an average of per-fold summaries",
        "checkpoints": "one per fold; a pooled row is not attributable to a single checkpoint",
    }, indent=2) + "\n")

    print(f"pooled {len(frames)} folds -> {n_studies} studies / "
          f"{pooled.group_id.nunique()} groups -> {args.out_dir}")
    ef = summary[summary.metric == "abs_ef_error_pp"].set_index("policy")
    for policy in ef.index:
        row = ef.loc[policy]
        print(f"  {policy:<14} EF MAE {row['mean']:.3f}  "
              f"delta {row['delta_vs_top3']:+.3f} [{row['delta_ci_low']:+.3f}, {row['delta_ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
