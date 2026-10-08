"""Compare beat-constrained EF read-outs on cached window curves.

The window policy study asked which *clip* to report. This asks which *beat*
inside it: the deployed selector takes the global argmax and argmin of the
volume curve, which need not lie in the same cardiac cycle. Every arm here is
scored on the curves already cached by ``eval_window_policies.py``, so this
runs on CPU in seconds and adds no forward passes.

    python scripts/eval_beat_readout.py \
        --windows outputs/paper/window_policies/echonet_test/windows \
        --cache_manifest outputs/paper/window_policies/echonet_test/cache_manifest.csv \
        --window_policy min_sigma \
        --out_dir outputs/paper/beat_readout/echonet_test

Arms are compared against ``selector`` -- what the pipeline reports today --
so a positive delta is a regression against current behaviour.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.inference.beat_readout import ARMS, study_arms  # noqa: E402
from echoverse_mae.inference.window_policy import paired_summary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--cache_manifest", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--window_policy", default="min_sigma",
                    choices=["middle_grid", "entropy_best", "entropy_top3",
                             "min_sigma", "all_windows"],
                    help="oracle_ef is excluded: it reads labels to select.")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--min_prominence_ml", type=float, default=2.0)
    ap.add_argument("--min_prominence_frac", type=float, default=0.10)
    ap.add_argument("--baseline", default="selector")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")

    manifest = pd.read_csv(args.cache_manifest)
    frames, failures = [], []
    for record in manifest.itertuples(index=False):
        path = args.windows / f"{record.stem}.npz"
        if not path.exists():
            failures.append({"stem": record.stem, "error": "missing cached window file"})
            continue
        try:
            with np.load(path) as cached:
                frames.append(study_arms(
                    record.stem, record.group_id, cached["v_q_ml"],
                    cached["edv_q_ml"], cached["esv_q_ml"], cached["starts"],
                    cached["entropy_score"], cached["taus"],
                    record.edv_true_ml, record.esv_true_ml,
                    policy=args.window_policy, arms=arms,
                    min_prominence_ml=args.min_prominence_ml,
                    min_prominence_frac=args.min_prominence_frac))
        except Exception as error:  # recorded, never silently dropped
            failures.append({"stem": record.stem, "error": f"{type(error).__name__}: {error}"})

    if not frames:
        raise SystemExit("no studies scored; check --windows and --cache_manifest")

    predictions = pd.concat(frames, ignore_index=True)
    summary = paired_summary(predictions, args.bootstrap, args.seed, baseline=args.baseline)

    diagnostics = (predictions[predictions.policy.isin(["amplitude", "amp_prom", "centre", "mean"])]
                   .groupby("policy")
                   .agg(mean_limbs=("n_limbs", "mean"),
                        fallback_rate=("fell_back", "mean"),
                        selector_is_limb_rate=("selector_is_limb", "mean"),
                        mean_limb_amplitude_ml=("limb_amplitude_ml", "mean"))
                   .reset_index())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "arm_predictions.csv", index=False)
    summary.to_csv(args.out_dir / "arm_summary.csv", index=False)
    diagnostics.to_csv(args.out_dir / "limb_diagnostics.csv", index=False)
    pd.DataFrame(failures, columns=["stem", "error"]).to_csv(
        args.out_dir / "failures.csv", index=False)

    n_studies = predictions.stem.nunique()
    (args.out_dir / "analysis_provenance.json").write_text(json.dumps({
        "schema_version": "1.0",
        "stage": "eval_beat_readout",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "code": {"python": platform.python_version(), "platform": platform.platform()},
        "effective_config": {
            "windows": str(args.windows), "cache_manifest": str(args.cache_manifest),
            "window_policy": args.window_policy, "arms": list(arms),
            "baseline": args.baseline, "bootstrap_resamples": args.bootstrap,
            "min_prominence_ml": args.min_prominence_ml,
            "min_prominence_frac": args.min_prominence_frac,
        },
        "n_studies": int(n_studies),
        "n_requested": int(len(manifest)),
        "n_failed": len(failures),
        "complete": len(failures) == 0 and n_studies == len(manifest),
        "ranking": "amplitude; amp_prom = amplitude * min(ed_prom, es_prom); "
                   "centre = |limb midpoint - window centre|; mean = average over all limbs",
        "fallback": "curves yielding no descending limb fall back to the selector "
                    "read-out and are counted in limb_diagnostics.fallback_rate",
        "window_policy_fixed": "the policy is resolved once from selector EF/sigma so "
                               "every arm sees identical windows",
        "labels": "no arm reads labels; oracle_ef is not an available window policy here",
        "intervals": "uncalibrated Gaussian EF intervals on the independent delta method, "
                     "unchanged from the window policy study",
        "bootstrap": "paired cluster resampling of group IDs; study-weighted mean",
    }, indent=2) + "\n")

    print(f"{n_studies} studies, {len(failures)} failures -> {args.out_dir}")
    ef = summary[summary.metric == "abs_ef_error_pp"].set_index("policy")
    for arm in arms:
        if arm in ef.index:
            row = ef.loc[arm]
            print(f"  {arm:<10} EF MAE {row['mean']:.3f}  "
                  f"delta {row['delta_vs_top3']:+.3f} [{row['delta_ci_low']:+.3f}, {row['delta_ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
