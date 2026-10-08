"""Analyse the Phase-1 alpha training sweep (scripts/run_alpha_training_sweep.sh).

The sweep tests whether training at a sharper soft extremum removes the
in-distribution EF bias, or whether the head compresses its curve to compensate.

Each arm is read in two ways, both from its cached windows (no inference):

- **deployed**: entropy_top3 at the arm's own trained alpha, i.e. the output
  that model reports. EDV/ESV/EF MAE and bias, stroke-volume (SV) bias, and the
  soft-extremum shortfall against the hard max/min of the same windows.
- **curve**: the hard max/min of the same selected windows. Its SV bias is the
  compression *of the learned curve itself*, independent of the pooling. If a
  sharper trained alpha removes the deployed EF bias because the pooling
  shrinks less, the curve SV bias stays put; if the head compensates by
  compressing its curve, the curve SV bias moves the other way.

Seeds are the replication unit: each alpha is summarised as mean and SD over
seeds, and paired against alpha = 12 of the same seed. VAL is primary (it also
chose each arm's epoch, equally in every arm); TEST is secondary.

    python scripts/analyse_alpha_training_sweep.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_inference_alpha import load_cohort, predict  # noqa: E402

REFERENCE_PHASE1 = REPO / "outputs/finetune/uniform_90/phase1/checkpoints"


def arm_metrics(windows_dir, alpha):
    studies, validation = load_cohort([windows_dir], trained_alpha=alpha)
    rows = []
    for s in studies:
        dep, hard = predict(s, alpha, alpha), predict(s, np.inf, alpha)
        rows.append({"edv_true": s["edv_true"], "esv_true": s["esv_true"],
                     "edv": dep["edv_pred"], "esv": dep["esv_pred"], "ef": dep["ef_pred"],
                     "edv_hard": hard["edv_pred"], "esv_hard": hard["esv_pred"],
                     "shortfall_edv": dep["shortfall_edv_vs_hard"], "excess_esv": dep["excess_esv_vs_hard"],
                     "entropy_ed": dep["selector_entropy_ed"]})
    t = pd.DataFrame(rows)
    ef_true = 100 * (1 - t.esv_true / t.edv_true)
    sv_true = t.edv_true - t.esv_true
    ef_hard = 100 * (1 - t.esv_hard / t.edv_hard)
    return {
        "n": len(t),
        "edv_mae": (t.edv - t.edv_true).abs().mean(), "esv_mae": (t.esv - t.esv_true).abs().mean(),
        "ef_mae": (t.ef - ef_true).abs().mean(), "ef_r": np.corrcoef(t.ef, ef_true)[0, 1],
        "edv_bias": (t.edv - t.edv_true).mean(), "esv_bias": (t.esv - t.esv_true).mean(),
        "ef_bias": (t.ef - ef_true).mean(), "sv_bias": ((t.edv - t.esv) - sv_true).mean(),
        "shortfall_edv_ml": t.shortfall_edv.mean(), "excess_esv_ml": t.excess_esv.mean(),
        "curve_sv_bias": ((t.edv_hard - t.esv_hard) - sv_true).mean(),
        "curve_ef_bias": (ef_hard - ef_true).mean(), "curve_ef_mae": (ef_hard - ef_true).abs().mean(),
        "selector_entropy_ed": t.entropy_ed.mean(),
        "cache_max_abs_edv_ml": float(validation.max_abs_edv_ml.max()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO / "outputs/alpha_training_sweep")
    ap.add_argument("--out", type=Path, default=REPO / "outputs/paper/alpha_training_sweep")
    ap.add_argument("--reference_run", type=Path, default=None,
                    help="Phase-1 run directory of the reference arm (default: the latest "
                         "run under outputs/finetune/uniform_90/phase1/checkpoints)")
    args = ap.parse_args()

    rows, missing = [], []
    for arm_dir in sorted(args.root.glob("a*_s*")):
        m = re.fullmatch(r"a([\d.]+)_s(\d+)", arm_dir.name)
        if not m or arm_dir.name.count(".incomplete"):
            continue
        alpha, seed = float(m.group(1)), int(m.group(2))
        runs = sorted((arm_dir / "phase1/checkpoints").glob("*/run_provenance.json"))
        if not runs:
            missing.append(f"{arm_dir.name}/train")
            continue
        prov = json.loads(runs[-1].read_text())
        if prov["effective_config"]["mil"]["alpha"]["end"] != alpha or prov["seed"] != seed:
            raise ValueError(f"{arm_dir.name}: provenance says alpha "
                             f"{prov['effective_config']['mil']['alpha']['end']}, seed {prov['seed']}")
        base = {"alpha": alpha, "seed": seed, "best_epoch": prov.get("best_epoch"),
                "val_crps_norm": prov.get("best_val_crps_norm"), "torch": prov["environment"]["torch"]}
        for split in ("val", "test"):
            wdir = arm_dir / f"windows_{split}"
            if not (wdir / "policy_summary.csv").exists():
                missing.append(f"{arm_dir.name}/{split}")
                continue
            rows.append({**base, "split": split, **arm_metrics(wdir, alpha)})
    if not rows:
        raise SystemExit(f"no finished arms under {args.root}")
    per_arm = pd.DataFrame(rows).sort_values(["split", "alpha", "seed"])

    # Seed-matched change against alpha = 12.
    ref = per_arm[per_arm.alpha == 12.0].set_index(["split", "seed"])
    metrics = ["edv_mae", "esv_mae", "ef_mae", "ef_bias", "sv_bias", "curve_sv_bias", "curve_ef_bias",
               "shortfall_edv_ml", "val_crps_norm"]
    for col in metrics:
        per_arm[f"{col}_vs12"] = [row[col] - ref.loc[(row["split"], row["seed"]), col]
                                  if (row["split"], row["seed"]) in ref.index else np.nan
                                  for _, row in per_arm.iterrows()]
    agg = (per_arm.groupby(["split", "alpha"])
           .agg(n_seeds=("seed", "nunique"),
                **{f"{c}_mean": (c, "mean") for c in metrics + ["ef_r", "excess_esv_ml", "selector_entropy_ed"]},
                **{f"{c}_sd": (c, "std") for c in metrics},
                **{f"{c}_vs12_mean": (f"{c}_vs12", "mean") for c in metrics},
                **{f"{c}_vs12_sd": (f"{c}_vs12", "std") for c in metrics})
           .reset_index())

    args.out.mkdir(parents=True, exist_ok=True)
    per_arm.to_csv(args.out / "per_arm.csv", index=False)
    agg.to_csv(args.out / "by_alpha.csv", index=False)
    reference_run = args.reference_run or sorted(p for p in REFERENCE_PHASE1.iterdir() if p.is_dir())[-1]
    ref_prov = json.loads((reference_run / "run_provenance.json").read_text())
    check = {"reference_run": reference_run.name, "reference_val_crps_norm": ref_prov["best_val_crps_norm"],
             "reference_best_epoch": ref_prov["best_epoch"], "reference_torch": ref_prov["environment"]["torch"]}
    r = per_arm[(per_arm.alpha == 12.0) & (per_arm.seed == 42) & (per_arm.split == "val")]
    if len(r):
        check.update(rebuilt_val_crps_norm=float(r.val_crps_norm.iloc[0]),
                     rebuilt_best_epoch=int(r.best_epoch.iloc[0]), rebuilt_torch=r.torch.iloc[0])
    (args.out / "summary.json").write_text(json.dumps(
        {"missing_stages": missing, "torch_builds": sorted(per_arm.torch.unique()),
         "reproduction_alpha12_seed42": check}, indent=2))
    show = ["split", "alpha", "n_seeds", "val_crps_norm_mean", "edv_mae_mean", "esv_mae_mean", "ef_mae_mean",
            "ef_bias_mean", "ef_bias_sd", "sv_bias_mean", "curve_sv_bias_mean", "shortfall_edv_ml_mean",
            "ef_mae_vs12_mean", "ef_mae_vs12_sd"]
    print(agg[show].round(3).to_string(index=False))
    print("\nmissing stages:", missing or "none")
    print("reproduction:", json.dumps(check))
    if len(per_arm.torch.unique()) > 1:
        print("WARNING: arms span several torch builds:", per_arm.torch.unique())


if __name__ == "__main__":
    main()
