#!/usr/bin/env python3
"""Patient-clustered paired differences for the pretraining ablation, external cohorts.

``summarise_pretraining_ablation.py`` bootstraps over studies. That is right on
EchoNet (one study per patient) but too narrow on MIMIC, where a patient
contributes up to six studies. This recomputes the external paired differences
(control arm minus the uniform_90 reference) with whole patients resampled, as
every other MIMIC interval in the manuscript is. It uses 10,000 resamples, seed
42, with the resampling of ``echoverse_mae.metrics.stats.bootstrap_ci`` via
``audit_reference_convention.cluster_resamples``.
EF is in percentage points.

``--reference`` selects the uniform_90 run, as in the summariser. ``published``
(``outputs/eval_prediction_test/uniform_90``) is what the manuscript reports.
``rerun`` (``outputs/eval_pretraining_ablation/uniform_90``) reproduces the
table originally built against the re-trained reference.

    python scripts/pretraining_ablation_clustered.py --reference published \\
        --out outputs/paper/pretraining_ablation_published/patient_clustered.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from audit_reference_convention import cluster_resamples  # noqa: E402
from summarise_pretraining_ablation import per_study_scores  # noqa: E402

ABLATION = REPO / "outputs/eval_pretraining_ablation"
REFERENCE_ROOT = {"published": REPO / "outputs/eval_prediction_test/uniform_90",
                  "rerun": ABLATION / "uniform_90"}
CONTROLS = ("random_init", "videomae_base_k400_full", "videomae_base_ssv2_full")
COHORTS = {"mimic_a4c": REPO / "manifests/mimic_a4c_folds.csv",
           "mimic_bp": REPO / "manifests/mimic_bp_folds.csv"}
WINDOWS = ("entropy", "middle")
METRICS = {"crps_edv_ml": "mL", "crps_esv_ml": "mL", "edv_mae_ml": "mL",
           "esv_mae_ml": "mL", "ef_mae": "pp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", choices=tuple(REFERENCE_ROOT), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []
    for cohort, manifest in COHORTS.items():
        groups = pd.read_csv(manifest, dtype={"stem": str}).set_index("stem")["group_id"]
        for window in WINDOWS:
            ref = per_study_scores(REFERENCE_ROOT[args.reference] / f"{cohort}_{window}")
            ref.index = ref.index.astype(str)
            for arm in CONTROLS:
                other = per_study_scores(ABLATION / arm / f"{cohort}_{window}")
                other.index = other.index.astype(str)
                stems = ref.index.intersection(other.index)
                if len(stems) != len(ref) or len(stems) != len(other):
                    raise ValueError(f"{arm} {cohort} {window}: arms scored different studies")
                g = groups.reindex(stems)
                if g.isna().any():
                    raise ValueError(f"{cohort}: studies without a patient key")
                resamples = cluster_resamples(g.to_numpy(), args.n_boot, args.seed)
                for metric, unit in METRICS.items():
                    scale = 100.0 if unit == "pp" else 1.0   # EF fraction -> pp
                    r = scale * ref.loc[stems, metric].to_numpy(float)
                    a = scale * other.loc[stems, metric].to_numpy(float)
                    d = a - r
                    draws = [np.mean(d[i]) for i in resamples]
                    lo, hi = np.percentile(draws, [2.5, 97.5])
                    rows.append(dict(arm=arm, cohort=cohort, window=window, metric=metric,
                                     unit=unit, n_studies=len(stems), n_patients=g.nunique(),
                                     reference_mean=r.mean(), arm_mean=a.mean(),
                                     delta_arm_minus_reference=d.mean(), ci95_lo=lo, ci95_hi=hi))
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows, reference = {args.reference})")


if __name__ == "__main__":
    main()
