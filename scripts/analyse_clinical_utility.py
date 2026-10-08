#!/usr/bin/env python3
"""Clinical-utility endpoints for the read-out ablation, with non-inferiority tests.

Mean absolute error is the wrong sole basis for choosing between these models.
A read-out is clinically useful to the extent that it puts studies on the right
side of a decision threshold, agrees with the reference within a tolerance a
reader would accept, and knows when it is wrong. Those are three different
questions and a 1 pp difference in EF MAE answers none of them.

This scores each arm on the endpoints that do, and tests non-inferiority
against the proposed read-out on each.

The endpoints
-------------
``discrimination``   AUC for EF < 50%, the single cut the 2026 ESC revision
                     defines. This is the quantity a triage or screening
                     deployment actually rides on.
``classification``   sensitivity, specificity and accuracy at that cut, and the
                     number of studies whose classification would change.
``agreement``        proportion of studies within 5 and within 10 EF points of
                     the reference, and the Bland-Altman limits of agreement.
                     A tolerance band is closer to how a reader judges a
                     measurement than a mean is.
``triage``           whether the model's own uncertainty identifies its own
                     large errors: AUROC of sigma(EF) against |EF error| > 10
                     pp, and the fraction of the cohort that must be escalated
                     to catch 90% of them at a threshold locked on validation.
                     A model that flags its failures is usable at an accuracy
                     a silent model is not.

On the margins
--------------
The EF-error margin is **derived from the reference standard's own
variability**, not chosen. EchoNet-Dynamic's repeat-acquisition study reports
median EF differences of 4.6 pp between monoplane Simpson estimates and 5.2 pp
between biplane estimates of the same patient. A non-inferiority margin should
preserve a substantial fraction of the tolerance implied by the comparator, so
the margin is set at half the repeat-acquisition median for the matching
convention: 2.3 pp where the reference is monoplane A4C and 2.6 pp where it is
biplane. A model-to-model EF difference smaller than that is smaller than half
the disagreement between two acquisitions of the same patient under the
measurement protocol that produced the labels, and it is not identifiable as a
difference in measurement quality.

The remaining margins have no such anchor in this work and are conventional
judgement calls, fixed before the numbers were read and deliberately not tuned
to the observed differences:

    AUC (EF < 50%)          0.05 absolute
    sensitivity at the cut  5 points absolute
    specificity at the cut  5 points absolute
    within 10 pp of ref     5 points absolute
    triage AUROC            0.05 absolute

A reader who disagrees with a margin can read the interval instead: every
endpoint reports the paired difference and its 95% interval, so the verdict is
recomputable against any other margin. Non-inferiority is declared when the
whole interval sits on the acceptable side of the margin, which is the
conventional one-sided reading, and the verdict is reported per endpoint rather
than aggregated into a single pass or fail.

What this cannot do: it is one seed per arm and one test set. Non-inferiority
here means "this evaluation found no clinically meaningful deficit", not
"equivalence established".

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
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from echoverse_mae.models.readout_ablation import ARM_ORDER, head_spec  # noqa: E402
from derive_ef_uncertainty import _auroc, conformal_threshold  # noqa: E402

REFERENCE_ARM = "shared_mil"

# The single ejection-fraction cut, following the 2026 ESC guideline revision
# that replaced the three-band split with one. Matches notebooks/paper/tmi_style.
EF_THRESHOLD_PCT = 50.0

# A study whose EF is wrong by more than this is the thing triage exists to
# catch. Same definition scripts/derive_ef_uncertainty.py uses.
LARGE_ERROR_PP = 10.0

# IQR = 2 * Phi^-1(0.75) * sigma for a normal.
NORMAL_IQR_HALF = 0.6745

# Half the reference standard's own repeat-acquisition median EF difference,
# by measurement convention: 4.6 pp monoplane and 5.2 pp biplane in
# EchoNet-Dynamic's repeat study. The margin therefore depends on which
# convention supplied a cohort's labels, not on the cohort's difficulty.
EF_MAE_MARGIN_PP = {
    "echonet_test": 2.3,   # monoplane A4C Simpson tracings
    "echonet_val": 2.3,
    "mimic_a4c": 2.3,      # A4C reference
    "mimic_bp": 2.6,       # biplane reference
}
DEFAULT_EF_MAE_MARGIN_PP = 2.3

# Stated before the numbers were looked at; see the module docstring.
MARGINS = {
    "auc_hf": 0.05,
    "sensitivity": 0.05,
    "specificity": 0.05,
    "within_10pp": 0.05,
    "triage_auroc": 0.05,
}
# Endpoints where a larger value is better. Everything else is lower-is-better.
HIGHER_IS_BETTER = set(MARGINS) | {"within_5pp", "accuracy"}


def sigma_ef_pp(df: pd.DataFrame) -> np.ndarray:
    """Per-study EF uncertainty in percentage points.

    For an arm predicting components this is the delta-method propagation of
    the two volume interquartile ranges, exactly as
    scripts/derive_ef_uncertainty.py defines it. For an arm predicting EF
    directly it is read off the EF interval itself, which needs no propagation.
    Both are the model's own statement about how sure it is, which is what the
    triage endpoint tests.
    """
    if "edv_q0.50_ml" in df.columns:
        edv50 = df["edv_q0.50_ml"].to_numpy(float)
        esv50 = df["esv_q0.50_ml"].to_numpy(float)
        s_edv = np.abs(df["edv_q0.75_ml"] - df["edv_q0.25_ml"]).to_numpy(float) / (2 * NORMAL_IQR_HALF)
        s_esv = np.abs(df["esv_q0.75_ml"] - df["esv_q0.25_ml"]).to_numpy(float) / (2 * NORMAL_IQR_HALF)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100.0 * np.sqrt((s_esv / edv50) ** 2 + (esv50 * s_edv / edv50 ** 2) ** 2)
    iqr = np.abs(df["ef_q0.75"] - df["ef_q0.25"]).to_numpy(float)
    return 100.0 * iqr / (2 * NORMAL_IQR_HALF)


def _stats(ef_pred: np.ndarray, ef_true: np.ndarray, sigma: np.ndarray) -> Dict[str, float]:
    """Every bootstrappable endpoint, from three arrays, in one pass.

    Kept array-based and computed together rather than one bootstrap per
    endpoint: the same resampled studies then underlie every interval, which is
    both faster and the correct joint treatment of endpoints measured on one
    cohort.
    """
    err = ef_pred - ef_true
    impaired_true = ef_true < EF_THRESHOLD_PCT
    impaired_pred = ef_pred < EF_THRESHOLD_PCT
    n_pos, n_neg = int(impaired_true.sum()), int((~impaired_true).sum())
    large = np.abs(err) > LARGE_ERROR_PP
    finite = np.isfinite(sigma)

    return {
        # Lower EF scores as "more impaired", so the score is negated.
        "auc_hf": _auroc(-ef_pred, impaired_true) if n_pos and n_neg else np.nan,
        "sensitivity": float((impaired_pred & impaired_true).sum() / n_pos) if n_pos else np.nan,
        "specificity": float(((~impaired_pred) & (~impaired_true)).sum() / n_neg) if n_neg else np.nan,
        "accuracy": float((impaired_pred == impaired_true).mean()),
        "within_5pp": float((np.abs(err) <= 5.0).mean()),
        "within_10pp": float((np.abs(err) <= 10.0).mean()),
        "ef_mae_pp": float(np.abs(err).mean()),
        # Does the model's own uncertainty find its own large errors?
        "triage_auroc": (_auroc(sigma[finite], large[finite])
                         if finite.any() and large[finite].any() and not large[finite].all()
                         else np.nan),
    }


BOOTSTRAPPED = ("auc_hf", "sensitivity", "specificity", "within_5pp",
                "within_10pp", "ef_mae_pp", "triage_auroc")


def endpoints(arm: "ArmData", sigma_threshold: Optional[float] = None) -> Dict[str, float]:
    """The bootstrappable endpoints plus the descriptive ones."""
    err = arm.ef_pred - arm.ef_true
    impaired_true = arm.ef_true < EF_THRESHOLD_PCT
    impaired_pred = arm.ef_pred < EF_THRESHOLD_PCT
    large = np.abs(err) > LARGE_ERROR_PP
    finite = np.isfinite(arm.sigma)

    out: Dict[str, float] = {"n": int(arm.ef_pred.size),
                             "prevalence_ef_lt50": float(impaired_true.mean())}
    out.update(_stats(arm.ef_pred, arm.ef_true, arm.sigma))
    out.update({
        "n_misclassified": int((impaired_pred != impaired_true).sum()),
        "ef_bias_pp": float(err.mean()),
        # Bland-Altman: the interval a reader would be told to expect.
        "loa_lower_pp": float(err.mean() - 1.96 * err.std(ddof=1)),
        "loa_upper_pp": float(err.mean() + 1.96 * err.std(ddof=1)),
        "loa_width_pp": float(2 * 1.96 * err.std(ddof=1)),
        "frac_large_error": float(large.mean()),
        "sigma_ef_median_pp": float(np.nanmedian(arm.sigma)),
    })
    if sigma_threshold is not None and finite.any():
        flag = arm.sigma >= sigma_threshold
        out["triage_threshold_pp"] = float(sigma_threshold)
        out["triage_escalation_rate"] = float(flag[finite].mean())
        out["triage_sensitivity"] = (float((flag & large)[finite].sum() / large[finite].sum())
                                     if large[finite].any() else np.nan)
    return out


def paired_bootstrap_all(
    ref: "ArmData", arm: "ArmData", n_boot: int, seed: int,
) -> Dict[str, Dict[str, float]]:
    """Intervals for arm minus reference on every endpoint, one resample set.

    The statistics are recomputed inside each replicate rather than averaged,
    because an AUC and a proportion are not means of per-study scores.
    """
    common = np.intersect1d(ref.stems, arm.stems)
    if common.size == 0:
        return {}
    ri = pd.Index(ref.stems).get_indexer(common)
    ai = pd.Index(arm.stems).get_indexer(common)
    r = ref.take(ri)
    a = arm.take(ai)

    point = {m: a_v - r_v for (m, a_v), r_v
             in zip(_stats(a.ef_pred, a.ef_true, a.sigma).items(),
                    _stats(r.ef_pred, r.ef_true, r.sigma).values())}
    base_ref = _stats(r.ef_pred, r.ef_true, r.sigma)
    base_arm = _stats(a.ef_pred, a.ef_true, a.sigma)

    rng = np.random.default_rng(seed)
    n = common.size
    draws: Dict[str, List[float]] = {m: [] for m in BOOTSTRAPPED}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sa = _stats(a.ef_pred[idx], a.ef_true[idx], a.sigma[idx])
        sr = _stats(r.ef_pred[idx], r.ef_true[idx], r.sigma[idx])
        for m in BOOTSTRAPPED:
            d = sa[m] - sr[m]
            if np.isfinite(d):
                draws[m].append(d)

    out: Dict[str, Dict[str, float]] = {}
    for m in BOOTSTRAPPED:
        if not draws[m]:
            continue
        arr = np.asarray(draws[m])
        out[m] = {
            "n_paired": int(n),
            "ref_value": base_ref[m],
            "arm_value": base_arm[m],
            "delta": float(point[m]),
            "ci95_lo": float(np.percentile(arr, 2.5)),
            "ci95_hi": float(np.percentile(arr, 97.5)),
        }
    return out


def margin_for(metric: str, cohort: str) -> Optional[float]:
    """The margin in force for one endpoint on one cohort.

    Only the EF-error margin is cohort-dependent, because only it is derived
    from the reference standard, and the two cohorts do not share a
    measurement convention.
    """
    if metric == "ef_mae_pp":
        return EF_MAE_MARGIN_PP.get(cohort, DEFAULT_EF_MAE_MARGIN_PP)
    return MARGINS.get(metric)


def verdict(metric: str, lo: float, hi: float, cohort: str = "") -> str:
    """Is the proposed read-out acceptably close to this alternative?

    The interval is on ``arm - reference``. Three outcomes, not two, because
    collapsing them hides which kind of negative result this is:

    ``non-inferior``  the whole interval is inside the margin. The alternative
                      cannot be better by a clinically meaningful amount.
    ``inferior``      the whole interval is beyond it. The reference is worse
                      by a clinically meaningful amount, and the write-up has
                      to say so.
    ``inconclusive``  the interval straddles the margin. This evaluation lacks
                      the resolution to place the difference, which is a
                      statement about the study and not about the models.
    """
    margin = margin_for(metric, cohort)
    if margin is None or not np.isfinite(lo) or not np.isfinite(hi):
        return "—"
    if metric in HIGHER_IS_BETTER:
        if hi < margin:
            return "non-inferior"
        return "inferior" if lo > margin else "inconclusive"
    if lo > -margin:
        return "non-inferior"
    return "inferior" if hi < -margin else "inconclusive"


@dataclass
class ArmData:
    """One arm on one cohort, as the three arrays every endpoint needs."""
    stems: np.ndarray
    ef_pred: np.ndarray   # percentage points
    ef_true: np.ndarray   # percentage points
    sigma: np.ndarray     # percentage points

    def take(self, idx: np.ndarray) -> "ArmData":
        return ArmData(self.stems[idx], self.ef_pred[idx],
                       self.ef_true[idx], self.sigma[idx])


def load_arm(eval_root: Path, arm: str, cohort: str, window: str,
             ef_offset_pp: float = 0.0) -> Optional[ArmData]:
    path = eval_root / arm / f"{cohort}_{window}" / "predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["has_gt"].astype(bool)]
    df = df[np.isfinite(df["ef_pred"]) & np.isfinite(df["ef_true"])]
    if df.empty:
        return None
    return ArmData(
        stems=df["stem"].astype(str).to_numpy(),
        # A calibration offset shifts the predictions before any endpoint is
        # computed, because a deployed system would be calibrated and the
        # threshold-dependent endpoints are exactly the ones an offset moves.
        # AUC is invariant to it; sensitivity, specificity and the tolerance
        # bands are not, which is the point of reporting both views.
        ef_pred=100.0 * df["ef_pred"].to_numpy(float) - ef_offset_pp,
        ef_true=100.0 * df["ef_true"].to_numpy(float),
        sigma=sigma_ef_pp(df),
    )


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
                    help="Cohort the triage threshold is locked on. Never scored itself.")
    ap.add_argument("--triage_sensitivity", type=float, default=0.90,
                    help="Target sensitivity for the validation-locked triage threshold.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/paper/readout_clinical")
    ap.add_argument("--calibrate", choices=["none", "val_offset"], default="none",
                    help="val_offset subtracts each arm's mean EF error, fitted on "
                         "the validation cohort and applied unchanged everywhere "
                         "else. A deployed system would be calibrated; the "
                         "uncalibrated view is what the models emit as trained.")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # ── the calibration offset, fitted on validation only ──
    offsets: Dict[str, float] = {arm: 0.0 for arm in ARM_ORDER}
    if args.calibrate == "val_offset":
        for arm in ARM_ORDER:
            val = load_arm(args.eval_root, arm, args.val_cohort, args.window)
            if val is not None:
                offsets[arm] = float((val.ef_pred - val.ef_true).mean())
        print(f"EF offsets fitted on {args.val_cohort} and applied unchanged:")
        for arm, o in offsets.items():
            print(f"  {arm:20s} {o:+.2f} pp")

    # ── the triage threshold, locked on validation and never refitted ──
    thresholds: Dict[str, float] = {}
    for arm in ARM_ORDER:
        val = load_arm(args.eval_root, arm, args.val_cohort, args.window, offsets[arm])
        if val is None:
            continue
        err = val.ef_pred - val.ef_true
        sigma = val.sigma
        large = np.abs(err) > LARGE_ERROR_PP
        ok = np.isfinite(sigma)
        if large[ok].any():
            thresholds[arm] = conformal_threshold(sigma[ok][large[ok]],
                                                  1.0 - args.triage_sensitivity)
    print(f"triage thresholds locked on {args.val_cohort} "
          f"(target sensitivity {100*args.triage_sensitivity:.0f}%):")
    for arm, t in thresholds.items():
        print(f"  {arm:20s} sigma(EF) >= {t:.2f} pp")

    rows: List[Dict] = []
    tests: List[Dict] = []
    for cohort in args.cohorts:
        frames = {arm: load_arm(args.eval_root, arm, cohort, args.window, offsets[arm])
                  for arm in ARM_ORDER}
        frames = {a: f for a, f in frames.items() if f is not None}
        if REFERENCE_ARM not in frames:
            continue
        for arm, df in frames.items():
            rows.append({"arm": arm, "cohort": cohort,
                         "components": head_spec(arm).reports_components,
                         **endpoints(df, thresholds.get(arm))})

        ref = frames[REFERENCE_ARM]
        for arm, df in frames.items():
            if arm == REFERENCE_ARM:
                continue
            for metric, res in paired_bootstrap_all(ref, df, args.n_boot, args.seed).items():
                tests.append({
                    "cohort": cohort, "arm": arm, "endpoint": metric,
                    "margin": margin_for(metric, cohort), **res,
                    "verdict": verdict(metric, res["ci95_lo"], res["ci95_hi"], cohort),
                })

    endpoints_df = pd.DataFrame(rows)
    tests_df = pd.DataFrame(tests)
    endpoints_df.to_csv(args.out / "endpoints.csv", index=False)
    tests_df.to_csv(args.out / "noninferiority.csv", index=False)

    lines = ["# Clinical-utility endpoints and non-inferiority\n"]
    if args.calibrate == "val_offset":
        lines.append(
            "**Calibrated view.** Each arm's mean EF error, fitted on "
            f"`{args.val_cohort}` and subtracted unchanged everywhere else. This "
            "is the comparison a deployed system would face, since a fixed "
            "offset is the cheapest correction there is. Discrimination (AUC) is "
            "invariant to it; sensitivity, specificity and the tolerance bands "
            "are not.\n"
        )
    else:
        lines.append(
            "**Uncalibrated view.** Endpoints as the models emit them. Every "
            "threshold-dependent endpoint here carries each arm's EF bias; see "
            "the calibrated view for the same comparison after a "
            "validation-fitted offset.\n"
        )
    lines.append(
        "Every comparison is *alternative arm minus* `" + REFERENCE_ARM + "`, on the "
        "same studies, 95% percentile bootstrap. The verdict column answers "
        "\"is the proposed read-out acceptably close to this alternative on this "
        "endpoint\", against the margins stated in the script docstring and "
        "fixed before the numbers were read. One seed and one test set: "
        "\"non-inferior\" means this evaluation found no clinically meaningful "
        "deficit, not that equivalence was established.\n"
    )
    lines.append(f"\nEF threshold {EF_THRESHOLD_PCT:.0f}%; a large error is "
                 f"|EF error| > {LARGE_ERROR_PP:.0f} pp; triage thresholds locked on "
                 f"`{args.val_cohort}` at {100*args.triage_sensitivity:.0f}% target "
                 "sensitivity and applied without refitting.\n")

    for cohort in args.cohorts:
        sub = endpoints_df[endpoints_df.cohort == cohort]
        if sub.empty:
            continue
        lines.append(f"\n## {cohort}\n")
        cols = ["arm", "n", "auc_hf", "sensitivity", "specificity", "accuracy",
                "n_misclassified", "within_5pp", "within_10pp", "ef_mae_pp",
                "loa_width_pp", "triage_auroc", "triage_escalation_rate",
                "triage_sensitivity"]
        cols = [c for c in cols if c in sub.columns]
        lines.append(sub[cols].to_markdown(index=False, floatfmt=".3f"))

        sub_t = tests_df[tests_df.cohort == cohort]
        if not sub_t.empty:
            lines.append(f"\n### Non-inferiority of `{REFERENCE_ARM}` on {cohort}\n")
            view = sub_t.copy()
            view["95% CI"] = [f"[{lo:+.3f}, {hi:+.3f}]"
                              for lo, hi in zip(view.ci95_lo, view.ci95_hi)]
            lines.append(view[["arm", "endpoint", "ref_value", "arm_value", "delta",
                               "95% CI", "margin", "verdict"]]
                         .to_markdown(index=False, floatfmt=".3f"))

    report = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(report)
    (args.out / "summary.json").write_text(json.dumps({
        "reference_arm": REFERENCE_ARM,
        "margins": MARGINS,
        "ef_mae_margins_pp": EF_MAE_MARGIN_PP,
        "ef_threshold_pct": EF_THRESHOLD_PCT,
        "large_error_pp": LARGE_ERROR_PP,
        "calibration": args.calibrate,
        "ef_offsets_pp": offsets,
        "triage_thresholds": thresholds,
        "endpoints": endpoints_df.to_dict("records"),
        "noninferiority": tests_df.to_dict("records"),
    }, indent=2, default=str))
    print(report)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
