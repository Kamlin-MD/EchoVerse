"""Derive the EF-uncertainty signal and its escalation threshold from predictions.

Volume prediction intervals do not transfer as an escalation signal: a 30 mL
interval means something different on a 60 mL ventricle than on a 200 mL one, and
cohorts differ systematically in ventricular size. Propagating both volume
intervals through EF removes that size confound, giving a per-study uncertainty in
EF percentage points.

For per-study median predictions EDV_0.5, ESV_0.5 and EF = 1 - ESV/EDV, the
multivariate delta method gives

    sigma(EF) = 100 * sqrt( (sigma_ESV / EDV_0.5)^2
                          + (ESV_0.5 * sigma_EDV / EDV_0.5^2)^2 )   [pp]

treating the two volume outputs as independent. That is a conservative
upper bound: EDV and ESV predictions are positively correlated, which would
narrow the true joint uncertainty. Volume sigmas come from the 50% interval,
sigma_X = PI50_X / (2 * 0.6745), using IQR = 2 * Phi^-1(0.75) * sigma. PI50 is
preferred over PI90 because the outer quantiles of this model are heavy-tailed.

Everything here is post-processing over the ``predictions.csv`` that
scripts/eval_curve_mil.py writes. No model, no imaging data and no GPU.

Threshold discipline
--------------------
An escalation threshold read off the same data it is evaluated on is not a
result. This script therefore derives the threshold on one cohort and, when asked
to score others, applies that locked value without refitting. The derivation
cohort must be a validation split: ``predictions.csv`` carries ``prov_split``, and
a derivation run on TRAIN or TEST is refused unless explicitly overridden.

A site deploying this should not reuse the derived number. ``--conformal_alpha``
reports the split-conformal threshold instead, which carries a finite-sample
sensitivity guarantee under exchangeability, together with how quickly it settles
as local labelled studies accumulate.

Example
-------
    python scripts/derive_ef_uncertainty.py \
      --predictions outputs/eval/validation/predictions.csv \
      --apply_to    outputs/eval/in_distribution_test/predictions.csv \
                    outputs/eval/external_zero_shot/predictions.csv \
      --out_dir     outputs/analysis/ef_uncertainty
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# IQR = 2 * Phi^-1(0.75) * sigma for a normal; Phi^-1(0.75) = 0.6745.
NORMAL_IQR_HALF = 0.6745

VALIDATION_SPLITS = {"VAL", "VALID", "VALIDATION"}


def _quantile_col(df: pd.DataFrame, volume: str, tau: float) -> Optional[str]:
    name = f"{volume}_q{tau:.2f}_ml"
    return name if name in df.columns else None


def load_predictions(path: Path) -> pd.DataFrame:
    """Read a predictions.csv and derive EF, its error, and sigma(EF)."""
    df = pd.read_csv(path)

    needed = ["edv_true_ml", "esv_true_ml"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing {missing}. Labelled predictions are required.")

    cols = {}
    for volume in ("edv", "esv"):
        for tau in (0.25, 0.50, 0.75):
            col = _quantile_col(df, volume, tau)
            if col is None:
                raise SystemExit(
                    f"{path}: missing the q{tau:.2f} column for {volume.upper()}. "
                    "sigma(EF) needs the 50% interval; rerun eval_curve_mil.py with "
                    "taus that include 0.25, 0.50 and 0.75."
                )
            cols[(volume, tau)] = col

    out = pd.DataFrame({"stem": df["stem"].astype(str)})
    for name in ("prov_split", "prov_fold", "prov_checkpoint_sha256", "prov_manifest_sha256"):
        out[name] = df[name] if name in df.columns else None

    edv50 = df[cols[("edv", 0.50)]].to_numpy(float)
    esv50 = df[cols[("esv", 0.50)]].to_numpy(float)
    pi50_edv = df[cols[("edv", 0.75)]].to_numpy(float) - df[cols[("edv", 0.25)]].to_numpy(float)
    pi50_esv = df[cols[("esv", 0.75)]].to_numpy(float) - df[cols[("esv", 0.25)]].to_numpy(float)

    sigma_edv = np.abs(pi50_edv) / (2.0 * NORMAL_IQR_HALF)
    sigma_esv = np.abs(pi50_esv) / (2.0 * NORMAL_IQR_HALF)

    with np.errstate(divide="ignore", invalid="ignore"):
        out["ef_pred_pct"] = 100.0 * (1.0 - esv50 / edv50)
        out["sigma_ef_pp"] = 100.0 * np.sqrt(
            (sigma_esv / edv50) ** 2 + (esv50 * sigma_edv / edv50 ** 2) ** 2
        )
        out["ef_true_pct"] = 100.0 * (
            1.0 - df["esv_true_ml"].to_numpy(float) / df["edv_true_ml"].to_numpy(float)
        )

    out["edv_median_ml"] = edv50
    out["esv_median_ml"] = esv50
    out["sigma_edv_ml"] = sigma_edv
    out["sigma_esv_ml"] = sigma_esv

    # Size-confounded baseline, for the contrast that motivates sigma(EF).
    hi = _quantile_col(df, "esv", 0.95)
    lo = _quantile_col(df, "esv", 0.05)
    if hi and lo:
        out["esv_pi90_ml"] = df[hi].to_numpy(float) - df[lo].to_numpy(float)
    elif "esv_sharpness_90" in df.columns:
        out["esv_pi90_ml"] = df["esv_sharpness_90"].to_numpy(float)

    out["ef_error_pp"] = out["ef_pred_pct"] - out["ef_true_pct"]
    out["abs_ef_error_pp"] = out["ef_error_pp"].abs()

    before = len(out)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["ef_pred_pct", "ef_true_pct", "sigma_ef_pp"]
    )
    if len(out) < before:
        print(f"  [warn] dropped {before - len(out)} row(s) with missing or "
              f"non-finite EF / sigma (zero EDV, or unlabelled)")
    if out.empty:
        raise SystemExit(f"{path}: no usable labelled rows.")
    return out.reset_index(drop=True)


def _auroc(signal: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUROC with tie correction; NaN if a class is absent."""
    if positive.all() or not positive.any():
        return float("nan")
    order = np.argsort(signal, kind="mergesort")
    ranks = np.empty(len(signal), dtype=float)
    ranks[order] = np.arange(1, len(signal) + 1, dtype=float)
    # Average ranks within ties so a constant signal scores 0.5, not 1.0.
    s_sorted = signal[order]
    start = 0
    for i in range(1, len(s_sorted) + 1):
        if i == len(s_sorted) or s_sorted[i] != s_sorted[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    n_pos = int(positive.sum())
    n_neg = len(signal) - n_pos
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _bootstrap_auroc_ci(
    signal: np.ndarray, positive: np.ndarray, n_boot: int, seed: int
) -> Tuple[float, float]:
    """Percentile CI, resampling records — the same unit as the bias protocol."""
    if n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(signal)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = _auroc(signal[idx], positive[idx])
        if np.isfinite(val):
            draws.append(val)
    if not draws:
        return float("nan"), float("nan")
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from scipy import stats

    if len(x) < 3:
        return float("nan"), float("nan")
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def _operating_point(signal: np.ndarray, positive: np.ndarray, threshold: float) -> Dict[str, float]:
    """Escalate when signal >= threshold."""
    flag = signal >= threshold
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    return {
        "threshold": float(threshold),
        "sensitivity": float((flag & positive).sum() / n_pos) if n_pos else float("nan"),
        "specificity": float(((~flag) & (~positive)).sum() / n_neg) if n_neg else float("nan"),
        "escalation_rate": float(flag.mean()),
        "n_escalated": int(flag.sum()),
    }


def youden_threshold(signal: np.ndarray, positive: np.ndarray) -> Dict[str, float]:
    """Threshold maximising sensitivity + specificity - 1 over observed values."""
    best = None
    for cand in np.unique(signal):
        point = _operating_point(signal, positive, cand)
        j = point["sensitivity"] + point["specificity"] - 1.0
        if best is None or j > best["youden_j"]:
            best = {**point, "youden_j": float(j)}
    return best or {}


def evaluate_signal(
    name: str, signal: np.ndarray, positive: np.ndarray, abs_error: np.ndarray,
    n_boot: int, seed: int,
) -> Dict[str, object]:
    auroc = _auroc(signal, positive)
    lo, hi = _bootstrap_auroc_ci(signal, positive, n_boot, seed)
    rho, pval = _spearman(signal, abs_error)
    return {
        "signal": name,
        "n": int(len(signal)),
        "n_positive": int(positive.sum()),
        "auroc": auroc,
        "auroc_ci95": [lo, hi],
        "spearman_rho_vs_abs_error": rho,
        "spearman_p": pval,
        "youden": youden_threshold(signal, positive),
    }


def conformal_threshold(sigma_pos: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold for sensitivity >= 1 - alpha.

    Among studies that actually erred, take the ceil((n+1)*alpha)-th smallest
    sigma: escalating everything at or above it catches at least a 1-alpha
    fraction of such studies on exchangeable future data.
    """
    if len(sigma_pos) == 0:
        return float("nan")
    k = int(np.ceil((len(sigma_pos) + 1) * alpha))
    k = min(max(k, 1), len(sigma_pos))
    return float(np.sort(sigma_pos)[k - 1])


def conformal_sweep(
    sigma: np.ndarray, positive: np.ndarray, alpha: float,
    sizes: List[int], n_repeats: int, seed: int,
) -> List[Dict[str, object]]:
    """How the conformal threshold settles as calibration studies accumulate."""
    rng = np.random.default_rng(seed)
    n = len(sigma)
    rows = []
    for size in sizes:
        if size > n:
            continue
        thresholds, sens, spec, rate = [], [], [], []
        for _ in range(n_repeats):
            idx = rng.choice(n, size=size, replace=False)
            t = conformal_threshold(sigma[idx][positive[idx]], alpha)
            if not np.isfinite(t):
                continue
            thresholds.append(t)
            point = _operating_point(sigma, positive, t)
            sens.append(point["sensitivity"])
            spec.append(point["specificity"])
            rate.append(point["escalation_rate"])
        if not thresholds:
            continue
        rows.append({
            "n_cal": int(size),
            "n_draws": len(thresholds),
            "threshold_median": float(np.median(thresholds)),
            "threshold_iqr": [float(np.percentile(thresholds, 25)),
                              float(np.percentile(thresholds, 75))],
            "sensitivity_median_on_full_cohort": float(np.median(sens)),
            "specificity_median_on_full_cohort": float(np.median(spec)),
            "escalation_rate_median": float(np.median(rate)),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--predictions", required=True, type=Path,
                    help="predictions.csv of the DERIVATION cohort (a validation split).")
    ap.add_argument("--apply_to", nargs="*", default=[], type=Path,
                    help="Further predictions.csv files to score at the locked threshold.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--error_threshold_pp", type=float, default=10.0,
                    help="|EF error| above this counts as a study needing escalation.")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="Bootstrap resamples for the AUROC CI (0 disables).")
    ap.add_argument("--conformal_alpha", type=float, default=0.10,
                    help="1 - target sensitivity for the split-conformal threshold.")
    ap.add_argument("--conformal_sizes", nargs="*", type=int, default=[25, 50, 100, 200])
    ap.add_argument("--conformal_repeats", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow_any_split", action="store_true",
                    help="Permit deriving the threshold on a non-validation split. "
                         "Records the override in the provenance.")
    args = ap.parse_args()

    if not args.predictions.exists():
        ap.error(f"missing --predictions: {args.predictions}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Derivation cohort: {args.predictions}")
    dev = load_predictions(args.predictions)

    splits = sorted({str(s).upper() for s in dev["prov_split"].dropna().unique()})
    if splits and not set(splits) & VALIDATION_SPLITS:
        message = (
            f"Derivation cohort split is {splits}, not a validation split. The "
            "escalation threshold must be derived on validation data and locked "
            "before any test or out-of-distribution evaluation; fitting it on the "
            "cohort it is reported against is not a result. Pass --allow_any_split "
            "to override deliberately."
        )
        if not args.allow_any_split:
            raise SystemExit(f"[refused] {message}")
        print(f"[override] {message}")
    print(f"  n = {len(dev)}   split = {splits or 'unrecorded'}")

    positive = (dev["abs_ef_error_pp"] > args.error_threshold_pp).to_numpy()
    print(f"  studies with |EF error| > {args.error_threshold_pp:g} pp: "
          f"{int(positive.sum())} ({100 * positive.mean():.1f}%)")

    signals = {"sigma_ef_pp": "EF uncertainty (delta method, size-normalised)"}
    if "esv_pi90_ml" in dev.columns:
        signals["esv_pi90_ml"] = "raw ESV 90% PI width (size-confounded baseline)"

    evaluated = []
    for col, label in signals.items():
        record = evaluate_signal(col, dev[col].to_numpy(float), positive,
                                 dev["abs_ef_error_pp"].to_numpy(float),
                                 args.bootstrap, args.seed)
        record["description"] = label
        evaluated.append(record)
        y = record["youden"]
        print(f"\n  {col}: AUROC {record['auroc']:.3f} "
              f"[{record['auroc_ci95'][0]:.3f}, {record['auroc_ci95'][1]:.3f}]  "
              f"Spearman {record['spearman_rho_vs_abs_error']:+.3f} "
              f"(p={record['spearman_p']:.3g})")
        print(f"    Youden threshold {y['threshold']:.3f}  J={y['youden_j']:.3f}  "
              f"sens {y['sensitivity']:.3f}  spec {y['specificity']:.3f}  "
              f"escalation {100 * y['escalation_rate']:.1f}%")

    locked = next(r for r in evaluated if r["signal"] == "sigma_ef_pp")["youden"]["threshold"]

    sigma = dev["sigma_ef_pp"].to_numpy(float)
    conformal = {
        "alpha": args.conformal_alpha,
        "target_sensitivity": 1.0 - args.conformal_alpha,
        "threshold_full_cohort": conformal_threshold(sigma[positive], args.conformal_alpha),
        "sweep": conformal_sweep(sigma, positive, args.conformal_alpha,
                                 args.conformal_sizes, args.conformal_repeats, args.seed),
    }
    print(f"\n  split-conformal (target sensitivity "
          f"{100 * conformal['target_sensitivity']:.0f}%): "
          f"threshold {conformal['threshold_full_cohort']:.3f} pp on the full cohort")
    for row in conformal["sweep"]:
        print(f"    n_cal={row['n_cal']:>4d}  threshold {row['threshold_median']:.2f} pp  "
              f"sens {row['sensitivity_median_on_full_cohort']:.3f}  "
              f"spec {row['specificity_median_on_full_cohort']:.3f}  "
              f"escalation {100 * row['escalation_rate_median']:.1f}%")

    dev["escalate_at_locked_threshold"] = sigma >= locked
    dev["cohort"] = "derivation"
    frames = [dev]

    applied = []
    for path in args.apply_to:
        if not path.exists():
            raise SystemExit(f"missing --apply_to file: {path}")
        print(f"\nApplying locked threshold {locked:.3f} pp to {path}")
        other = load_predictions(path)
        other_pos = (other["abs_ef_error_pp"] > args.error_threshold_pp).to_numpy()
        point = _operating_point(other["sigma_ef_pp"].to_numpy(float), other_pos, locked)
        record = evaluate_signal("sigma_ef_pp", other["sigma_ef_pp"].to_numpy(float),
                                 other_pos, other["abs_ef_error_pp"].to_numpy(float),
                                 args.bootstrap, args.seed)
        applied.append({
            "predictions": str(path),
            "split": sorted({str(s).upper() for s in other["prov_split"].dropna().unique()}),
            "n": int(len(other)),
            "n_positive": int(other_pos.sum()),
            "at_locked_threshold": point,
            "signal_discrimination": {k: record[k] for k in
                                      ("auroc", "auroc_ci95", "spearman_rho_vs_abs_error",
                                       "spearman_p")},
        })
        print(f"  n={len(other)}  AUROC {record['auroc']:.3f}  "
              f"sens {point['sensitivity']:.3f}  spec {point['specificity']:.3f}  "
              f"escalation {100 * point['escalation_rate']:.1f}%")
        other["escalate_at_locked_threshold"] = other["sigma_ef_pp"].to_numpy(float) >= locked
        other["cohort"] = path.parent.name or str(path)
        frames.append(other)

    per_study = args.out_dir / "ef_uncertainty.csv"
    pd.concat(frames, ignore_index=True).to_csv(per_study, index=False)

    metrics = {
        "estimator": {
            "name": "sigma(EF) via multivariate delta method",
            "formula": "100 * sqrt((sigma_ESV/EDV_0.5)^2 + (ESV_0.5*sigma_EDV/EDV_0.5^2)^2)",
            "volume_sigma": "PI50 / (2 * 0.6745)",
            "independence_assumption": "EDV and ESV treated as independent (conservative)",
        },
        "outcome_definition": f"|EF error| > {args.error_threshold_pp} pp",
        "derivation": {
            "predictions": str(args.predictions),
            "split": splits,
            "split_override": bool(args.allow_any_split),
            "n": int(len(dev)),
            "n_positive": int(positive.sum()),
            "signals": evaluated,
            "locked_threshold_pp": float(locked),
        },
        "split_conformal": conformal,
        "applied_cohorts": applied,
    }
    (args.out_dir / "ef_uncertainty_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    from echoverse_mae.utils.provenance import RunProvenance

    RunProvenance(
        stage="derive_ef_uncertainty",
        seed=args.seed,
        effective_config={
            "error_threshold_pp": args.error_threshold_pp,
            "bootstrap": args.bootstrap,
            "conformal_alpha": args.conformal_alpha,
            "conformal_sizes": args.conformal_sizes,
            "conformal_repeats": args.conformal_repeats,
            "allow_any_split": bool(args.allow_any_split),
            "derivation_predictions": str(args.predictions),
            "applied_predictions": [str(p) for p in args.apply_to],
        },
    ).write(args.out_dir)

    print(f"\nWrote {per_study}, ef_uncertainty_metrics.json, run_provenance.json "
          f"to {args.out_dir}")
    print(f"Created {datetime.now(timezone.utc).isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
