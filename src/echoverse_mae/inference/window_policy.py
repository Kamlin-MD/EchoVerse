"""Fixed window-selection policies and paired study-level evaluation.

EF sigma matches derive_ef_uncertainty.py: independent-output delta propagation
of IQR-derived volume sigmas. It is a confidence score, not calibrated coverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


POLICIES = ("middle_grid", "entropy_best", "entropy_top3", "min_sigma",
            "all_windows", "oracle_ef")


def quantile_index(taus, value):
    matches = np.flatnonzero(np.isclose(taus, value))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one quantile at {value}")
    return int(matches[0])


def ef_and_sigma(edv, esv, taus):
    """Unclipped ratio-of-medians EF and the existing IQR delta-method sigma."""
    lower, median, upper = [quantile_index(taus, value) for value in (0.25, 0.5, 0.75)]
    edv, esv = np.asarray(edv, dtype=float), np.asarray(esv, dtype=float)
    if edv.shape != esv.shape or edv.shape[-1] != len(taus):
        raise ValueError("volume quantiles must share a shape ending in len(taus)")
    if not np.isfinite(edv).all() or not np.isfinite(esv).all() or np.any(edv[..., median] <= 0):
        raise ValueError("non-finite quantiles or non-positive median EDV")
    sigma_edv = np.abs(edv[..., upper] - edv[..., lower]) / (2 * 0.6745)
    sigma_esv = np.abs(esv[..., upper] - esv[..., lower]) / (2 * 0.6745)
    edv_med, esv_med = edv[..., median], esv[..., median]
    predicted = 100 * (1 - esv_med / edv_med)
    sigma = 100 * np.sqrt((sigma_esv / edv_med) ** 2
                          + (esv_med * sigma_edv / edv_med ** 2) ** 2)
    if not np.isfinite(predicted).all() or not np.isfinite(sigma).all():
        raise ValueError("non-finite derived EF or sigma")
    return predicted, sigma


def select_windows(policy, starts, scores, sigma, predicted_ef, reference_ef):
    """Return indices in the original ascending-start candidate order.

    Ties use the first candidate. The middle baseline selects the grid window
    nearest the midpoint of the candidate start range, not a new extra window.
    """
    starts, scores, sigma = map(np.asarray, (starts, scores, sigma))
    if not len(starts) or any(values.shape != starts.shape for values in (scores, sigma)):
        raise ValueError("candidate starts, scores and sigmas must be nonempty matching vectors")
    if not np.isfinite(scores).all() or not np.isfinite(sigma).all():
        raise ValueError("non-finite selection scores")
    if policy == "middle_grid":
        return np.array([np.argmin(np.abs(starts - (starts.min() + starts.max()) / 2))])
    if policy == "entropy_best":
        return np.array([np.argmax(scores)])
    if policy == "entropy_top3":
        return np.argsort(-scores, kind="stable")[:3]
    if policy == "min_sigma":
        return np.array([np.argmin(sigma)])
    if policy == "all_windows":
        return np.arange(len(starts))
    if policy == "oracle_ef":
        if not np.isfinite(reference_ef):
            raise ValueError("oracle requires a finite reference EF")
        return np.array([np.argmin(np.abs(np.asarray(predicted_ef) - reference_ef))])
    raise ValueError(f"unknown policy {policy!r}")


def study_policies(stem, group, edv, esv, starts, scores, taus, edv_true, esv_true):
    """Evaluate every policy on identical candidates and average volume quantiles.

    The oracle minimises single-window EF error; it is not an anatomical oracle
    or a bound on ensemble performance. Averaged quantiles follow the existing
    ensemble rule, not a mixture distribution or a variance-of-the-mean model.
    """
    if not (np.isfinite(edv_true) and np.isfinite(esv_true)
            and edv_true > 0 and 0 <= esv_true <= edv_true):
        raise ValueError("invalid reference EDV/ESV")
    predicted_ef, sigma = ef_and_sigma(edv, esv, taus)
    reference_ef = 100 * (1 - esv_true / edv_true)
    median = quantile_index(taus, 0.5)
    rows = []
    for policy in POLICIES:
        selected = select_windows(policy, starts, scores, sigma, predicted_ef, reference_ef)
        pooled_edv, pooled_esv = edv[selected].mean(0), esv[selected].mean(0)
        pooled_ef, pooled_sigma = ef_and_sigma(pooled_edv, pooled_esv, taus)
        row = {
            "stem": str(stem), "group_id": str(group), "policy": policy,
            "uses_labels": policy == "oracle_ef", "n_candidates": len(starts),
            "n_selected": len(selected),
            "selected_candidate_indices": ",".join(str(int(index)) for index in selected),
            "selected_starts": ",".join(str(int(starts[index])) for index in selected),
            "edv_true_ml": edv_true, "esv_true_ml": esv_true,
            "ef_true_pct": reference_ef, "edv_pred_ml": pooled_edv[median],
            "esv_pred_ml": pooled_esv[median], "ef_pred_pct": float(pooled_ef),
            "sigma_ef_pp": float(pooled_sigma),
            "ef_error_pp": float(pooled_ef - reference_ef),
            "abs_ef_error_pp": float(abs(pooled_ef - reference_ef)),
            "edv_error_ml": float(pooled_edv[median] - edv_true),
            "esv_error_ml": float(pooled_esv[median] - esv_true),
            "edv_abs_error_ml": float(abs(pooled_edv[median] - edv_true)),
            "esv_abs_error_ml": float(abs(pooled_esv[median] - esv_true)),
            "selector_entropy": float(1 - np.mean(np.asarray(scores)[selected])),
            "all_window_ef_std_pp": float(np.std(predicted_ef)),
            "selected_window_ef_std_pp": float(np.std(predicted_ef[selected])),
            "quantile_crossing": bool(np.any(np.diff(pooled_edv) < 0) or np.any(np.diff(pooled_esv) < 0)),
            "ef_outside_physical_range": bool(pooled_ef < 0 or pooled_ef > 100),
            "candidate_crossing_fraction": float(np.mean(
                np.any(np.diff(edv, axis=-1) < 0, axis=-1)
                | np.any(np.diff(esv, axis=-1) < 0, axis=-1))),
        }
        for nominal in (0.5, 0.9):
            suffix = str(int(100 * nominal))
            radius = norm.ppf((1 + nominal) / 2) * pooled_sigma
            row[f"ef_normal{suffix}_covered"] = bool(abs(pooled_ef - reference_ef) <= radius)
            row[f"ef_normal{suffix}_width_pp"] = float(2 * radius)
            lower = quantile_index(taus, (1 - nominal) / 2)
            upper = quantile_index(taus, (1 + nominal) / 2)
            for name, quantiles, target in (("edv", pooled_edv, edv_true), ("esv", pooled_esv, esv_true)):
                row[f"{name}_pi{suffix}_covered"] = bool(quantiles[lower] <= target <= quantiles[upper])
                row[f"{name}_pi{suffix}_width_ml"] = float(quantiles[upper] - quantiles[lower])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_summary(frame, n_boot=2000, seed=42, baseline="entropy_top3"):
    """Study-weighted estimates with a paired cluster bootstrap over group IDs."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if frame.duplicated(["stem", "policy"]).any():
        raise ValueError("duplicate study/policy rows")
    reference = frame[frame.policy == baseline].set_index("stem")
    if reference.empty or reference.group_id.isna().any():
        raise ValueError("a nonempty baseline with complete group IDs is required")
    metrics = ["abs_ef_error_pp", "edv_abs_error_ml", "esv_abs_error_ml", "ef_error_pp",
               "edv_error_ml", "esv_error_ml",
               "sigma_ef_pp", "ef_normal50_covered", "ef_normal90_covered",
               "ef_normal90_width_pp", "edv_pi90_covered", "esv_pi90_covered",
               "edv_pi90_width_ml", "esv_pi90_width_ml", "quantile_crossing"]
    group_codes, groups = pd.factorize(reference.group_id, sort=True)
    group_counts = np.bincount(group_codes).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n_boot)
    denominators = draws @ group_counts
    rows = []
    for policy, subset in frame.groupby("policy", sort=False):
        subset = subset.set_index("stem")
        if set(subset.index) != set(reference.index):
            raise ValueError("policies must share exactly the same study set")
        subset = subset.loc[reference.index]
        if not np.array_equal(subset.group_id, reference.group_id):
            raise ValueError("group IDs must agree across policies")
        for metric in metrics:
            values = subset[metric].to_numpy(float)
            differences = values - reference[metric].to_numpy(float)
            sums = np.bincount(group_codes, weights=values)
            diff_sums = np.bincount(group_codes, weights=differences)
            low, high = np.quantile((draws @ sums) / denominators, [0.025, 0.975])
            delta_low, delta_high = np.quantile((draws @ diff_sums) / denominators, [0.025, 0.975])
            rows.append({"policy": policy, "metric": metric, "mean": values.mean(),
                         "ci_low": low, "ci_high": high, "delta_vs_top3": differences.mean(),
                         "delta_ci_low": delta_low, "delta_ci_high": delta_high,
                         "n_studies": len(reference), "n_groups": len(groups)})
    return pd.DataFrame(rows)


def risk_coverage(frame):
    """Descriptive selective risk by each score; retain all ties at a threshold."""
    rows = []
    for policy, subset in frame.groupby("policy", sort=False):
        if policy == "oracle_ef":
            continue
        for signal in ("sigma_ef_pp", "selector_entropy", "all_window_ef_std_pp"):
            for fraction in np.linspace(0.1, 1, 10):
                threshold = np.quantile(subset[signal], fraction, method="higher")
                retained = subset[subset[signal] <= threshold]
                rows.append({"policy": policy, "signal": signal, "requested_coverage": fraction,
                             "coverage": len(retained) / len(subset), "threshold": threshold,
                             "n_retained": len(retained), "ef_mae_pp": retained.abs_ef_error_pp.mean()})
    return pd.DataFrame(rows)