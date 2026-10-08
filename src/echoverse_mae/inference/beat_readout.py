"""Beat-constrained EF read-out: take ED and ES from the *same* descending limb.

The deployed selector reads EDV and ESV off the global argmax and argmin of the
predicted volume curve (``cycles.decompose`` records this as
``selector_pair_is_limb``). Nothing forces those two chunks to belong to one
beat, so on a multi-beat window the reported stroke volume can be the largest
end-diastole of one beat against the smallest end-systole of another --
an excursion no single cardiac cycle ever performed.

Every arm here is a different answer to "which limb do we read?", evaluated on
cached curves. The read-out arm is orthogonal to the window policy: the policy
picks *which clip*, the arm picks *which beat inside it*.

Ranking keys
------------
``amplitude``  largest volume drop. The rule used by the cycle-pair analysis
               (docs/temporal_analyses.md) and the most interpretable, but it ties often and under
               ectopy or AF it preferentially selects the post-pause beat,
               whose long filling time inflates EDV and stroke volume
               (see docs/inference_and_uncertainty.md).
``amp_prom``   amplitude x the *limiting* prominence, ``min(ed_prom, es_prom)``.
               A limb is only as well-defined as its weaker turning point, so
               the minimum is the conservative reduction; the product breaks the ties
               amplitude alone leaves.
``centre``     limb whose midpoint sits nearest the window centre. Carries no
               amplitude preference at all, which makes it the control that
               isolates how much of any gain is just "pick the biggest beat".
``mean``       average the volume *quantiles* over every admissible limb, then
               derive one EF. This follows the project's existing ensemble rule.
``mean_ef_dominant``
               as ``mean_ef`` but averaging only limbs within 50 % of the
               window's deepest amplitude. Unweighted averaging over every limb
               is not a fair rendering of a beat-to-beat protocol: 9.8 % of
               enumerated limbs are shallow partial excursions (<15 mL) whose
               EFs sit at 3-8 %, and giving those equal weight is an artefact
               of enumeration, not a property of averaging beats.
``mean_ef``    derive an EF per limb and average the *EFs*. This is the
               EchoNet-Dynamic-style beat-to-beat protocol. It is not the same
               estimator as ``mean``: EF is a nonlinear ratio, so by Jensen's
               inequality the mean of the ratios is not the ratio of the means,
               and the two can disagree by more than the effect under test.
               Reported EDV/ESV stay the limb averages, so for this arm alone
               ``ef_pred_pct`` is deliberately *not* recoverable from them.

No arm may read labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import norm

from .cycles import decompose
from .window_policy import ef_and_sigma, quantile_index, select_windows

ARMS = ("selector", "global", "amplitude", "amp_prom", "centre", "mean", "mean_ef", "mean_ef_dominant")
RANKED_ARMS = ("amplitude", "amp_prom", "centre")


def _nanmean(values) -> float:
    """Mean of the non-NaN entries; NaN when there are none.

    The ``selector`` and ``global`` arms record no limb statistics, so an
    all-NaN list is expected rather than an error worth warning about.
    """
    kept = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(kept)) if kept else float("nan")


def rank_key(pair, key: str, n_chunks: int):
    """Sort key for one limb. Lower sorts first; ties fall back to ED position."""
    if key == "amplitude":
        return (-pair.amplitude, pair.ed_chunk)
    if key == "amp_prom":
        limiting = min(pair.ed_prominence, pair.es_prominence)
        return (-(pair.amplitude * limiting), -pair.amplitude, pair.ed_chunk)
    if key == "centre":
        centre = (n_chunks - 1) / 2
        return (abs((pair.ed_chunk + pair.es_chunk) / 2 - centre), -pair.amplitude, pair.ed_chunk)
    raise ValueError(f"unknown ranking key {key!r}")


def limb_volumes(v_q: np.ndarray, pair) -> tuple[np.ndarray, np.ndarray]:
    """Volume quantiles at one limb's ED and ES chunks. ``v_q`` is (n_taus, n_chunks)."""
    return v_q[:, pair.ed_chunk].copy(), v_q[:, pair.es_chunk].copy()


def window_readout(v_q, edv_q, esv_q, taus, arm, min_prominence_ml=2.0,
                   min_prominence_frac=0.10):
    """Volume quantiles for one window under one arm, plus what the curve looked like.

    Falls back to the selector read-out when the curve yields no descending
    limb -- a flat or monotone window has no beat to find. The fallback is
    counted, never silent: a gain that is really "most windows fell back" is
    not a gain from beat selection.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    v_q = np.asarray(v_q, dtype=float)
    if v_q.ndim != 2 or v_q.shape[0] != len(taus):
        raise ValueError("v_q must be (n_taus, n_chunks) matching taus")
    median = quantile_index(taus, 0.5)
    curve = v_q[median]
    n_chunks = v_q.shape[1]

    if arm == "selector":
        return np.asarray(edv_q, float), np.asarray(esv_q, float), {
            "n_limbs": np.nan, "fell_back": False, "selector_is_limb": np.nan,
            "limb_amplitude_ml": np.nan, "limb_efs": [], "limb_sigmas": []}

    if arm == "global":
        hi, lo = int(np.argmax(curve)), int(np.argmin(curve))
        return v_q[:, hi].copy(), v_q[:, lo].copy(), {
            "n_limbs": np.nan, "fell_back": False, "selector_is_limb": np.nan,
            "limb_amplitude_ml": float(curve[hi] - curve[lo]),
            "limb_efs": [], "limb_sigmas": []}

    result = decompose(curve, min_prominence_ml, min_prominence_frac)
    pairs = result.pairs
    diagnostics = {"n_limbs": float(len(pairs)), "fell_back": False,
                   "selector_is_limb": bool(result.selector_pair_is_limb),
                   "limb_amplitude_ml": np.nan, "limb_efs": [], "limb_sigmas": []}
    if not pairs:
        diagnostics["fell_back"] = True
        return np.asarray(edv_q, float), np.asarray(esv_q, float), diagnostics

    if arm == "mean":
        eds, ess = zip(*(limb_volumes(v_q, p) for p in pairs))
        diagnostics["limb_amplitude_ml"] = float(np.mean([p.amplitude for p in pairs]))
        return np.mean(eds, axis=0), np.mean(ess, axis=0), diagnostics

    if arm in ("mean_ef", "mean_ef_dominant"):
        if arm == "mean_ef_dominant":
            deepest = max(p.amplitude for p in pairs)
            pairs = [p for p in pairs if p.amplitude >= 0.5 * deepest]
        diagnostics["limb_amplitude_ml"] = float(np.mean([p.amplitude for p in pairs]))
        eds, ess = zip(*(limb_volumes(v_q, p) for p in pairs))
        per_limb = [ef_and_sigma(ed, es, taus) for ed, es in zip(eds, ess)]
        diagnostics["limb_efs"] = [float(ef) for ef, _ in per_limb]
        diagnostics["limb_sigmas"] = [float(sd) for _, sd in per_limb]
        return np.mean(eds, axis=0), np.mean(ess, axis=0), diagnostics

    chosen = min(pairs, key=lambda p: rank_key(p, arm, n_chunks))
    diagnostics["limb_amplitude_ml"] = float(chosen.amplitude)
    ed_q, es_q = limb_volumes(v_q, chosen)
    return ed_q, es_q, diagnostics


def study_arms(stem, group, v_q, edv, esv, starts, scores, taus, edv_true, esv_true,
               policy="min_sigma", arms=ARMS, min_prominence_ml=2.0,
               min_prominence_frac=0.10):
    """Every read-out arm under one fixed window policy, on identical candidates.

    The policy is resolved once from the *selector* EF and sigma, so all arms
    see exactly the same windows. Letting each arm reselect would confound the
    beat question with the window question.
    """
    if not (np.isfinite(edv_true) and np.isfinite(esv_true)
            and edv_true > 0 and 0 <= esv_true <= edv_true):
        raise ValueError("invalid reference EDV/ESV")
    v_q = np.asarray(v_q, dtype=float)
    edv, esv = np.asarray(edv, float), np.asarray(esv, float)
    predicted_ef, sigma = ef_and_sigma(edv, esv, taus)
    reference_ef = 100 * (1 - esv_true / edv_true)
    selected = select_windows(policy, starts, scores, sigma, predicted_ef, reference_ef)
    median = quantile_index(taus, 0.5)

    rows = []
    for arm in arms:
        per_window = [window_readout(v_q[i], edv[i], esv[i], taus, arm,
                                     min_prominence_ml, min_prominence_frac)
                      for i in selected]
        pooled_edv = np.mean([r[0] for r in per_window], axis=0)
        pooled_esv = np.mean([r[1] for r in per_window], axis=0)
        pooled_ef, pooled_sigma = ef_and_sigma(pooled_edv, pooled_esv, taus)
        diagnostics = [r[2] for r in per_window]
        if arm in ("mean_ef", "mean_ef_dominant"):
            # Beat-to-beat averaging: one EF per limb, pooled over every limb in
            # every selected window. Sigma is the mean of the per-limb sigmas --
            # no sqrt(K) shrinkage, matching the existing ensemble convention.
            efs = [ef for d in diagnostics for ef in d["limb_efs"]]
            sigmas = [sd for d in diagnostics for sd in d["limb_sigmas"]]
            if efs:
                pooled_ef, pooled_sigma = float(np.mean(efs)), float(np.mean(sigmas))
        row = {
            "stem": str(stem), "group_id": str(group), "policy": arm,
            "window_policy": policy, "n_candidates": len(starts),
            "n_selected": len(selected),
            "edv_true_ml": edv_true, "esv_true_ml": esv_true,
            "ef_true_pct": reference_ef,
            "edv_pred_ml": float(pooled_edv[median]), "esv_pred_ml": float(pooled_esv[median]),
            "ef_pred_pct": float(pooled_ef), "sigma_ef_pp": float(pooled_sigma),
            "ef_error_pp": float(pooled_ef - reference_ef),
            "abs_ef_error_pp": float(abs(pooled_ef - reference_ef)),
            "edv_error_ml": float(pooled_edv[median] - edv_true),
            "esv_error_ml": float(pooled_esv[median] - esv_true),
            "edv_abs_error_ml": float(abs(pooled_edv[median] - edv_true)),
            "esv_abs_error_ml": float(abs(pooled_esv[median] - esv_true)),
            "n_limbs": _nanmean([d["n_limbs"] for d in diagnostics]),
            "fell_back": bool(any(d["fell_back"] for d in diagnostics)),
            "selector_is_limb": _nanmean([d["selector_is_limb"] for d in diagnostics]),
            "limb_amplitude_ml": _nanmean([d["limb_amplitude_ml"] for d in diagnostics]),
            "quantile_crossing": bool(np.any(np.diff(pooled_edv) < 0)
                                      or np.any(np.diff(pooled_esv) < 0)),
            "ef_outside_physical_range": bool(pooled_ef < 0 or pooled_ef > 100),
        }
        # Same interval bookkeeping as ``study_policies`` so ``paired_summary``
        # consumes these rows unchanged. The EF intervals remain uncalibrated
        # Gaussian approximations built on the independent delta method.
        for nominal in (0.5, 0.9):
            suffix = str(int(100 * nominal))
            radius = norm.ppf((1 + nominal) / 2) * pooled_sigma
            row[f"ef_normal{suffix}_covered"] = bool(abs(pooled_ef - reference_ef) <= radius)
            row[f"ef_normal{suffix}_width_pp"] = float(2 * radius)
            lower = quantile_index(taus, (1 - nominal) / 2)
            upper = quantile_index(taus, (1 + nominal) / 2)
            for name, quantiles, target in (("edv", pooled_edv, edv_true),
                                            ("esv", pooled_esv, esv_true)):
                row[f"{name}_pi{suffix}_covered"] = bool(quantiles[lower] <= target <= quantiles[upper])
                row[f"{name}_pi{suffix}_width_ml"] = float(quantiles[upper] - quantiles[lower])
        rows.append(row)
    return pd.DataFrame(rows)
