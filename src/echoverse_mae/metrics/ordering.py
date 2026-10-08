"""Structural validity of a volume read-out: ordering, sign, and derived EF.

The shared-coordinate MIL head cannot predict an end-diastolic volume below the
end-systolic volume of the same quantile index. That is a property of the
construction rather than something the loss asks for — see
``echoverse_mae.models.readout_ablation`` for the statement and its proof
sketch — and the functions here measure the property so the claim is checked on
real predictions instead of asserted.

Everything in this module is a deterministic count over predictions. It needs
no seed, no bootstrap and no held-out comparison to mean something: either an
arm emitted an inadmissible measurement or it did not. That makes it the one
part of the read-out comparison that a single training run can settle, which is
why it is reported first.

Three kinds of inadmissibility are separated, because they have different
clinical readings:

``ordering``   EDV_q < ESV_q. The ventricle is predicted to be smaller at
               end-diastole than at end-systole, which is not a measurement
               error of degree but a statement that cannot be true.
``sign``       a predicted volume at or below zero. Possible for any arm that
               regresses in a z-scored coordinate without a positivity
               constraint, including the proposed one.
``ef_domain``  a derived EF outside [0, 1). For the proposed head this can only
               come from a non-positive EDV, since ordering is guaranteed.

A rate of zero is reported as zero rather than omitted: "no violations" is the
result for the reference arm and it has to be visible in the table.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

# Below this the EF denominator is unusable and the ratio is not reported as a
# number. Matches the 1e-8 guard the evaluators use, expressed in millilitres.
MIN_EDV_ML = 1e-6


def _as_2d(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2:
        raise ValueError(f"expected quantiles shaped (N,) or (N,Q), got {q.shape}")
    return q


def ordering_statistics(
    edv_q: np.ndarray,
    esv_q: np.ndarray,
    taus: Optional[np.ndarray] = None,
    median_idx: Optional[int] = None,
) -> Dict[str, float]:
    """How often, and by how much, a prediction has EDV below ESV.

    Rates are reported two ways, because they answer different questions:
    per *quantile level* (how much of the predicted distribution is
    inadmissible) and per *study* (how many reports a clinician would receive
    containing an impossible pair). A study counts as violating if any quantile
    level does.

    ``median_idx`` selects the level the point estimate comes from; with
    ``taus`` given it defaults to the index of 0.5.
    """
    edv = _as_2d(edv_q)
    esv = _as_2d(esv_q)
    if edv.shape != esv.shape:
        raise ValueError(f"shape mismatch: EDV {edv.shape} vs ESV {esv.shape}")

    if median_idx is None and taus is not None:
        hits = np.where(np.isclose(np.asarray(taus, dtype=float), 0.5))[0]
        median_idx = int(hits[0]) if hits.size else edv.shape[1] // 2
    if median_idx is None:
        median_idx = edv.shape[1] // 2

    gap = edv - esv  # >= 0 is admissible
    violating = gap < 0.0
    finite = np.isfinite(gap)

    n_levels = int(finite.sum())
    n_studies = int(edv.shape[0])
    study_violates = np.any(violating & finite, axis=1)

    out: Dict[str, float] = {
        "n_studies": n_studies,
        "n_quantile_levels": n_levels,
        "ordering_violation_rate_levels": float(violating[finite].mean()) if n_levels else float("nan"),
        "ordering_violation_rate_studies": float(study_violates.mean()) if n_studies else float("nan"),
        "n_studies_violating": int(study_violates.sum()),
        "ordering_violation_rate_median": float(
            (gap[:, median_idx] < 0.0)[np.isfinite(gap[:, median_idx])].mean()
        ) if n_studies else float("nan"),
        "median_idx": int(median_idx),
        # Magnitude matters separately from rate: a 0.2 mL crossing is a
        # numerically indistinguishable pair, a 40 mL crossing is a different
        # failure. Both are inadmissible; only the second is also absurd.
        "ordering_gap_min_ml": float(np.nanmin(gap)) if n_levels else float("nan"),
        "ordering_gap_mean_ml": float(np.nanmean(gap)) if n_levels else float("nan"),
    }
    if violating[finite].any():
        mag = -gap[violating & finite]
        out["ordering_violation_mean_magnitude_ml"] = float(mag.mean())
        out["ordering_violation_max_magnitude_ml"] = float(mag.max())
        out["ordering_violation_p95_magnitude_ml"] = float(np.percentile(mag, 95))
    else:
        out["ordering_violation_mean_magnitude_ml"] = 0.0
        out["ordering_violation_max_magnitude_ml"] = 0.0
        out["ordering_violation_p95_magnitude_ml"] = 0.0
    return out


def sign_statistics(edv_q: np.ndarray, esv_q: np.ndarray) -> Dict[str, float]:
    """Non-positive predicted volumes, which no arm's structure rules out."""
    edv = _as_2d(edv_q)
    esv = _as_2d(esv_q)
    stats: Dict[str, float] = {}
    for name, arr in (("edv", edv), ("esv", esv)):
        finite = np.isfinite(arr)
        bad = (arr <= 0.0) & finite
        stats[f"{name}_nonpositive_rate_levels"] = (
            float(bad[finite].mean()) if finite.any() else float("nan")
        )
        stats[f"{name}_nonpositive_rate_studies"] = float(np.any(bad, axis=1).mean())
        stats[f"{name}_min_ml"] = float(np.nanmin(arr)) if finite.any() else float("nan")
    return stats


def ef_domain_statistics(
    ef_pred: np.ndarray,
    lo: float = 0.0,
    hi: float = 1.0,
) -> Dict[str, float]:
    """Derived or predicted EF outside the interval it is defined on.

    EF is a fraction here, matching the evaluators. An EF-only arm regresses in
    a z-scored coordinate and so can leave [0, 1) directly; a volume arm can
    only leave it through its components.
    """
    ef = np.asarray(ef_pred, dtype=np.float64).ravel()
    finite = np.isfinite(ef)
    out_of_domain = ((ef < lo) | (ef >= hi)) & finite
    return {
        "ef_out_of_domain_rate": float(out_of_domain[finite].mean()) if finite.any() else float("nan"),
        "n_ef_out_of_domain": int(out_of_domain.sum()),
        "ef_negative_rate": float(((ef < 0.0) & finite)[finite].mean()) if finite.any() else float("nan"),
        "ef_min": float(np.nanmin(ef)) if finite.any() else float("nan"),
        "ef_max": float(np.nanmax(ef)) if finite.any() else float("nan"),
        "n_ef_non_finite": int((~finite).sum()),
    }


def ef_from_volume_quantiles(
    edv_q: np.ndarray,
    esv_q: np.ndarray,
    median_idx: int,
) -> np.ndarray:
    """EF as the ratio of median volumes, the manuscript's point estimate.

    Returns NaN where EDV is too small to divide by, rather than a large
    number: a study whose EDV prediction collapsed has no EF, and silently
    emitting one would put an arbitrary value into every downstream mean.
    """
    edv = _as_2d(edv_q)[:, median_idx]
    esv = _as_2d(esv_q)[:, median_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        ef = np.where(edv > MIN_EDV_ML, (edv - esv) / edv, np.nan)
    return ef


def validity_report(
    edv_q: Optional[np.ndarray],
    esv_q: Optional[np.ndarray],
    ef_pred: Optional[np.ndarray] = None,
    taus: Optional[np.ndarray] = None,
    median_idx: Optional[int] = None,
) -> Dict[str, float]:
    """Every structural check that applies to the arm that produced these.

    An arm with no component volumes passes ``edv_q=None``; it then gets the EF
    domain check alone, and the absence of the others is itself part of the
    result — ordering cannot be checked on a model that never states the two
    quantities whose order is in question.
    """
    report: Dict[str, float] = {}
    if edv_q is not None and esv_q is not None:
        report.update(ordering_statistics(edv_q, esv_q, taus=taus, median_idx=median_idx))
        report.update(sign_statistics(edv_q, esv_q))
        report["components_reported"] = True
        if ef_pred is None:
            idx = report["median_idx"]
            ef_pred = ef_from_volume_quantiles(edv_q, esv_q, int(idx))
    else:
        report["components_reported"] = False
        report["ordering_checkable"] = False
    if ef_pred is not None:
        report.update(ef_domain_statistics(ef_pred))
    return report


def soft_extremum_pair(v: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """The proposed head's pooling, in NumPy, for checking the ordering claim.

    ``v`` is (..., T). Returns the soft-max and soft-min pooled values. Kept
    here rather than in the test so the property can also be checked against a
    trained model's ``v_q`` output during analysis, not only on random inputs.
    """
    v = np.asarray(v, dtype=np.float64)
    a = float(alpha)
    def _pool(sign: float) -> np.ndarray:
        z = sign * a * v
        z = z - z.max(axis=-1, keepdims=True)  # stabilise before exponentiating
        w = np.exp(z)
        w = w / w.sum(axis=-1, keepdims=True)
        return (w * v).sum(axis=-1)
    return _pool(+1.0), _pool(-1.0)
