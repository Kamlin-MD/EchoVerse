"""Cohort-level statistics shared by the summary scripts.

EF is derived from paired volumes, discrimination is scored on the predicted
continuous EF, and confidence intervals are percentile bootstraps that can
resample whole clusters (patients) rather than rows.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

HF_EF_THRESHOLD = 50.0
"""Reduced-EF threshold, in percent. Discrimination is reported for EF < 50%."""


def ef_from_volumes(edv: np.ndarray, esv: np.ndarray) -> np.ndarray:
    """EF in percent from paired volumes, with non-positive EDV excluded."""
    edv = np.asarray(edv, dtype=float)
    esv = np.asarray(esv, dtype=float)
    out = np.full(edv.shape, np.nan)
    ok = edv > 0
    out[ok] = 100.0 * (edv[ok] - esv[ok]) / edv[ok]
    return out


def roc_auc_hf(ef_true: np.ndarray, ef_pred: np.ndarray,
               threshold: float = HF_EF_THRESHOLD) -> float:
    """AUC for ``EF < threshold``, scoring with the predicted EF reversed.

    The label is the reference EF below the threshold; the score is
    ``-EF_pred``. This measures discrimination by the predicted continuous EF;
    no model is trained on the binary target.
    """
    from sklearn.metrics import roc_auc_score

    ef_true = np.asarray(ef_true, dtype=float)
    ef_pred = np.asarray(ef_pred, dtype=float)
    ok = np.isfinite(ef_true) & np.isfinite(ef_pred)
    label = (ef_true[ok] < threshold).astype(int)
    if label.min() == label.max():
        return float("nan")
    return float(roc_auc_score(label, -ef_pred[ok]))


def bootstrap_ci(statistic, *arrays, n_boot: int = 2000, seed: int = 42,
                 groups: Optional[np.ndarray] = None,
                 ci: float = 0.95) -> Tuple[float, float, float]:
    """Percentile CI for any statistic of aligned arrays.

    ``groups`` resamples whole clusters rather than rows. On MIMIC a patient
    contributes several studies, so resampling studies independently would
    understate the interval width.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = float(statistic(*arrays))

    draws = np.empty(n_boot)
    if groups is None:
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            draws[b] = statistic(*[a[idx] for a in arrays])
    else:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        index_of = {g: np.flatnonzero(groups == g) for g in unique}
        for b in range(n_boot):
            picked = rng.choice(unique, size=unique.size, replace=True)
            idx = np.concatenate([index_of[g] for g in picked])
            draws[b] = statistic(*[a[idx] for a in arrays])

    tail = (1.0 - ci) / 2.0
    lo, hi = np.nanpercentile(draws, [tail * 100, (1 - tail) * 100])
    return point, float(lo), float(hi)
