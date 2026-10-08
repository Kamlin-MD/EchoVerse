from __future__ import annotations
import numpy as np

# NumPy 2.0 removed ``np.trapz`` and added ``np.trapezoid``. Resolve once, at
# import, with a short-circuit: ``getattr(np, "trapezoid", np.trapz)`` evaluates
# its default eagerly, so it raises AttributeError on exactly the NumPy versions
# the fallback exists for.
_TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def crps_from_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> float:
    """
    Approximate CRPS via quantile loss integral:
      CRPS(F,y) = 2 * ∫_0^1 ρ_τ(y - q_τ) dτ
    With discrete taus, we approximate integral using trapezoidal rule.

    y:   (N,) true values
    q:   (N,Q) predicted quantiles
    taus:(Q,) quantile levels
    """
    y = y.reshape(-1, 1)
    taus = taus.reshape(1, -1)

    e = y - q  # (N,Q)
    rho = np.maximum(taus * e, (taus - 1.0) * e)  # pinball per tau
    # integrate over tau dimension using trapezoidal rule
    tau_vec = taus.flatten()
    integral = _TRAPEZOID(rho, x=tau_vec, axis=1)  # (N,)
    return float(2.0 * integral.mean())


def sharpness_from_quantiles(q: np.ndarray, taus: np.ndarray) -> dict:
    """
    Compute sharpness (prediction interval width) — GT-free.
    
    Sharpness = mean width of prediction intervals.
    Narrower intervals = sharper predictions (more confident).
    
    This is the GT-free component of WIS that can be used during inference
    to assess predictive uncertainty without ground truth.
    
    Args:
        q: (N, Q) predicted quantiles
        taus: (Q,) quantile levels (must include pairs like 0.05/0.95, 0.25/0.75)
    
    Returns:
        dict with sharpness metrics:
            - sharpness_90: mean width of 90% PI (q95 - q05)
            - sharpness_50: mean width of 50% PI (q75 - q25)
            - sharpness_90_per_sample: (N,) per-sample 90% PI width
            - sharpness_50_per_sample: (N,) per-sample 50% PI width
    """
    # Use np.isclose to handle floating point precision issues
    def find_tau_idx(target: float) -> int:
        matches = np.where(np.isclose(taus, target, atol=1e-3))[0]
        return int(matches[0]) if len(matches) > 0 else -1
    
    result = {}
    
    # Find tau indices using float-tolerant matching
    i05 = find_tau_idx(0.05)
    i95 = find_tau_idx(0.95)
    i25 = find_tau_idx(0.25)
    i75 = find_tau_idx(0.75)
    
    # 90% PI: q0.95 - q0.05
    if i05 >= 0 and i95 >= 0:
        w90 = q[:, i95] - q[:, i05]
        result["sharpness_90"] = float(np.mean(w90))
        result["sharpness_90_std"] = float(np.std(w90))
        result["sharpness_90_per_sample"] = w90.astype(np.float32)
    
    # 50% PI: q0.75 - q0.25
    if i25 >= 0 and i75 >= 0:
        w50 = q[:, i75] - q[:, i25]
        result["sharpness_50"] = float(np.mean(w50))
        result["sharpness_50_std"] = float(np.std(w50))
        result["sharpness_50_per_sample"] = w50.astype(np.float32)
    
    return result


def dispersion_from_quantiles(q: np.ndarray, taus: np.ndarray) -> dict:
    """
    Compute dispersion metrics — GT-free measures of predictive uncertainty.
    
    Dispersion captures how spread out the quantile predictions are.
    Higher dispersion = more uncertain prediction.
    
    Args:
        q: (N, Q) predicted quantiles
        taus: (Q,) quantile levels
    
    Returns:
        dict with dispersion metrics:
            - iqr: interquartile range (q75 - q25)
            - range_90: 90% range (q95 - q05)
            - median_pred: median prediction (q50)
            - rel_dispersion_90: ratio of 90% range to median (relative uncertainty)
    """
    # Use np.isclose to handle floating point precision issues
    def find_tau_idx(target: float) -> int:
        matches = np.where(np.isclose(taus, target, atol=1e-3))[0]
        return int(matches[0]) if len(matches) > 0 else -1
    
    i05 = find_tau_idx(0.05)
    i95 = find_tau_idx(0.95)
    i25 = find_tau_idx(0.25)
    i75 = find_tau_idx(0.75)
    i50 = find_tau_idx(0.50)
    
    result = {}
    
    # Median (point estimate)
    if i50 >= 0:
        result["median_pred"] = q[:, i50].astype(np.float32)
        result["median_pred_mean"] = float(np.mean(q[:, i50]))
    
    # IQR (interquartile range)
    if i25 >= 0 and i75 >= 0:
        iqr = q[:, i75] - q[:, i25]
        result["iqr"] = iqr.astype(np.float32)
        result["iqr_mean"] = float(np.mean(iqr))
    
    # 90% range
    if i05 >= 0 and i95 >= 0:
        r90 = q[:, i95] - q[:, i05]
        result["range_90"] = r90.astype(np.float32)
        result["range_90_mean"] = float(np.mean(r90))
        
        # Relative uncertainty (coefficient of dispersion)
        if i50 >= 0:
            median = q[:, i50]
            rel_disp = r90 / (median + 1e-8)
            result["rel_dispersion_90"] = rel_disp.astype(np.float32)
            result["rel_dispersion_90_mean"] = float(np.mean(rel_disp))
    
    return result


def wis_from_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> float:
    """
    Weighted Interval Score computed from symmetric central intervals implied by quantiles.

    With taus = [0.05,0.25,0.5,0.75,0.95], we have two central intervals:
      90%: [q0.05, q0.95], alpha=0.10
      50%: [q0.25, q0.75], alpha=0.50
    WIS = (1/(K+0.5)) * (0.5*|y-m| + Σ_k (α_k/2)*IS_{α_k})
    where IS includes width + penalties for misses.
    """
    tau_list = taus.tolist()
    # map tau -> column index
    idx = {t: i for i, t in enumerate(tau_list)}
    assert 0.5 in idx, "taus must include 0.5 for WIS"

    m = q[:, idx[0.5]]  # median
    abs_err = np.abs(y - m)

    intervals = []
    if 0.05 in idx and 0.95 in idx:
        intervals.append((0.10, q[:, idx[0.05]], q[:, idx[0.95]]))
    if 0.25 in idx and 0.75 in idx:
        intervals.append((0.50, q[:, idx[0.25]], q[:, idx[0.75]]))

    K = len(intervals)
    total = 0.5 * abs_err

    for alpha, lo, hi in intervals:
        width = hi - lo
        below = (y < lo).astype(np.float32)
        above = (y > hi).astype(np.float32)
        penalty = (2.0 / alpha) * ((lo - y) * below + (y - hi) * above)
        iscore = width + penalty
        total += (alpha / 2.0) * iscore

    wis = total / (K + 0.5)
    return float(np.mean(wis))
