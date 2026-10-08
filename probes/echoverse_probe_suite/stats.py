"""Sample-weighted aggregation and bootstrap uncertainty for probe metrics.

Why per-sample values
---------------------
Probe metrics used to be averaged over mini-batches. With 205 validation studies
at batch size 16 the final batch holds 13, so a plain mean over batch means gives
those 13 studies 23% more weight each than the rest. Every suite therefore
returns one value per study, and aggregation happens once, here.

Why bootstrap intervals
-----------------------
The probe suite ranks encoders, and a ranking on 205 studies is worth little
without a statement of how much of the gap is sampling noise. Every reported
mean carries a percentile bootstrap interval resampled over studies, and
encoders are compared with a *paired* bootstrap over the same study set, which
removes the between-study variance that both encoders share and is far more
sensitive than comparing two independent intervals.

Overlapping marginal intervals do not imply a non-significant difference. Use
:func:`paired_bootstrap_diff` for the comparison, not the marginals.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

DEFAULT_N_BOOT = 10_000
DEFAULT_ALPHA = 0.05


def _as_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    return arr


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> Dict[str, float]:
    """Mean of *values* with a percentile bootstrap interval over studies.

    Args:
        values: One value per study.
        n_boot: Resamples. 10,000 gives a stable 95% interval to ~3 decimals.
        alpha: Two-sided level; 0.05 gives a 95% interval.
        seed: Resampling seed, so an interval is reproducible.

    Returns:
        ``mean``, ``ci_lo``, ``ci_hi``, ``se`` (bootstrap standard error),
        ``n``. Degenerate inputs (empty, or a single study) return the mean with
        a null interval rather than raising, so one thin stratum cannot abort a
        whole run.
    """
    arr = _as_1d(values)
    n = arr.size
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "se": float("nan"), "n": 0}
    mean = float(arr.mean())
    if n == 1:
        return {"mean": mean, "ci_lo": mean, "ci_hi": mean, "se": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(boot_means.std(ddof=1)),
        "n": int(n),
    }


def paired_bootstrap_diff(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap of ``mean(a) - mean(b)`` over a shared study set.

    Both inputs must be aligned study-for-study; the caller is responsible for
    that alignment (see :func:`align_by_stem`). Resampling studies rather than
    the two arms independently keeps each study's pair together, so the shared
    between-study variance cancels.

    Returns:
        ``diff``, ``ci_lo``, ``ci_hi``, ``p_two_sided`` (the bootstrap
        proportion of resamples whose difference falls on the opposite side of
        zero, doubled and clipped to 1), and ``n``.
    """
    arr_a, arr_b = _as_1d(a), _as_1d(b)
    if arr_a.size != arr_b.size:
        raise ValueError(
            f"Paired bootstrap needs aligned arms: got {arr_a.size} and {arr_b.size} "
            "values. Align them by study identifier first."
        )
    n = arr_a.size
    if n == 0:
        return {"diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p_two_sided": float("nan"), "n": 0}

    delta = arr_a - arr_b
    diff = float(delta.mean())
    if n == 1:
        return {"diff": diff, "ci_lo": diff, "ci_hi": diff,
                "p_two_sided": float("nan"), "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # Proportion of resamples on the far side of zero from the observed effect.
    tail = float((boot <= 0).mean()) if diff > 0 else float((boot >= 0).mean())
    p = min(1.0, 2.0 * tail)

    return {
        "diff": diff,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p,
        "n": int(n),
    }


def align_by_stem(
    a: Mapping[str, float],
    b: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Restrict two stem-keyed metric maps to their shared studies, in stem order."""
    shared = sorted(set(a) & set(b))
    return (
        np.array([a[s] for s in shared], dtype=float),
        np.array([b[s] for s in shared], dtype=float),
        shared,
    )


def summarise_per_sample(
    per_sample: Mapping[str, Sequence[float] | np.ndarray],
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
    prefix: str = "",
) -> Dict[str, float]:
    """Flatten a dict of per-study arrays into means with bootstrap intervals.

    Each input key ``k`` yields ``k``, ``k_ci_lo``, ``k_ci_hi`` and ``k_se``.
    The plain key holds the sample-weighted mean, so downstream code that only
    reads ``k`` keeps working.
    """
    out: Dict[str, float] = {}
    for key, values in per_sample.items():
        stats = bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed)
        name = f"{prefix}{key}"
        out[name] = stats["mean"]
        out[f"{name}_ci_lo"] = stats["ci_lo"]
        out[f"{name}_ci_hi"] = stats["ci_hi"]
        out[f"{name}_se"] = stats["se"]
        out[f"{name}_n"] = stats["n"]
    return out


def across_seed_summary(
    per_seed_means: Mapping[int, float],
    label: str = "",
) -> Dict[str, float]:
    """Mean and spread of a metric across probe-head seeds.

    Bootstrap intervals describe uncertainty from the finite study sample; this
    describes uncertainty from head initialisation and data order. Both belong
    in a ranking claim, and they are not interchangeable.
    """
    vals = np.asarray(list(per_seed_means.values()), dtype=float)
    prefix = f"{label}_" if label else ""
    if vals.size == 0:
        return {}
    return {
        f"{prefix}seed_mean": float(vals.mean()),
        f"{prefix}seed_sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        f"{prefix}seed_min": float(vals.min()),
        f"{prefix}seed_max": float(vals.max()),
        f"{prefix}n_seeds": int(vals.size),
    }


def rank_encoders(
    per_encoder: Mapping[str, Mapping[str, float]],
    metric: str,
    higher_is_better: bool,
    reference: Optional[str] = None,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 0,
) -> list[Dict[str, object]]:
    """Rank encoders on *metric*, each compared to a reference by paired bootstrap.

    Args:
        per_encoder: ``encoder_id -> {stem: value}`` for one metric.
        metric: Name recorded on each row.
        higher_is_better: Sort direction.
        reference: Encoder to compare against. Defaults to the best-scoring one,
            which makes every other row read as "how far behind, and is the gap
            distinguishable from noise".

    Returns:
        Rows ordered best first, each with the encoder's mean and interval and,
        where a reference is available, the paired difference against it.
    """
    marginals = {
        enc: bootstrap_ci(list(vals.values()), n_boot=n_boot, alpha=alpha, seed=seed)
        for enc, vals in per_encoder.items()
    }
    order = sorted(marginals, key=lambda e: marginals[e]["mean"], reverse=higher_is_better)
    if reference is None and order:
        reference = order[0]

    rows: list[Dict[str, object]] = []
    for rank, enc in enumerate(order, start=1):
        row: Dict[str, object] = {
            "rank": rank,
            "encoder_id": enc,
            "metric": metric,
            "mean": marginals[enc]["mean"],
            "ci_lo": marginals[enc]["ci_lo"],
            "ci_hi": marginals[enc]["ci_hi"],
            "n": marginals[enc]["n"],
            "reference": reference,
        }
        if reference is not None and enc != reference:
            arm, ref, shared = align_by_stem(per_encoder[enc], per_encoder[reference])
            diff = paired_bootstrap_diff(arm, ref, n_boot=n_boot, alpha=alpha, seed=seed)
            row.update({
                "diff_vs_reference": diff["diff"],
                "diff_ci_lo": diff["ci_lo"],
                "diff_ci_hi": diff["ci_hi"],
                "diff_p_two_sided": diff["p_two_sided"],
                "diff_n_paired": diff["n"],
                "distinguishable": bool(diff["ci_lo"] > 0 or diff["ci_hi"] < 0),
            })
        rows.append(row)
    return rows
