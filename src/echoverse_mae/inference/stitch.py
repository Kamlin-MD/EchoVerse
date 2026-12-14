"""Stitch per-window latent volume curves into one clip-length volume-time curve.

Why this exists
---------------
The encoder sees 32 sampled frames at a time and emits a 16-point latent volume
curve, one value per tubelet. The claim under test is that this curve behaves as
an analogue of the volume-time graph. A 32-frame window holds at most a beat or
two, so to compare against a frame-level reference (the EchoNet-Dynamic
segmentation area, or the traced ED/ES frames) the window curves have to be laid
back onto the clip's own frame axis and combined where they overlap.

Design choices, and why
-----------------------
* **A tubelet stands at the midpoint of the frames it covers.** This is the same
  convention as :func:`echoverse_mae.inference.windows.tubelet_midpoints`, so a
  stitched curve and every earlier localisation result agree on which source
  frame a chunk means.
* **Each window is linearly interpolated between its own tubelet midpoints**
  before combination. At frame stride ``s`` the midpoints are ``2s`` frames
  apart; with dense window starts, other windows supply real samples at the
  in-between frames, so interpolation only fills what no window sampled.
  Windows are never extrapolated beyond their first and last midpoint.
* **Combination is a parameter, not a decision made here.** ``mean`` is plain
  overlap-averaging; ``taper`` down-weights frames near a window's edge, where the
  encoder has context on one side only (an overlap-add taper); ``median`` is the
  robust alternative. The sweep chooses among them on VAL.
* **The across-window spread is returned alongside the curve.** If the latent
  curve really tracks volume, overlapping windows should agree on a frame's value
  whatever position that frame takes inside each window; the spread measures that
  directly and is reported, not used for selection.
* **Uncovered frames are NaN.** The first and last ``~s/2`` frames of a clip lie
  outside every window's midpoint range. Callers that need a value there must say
  so explicitly (see :func:`value_at`), and are told when they did.

Nothing in this module runs the model; it is pure numpy so it can be swept over
cached window outputs on the CPU.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from echoverse_mae.data.finetune_dataset import compute_span

AGGREGATIONS = ("mean", "taper", "median")


def dense_starts(T: int, frame_stride: int, L: int = 32) -> List[int]:
    """Every admissible window start at ``frame_stride``; empty if none fits."""
    span = compute_span(frame_stride, L)
    if span > T:
        return []
    return list(range(0, T - span + 1))


def subsample_starts(starts: Sequence[int], step: int) -> List[int]:
    """Starts spaced ``step`` frames apart from the first, always keeping the last.

    Keeping the last start mirrors
    :func:`echoverse_mae.inference.windows.generate_strided_windows`, so the clip's
    tail is covered at every step size rather than only when it divides evenly.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    starts = sorted(int(s) for s in starts)
    if not starts:
        return []
    chosen = [s for s in starts if (s - starts[0]) % step == 0]
    if chosen[-1] != starts[-1]:
        chosen.append(starts[-1])
    return chosen


def window_midpoints(start: int, frame_stride: int, L: int = 32,
                     tubelet_t: int = 2) -> np.ndarray:
    """Source-frame midpoint of each tubelet of a window (float, may be x.5)."""
    indices = start + frame_stride * np.arange(L)
    return indices.reshape(-1, tubelet_t).mean(axis=1)


def _taper(frames: np.ndarray, lo: float, hi: float, pad: float) -> np.ndarray:
    """Triangular weight peaking at the window centre, strictly positive at its edges."""
    centre = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) + pad
    return np.clip(1.0 - np.abs(frames - centre) / half, 1e-6, None)


def stitch(curves: np.ndarray, starts: Sequence[int], frame_stride: int, T: int,
           aggregation: str = "mean", L: int = 32,
           tubelet_t: int = 2) -> Dict[str, np.ndarray]:
    """Combine window curves onto the clip's frame axis.

    Args:
        curves: ``(n_windows, n_tubelets)`` latent volumes in mL, one row per start.
        starts: first source frame of each window.
        frame_stride: sampling stride inside every window.
        T: number of frames in the clip.
        aggregation: one of :data:`AGGREGATIONS`.

    Returns:
        ``v`` (T,) stitched curve, NaN where no window reaches; ``n_cover`` (T,)
        number of windows contributing to each frame; ``spread`` (T,) the
        across-window standard deviation at each frame (NaN below two windows).
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
    curves = np.asarray(curves, dtype=np.float64)
    starts = list(starts)
    if curves.ndim != 2 or curves.shape[0] != len(starts):
        raise ValueError("curves must be (n_windows, n_tubelets) with one start each")

    n_win = len(starts)
    frames = np.arange(T, dtype=np.float64)
    samples = np.full((n_win, T), np.nan)
    weights = np.zeros((n_win, T))
    pad = tubelet_t * frame_stride / 2.0

    for w, start in enumerate(starts):
        mid = window_midpoints(int(start), frame_stride, L, tubelet_t)
        lo, hi = mid[0], mid[-1]
        inside = (frames >= lo) & (frames <= hi)
        if not inside.any():
            continue
        f = frames[inside]
        samples[w, inside] = np.interp(f, mid, curves[w])
        weights[w, inside] = 1.0 if aggregation != "taper" else _taper(f, lo, hi, pad)

    covered = np.isfinite(samples)
    n_cover = covered.sum(axis=0)
    v = np.full(T, np.nan)
    ok = n_cover > 0

    if aggregation == "median":
        v[ok] = np.nanmedian(samples[:, ok], axis=0)
    else:
        num = np.where(covered, samples * weights, 0.0).sum(axis=0)
        den = weights.sum(axis=0)
        v[ok] = num[ok] / den[ok]

    spread = np.full(T, np.nan)
    multi = n_cover > 1
    if multi.any():
        spread[multi] = np.nanstd(samples[:, multi], axis=0, ddof=1)
    return {"v": v, "n_cover": n_cover, "spread": spread}


def value_at(curve: np.ndarray, frame: int) -> Tuple[float, bool]:
    """Curve value at a source frame, taking the nearest covered frame if needed.

    Returns ``(value, extrapolated)``; ``extrapolated`` is True when the frame
    itself was uncovered, so a caller can report or exclude those cases.
    """
    curve = np.asarray(curve, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(curve))
    if finite.size == 0:
        return float("nan"), True
    frame = int(frame)
    if 0 <= frame < curve.size and np.isfinite(curve[frame]):
        return float(curve[frame]), False
    nearest = finite[np.argmin(np.abs(finite - frame))]
    return float(curve[nearest]), True


def best_lag_correlation(x: np.ndarray, y: np.ndarray, max_lag: int,
                         min_overlap: int = 16) -> Tuple[int, float]:
    """Lag (frames) maximising Pearson r between ``x[t]`` and ``y[t + lag]``.

    Positive lag means ``y`` trails ``x``. Only frames where both are finite are
    used at each lag; lags with fewer than ``min_overlap`` such frames are skipped.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    best: Tuple[int, float] = (0, float("nan"))
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = x[: x.size - lag], y[lag:]
        else:
            a, b = x[-lag:], y[: y.size + lag]
        r = pearson(a, b, min_overlap)
        if np.isfinite(r) and (not np.isfinite(best[1]) or r > best[1]):
            best = (lag, r)
    return best


def pearson(a: np.ndarray, b: np.ndarray, min_overlap: int = 16) -> float:
    """Pearson r over jointly finite entries; NaN if too few or either is constant."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_overlap:
        return float("nan")
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def spearman(a: np.ndarray, b: np.ndarray, min_overlap: int = 16) -> float:
    """Spearman rho over jointly finite entries (average ranks for ties)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_overlap:
        return float("nan")
    return pearson(_rank(a[m]), _rank(b[m]), min_overlap)


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    ranks[order] = np.arange(x.size, dtype=np.float64)
    # average ties
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def local_extremum_offset(curve: np.ndarray, frame: int, radius: int,
                          kind: str = "max") -> Optional[int]:
    """Offset from ``frame`` to the curve's max (or min) within ``±radius`` frames."""
    curve = np.asarray(curve, dtype=np.float64)
    lo, hi = max(0, frame - radius), min(curve.size, frame + radius + 1)
    seg = curve[lo:hi]
    if not np.isfinite(seg).any():
        return None
    idx = np.nanargmax(seg) if kind == "max" else np.nanargmin(seg)
    return int(lo + idx - frame)
