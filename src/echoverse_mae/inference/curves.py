"""Keep temporal curve/selector pairs in their original source-frame windows."""
from __future__ import annotations

import numpy as np


def pack_window_curves(windows, temporal_stride, top_k, decode):
    """Pack ranked windows; missing slots are NaN and have source indices -1.

    A mean curve and mean selector are not a valid MIL pair. Each window must
    retain its own curve, weights and source indices for temporal localisation.
    """
    if not windows or len(windows) > top_k:
        raise ValueError("expected between one and top_k selected windows")
    shape = np.asarray(windows[0]["v_q"]).shape
    if len(shape) != 2:
        raise ValueError("expected a (quantiles, chunks) curve")
    curves = np.full((top_k, *shape), np.nan, dtype=np.float32)
    weights_ed = np.full_like(curves, np.nan)
    weights_es = np.full_like(curves, np.nan)
    starts = np.full(top_k, -1, dtype=np.int64)
    for index, window in enumerate(windows):
        values = [np.asarray(window[key]) for key in ("v_q", "w_ed", "w_es")]
        if any(value.shape != shape or not np.isfinite(value).all() for value in values):
            raise ValueError("each curve and selector must be finite and share a shape")
        curves[index] = decode(values[0])
        weights_ed[index], weights_es[index] = values[1:]
        starts[index] = window["start"]
    return {
        "window_v_latent_q_ml": curves,
        "window_w_ed": weights_ed,
        "window_w_es": weights_es,
        "window_starts": starts,
        "window_temporal_stride": np.int64(temporal_stride),
        "window_count": np.int64(len(windows)),
    }