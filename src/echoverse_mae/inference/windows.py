"""Temporal window enumeration and selector-entropy scoring for inference.

A study is longer than the encoder's 32-frame input and may span several cardiac
cycles, so inference tiles it into overlapping candidate windows and ranks them by
how sharply the MIL selector localises end-diastole and end-systole. Sampling
inside a window uses the same length-dependent stride as training, so a window is
the same kind of object the model was trained on; ``position_stride`` only moves
where the window starts.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np

from echoverse_mae.data.finetune_dataset import compute_span, get_stride


def generate_strided_windows(
    T: int,
    L: int = 32,
    position_stride: int = 16,
) -> List[Tuple[int, int, List[int]]]:
    """Enumerate candidate windows over a clip of ``T`` frames.

    Returns:
        ``(start_frame, temporal_stride, frame_indices)`` per window. Empty if no
        window fits.
    """
    temporal_stride = get_stride(T)
    span = compute_span(temporal_stride, L)

    # A stride chosen for the corpus can overshoot a short clip; fall back so the
    # window still fits rather than dropping the study.
    if span > T:
        temporal_stride = 1
        span = compute_span(temporal_stride, L)

    max_start = max(0, T - span)
    starts = list(range(0, max_start + 1, position_stride))
    if starts and starts[-1] != max_start:
        starts.append(max_start)

    windows = []
    for start in starts:
        # Even-align when the stride is even, matching training, so sampled
        # indices stay on the two-frame tubelet grid.
        if temporal_stride % 2 == 0:
            start -= start % 2
        indices = [start + i * temporal_stride for i in range(L)]
        if all(0 <= idx < T for idx in indices):
            windows.append((start, temporal_stride, indices))
    return windows


def tubelet_midpoints(indices: Sequence[int], tubelet_t: int = 2) -> np.ndarray:
    """Original-frame midpoint of each tubelet in a window.

    The encoder indexes tubelets of ``tubelet_t`` sampled frames, so a chunk has
    no single source frame. The midpoint is the representative used everywhere a
    chunk has to be compared with an annotated frame; at stride ``s`` a chunk
    covers ``tubelet_t * s`` original frames, which is the floor on any distance
    measured this way.
    """
    n = len(indices) // tubelet_t
    return np.array([
        (indices[tubelet_t * k] + indices[tubelet_t * k + tubelet_t - 1]) / 2.0
        for k in range(n)
    ])


def tubelet_to_frame(tubelet: int, indices: Sequence[int], tubelet_t: int = 2) -> int:
    """Representative original frame of one tubelet."""
    first = indices[tubelet_t * tubelet]
    last = indices[tubelet_t * tubelet + tubelet_t - 1]
    return (first + last) // 2


def frame_to_tubelet(frame: int, indices: Sequence[int],
                     tubelet_t: int = 2) -> Tuple[int, float]:
    """Nearest tubelet to an original frame, and the residual in frames.

    The residual is the resolution floor of the mapping, not an error of the
    model: a frame between two tubelet midpoints cannot be represented exactly.
    """
    midpoints = tubelet_midpoints(indices, tubelet_t)
    distances = np.abs(midpoints - float(frame))
    nearest = int(np.argmin(distances))
    return nearest, float(distances[nearest])


def compute_entropy_score(
    w_ed: np.ndarray,
    w_es: np.ndarray,
    med_idx: int = 2,
    return_components: bool = False,
) -> Union[float, Tuple[float, float, float]]:
    """Score a window by the sharpness of its ED/ES selector weights.

    Returns ``1 - mean(normalised entropy)`` over the two selectors, so higher is
    a more confident temporal localisation and the score is comparable across
    clip lengths.
    """
    w_ed_med = w_ed[med_idx] if w_ed.ndim == 2 else w_ed
    w_es_med = w_es[med_idx] if w_es.ndim == 2 else w_es

    max_entropy = np.log(len(w_ed_med))
    eps = 1e-12

    h_ed = -np.sum(w_ed_med * np.log(w_ed_med + eps)) / max_entropy
    h_es = -np.sum(w_es_med * np.log(w_es_med + eps)) / max_entropy
    score = 1.0 - (h_ed + h_es) / 2.0

    if return_components:
        return float(score), float(h_ed), float(h_es)
    return float(score)
