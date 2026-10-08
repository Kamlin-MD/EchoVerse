"""The window-shift equivariance test, checked against generators of known behaviour.

The claim the script rests on is arithmetic: shift a window by a whole number of
chunks and a chunk index shifts by exactly that many chunks, so the *original
frame* a detected event names is unchanged. Chunk ``k`` of a window starting at
``s`` with stride ``r`` covers sampled frames ``s+2kr`` and ``s+(2k+1)r``, whose
midpoint is ``(2s + (4k+1)r) / 2``. Shifting by ``c`` chunks means ``delta =
2cr``, and the same event lands in chunk ``k-c``, whose midpoint is
``(2(s+2cr) + (4(k-c)+1)r) / 2`` -- the same number.

So two generators have known answers, and both are exercised here:

    equivariant   a chunk's value is the mean of an underlying frame signal over
                  the frames that chunk covers. Recovered frames must agree
                  *exactly* inside the overlap.
    window-locked a chunk's value depends only on its index in the input, not on
                  the video. Recovered frames must disagree by exactly the shift.

If the first test ever fails, the geometry is wrong and every equivariance number
is wrong with it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from echoverse_mae.inference.windows import tubelet_to_frame  # noqa: E402
from eval_cycle_shift_equivariance import (  # noqa: E402
    comparable,
    inset_overlap,
    match_limbs,
    shifted_window,
    window_limbs,
)

L, TUBELET_T = 32, 2


def underlying(frame: np.ndarray, period: float = 45.0, phase: float = 7.0) -> np.ndarray:
    """A smooth volume-like signal over original frames."""
    return 90.0 + 25.0 * np.cos(2.0 * np.pi * (frame - phase) / period)


def period_for(stride: int) -> float:
    """A period giving each window about two beats, whatever the stride.

    The geometry claim does not depend on the period, but the *test* needs a
    limb inside the inset overlap to compare. A 32-frame window at stride 1
    spans 32 original frames, which at 50 fps is less than one real beat, so a
    fixed period would leave nothing to compare there -- an artefact of the
    fixture, not of the code under test.
    """
    return 14.0 * stride


def equivariant_curve(indices, **kwargs) -> np.ndarray:
    """A chunk is the mean of the signal over the frames it covers."""
    idx = np.asarray(indices, dtype=float)
    return np.array([underlying(idx[TUBELET_T * k: TUBELET_T * k + TUBELET_T],
                                **kwargs).mean()
                     for k in range(len(idx) // TUBELET_T)])


def window_locked_curve(indices, **kwargs) -> np.ndarray:
    """A chunk's value depends on its index in the input, not on the video."""
    n = len(indices) // TUBELET_T
    return underlying(np.arange(n, dtype=float) * 4.0, **kwargs)


def _views(stride, delta, curve_fn, n_frames=400, base_start=50):
    """Comparable limbs for a base window and its shifted copy."""
    base = [base_start + i * stride for i in range(L)]
    moved = shifted_window(base, delta, n_frames)
    assert moved is not None
    span = inset_overlap(base, moved, stride)
    period = period_for(stride)
    left = comparable(window_limbs(curve_fn(base, period=period), base, 2.0, 0.10), span)
    right = comparable(window_limbs(curve_fn(moved, period=period), moved, 2.0, 0.10),
                       span)
    return left, right, span


@pytest.mark.parametrize("stride", [1, 2, 4])
@pytest.mark.parametrize("chunk_shift", [-2, -1, 1, 2])
def test_whole_chunk_shift_recovers_identical_frames(stride, chunk_shift):
    delta = chunk_shift * TUBELET_T * stride
    left, right, _ = _views(stride, delta, equivariant_curve)
    chunk_frames = TUBELET_T * stride

    matched, _, _ = match_limbs(left, right, 2.0 * chunk_frames)
    assert matched, "the overlap should contain a comparable limb"
    # The claim under test: where a limb is comparable in both views, the
    # original frames it names are identical -- not close, identical. Limbs
    # comparable in only one view are a separate matter, see the test below.
    for a, b in matched:
        assert a["ed_frame"] == b["ed_frame"], (stride, chunk_shift, a, b)
        assert a["es_frame"] == b["es_frame"], (stride, chunk_shift, a, b)


def test_a_plateau_reaching_the_edge_is_comparable_in_one_view_only():
    """The one asymmetry a whole-chunk shift can still produce.

    A trough sitting on a flat run is an interior minimum while the run has a
    higher chunk beyond it, and boundary-anchored once the shift slides that run
    onto the window edge -- from there the curve cannot say whether the trough
    continues past the window. The frames the two views name are still
    identical; the limb is simply evidence in one view and not the other.

    The script charges this to the model, in ``unmatched_limb_frac``. That is
    the conservative direction and it is deliberate: better to under-state
    equivariance than to quietly drop the inconvenient limbs.
    """
    stride, chunk_shift = 2, -1
    delta = chunk_shift * TUBELET_T * stride
    left, right, _ = _views(stride, delta, equivariant_curve)

    assert len(left) == 2 and len(right) == 1, (left, right)
    matched, unmatched_base, unmatched_moved = match_limbs(left, right,
                                                           2.0 * TUBELET_T * stride)
    assert len(matched) == 1 and (unmatched_base, unmatched_moved) == (1, 0)
    assert matched[0][0]["ed_frame"] == matched[0][1]["ed_frame"]


@pytest.mark.parametrize("stride", [2, 4])
def test_window_locked_detector_disagrees_by_exactly_the_shift(stride):
    """The contrast the script reports must be reachable by a real failure mode."""
    delta = 1 * TUBELET_T * stride
    left, right, _ = _views(stride, delta, window_locked_curve)

    matched, _, _ = match_limbs(left, right, 4.0 * TUBELET_T * stride)
    assert matched
    # Every limb sits at the same chunk index in both views, so every recovered
    # frame moved with the window by exactly the shift.
    assert all(abs(a["ed_frame"] - b["ed_frame"]) == delta for a, b in matched), matched


def test_half_chunk_shift_disagrees_only_by_quantisation():
    """A half-chunk shift cannot recover the identical frame, by construction."""
    stride = 4
    left, right, _ = _views(stride, stride, equivariant_curve)  # half a chunk
    chunk_frames = TUBELET_T * stride

    matched, _, _ = match_limbs(left, right, 2.0 * chunk_frames)
    assert matched
    assert all(abs(a["ed_frame"] - b["ed_frame"]) <= chunk_frames / 2
               for a, b in matched), matched


def test_a_limb_with_an_edge_extremum_is_not_comparable():
    """The defect that made an earlier version compare two different limbs.

    A limb whose minimum sits on the window edge has that end placed by the
    truncation, so it is excluded even when its maximum is genuinely interior
    and inside the overlap.
    """
    span = (0.0, 100.0)
    interior = {"rank": 1, "ed_frame": 20, "es_frame": 30, "boundary": False,
                "amplitude": 30.0}
    edge = {"rank": 2, "ed_frame": 60, "es_frame": 70, "boundary": True,
            "amplitude": 25.0}
    outside = {"rank": 3, "ed_frame": 90, "es_frame": 120, "boundary": False,
               "amplitude": 25.0}

    assert comparable([interior, edge, outside], span) == [interior]


def test_an_unmatched_limb_is_counted_not_paired():
    """Beyond tolerance a limb stays unmatched rather than pairing with any other."""
    a = {"rank": 1, "ed_frame": 20, "es_frame": 30, "boundary": False, "amplitude": 30.0}
    b = {"rank": 1, "ed_frame": 80, "es_frame": 90, "boundary": False, "amplitude": 30.0}

    matched, unmatched_base, unmatched_moved = match_limbs([a], [b], tolerance=8.0)
    assert matched == [] and (unmatched_base, unmatched_moved) == (1, 1)

    matched, unmatched_base, unmatched_moved = match_limbs([a], [b], tolerance=100.0)
    assert len(matched) == 1 and (unmatched_base, unmatched_moved) == (0, 0)


def test_matching_is_one_to_one():
    """Two base limbs cannot both claim the same shifted limb."""
    base = [{"rank": 1, "ed_frame": 20, "es_frame": 30, "boundary": False,
             "amplitude": 30.0},
            {"rank": 2, "ed_frame": 24, "es_frame": 34, "boundary": False,
             "amplitude": 28.0}]
    moved = [{"rank": 1, "ed_frame": 21, "es_frame": 31, "boundary": False,
              "amplitude": 30.0}]

    matched, unmatched_base, unmatched_moved = match_limbs(base, moved, tolerance=16.0)
    assert len(matched) == 1
    assert matched[0][0]["ed_frame"] == 20, "the closest pairing wins"
    assert (unmatched_base, unmatched_moved) == (1, 0)


def test_chunk_midpoint_algebra_holds_for_every_chunk():
    """The identity the whole test rests on, stated directly."""
    for stride in (1, 2, 3, 4):
        for chunk_shift in (-3, -1, 1, 3):
            base = [10 + i * stride for i in range(L)]
            delta = chunk_shift * TUBELET_T * stride
            moved = [f + delta for f in base]
            for k in range(L // TUBELET_T):
                j = k - chunk_shift
                if not 0 <= j < L // TUBELET_T:
                    continue
                assert (tubelet_to_frame(k, base, TUBELET_T)
                        == tubelet_to_frame(j, moved, TUBELET_T))


def test_overlap_is_inset_by_one_chunk_at_each_end():
    stride = 4
    base = [0 + i * stride for i in range(L)]
    moved = shifted_window(base, 2 * TUBELET_T * stride, 400)
    low, high = inset_overlap(base, moved, stride)

    margin = TUBELET_T * stride
    assert low == max(base[0], moved[0]) + margin
    assert high == min(base[-1], moved[-1]) - margin
    assert low < high





def test_a_window_leaving_the_clip_is_reported_as_unfittable():
    base = [0 + i * 4 for i in range(L)]
    assert shifted_window(base, -8, 400) is None
    assert shifted_window(base, 8, base[-1] + 4) is None
    assert shifted_window(base, 8, 400) is not None
