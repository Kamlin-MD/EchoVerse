"""Candidate cardiac cycles read off a latent volume-time curve.

The fine-tuned model emits ``v_q``, a volume per temporal chunk, and pools it
with ``w_ed = softmax(alpha * v_q)`` and ``w_es = softmax(-alpha * v_q)``. Taking
the argmax of either selector is therefore *exactly* taking the global maximum
or minimum of the curve, and a single (global max, global min) pair is the only
localisation that readout can express.

That is too coarse for the window geometry in use. A 32-frame window sampled at
stride 4 spans 124 original frames -- several beats at any plausible heart rate --
so the curve holds several descending limbs, each a candidate systole. An
annotator traced one of them. The global extremum pair may straddle two
different beats, and a model that found a real cycle one beat away from the
traced one scores as badly as a model that found nothing.

This module decomposes the curve into its alternating extrema and enumerates
the descending limbs as candidate ``(ED, ES)`` pairs, so that a match can be
reported as one of a fixed set of outcomes -- the top-ranked pair matched, a
lower-ranked candidate matched, the right phase matched on the wrong beat, one
event matched, nothing matched, or the curve admitted no pair at all -- rather
than as a distance that silently conflates them.

Everything here is pure and deterministic: the curve goes in, candidate pairs
and a match class come out. Model loading, decoding and the null models live in
``scripts/eval_cycle_pairs.py``. Chunk indices, not frames, are the unit
throughout; one chunk is ``tubelet_t`` sampled frames, hence ``tubelet_t *
stride`` original frames, which is the resolution floor of any match reported
from here.

The reporting contract these outcomes feed is docs/temporal_analyses.md. It is
the part that matters: a candidate-derived match rate quoted without its
candidate-count distribution and its null is not interpretable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAXIMUM = "max"
MINIMUM = "min"

#: Exhaustive, mutually exclusive match outcomes, in precedence order. Every
#: study in the denominator lands in exactly one, so the fractions sum to 1.
MATCH_CLASSES = (
    "degenerate",     # the curve admitted no admissible ED-first pair at all
    "solid",          # the top-ranked candidate matched both events
    "derived",        # a lower-ranked candidate matched both events
    "phase_shifted",  # a candidate matched both events a whole beat away
    "half",           # exactly one of the two events matched
    "none",           # no candidate matched either event
)


@dataclass(frozen=True)
class Extremum:
    """One kept turning point of the curve.

    ``chunk`` is the centre of the flat run that produced it, rounded down.
    ``at_boundary`` marks a turning point that sits on chunk 0 or the last
    chunk, where the window edge -- not the curve -- decides the position.
    """

    chunk: int
    kind: str
    value: float
    prominence: float
    plateau_len: int
    at_boundary: bool


@dataclass(frozen=True)
class CyclePair:
    """A descending limb of the curve: one candidate ``(ED, ES)``.

    ``amplitude`` is the volume drop across the limb, in whatever unit the
    curve was in (mL once decoded). It is the default ranking key, on the view
    that the dominant beat in the window is the one with the largest excursion.
    """

    ed_chunk: int
    es_chunk: int
    ed_value: float
    es_value: float
    amplitude: float
    ed_prominence: float
    es_prominence: float
    boundary_anchored: bool


@dataclass(frozen=True)
class PeriodEstimate:
    """A beat length in chunks, with the evidence behind it.

    Successive beats are not repeats of one another, so a single peak-to-peak
    gap is one measurement of one interval and not "the period". ``admissible``
    is False unless the estimate rests on at least ``min_intervals`` intervals
    and falls inside the physiologically plausible band it was given, and
    ``reason`` says which test it failed. Anything that consumes a period must
    check ``admissible`` first.
    """

    chunks: Optional[float] = None
    n_intervals: int = 0
    cv: Optional[float] = None
    admissible: bool = False
    reason: str = "no interior maxima"


@dataclass
class CycleDecomposition:
    """Everything derived from one curve, before any comparison to a label."""

    extrema: List[Extremum] = field(default_factory=list)
    pairs: List[CyclePair] = field(default_factory=list)
    period: PeriodEstimate = field(default_factory=PeriodEstimate)
    selector_pair_index: Optional[int] = None
    selector_pair_is_limb: bool = False
    curve_range: float = 0.0

    @property
    def period_chunks(self) -> Optional[float]:
        """The raw estimate, admissible or not. Report it; do not compute on it."""
        return self.period.chunks


# --------------------------------------------------------------------------
# Turning points
# --------------------------------------------------------------------------

def _flat_runs(curve: np.ndarray, flat_tol: float) -> List[Tuple[int, int]]:
    """Maximal runs of near-equal samples, as inclusive ``(lo, hi)`` bounds.

    Each sample is compared with the value that *opened* the run rather than
    with its predecessor, so a slow ramp does not chain into one long "flat"
    run through repeated within-tolerance steps.
    """
    runs: List[Tuple[int, int]] = []
    lo = 0
    for i in range(1, len(curve)):
        if abs(curve[i] - curve[lo]) > flat_tol:
            runs.append((lo, i - 1))
            lo = i
    runs.append((lo, len(curve) - 1))
    return runs


def _run_kind(curve: np.ndarray, lo: int, hi: int) -> Optional[str]:
    """Whether a run turns the curve over, and which way.

    A run touching the array edge has one absent neighbour, and the absent side
    never blocks: an edge run is a maximum when its inward neighbour is lower
    and a minimum when it is higher. This admits the genuine case of a window
    that opens at end-diastole and descends -- 10% of the annotated ED chunks in
    the exact probe table are chunk 0 -- at the cost of also admitting a window
    that merely truncates a limb. The resulting pair is flagged
    ``boundary_anchored`` so the two can be separated in reporting.
    """
    n = len(curve)
    if lo == 0 and hi == n - 1:
        return None  # a wholly flat curve turns over nowhere
    value = float(curve[lo:hi + 1].mean())
    left = float(curve[lo - 1]) if lo > 0 else None
    right = float(curve[hi + 1]) if hi < n - 1 else None
    if (left is None or left < value) and (right is None or right < value):
        return MAXIMUM
    if (left is None or left > value) and (right is None or right > value):
        return MINIMUM
    return None  # a step partway up or down a monotone stretch


def _prominence(signal: np.ndarray, lo: int, hi: int, level: float,
                flat_tol: float) -> float:
    """Topographic prominence of the run ``[lo, hi]`` in ``signal``.

    ``signal`` is oriented so the run is a maximum (negate the curve for a
    minimum). Following the usual definition, a horizontal line is extended
    each way until it meets a higher sample or the array edge, and the base is
    the *higher* of the two intervals' minima -- so a small bump beside a deep
    valley scores small, which is the behaviour the prominence gate needs.

    One deliberate departure from ``scipy.signal.peak_prominences``: where the
    run sits on the array edge, that side's interval is empty, and scipy's rule
    would make the base the peak itself and the prominence zero. Here the empty
    side is skipped and the base comes from the side that exists. Without this
    every edge turning point would fail any prominence gate, and edge turning
    points are real -- see ``_run_kind``.
    """
    n = len(signal)

    left_min = np.inf
    j = lo - 1
    while j >= 0 and signal[j] <= level + flat_tol:
        left_min = min(left_min, float(signal[j]))
        j -= 1
    left_seen = lo > 0

    right_min = np.inf
    j = hi + 1
    while j < n and signal[j] <= level + flat_tol:
        right_min = min(right_min, float(signal[j]))
        j += 1
    right_seen = hi < n - 1

    bases = [m for m, seen in ((left_min, left_seen), (right_min, right_seen))
             if seen and np.isfinite(m)]
    if not bases:
        return 0.0
    return float(level - max(bases))


def find_extrema(curve: Sequence[float], min_prominence: float = 0.0,
                 min_prominence_frac: float = 0.0,
                 flat_tol: float = 1e-4) -> List[Extremum]:
    """Turning points of ``curve`` that clear both prominence gates.

    Two gates, and a turning point must clear both. ``min_prominence`` is
    absolute, in the curve's own unit, and removes ripple on a curve with
    little excursion. ``min_prominence_frac`` is a fraction of the curve's
    full range, and removes ripple that is small relative to a large
    excursion. Neither alone suffices: a flat curve makes the relative gate
    trivially passable, and a high-amplitude curve makes the absolute gate
    trivially passable.

    These two numbers are the only free parameters in the whole derivation, and
    the match rate moves with them. They must be fixed on data that is not the
    data being reported on, and the sensitivity of the result to them reported
    alongside it. ``scripts/eval_cycle_pairs.py`` sweeps them for exactly that.
    """
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 1:
        raise ValueError(f"expected a 1-D curve, got shape {curve.shape}")
    if len(curve) < 2 or not np.isfinite(curve).all():
        raise ValueError("a curve must have at least two finite samples")

    curve_range = float(curve.max() - curve.min())
    floor = max(float(min_prominence), float(min_prominence_frac) * curve_range)

    extrema: List[Extremum] = []
    for lo, hi in _flat_runs(curve, flat_tol):
        kind = _run_kind(curve, lo, hi)
        if kind is None:
            continue
        value = float(curve[lo:hi + 1].mean())
        signal = curve if kind == MAXIMUM else -curve
        level = value if kind == MAXIMUM else -value
        prominence = _prominence(signal, lo, hi, level, flat_tol)
        if prominence < floor:
            continue
        extrema.append(Extremum(
            chunk=lo + (hi - lo) // 2,
            kind=kind,
            value=value,
            prominence=prominence,
            plateau_len=hi - lo + 1,
            at_boundary=(lo == 0 or hi == len(curve) - 1),
        ))
    return extrema


def alternate(extrema: Sequence[Extremum]) -> List[Extremum]:
    """Collapse a run of same-kind turning points to the most extreme one.

    The prominence gate can delete the minimum separating two maxima, leaving
    two maxima adjacent in the sequence. Keeping both would invent a limb
    between them that the curve does not contain, so the weaker is dropped.
    Ties keep the earlier chunk, which makes the result independent of input
    order.
    """
    kept: List[Extremum] = []
    for item in sorted(extrema, key=lambda e: e.chunk):
        if kept and kept[-1].kind == item.kind:
            previous = kept[-1]
            better = (item.value > previous.value if item.kind == MAXIMUM
                      else item.value < previous.value)
            if better:
                kept[-1] = item
            continue
        kept.append(item)
    return kept


def estimate_period(extrema: Sequence[Extremum], min_intervals: int = 2,
                    bounds: Optional[Tuple[float, float]] = None) -> PeriodEstimate:
    """Beat length in chunks from the interior maximum-to-maximum spacings.

    Three deliberate restrictions, each of which was reached by looking at what
    the unrestricted version produced on real curves:

    **Interior maxima only.** A maximum on the window edge is placed by the
    truncation, not by the curve (see ``_run_kind``), so including it
    contaminates the spacing with an arbitrary distance.

    **At least ``min_intervals`` intervals.** Two maxima give one interval, and
    one interval is a single measurement of a single beat. Since beats are not
    repeats of one another, calling that "the period" and then computing integer
    multiples of it is not sound. The default of 2 is the weakest defensible
    requirement, not a comfortable one.

    **Inside ``bounds``.** A plausible band in chunks, which the caller derives
    from frame rate and sampling stride; outside it the "period" is ripple being
    read as a beat. Without bounds the check is skipped and the estimate is
    admissible on interval count alone.

    ``cv`` is the coefficient of variation of the intervals and summarises
    beat-to-beat variability. It is reported, never thresholded here:
    a variable rhythm is a property of the heart, not a defect of the estimate.
    """
    peaks = sorted(e.chunk for e in extrema if e.kind == MAXIMUM and not e.at_boundary)
    if len(peaks) < 2:
        return PeriodEstimate(reason=f"{len(peaks)} interior maxima, need 2")

    gaps = np.diff(peaks).astype(float)
    period = float(np.median(gaps))
    cv = float(gaps.std() / gaps.mean()) if gaps.mean() > 0 else None

    if len(gaps) < min_intervals:
        return PeriodEstimate(period, len(gaps), cv, False,
                              f"{len(gaps)} interval(s), need {min_intervals}")
    if bounds is not None and not (bounds[0] <= period <= bounds[1]):
        return PeriodEstimate(period, len(gaps), cv, False,
                              f"{period:.1f} chunks outside "
                              f"[{bounds[0]:.1f}, {bounds[1]:.1f}]")
    return PeriodEstimate(period, len(gaps), cv, True, "ok")


# --------------------------------------------------------------------------
# Candidate pairs
# --------------------------------------------------------------------------

def _pair_from(ed: Extremum, es: Extremum) -> CyclePair:
    return CyclePair(
        ed_chunk=ed.chunk,
        es_chunk=es.chunk,
        ed_value=ed.value,
        es_value=es.value,
        amplitude=ed.value - es.value,
        ed_prominence=ed.prominence,
        es_prominence=es.prominence,
        boundary_anchored=ed.at_boundary or es.at_boundary,
    )


def decompose(curve: Sequence[float], min_prominence: float = 0.0,
              min_prominence_frac: float = 0.0, flat_tol: float = 1e-4,
              rank_by: str = "amplitude", period_min_intervals: int = 2,
              period_bounds: Optional[Tuple[float, float]] = None,
              ) -> CycleDecomposition:
    """Full decomposition of one curve into ranked candidate cycles.

    Candidates are the *consecutive* (maximum, minimum) pairs of the alternating
    sequence -- the descending limbs. Enumerating all maximum/minimum pairs with
    the maximum first would instead give up to ``n_max * n_min`` candidates,
    most of them spanning intervals the curve rises through, and would inflate
    any hit rate for free. A descending limb is the object a systolic interval
    actually is.

    Ranking is by ``amplitude`` (largest volume drop first) or ``position``
    (earliest first). Amplitude is the default because the deepest limb is the
    best single guess at the beat an annotator would pick. Whichever is used,
    the rank-1 match rate and the match-at-any-rank rate must both be reported:
    the first alone hides the beat ambiguity, the second alone is uninterpretable
    without the candidate count.
    """
    if rank_by not in ("amplitude", "position"):
        raise ValueError(f"rank_by must be 'amplitude' or 'position', got {rank_by!r}")

    curve = np.asarray(curve, dtype=float)
    extrema = alternate(find_extrema(curve, min_prominence, min_prominence_frac, flat_tol))

    pairs = [
        _pair_from(extrema[i], extrema[i + 1])
        for i in range(len(extrema) - 1)
        if extrema[i].kind == MAXIMUM and extrema[i + 1].kind == MINIMUM
    ]
    if rank_by == "amplitude":
        pairs.sort(key=lambda p: (-p.amplitude, p.ed_chunk))
    else:
        pairs.sort(key=lambda p: p.ed_chunk)

    # The pair the deployed selector would report: argmax/argmin of the curve.
    # It is not always one of the limbs -- when it is not, the model's own
    # EDV/ESV readout is pooling across two different beats, which is worth
    # counting rather than hiding.
    global_max, global_min = int(np.argmax(curve)), int(np.argmin(curve))
    selector_index = next(
        (i for i, p in enumerate(pairs)
         if p.ed_chunk == global_max and p.es_chunk == global_min),
        None,
    )

    return CycleDecomposition(
        extrema=extrema,
        pairs=pairs,
        period=estimate_period(extrema, period_min_intervals, period_bounds),
        selector_pair_index=selector_index,
        selector_pair_is_limb=selector_index is not None,
        curve_range=float(curve.max() - curve.min()),
    )


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

def classify_match(decomposition: CycleDecomposition, ed_chunk: int, es_chunk: int,
                   tolerance: int = 0,
                   allow_boundary: bool = True) -> Dict[str, object]:
    """Compare ranked candidates with one annotated ``(ED, ES)`` chunk pair.

    Returns the class from :data:`MATCH_CLASSES`, the 1-based rank of the
    matching candidate, the signed chunk offsets of that candidate, and the beat
    offset when the match was a whole beat away.

    ``phase_shifted`` needs an *admissible* period (see :func:`estimate_period`:
    at least two intervals between interior maxima, inside a plausible band).
    Where no such period exists the study falls to ``half`` or ``none`` rather
    than being classified on a single beat's spacing, so the class is a floor on
    wrong-beat matches and never a ceiling. Nothing else in this module assumes
    the curve is periodic at all: a limb is a local object, so beat-to-beat
    variation in amplitude, duration or shape does not affect whether it is
    found.

    Annotated pairs with ED at or after ES in window-local time -- 1.2% of the
    exact probe table -- cannot match any descending limb and are scored here
    unchanged, so they can only fail. Dropping them would lift the headline by
    about a point for free. Report their count and their separate rate instead.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be a non-negative number of chunks")

    pairs = decomposition.pairs
    if not allow_boundary:
        pairs = [p for p in pairs if not p.boundary_anchored]

    result: Dict[str, object] = {
        "match_class": "degenerate",
        "match_rank": None,
        "ed_delta": None,
        "es_delta": None,
        "beat_offset": None,
        "n_candidates": len(pairs),
        "matched_event": None,
    }
    if not pairs:
        return result

    def hit(pair: CyclePair) -> Tuple[bool, bool]:
        return (abs(pair.ed_chunk - ed_chunk) <= tolerance,
                abs(pair.es_chunk - es_chunk) <= tolerance)

    for rank, pair in enumerate(pairs, start=1):
        ed_ok, es_ok = hit(pair)
        if ed_ok and es_ok:
            result.update(
                match_class="solid" if rank == 1 else "derived",
                match_rank=rank,
                ed_delta=pair.ed_chunk - ed_chunk,
                es_delta=pair.es_chunk - es_chunk,
                beat_offset=0,
            )
            return result

    # Right phase, wrong beat: the whole candidate sits an integer number of
    # beats from the annotation, both events displaced the same way.
    period = decomposition.period.chunks if decomposition.period.admissible else None
    if period and period > 0:
        for rank, pair in enumerate(pairs, start=1):
            for offset in _beat_offsets(pair, ed_chunk, es_chunk, period):
                shift = offset * period
                if (abs(pair.ed_chunk + shift - ed_chunk) <= tolerance
                        and abs(pair.es_chunk + shift - es_chunk) <= tolerance):
                    result.update(
                        match_class="phase_shifted",
                        match_rank=rank,
                        ed_delta=pair.ed_chunk - ed_chunk,
                        es_delta=pair.es_chunk - es_chunk,
                        beat_offset=int(offset),
                    )
                    return result

    for rank, pair in enumerate(pairs, start=1):
        ed_ok, es_ok = hit(pair)
        if ed_ok or es_ok:
            result.update(
                match_class="half",
                match_rank=rank,
                ed_delta=pair.ed_chunk - ed_chunk,
                es_delta=pair.es_chunk - es_chunk,
                matched_event="ED" if ed_ok else "ES",
            )
            return result

    best = min(pairs, key=lambda p: abs(p.ed_chunk - ed_chunk) + abs(p.es_chunk - es_chunk))
    result.update(match_class="none", ed_delta=best.ed_chunk - ed_chunk,
                  es_delta=best.es_chunk - es_chunk)
    return result


def _beat_offsets(pair: CyclePair, ed_chunk: int, es_chunk: int,
                  period: float) -> List[int]:
    """Whole-beat displacements worth testing for this pair, nearest first."""
    raw = ((ed_chunk - pair.ed_chunk) + (es_chunk - pair.es_chunk)) / (2.0 * period)
    candidates = {int(np.floor(raw)), int(np.ceil(raw)), int(round(raw))}
    return sorted((c for c in candidates if c != 0), key=abs)


# --------------------------------------------------------------------------
# The chance level a match rate has to beat
# --------------------------------------------------------------------------

def combinatorial_null(n_chunks: int, ed_chunk: int, es_chunk: int,
                       tolerance: int, n_candidates: int) -> float:
    """Chance that ``n_candidates`` uniform ordered chunk pairs hit this label.

    A pair is drawn uniformly from the ``C(n, 2)`` ordered chunk pairs ``i < j``
    and hits when both events fall within ``tolerance``. Combined across
    candidates as ``1 - (1 - p) ** n_candidates``.

    This is a sanity reference and nothing more. It assumes candidates are
    independent and positions uniform, and both are false: annotated ED clusters
    at the start of the window and near chunk 8, so a model biased toward those
    positions beats this null without carrying any phase information. The
    permutation null in ``scripts/eval_cycle_pairs.py`` is the one that controls
    for that, and it is the null a reported effect has to clear.

    Returns 0.0 where the label has ED at or after ES, since no ordered pair can
    ever hit it.
    """
    if n_candidates <= 0:
        return 0.0
    ed_options = [i for i in range(n_chunks) if abs(i - ed_chunk) <= tolerance]
    es_options = [j for j in range(n_chunks) if abs(j - es_chunk) <= tolerance]
    hits = sum(1 for i in ed_options for j in es_options if i < j)
    total = n_chunks * (n_chunks - 1) / 2
    probability = hits / total
    return float(1.0 - (1.0 - probability) ** n_candidates)
