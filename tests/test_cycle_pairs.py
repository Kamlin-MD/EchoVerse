"""Cycle-pair derivation: turning points, candidate limbs, match classes, nulls.

Every curve here is written out by hand so the expected answer is arguable from
the numbers alone. The two-beat curve is the workhorse: peaks at chunks 6 and 12,
troughs at 9 and 15, so the beat length is 6 chunks and there are exactly two
descending limbs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from echoverse_mae.inference.cycles import (  # noqa: E402
    MATCH_CLASSES,
    MAXIMUM,
    MINIMUM,
    _prominence,
    alternate,
    classify_match,
    combinatorial_null,
    decompose,
    estimate_period,
    find_extrema,
)

# Rises to a peak at 6, then two full beats of length 6. Only ONE interval
# between interior maxima, so it has no admissible period.
TWO_BEAT = np.array([40, 44, 48, 52, 56, 60, 64, 54, 44, 34, 44, 54, 64, 54, 44, 34],
                    dtype=float)

# Three interior maxima at 4, 7, 10 and troughs at 6, 9, 12: two intervals of
# three chunks, so a period is admissible. Chunks 0-3 rise monotonically into
# the first peak, so (1, 3) is one period before a limb without being a limb.
THREE_BEAT = np.array([30, 40, 50, 60, 70, 50, 35, 70, 50, 35, 70, 50, 35, 45, 55, 65],
                      dtype=float)


def test_two_beat_curve_gives_two_descending_limbs():
    result = decompose(TWO_BEAT, min_prominence=2.0, min_prominence_frac=0.10)

    assert [(e.chunk, e.kind) for e in result.extrema] == [
        (0, MINIMUM), (6, MAXIMUM), (9, MINIMUM), (12, MAXIMUM), (15, MINIMUM)
    ]
    assert [(p.ed_chunk, p.es_chunk) for p in result.pairs] == [(6, 9), (12, 15)]
    assert all(p.amplitude == 30.0 for p in result.pairs)


def test_amplitude_ranking_puts_the_deepest_limb_first():
    curve = TWO_BEAT.copy()
    curve[12:] = [70, 55, 40, 25]  # second beat now the deeper excursion
    result = decompose(curve, 2.0, 0.10)

    assert [(p.ed_chunk, p.es_chunk) for p in result.pairs] == [(12, 15), (6, 9)]
    assert result.pairs[0].amplitude == 45.0


def test_position_ranking_ignores_amplitude():
    curve = TWO_BEAT.copy()
    curve[12:] = [70, 55, 40, 25]
    result = decompose(curve, 2.0, 0.10, rank_by="position")

    assert [p.ed_chunk for p in result.pairs] == [6, 12]


def test_prominence_gate_removes_ripple_but_keeps_the_beat():
    curve = TWO_BEAT.copy()
    curve[8] = 55.0  # a 1 mL wobble partway down the first limb

    gated = decompose(curve, min_prominence=2.0, min_prominence_frac=0.0)
    assert [(p.ed_chunk, p.es_chunk) for p in gated.pairs] == [(6, 9), (12, 15)]

    ungated = decompose(curve, min_prominence=0.0, min_prominence_frac=0.0)
    assert len(ungated.pairs) == 3, "without a gate the wobble invents a limb"


def test_relative_and_absolute_gates_are_both_needed():
    small = TWO_BEAT / 100.0  # a 0.3 mL excursion: real shape, tiny amplitude
    assert decompose(small, min_prominence=2.0, min_prominence_frac=0.0).pairs == []
    assert len(decompose(small, min_prominence=0.0, min_prominence_frac=0.10).pairs) == 2


def test_plateau_yields_one_turning_point_at_its_centre():
    curve = np.array([10, 20, 30, 30, 30, 20, 10, 20, 30, 20, 10, 5, 10, 20, 30, 20],
                     dtype=float)
    extrema = find_extrema(curve, 1.0, 0.0)
    plateau = [e for e in extrema if e.plateau_len > 1]

    assert len(plateau) == 1
    assert (plateau[0].chunk, plateau[0].kind, plateau[0].plateau_len) == (3, MAXIMUM, 3)


def test_flat_curve_turns_over_nowhere():
    assert find_extrema(np.full(16, 42.0), 0.0, 0.0) == []
    assert decompose(np.full(16, 42.0)).pairs == []


def test_monotone_curves_and_the_boundary_flag():
    falling = np.linspace(80, 20, 16)
    pairs = decompose(falling, 2.0, 0.10).pairs
    assert [(p.ed_chunk, p.es_chunk) for p in pairs] == [(0, 15)]
    assert pairs[0].boundary_anchored, "both ends are set by the window, not the curve"

    rising = np.linspace(20, 80, 16)
    assert decompose(rising, 2.0, 0.10).pairs == [], "a rising ramp holds no systole"


def test_alternate_keeps_the_stronger_of_two_adjacent_same_kind_extrema():
    result = decompose(TWO_BEAT, 2.0, 0.10)
    maxima = [e for e in result.extrema if e.kind == MAXIMUM]
    collapsed = alternate(maxima)

    assert len(collapsed) == 1
    assert collapsed[0].chunk == 6, "equal values keep the earlier chunk"


def test_selector_pair_can_straddle_two_beats():
    # Tallest peak in the first beat, deepest trough in the second: the
    # argmax/argmin readout pairs across beats, so it is not a limb.
    curve = np.array([40, 44, 48, 52, 56, 60, 70, 55, 45, 40, 45, 52, 60, 50, 40, 30],
                     dtype=float)
    result = decompose(curve, 2.0, 0.10)

    assert (int(np.argmax(curve)), int(np.argmin(curve))) == (6, 15)
    assert not result.selector_pair_is_limb
    assert result.selector_pair_index is None

    matched = decompose(TWO_BEAT, 2.0, 0.10)
    assert matched.selector_pair_is_limb
    assert matched.selector_pair_index == 0


@pytest.mark.parametrize("label,expected,rank", [
    ((6, 9), "solid", 1),      # the top-ranked limb
    ((12, 15), "derived", 2),  # a real limb, but not the first
    ((6, 14), "half", 1),      # ED only
    ((2, 5), "none", None),    # neither event, at any rank or beat
    # One beat early, but this curve has a single inter-peak interval, so there
    # is no admissible period to shift by and the study is not classified on it.
    ((0, 3), "none", None),
])
def test_match_classes_on_the_two_beat_curve(label, expected, rank):
    result = decompose(TWO_BEAT, 2.0, 0.10)
    match = classify_match(result, *label, tolerance=0)

    assert match["match_class"] == expected
    assert match["match_rank"] == rank
    assert match["match_class"] in MATCH_CLASSES


def test_phase_shift_needs_two_intervals_and_records_the_beat():
    """A wrong-beat match is only claimed where a period rests on two intervals."""
    result = decompose(THREE_BEAT, 2.0, 0.10)

    assert result.period.admissible, result.period.reason
    assert (result.period.chunks, result.period.n_intervals) == (3.0, 2)
    assert [(p.ed_chunk, p.es_chunk) for p in result.pairs] == [(4, 6), (7, 9), (10, 12)]

    match = classify_match(result, 1, 3, tolerance=0)
    assert match["match_class"] == "phase_shifted"
    assert match["beat_offset"] == -1


def test_a_single_interval_is_not_a_period():
    """Beats are not repeats, so one peak-to-peak gap is one measurement."""
    period = decompose(TWO_BEAT, 2.0, 0.10).period

    assert period.chunks == 6.0, "the raw estimate is still reported"
    assert not period.admissible
    assert "need 2" in period.reason


def test_boundary_maxima_do_not_enter_the_period():
    """An edge maximum is placed by the truncation, so it is not a beat marker."""
    # Interior maxima at 4, 7, 10; the rise at the end makes chunk 15 a maximum.
    extrema = find_extrema(THREE_BEAT, 2.0, 0.10)
    edge = [e for e in extrema if e.kind == MAXIMUM and e.at_boundary]
    assert edge, "this curve is supposed to end on an edge maximum"

    assert estimate_period(extrema).chunks == 3.0, "spacing from interior maxima only"


def test_period_outside_the_plausible_band_is_inadmissible():
    """A 3-chunk 'period' is a 250 bpm heart rate at stride 2: it is ripple."""
    extrema = find_extrema(THREE_BEAT, 2.0, 0.10)

    assert estimate_period(extrema, bounds=(5.0, 18.75)).admissible is False
    assert estimate_period(extrema, bounds=(2.5, 9.4)).admissible is True


def test_period_reports_beat_to_beat_variability():
    """cv is reported, never thresholded: a variable rhythm is not a defect."""
    irregular = np.array([70, 50, 35, 70, 50, 35, 45, 70, 50, 40, 35, 45, 70, 50, 40, 35],
                         dtype=float)
    period = decompose(irregular, 2.0, 0.10).period

    assert period.n_intervals >= 2
    assert period.cv > 0.0


def test_half_match_names_the_event_it_found():
    result = decompose(TWO_BEAT, 2.0, 0.10)
    assert classify_match(result, 6, 14, tolerance=0)["matched_event"] == "ED"
    assert classify_match(result, 2, 9, tolerance=0)["matched_event"] == "ES"


def test_tolerance_promotes_a_near_miss_to_solid():
    result = decompose(TWO_BEAT, 2.0, 0.10)
    assert classify_match(result, 7, 10, tolerance=0)["match_class"] != "solid"
    assert classify_match(result, 7, 10, tolerance=1)["match_class"] == "solid"


def test_degenerate_is_reported_not_dropped():
    match = classify_match(decompose(np.full(16, 42.0)), 6, 9, tolerance=1)

    assert match["match_class"] == "degenerate"
    assert match["n_candidates"] == 0
    assert match["match_rank"] is None


def test_excluding_boundary_pairs_can_empty_the_candidate_set():
    result = decompose(np.linspace(80, 20, 16), 2.0, 0.10)

    assert classify_match(result, 0, 15, tolerance=0)["match_class"] == "solid"
    stricter = classify_match(result, 0, 15, tolerance=0, allow_boundary=False)
    assert stricter["match_class"] == "degenerate"


def test_a_label_with_ed_after_es_can_never_match_a_limb():
    result = decompose(TWO_BEAT, 2.0, 0.10)
    match = classify_match(result, 9, 6, tolerance=0)

    assert match["match_class"] not in ("solid", "derived")
    assert combinatorial_null(16, 9, 6, 0, 2) == 0.0


def test_combinatorial_null_counts_ordered_pairs_exactly():
    # 16 chunks give 120 ordered pairs; exactly one of them is (5, 8).
    assert combinatorial_null(16, 5, 8, 0, 1) == pytest.approx(1 / 120)
    # At one chunk of slack, 3 ED options x 3 ES options, all correctly ordered.
    assert combinatorial_null(16, 5, 8, 1, 1) == pytest.approx(9 / 120)
    # Two independent candidates.
    assert combinatorial_null(16, 5, 8, 0, 2) == pytest.approx(1 - (1 - 1 / 120) ** 2)
    assert combinatorial_null(16, 5, 8, 0, 0) == 0.0


def test_null_rises_with_the_candidate_count():
    values = [combinatorial_null(16, 5, 8, 1, k) for k in range(1, 6)]
    assert values == sorted(values)
    assert values[-1] > 2 * values[0], "enumerating candidates alone should not produce hits"


def test_prominence_matches_scipy_for_interior_peaks():
    signal_module = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(0)

    for _ in range(50):
        curve = rng.normal(size=16) * 10.0
        peaks, _ = signal_module.find_peaks(curve)
        if not len(peaks):
            continue
        expected, _, _ = signal_module.peak_prominences(curve, peaks)
        for peak, reference in zip(peaks, expected):
            ours = _prominence(curve, int(peak), int(peak), float(curve[peak]), 0.0)
            assert ours == pytest.approx(reference)


def test_curve_must_be_one_dimensional_and_finite():
    with pytest.raises(ValueError):
        find_extrema(np.zeros((2, 16)))
    with pytest.raises(ValueError):
        find_extrema(np.array([1.0, np.nan, 3.0]))
    with pytest.raises(ValueError):
        decompose(TWO_BEAT, rank_by="nonsense")
    with pytest.raises(ValueError):
        classify_match(decompose(TWO_BEAT), 6, 9, tolerance=-1)


# --------------------------------------------------------------------------
# The candidate table this analysis reads
# --------------------------------------------------------------------------

CANDIDATE_TABLES = [
    ROOT / "data" / "echonet_dynamic" / name
    for name in ("probe_candidates_split_honest.csv", "probe_candidates_relaxed.csv")
]


@pytest.mark.parametrize("table", CANDIDATE_TABLES, ids=lambda p: p.stem)
def test_candidate_rows_reproduce_their_own_window_geometry(table):
    """The window is rebuilt from the row, and must land where the row says.

    A table built under a different sampler would otherwise show up as an
    unexplained loss of match rate rather than as an error.
    """
    if not table.exists():
        pytest.skip(f"{table.name} not present")
    from eval_cycle_pairs import candidate_window, check_row_geometry

    rows = pd.read_csv(table)
    problems = [
        (row.stem, check_row_geometry(row, candidate_window(row.start_idx, row.stride)))
        for row in rows.itertuples(index=False)
    ]
    failures = [(stem, reason) for stem, reason in problems if reason]
    assert not failures, f"{len(failures)} rows disagree, first: {failures[:3]}"
