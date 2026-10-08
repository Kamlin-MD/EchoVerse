"""Window containment in scripts/eval_temporal_localisation.py."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_temporal_localisation.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("eval_temporal_localisation", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(start, stride, ed, es, ed_diff=0, es_diff=0):
    return {"ent_win_start": start, "ent_win_stride": stride,
            "ed_frame_gt": ed, "es_frame_gt": es,
            "ent_win_ed_tub_diff": ed_diff, "ent_win_es_tub_diff": es_diff}


def test_both_window_ends_are_inclusive(module):
    # stride 2 from frame 10: the window samples frames 10, 12, ..., 72.
    rows = pd.DataFrame([_row(10, 2, 10, 72)])
    out = module.window_containment(rows, window_frames=32)
    assert out["ent_win_both_in_window_frac"] == 1.0


def test_annotation_past_the_last_sampled_frame_is_outside(module):
    rows = pd.DataFrame([_row(10, 2, 10, 73), _row(10, 2, 9, 40)])
    out = module.window_containment(rows, window_frames=32)
    assert out["ent_win_both_in_window_frac"] == 0.0
    assert out["ent_win_ed_in_window_frac"] == 0.5
    assert out["ent_win_es_in_window_frac"] == 0.5


def test_exact_match_requires_the_annotation_inside_the_window(module):
    rows = pd.DataFrame([
        _row(0, 1, 5, 20, ed_diff=0, es_diff=1),    # ED exact, ES one tubelet off
        _row(0, 1, 40, 20, ed_diff=0, es_diff=0),   # ED outside: not exact
    ])
    out = module.window_containment(rows, window_frames=32)
    assert out["ent_win_ed_exact_in_window_frac"] == 0.5
    assert out["ent_win_es_exact_in_window_frac"] == 0.5
    assert out["n_studies"] == 2
