"""ED/ES label builder on a synthetic VolumeTracings/FileList pair."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_ed_es_labels import build  # noqa: E402

COLUMNS = ["stem", "NumFrames", "Split", "EF", "ESV", "EDV", "EDFrame", "ESFrame",
           "ED_area_proxy", "ES_area_proxy", "n_traced_frames", "ED_in_range",
           "ES_in_range", "ED_before_ES", "Delta_frames_ES_minus_ED"]


def _discs(stem: str, frame: int, half_width: float, n: int = 21):
    """n horizontal chords of equal width over y in [30, 80]: a rectangle."""
    return [{"FileName": f"{stem}.avi", "X1": 56.0 - half_width, "Y1": y,
             "X2": 56.0 + half_width, "Y2": y, "Frame": frame}
            for y in np.linspace(30.0, 80.0, n)]


def _inputs():
    rows = []
    # A: ED (wide) before ES (narrow).
    rows += _discs("A", 10, 20.0) + _discs("A", 25, 10.0)
    # B: ES traced first; ED frame lies beyond the video length.
    rows += _discs("B", 3, 8.0) + _discs("B", 70, 15.0)
    # C: one frame has too few discs, leaving a single valid traced frame.
    rows += _discs("C", 5, 20.0) + _discs("C", 20, 10.0, n=10)
    # D: traced but absent from FileList.
    rows += _discs("D", 1, 20.0) + _discs("D", 9, 10.0)
    tracings = pd.DataFrame(rows)
    filelist = pd.DataFrame([
        {"FileName": "A", "EF": 50.0, "ESV": 40.0, "EDV": 80.0,
         "NumberOfFrames": 60, "Split": "TRAIN"},
        {"FileName": "B", "EF": 60.0, "ESV": 20.0, "EDV": 50.0,
         "NumberOfFrames": 50, "Split": "VAL"},
        {"FileName": "C", "EF": 55.0, "ESV": 30.0, "EDV": 66.0,
         "NumberOfFrames": 40, "Split": "TEST"},
    ])
    return tracings, filelist


def test_labels_from_area_proxy():
    df = build(*_inputs())
    assert list(df.columns) == COLUMNS
    # C (one valid traced frame) and D (not in FileList) are dropped; rows are
    # ordered by ED_area_proxy, so B (half-width 15) precedes A (half-width 20).
    assert df["stem"].tolist() == ["B", "A"]
    a, b = df.set_index("stem").loc["A"], df.set_index("stem").loc["B"]

    assert (a.EDFrame, a.ESFrame) == (10, 25)
    assert (b.EDFrame, b.ESFrame) == (70, 3)
    # 21 chords of width 2*hw spaced 2.5 px apart; the one-sided end spacing is
    # also 2.5, so the proxy is 2*hw * 21 * 2.5.
    np.testing.assert_allclose(a.ED_area_proxy, 40.0 * 52.5)
    np.testing.assert_allclose(a.ES_area_proxy, 20.0 * 52.5)
    assert a.n_traced_frames == 2

    assert bool(a.ED_in_range) and bool(a.ES_in_range) and bool(a.ED_before_ES)
    assert not bool(b.ED_in_range) and bool(b.ES_in_range)
    assert not bool(b.ED_before_ES)
    assert a.Delta_frames_ES_minus_ED == 15 and b.Delta_frames_ES_minus_ED == -67
    assert (a.NumFrames, a.Split, a.EF) == (60, "TRAIN", 50.0)
    for c in ("EDFrame", "ESFrame", "n_traced_frames", "Delta_frames_ES_minus_ED"):
        assert df[c].dtype == np.int64


def test_cli_writes_csv(tmp_path):
    tracings, filelist = _inputs()
    vt, fl = tmp_path / "VolumeTracings.csv", tmp_path / "FileList.csv"
    tracings.to_csv(vt, index=False)
    filelist.to_csv(fl, index=False)
    out = tmp_path / "labels.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_ed_es_labels.py"),
                    "--volume_tracings", str(vt), "--filelist", str(fl),
                    "--out", str(out)], check=True, capture_output=True)
    text = out.read_text().splitlines()
    assert text[0] == ",".join(COLUMNS)
    assert text[2].startswith("A,60,TRAIN,50.0,40.0,80.0,10,25,")
    assert text[2].endswith(",2,True,True,True,15")
