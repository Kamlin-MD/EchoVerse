"""Tracing-mask builder on a synthetic VolumeTracings table."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_tracing_masks import build  # noqa: E402


def _disc_rows(stem: str, frame: int, half_width: float, cx: float = 56.0):
    """A stack of horizontal chords: a rectangle of the given half-width."""
    return [{"FileName": f"{stem}.avi", "X1": cx - half_width, "Y1": y,
             "X2": cx + half_width, "Y2": y, "Frame": frame}
            for y in np.linspace(30.0, 80.0, 21)]


def _write_inputs(tmp_path: Path):
    rows, files = [], []
    # Study A: the earlier traced frame is the larger one (ED first).
    rows += _disc_rows("STUDY_A", 10, 20.0) + _disc_rows("STUDY_A", 40, 10.0)
    files.append({"FileName": "STUDY_A", "NumberOfFrames": 63, "Split": "TRAIN"})
    # Study B: the later traced frame is the larger one (ES first).
    rows += _disc_rows("STUDY_B", 0, 8.0) + _disc_rows("STUDY_B", 62, 18.0)
    files.append({"FileName": "STUDY_B", "NumberOfFrames": 63, "Split": "VAL"})
    # Study C: too short for a 32-frame clip; never a candidate.
    rows += _disc_rows("STUDY_C", 2, 15.0) + _disc_rows("STUDY_C", 10, 9.0)
    files.append({"FileName": "STUDY_C", "NumberOfFrames": 20, "Split": "TEST"})
    vt, fl = tmp_path / "VolumeTracings.csv", tmp_path / "FileList.csv"
    pd.DataFrame(rows).to_csv(vt, index=False)
    pd.DataFrame(files).to_csv(fl, index=False)
    return vt, fl


def test_builds_expected_archives(tmp_path):
    vt, fl = _write_inputs(tmp_path)
    out = tmp_path / "masks"
    written = build(vt, fl, out, n_select=10, seed=42)
    assert sorted(written) == ["STUDY_A", "STUDY_B"]
    assert sorted(p.stem for p in out.glob("*.npz")) == ["STUDY_A", "STUDY_B"]

    pos = np.linspace(0, 62, 32)
    expected = {"STUDY_A": (10, 40), "STUDY_B": (62, 0)}
    for stem, (ed_orig, es_orig) in expected.items():
        with np.load(out / f"{stem}.npz") as z:
            assert sorted(z.files) == ["frame_ed", "frame_ed_original", "frame_es",
                                       "frame_es_original", "masks"]
            masks = z["masks"]
            assert masks.dtype == np.uint8 and masks.shape == (32, 112, 112)
            for k in ("frame_ed", "frame_es", "frame_ed_original", "frame_es_original"):
                assert z[k].dtype == np.int64 and z[k].shape == ()
            assert int(z["frame_ed_original"]) == ed_orig
            assert int(z["frame_es_original"]) == es_orig
            t_ed, t_es = int(z["frame_ed"]), int(z["frame_es"])
            assert t_ed == int(np.argmin(np.abs(pos - ed_orig)))
            assert t_es == int(np.argmin(np.abs(pos - es_orig)))
            assert masks[t_ed].sum() > masks[t_es].sum() > 0
            others = np.delete(masks, [t_ed, t_es], axis=0)
            assert others.sum() == 0
