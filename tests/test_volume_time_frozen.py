"""The volume-time consilience analysis is frozen; fail if it drifts.

The code that produced the reported numbers must be byte-identical to the
frozen record. If the analysis outputs are present locally, their VAL
selections must match the frozen ones. To change the analysis on purpose,
re-run it and re-freeze the record.
"""
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FROZEN = json.loads((REPO / "configs/analysis/volume_time_consilience.frozen.json").read_text())
OUT = REPO / "outputs/paper/volume_time_consilience"


@pytest.mark.parametrize("path", sorted(FROZEN["code_sha256"]))
def test_code_unchanged_since_freeze(path):
    digest = hashlib.sha256((REPO / path).read_bytes()).hexdigest()
    assert digest == FROZEN["code_sha256"][path], f"{path} changed after the analysis was frozen"


def test_segmentation_weights_pinned_in_script():
    text = (REPO / "scripts/segment_lv_area.py").read_text()
    assert FROZEN["segmentation_reference"]["sha256"] in text
    assert FROZEN["segmentation_reference"]["url"].split("/download/")[0] in text


@pytest.mark.skipif(not (OUT / "eval/report.json").exists(), reason="analysis outputs not present")
def test_local_outputs_match_frozen_selections():
    ev = json.loads((OUT / "eval/report.json").read_text())
    assert ev["selected_trajectory_config"] == FROZEN["trajectory_stitching"]["config"]
    assert ev["selected_point_config"] == FROZEN["point_stitching"]["config"]
    assert ev["reference"] == FROZEN["inference_geometry_reference"]
    timing = OUT / "event_timing/report.json"
    if timing.exists():
        et = json.loads(timing.read_text())
        assert et["prominence_selected_on_val"] == FROZEN["event_detector"]["prominence_floor_selected_on_val"]
