"""The probe dataset builder is the reproducible route to encoder selection.

Encoder selection ran on a table of studies whose ED and ES frames both fall
inside one deterministic 32-frame window. Without a script that rebuilds it, the
probe results in the manuscript cannot be reproduced at all, so the construction
rules are pinned here: window-position search order, chunk arithmetic, the split
filter that decides whether held-out data reaches encoder selection, and a
partition that does not depend on input row order.

Runs on tracings built in the test: no licensed data.
"""
from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

from tests.conftest import run_script

N_DISCS = 20


def _tracing_rows(stem: str, frame: int, area_scale: float):
    """One frame's worth of Simpson discs, widest at ``area_scale``.

    Discs are evenly spaced down the long axis, so the area proxy is monotone in
    area_scale and the max/min-area frames are known in advance.
    """
    rows = []
    for i in range(N_DISCS):
        y = 10.0 + 4.0 * i
        half = area_scale * (10.0 + 5.0 * (1.0 - abs(i - N_DISCS / 2) / (N_DISCS / 2)))
        rows.append({"FileName": f"{stem}.avi", "X1": 56.0 - half, "Y1": y,
                     "X2": 56.0 + half, "Y2": y, "Frame": frame})
    return rows


@pytest.fixture(scope="module")
def echonet_like(tmp_path_factory):
    """A miniature EchoNet: known ED/ES frames, both reachable in some window."""
    root = tmp_path_factory.mktemp("probe_src")

    # (stem, n_frames, ed_frame, es_frame, split). Frame indices are even and
    # inside the first window so stride-2 sampling can land on them.
    studies = [
        ("STUDYTRAIN01", 100, 0, 20, "TRAIN"),
        ("STUDYTRAIN02", 100, 4, 24, "TRAIN"),
        ("STUDYTRAIN03", 100, 8, 28, "TRAIN"),
        ("STUDYTRAIN04", 100, 12, 32, "TRAIN"),
        ("STUDYVAL01", 100, 2, 22, "VAL"),
        ("STUDYVAL02", 100, 6, 26, "VAL"),
        ("STUDYTEST01", 100, 10, 30, "TEST"),
        ("STUDYTEST02", 100, 14, 34, "TEST"),
        ("STUDYSHORT01", 16, 2, 8, "TRAIN"),          # shorter than the clip
        ("STUDYUNREACHABLE01", 100, 1, 99, "TRAIN"),  # no window holds both
    ]

    tracings = []
    for stem, _, ed, es, _ in studies:
        tracings += _tracing_rows(stem, ed, area_scale=1.6)   # ED: larger cavity
        tracings += _tracing_rows(stem, es, area_scale=1.0)   # ES: smaller
    tr_path = root / "VolumeTracings.csv"
    with open(tr_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["FileName", "X1", "Y1", "X2", "Y2", "Frame"])
        w.writeheader()
        w.writerows(tracings)

    fl_path = root / "FileList.csv"
    pd.DataFrame([
        {"FileName": f"{stem}.avi", "NumberOfFrames": n, "Split": split,
         "EF": 55.0, "EDV": 100.0, "ESV": 45.0}
        for stem, n, _, _, split in studies
    ]).to_csv(fl_path, index=False)

    return {"root": root, "tracings": tr_path, "filelist": fl_path,
            "studies": studies}


def _build(echonet_like, out_name, *extra):
    out_dir = echonet_like["root"] / out_name
    result = run_script(
        "build_probe_dataset.py",
        "--volume_tracings", str(echonet_like["tracings"]),
        "--filelist", str(echonet_like["filelist"]),
        "--out_dir", str(out_dir),
        *extra,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out_dir, result.stdout


def test_ed_is_the_larger_cavity_and_chunks_follow_the_tubelet(echonet_like):
    """ED/ES come from max/min traced area, and chunk = in-clip frame // 2."""
    out_dir, _ = _build(echonet_like, "default")
    df = pd.read_csv(out_dir / "probe_candidates.csv")

    expected = {stem: (ed, es) for stem, _, ed, es, _ in echonet_like["studies"]}
    for row in df.itertuples(index=False):
        ed, es = expected[row.stem]
        assert (row.EDFrame, row.ESFrame) == (ed, es), row.stem
        assert row.ED_chunk == row.ED_t // 2
        assert row.ES_chunk == row.ES_t // 2
        assert 0 <= row.ED_t < 32 and 0 <= row.ES_t < 32
        assert row.K_mode in ("start", "middle", "end")


def test_unusable_studies_are_dropped(echonet_like):
    """A label the encoder cannot see makes the probe task ill-posed."""
    out_dir, _ = _build(echonet_like, "drops")
    stems = set(pd.read_csv(out_dir / "probe_candidates.csv")["stem"])
    assert "STUDYSHORT01" not in stems, "clip shorter than the model input"
    assert "STUDYUNREACHABLE01" not in stems, "no window contains both ED and ES"


def test_default_excludes_the_held_out_split(echonet_like):
    """Encoder selection must not see TEST unless that is asked for explicitly."""
    out_dir, _ = _build(echonet_like, "trainval")
    stems = set(pd.read_csv(out_dir / "probe_candidates.csv")["stem"])
    assert not any(s.startswith("STUDYTEST") for s in stems)

    all_dir, stdout = _build(echonet_like, "all",
                             "--splits", "ALL", "--split_mode", "stratified")
    all_stems = set(pd.read_csv(all_dir / "probe_candidates.csv")["stem"])
    assert any(s.startswith("STUDYTEST") for s in all_stems)
    assert "held-out TEST" in stdout, "--splits ALL should warn about leakage"
    assert all_stems > stems


def test_official_mode_refuses_to_partition_held_out_studies(echonet_like):
    """The default partition cannot be built over a pool containing TEST.

    ``--split_mode official`` maps each study to the EchoNet split it belongs
    to, and a TEST study has no admissible side to land on: it may neither fit the
    probe heads nor score them. The builder therefore fails: routing it to
    either side would put held-out data into encoder selection.
    """
    out_dir = echonet_like["root"] / "official_all"
    result = run_script(
        "build_probe_dataset.py",
        "--volume_tracings", str(echonet_like["tracings"]),
        "--filelist", str(echonet_like["filelist"]),
        "--out_dir", str(out_dir),
        "--splits", "ALL",
    )
    assert result.returncode != 0
    assert "non-TRAIN/VAL splits" in result.stdout + result.stderr


def test_official_partition_follows_the_echonet_split(echonet_like):
    """Probe-train is exactly the TRAIN studies and probe-val exactly the VAL ones.

    This is what makes the probe suite part of a clean selection story: the same
    partition boundary runs through pretraining, probe fitting, probe scoring and
    the downstream evaluation, so no stage is scored on data an earlier stage saw.
    """
    out_dir, _ = _build(echonet_like, "official")
    train = set(pd.read_csv(out_dir / "probe_candidates_train.csv")["stem"])
    val = set(pd.read_csv(out_dir / "probe_candidates_val.csv")["stem"])

    assert train and val, "both partitions should be non-empty"
    assert not train & val, "partitions must be disjoint"
    assert all(s.startswith("STUDYTRAIN") for s in train), sorted(train)
    assert all(s.startswith("STUDYVAL") for s in val), sorted(val)

    record = json.loads((out_dir / "probe_candidates.provenance.json").read_text())
    assert record["split_mode"] == "official"
    assert record["val_frac"] is None, "val_frac does not apply to the official split"
    assert record["echonet_split_counts"] == {"TRAIN": len(train), "VAL": len(val)}


def test_partition_is_independent_of_input_row_order(echonet_like):
    """Shuffling the inputs must not change who lands in validation.

    The partition used originally was drawn in an order the input CSVs do not
    determine, so it cannot be reconstructed. The current partition does not
    depend on input order, and this test checks that.
    """
    base_dir, _ = _build(echonet_like, "order_a",
                         "--splits", "ALL", "--split_mode", "stratified")

    shuffled = echonet_like["root"] / "shuffled"
    shuffled.mkdir(exist_ok=True)
    tr = pd.read_csv(echonet_like["tracings"])
    fl = pd.read_csv(echonet_like["filelist"])
    # Reverse the study order in FileList; keep each frame's disc rows contiguous
    # and in file order, since the area proxy reads them apex-to-base.
    fl.iloc[::-1].to_csv(shuffled / "FileList.csv", index=False)
    order = {name: i for i, name in enumerate(reversed(fl["FileName"].tolist()))}
    tr["_k"] = tr["FileName"].map(order)
    tr.sort_values(["_k", "Frame"], kind="stable").drop(columns="_k").to_csv(
        shuffled / "VolumeTracings.csv", index=False)

    result = run_script(
        "build_probe_dataset.py",
        "--volume_tracings", str(shuffled / "VolumeTracings.csv"),
        "--filelist", str(shuffled / "FileList.csv"),
        "--out_dir", str(shuffled / "out"),
        "--splits", "ALL", "--split_mode", "stratified",
    )
    assert result.returncode == 0, result.stdout + result.stderr

    for part in ("probe_candidates_train.csv", "probe_candidates_val.csv"):
        a = set(pd.read_csv(base_dir / part)["stem"])
        b = set(pd.read_csv(shuffled / "out" / part)["stem"])
        assert a == b, f"{part} changed when the inputs were reordered"


def test_provenance_records_the_split_filter(echonet_like):
    out_dir, _ = _build(echonet_like, "prov")
    record = json.loads((out_dir / "probe_candidates.provenance.json").read_text())
    assert record["echonet_splits_used"] == ["TRAIN", "VAL"]
    assert record["frames"] == 32 and record["tubelet_t"] == 2
    assert record["n_candidates"] == record["n_train"] + record["n_val"]


def test_none_mode_emits_a_pooled_table_over_the_held_out_split(echonet_like):
    """A TEST table can be built, but only with no probe partition.

    The post-hoc cycle-pair measurement needs the same window and chunk rule on
    a split nothing upstream has touched (docs/temporal_analyses.md). Emitting
    no train/val files is what keeps that table out of encoder selection: there
    is nothing for a probe head to be fitted or scored on.
    """
    out_dir, stdout = _build(echonet_like, "test_pool",
                             "--prefix", "cycle_candidates_test",
                             "--splits", "TEST", "--split_mode", "none")

    table = pd.read_csv(out_dir / "cycle_candidates_test.csv")
    assert not table.empty
    assert set(table["echonet_split"]) == {"TEST"}
    assert "no probe partition" in stdout

    for partition in ("train", "val"):
        assert not (out_dir / f"cycle_candidates_test_{partition}.csv").exists(), \
            "a partition file invites the table to be used for selection"

    record = json.loads((out_dir / "cycle_candidates_test.provenance.json").read_text())
    assert record["split_mode"] == "none"
    assert record["echonet_splits_used"] == ["TEST"]
    assert record["n_train"] is None and record["n_val"] is None


def test_none_mode_keeps_the_official_guard_intact(echonet_like):
    """With the pooled mode available, official mode still refuses TEST studies."""
    out_dir = echonet_like["root"] / "official_still_refuses"
    result = run_script(
        "build_probe_dataset.py",
        "--volume_tracings", str(echonet_like["tracings"]),
        "--filelist", str(echonet_like["filelist"]),
        "--out_dir", str(out_dir),
        "--splits", "TRAIN", "VAL", "TEST",
    )
    assert result.returncode != 0
    assert "non-TRAIN/VAL splits" in result.stdout + result.stderr
