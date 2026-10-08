"""Preprocessing must preserve native clip length and the NPZ input contract.

The temporal design of the method lives in the dataset loaders: a length-dependent
stride, a chosen window position, and entropy-ranked multi-window inference. All
three read the full-length sequence from disk. A preprocessing step that resampled
every study to the model's 32-frame input would leave the pipeline running and
every one of those mechanisms inert, so the invariant is tested rather than
assumed.

Runs on arrays built in the test: no licensed data, no ROI model, no GPU.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import run_script

# Deliberately spans the stride thresholds (<64, 64-159, >=160) and includes a
# study shorter than the 32-frame model input.
NATIVE_LENGTHS = (17, 40, 63, 64, 101, 159, 160, 233)


@pytest.fixture(scope="module")
def source_npz(tmp_path_factory):
    """Source clips of differing native length, at a non-112 source size."""
    root = tmp_path_factory.mktemp("preprocess_src")
    src = root / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i, n in enumerate(NATIVE_LENGTHS):
        frames = rng.integers(0, 256, size=(n, 256, 256, 1), dtype=np.uint8)
        np.savez_compressed(src / f"REC{i:03d}.npz", frames=frames)
    return root


@pytest.fixture(scope="module")
def preprocessed(source_npz):
    out = source_npz / "npz"
    manifest = source_npz / "manifests" / "preprocessed.csv"
    result = run_script(
        "preprocess_to_npz.py",
        "--source", "npz",
        "--input_dir", str(source_npz / "src"),
        "--output_dir", str(out),
        "--no_roi",
        "--num_workers", "1",
        "--write_manifest", str(manifest),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {"dir": out, "manifest": manifest, "stdout": result.stdout}


def _load(path):
    with np.load(path) as z:
        return z["video"]


def test_native_frame_count_is_preserved(preprocessed):
    """The invariant. No temporal resampling, to 32 frames or anything else."""
    produced = sorted(preprocessed["dir"].glob("*.npz"))
    assert len(produced) == len(NATIVE_LENGTHS)

    lengths = [_load(p).shape[0] for p in produced]
    assert lengths == list(NATIVE_LENGTHS), (
        f"frame counts changed: {lengths} != {list(NATIVE_LENGTHS)}"
    )
    assert len(set(lengths)) > 1, "a single distinct length means the set was resampled"
    assert 32 not in set(lengths) or lengths.count(32) == NATIVE_LENGTHS.count(32)


def test_output_contract(preprocessed):
    for path in sorted(preprocessed["dir"].glob("*.npz")):
        v = _load(path)
        assert v.ndim == 4 and v.shape[1:] == (112, 112, 1), f"{path.name}: {v.shape}"
        assert v.dtype == np.float32, f"{path.name}: {v.dtype}"
        assert v.min() >= 0.0 and v.max() <= 1.0, f"{path.name}: [{v.min()}, {v.max()}]"


def test_manifest_records_native_lengths(preprocessed):
    import csv

    with open(preprocessed["manifest"]) as f:
        rows = list(csv.DictReader(f))
    assert [int(r["n_frames"]) for r in rows] == list(NATIVE_LENGTHS)


def test_provenance_states_no_resampling_and_roi_status(preprocessed):
    import json

    sidecar = preprocessed["manifest"].with_suffix(".csv.provenance.json")
    record = json.loads(sidecar.read_text())
    assert record["output_contract"]["temporal_resampling"].startswith("none")
    assert record["roi"]["applied"] is False
    assert record["frame_counts"]["min"] == min(NATIVE_LENGTHS)
    assert record["frame_counts"]["max"] == max(NATIVE_LENGTHS)


def test_short_clips_are_reported(preprocessed):
    """A study below the model input is a cohort-definition decision, so say so."""
    assert "fewer than 32 frames" in preprocessed["stdout"]


def test_video_source_requires_an_explicit_roi_decision(source_npz):
    """Masking overlays is not optional by accident; --no_roi has to be deliberate."""
    result = run_script(
        "preprocess_to_npz.py",
        "--source", "avi",
        "--input_dir", str(source_npz / "src"),
        "--output_dir", str(source_npz / "unused"),
    )
    assert result.returncode != 0
    assert "--roi_onnx" in result.stdout + result.stderr


def test_letterbox_preserves_aspect_ratio(tmp_path):
    """A non-square source must not be stretched: pad, don't distort."""
    src = tmp_path / "src"
    src.mkdir()
    # Bright rectangle, twice as wide as tall.
    frames = np.full((8, 64, 128, 1), 200, dtype=np.uint8)
    np.savez_compressed(src / "WIDE.npz", frames=frames)

    out = tmp_path / "npz"
    result = run_script(
        "preprocess_to_npz.py",
        "--source", "npz", "--input_dir", str(src), "--output_dir", str(out),
        "--no_roi", "--letterbox", "--num_workers", "1",
    )
    assert result.returncode == 0, result.stdout + result.stderr

    v = _load(out / "WIDE.npz")[0, :, :, 0]
    assert v.shape == (112, 112)
    # 64x128 scaled by 112/128 -> 56 rows of content, centred: 28 blank above/below.
    assert v[:28].max() == pytest.approx(0.0), "content should be zero-padded above"
    assert v[-28:].max() == pytest.approx(0.0), "content should be zero-padded below"
    assert v[28:84].min() > 0.5, "the content band should span the full width"


# --------------------------------------------------------------------------
# The contract has to survive into evaluation
# --------------------------------------------------------------------------

def test_full_length_clips_are_rejected_by_the_pre_cropped_eval_path(
    synthetic_dataset, labelled_manifest
):
    """Native-length clips must not reach the encoder without windowing.

    ``eval_curve_mil.py`` selects ``NPZEvalDataset`` when ``--window`` is omitted.
    That path assumes clips already cut to the model's 32 frames, so handing it
    the full-length clips this pipeline produces has to be an error naming the
    fix, not a wrong-length tensor passed to the tubelet embedding.
    """
    from echoverse_mae.data.eval_dataset import NPZEvalDataset

    ds = NPZEvalDataset(
        npz_dir=synthetic_dataset / "npz",
        manifest=labelled_manifest,
        split="TEST",
    )
    assert len(ds) > 0
    with pytest.raises(ValueError, match="native length"):
        ds[0]


def test_windowed_eval_path_accepts_full_length_clips(synthetic_dataset, labelled_manifest):
    """The reproduction path: window a native-length clip down to the model input."""
    from echoverse_mae.data.eval_dataset import NPZWindowedEvalDataset

    ds = NPZWindowedEvalDataset(
        npz_dir=synthetic_dataset / "npz",
        manifest=labelled_manifest,
        split="TEST",
        window="middle",
    )
    video, _, _ = ds[0]
    assert video.shape == (1, 32, 112, 112), video.shape
