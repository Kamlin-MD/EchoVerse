"""The frozen-feature volume probe, which decides how the collapse is described.

The pretraining ablation's non-echo arms predicted a constant. Whether that is
"the features carry no signal" or "the schedule could not train these arms"
changes what the manuscript may claim, and the probe is what separates them.
So its failure modes matter: a probe that found signal in noise, or missed
signal that was planted, would license the wrong sentence.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import REPO_ROOT


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


probe = _load("probe_frozen_volume_signal", "scripts/probe_frozen_volume_signal.py")


N_FIT, N_EVAL, T_CHUNKS, DIM = 300, 120, 16, 24


def _write_cache(path: Path, stems, z) -> None:
    torch.save({"z": torch.tensor(z, dtype=torch.float32),
                "ed": torch.zeros(len(stems), dtype=torch.long),
                "es": torch.zeros(len(stems), dtype=torch.long),
                "stems": list(stems),
                "format": "echoverse-probe-embeddings-v1"}, path)


@pytest.fixture
def synthetic_cache(tmp_path):
    """Two arms: one whose features encode volume, one that is pure noise.

    Labels are shared, so any difference between the arms is the embedding.
    """
    rng = np.random.default_rng(0)
    stems = {"fit": [f"s{i:04d}" for i in range(N_FIT)],
             "inner_val": [f"i{i:04d}" for i in range(N_EVAL)],
             "val": [f"v{i:04d}" for i in range(N_EVAL)]}

    rows, truth = [], {}
    for split, names in stems.items():
        edv = rng.uniform(60, 220, size=len(names))
        esv = edv * rng.uniform(0.25, 0.65, size=len(names))
        truth[split] = edv
        rows += [{"stem": s, "edv_ml": a, "esv_ml": b, "split": "TRAIN"}
                 for s, a, b in zip(names, edv, esv)]
    manifest = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    cache = tmp_path / "cache"
    cache.mkdir()
    direction = rng.normal(size=DIM)
    for split, names in stems.items():
        noise = rng.normal(size=(len(names), T_CHUNKS, DIM))
        # "informative": volume written into one direction of every chunk.
        signal = noise + (truth[split][:, None, None] - 140.0) / 40.0 * direction
        _write_cache(cache / f"informative__{split}__h.pt", names, signal)
        _write_cache(cache / f"noise__{split}__h.pt", names, noise)
        # "degenerate": every study gets nearly the same vector.
        flat = np.ones((len(names), T_CHUNKS, DIM)) + 1e-6 * noise
        _write_cache(cache / f"degenerate__{split}__h.pt", names, flat)
    return cache, pd.read_csv(manifest, dtype={"stem": str}).set_index("stem")


# --------------------------------------------------------------------------
# The probe recovers planted signal and does not invent it
# --------------------------------------------------------------------------

def test_planted_signal_is_recovered(synthetic_cache):
    cache, labels = synthetic_cache
    res = probe.run_arm(cache, "informative", labels, "mean", "probe_cache")
    edv = res["volumes"]["edv"]["val"]
    assert edv["r"] > 0.9
    assert edv["mae_vs_constant_ml"] < -5.0, "should beat the fit-mean constant"


def test_pure_noise_does_not_beat_the_constant(synthetic_cache):
    cache, labels = synthetic_cache
    res = probe.run_arm(cache, "noise", labels, "mean", "probe_cache")
    edv = res["volumes"]["edv"]["val"]
    assert edv["mae_vs_constant_ml"] > -1.5, (
        "ridge on unrelated features must not appear to beat predicting the mean; "
        "if it does, the penalty search or the split discipline is wrong"
    )


def test_degenerate_embedding_is_visible_as_low_spread(synthetic_cache):
    cache, labels = synthetic_cache
    degenerate = probe.run_arm(cache, "degenerate", labels, "mean", "probe_cache")
    informative = probe.run_arm(cache, "informative", labels, "mean", "probe_cache")
    assert (degenerate["embedding_spread"]["val"]["mean_pairwise_cosine_distance"]
            < informative["embedding_spread"]["val"]["mean_pairwise_cosine_distance"])
    assert degenerate["embedding_spread"]["val"]["mean_pairwise_cosine_distance"] < 1e-3


def test_both_poolings_agree_on_the_ordering(synthetic_cache):
    cache, labels = synthetic_cache
    for how in ("mean", "mean_std"):
        good = probe.run_arm(cache, "informative", labels, how, "probe_cache")
        bad = probe.run_arm(cache, "noise", labels, how, "probe_cache")
        assert (good["volumes"]["edv"]["val"]["mae_ml"]
                < bad["volumes"]["edv"]["val"]["mae_ml"]), how


# --------------------------------------------------------------------------
# Pieces that would fail silently
# --------------------------------------------------------------------------

def test_constant_prediction_reports_nan_correlation_not_zero():
    """A collapsed arm must not be described as having zero correlation."""
    truth = np.linspace(60, 200, 50)
    assert np.isnan(probe.score(truth, np.full(50, 120.0))["r"])
    assert probe.score(truth, np.full(50, 120.0))["pred_sd_ml"] == 0.0


def test_inner_val_mask_is_deterministic_and_roughly_the_right_size():
    stems = [f"study{i}" for i in range(4000)]
    first = probe._inner_val_mask(stems)
    second = probe._inner_val_mask(list(reversed(stems)))[::-1]
    assert np.array_equal(first, second), (
        "the division must follow the study id, not its position, or two arms "
        "encoded in different orders would be fitted on different data"
    )
    assert 0.12 < first.mean() < 0.18


def test_pooling_shapes():
    z = torch.zeros(7, T_CHUNKS, DIM)
    assert probe.pool(z, "mean").shape == (7, DIM)
    assert probe.pool(z, "mean_std").shape == (7, 2 * DIM)
    assert probe.pool(z, "flat").shape == (7, T_CHUNKS * DIM)


def test_two_cached_files_for_one_arm_and_split_is_an_error(tmp_path):
    """The hash suffix exists to make this impossible; if it happens, stop."""
    for suffix in ("aaa", "bbb"):
        _write_cache(tmp_path / f"arm__val__{suffix}.pt", ["a"], np.zeros((1, 2, 3)))
    with pytest.raises(SystemExit, match="cached embeddings"):
        probe.load_split(tmp_path, "arm", "val")
