"""Regression test: enabled label noise must change the targets the loss sees.

Correlated Gaussian EDV/ESV label noise is part of the training strategy and its
level was a swept hyperparameter. In commits 8adb27b (Phase 1) and 8e2c235
(Phase 2) the training loop recomputed targets from the raw EDV/ESV columns,
discarding the dataset's perturbed normalised targets, so the pinball loss
received unperturbed labels while the configuration and logs reported noise as
active.

Coverage:

* the noise kernel's scale, correlation and determinism;
* the dataset emits perturbed ``edv_norm``/``esv_norm`` for TRAIN and clean
  values for VAL;
* the training loop's target assignment reads those perturbed fields.

The last check inspects the training script's source, because the defect was a
re-encoding statement between the dataset and the loss that a dataset-level test
would not detect.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from echoverse_mae.data.finetune_dataset import EchoNetFineTuneDataset
from echoverse_mae.utils.label_noise import (
    LabelNoiseConfig,
    perturb_normalised_targets,
    resolve_noise_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_finetune_curve_mil.py"


# --------------------------------------------------------------------------
# Level 1: the noise kernel
# --------------------------------------------------------------------------

def test_noise_off_is_identity():
    cfg = LabelNoiseConfig(enable=False, edv_sigma_ml=15.0, esv_sigma_ml=12.0, rho=0.8)
    rng = np.random.default_rng(0)
    assert perturb_normalised_targets(1.25, -0.5, cfg, vol_std=40.0, rng=rng) == (1.25, -0.5)


def test_noise_on_changes_targets():
    cfg = LabelNoiseConfig(enable=True, edv_sigma_ml=15.0, esv_sigma_ml=12.0, rho=0.8)
    rng = np.random.default_rng(0)
    edv, esv = perturb_normalised_targets(1.25, 0.5, cfg, vol_std=40.0, rng=rng)
    assert edv != pytest.approx(1.25), "EDV target was not perturbed"
    assert esv != pytest.approx(0.5), "ESV target was not perturbed"


def test_noise_is_reproducible_for_a_fixed_seed():
    cfg = LabelNoiseConfig(enable=True, edv_sigma_ml=15.0, esv_sigma_ml=12.0, rho=0.8)
    a = perturb_normalised_targets(1.0, 0.0, cfg, 40.0, np.random.default_rng(7))
    b = perturb_normalised_targets(1.0, 0.0, cfg, 40.0, np.random.default_rng(7))
    assert a == b


def test_noise_scale_tracks_configured_sigma():
    """Empirical spread must match the configured sigma converted to z-space."""
    vol_std = 40.0
    cfg = LabelNoiseConfig(
        enable=True, edv_sigma_ml=20.0, esv_sigma_ml=20.0, rho=0.0,
        enforce_edv_ge_esv=False,
    )
    rng = np.random.default_rng(1234)
    draws = np.array([
        perturb_normalised_targets(0.0, 0.0, cfg, vol_std, rng) for _ in range(20000)
    ])
    expected_sigma = 20.0 / vol_std  # 0.5 in normalised units
    assert draws[:, 0].std() == pytest.approx(expected_sigma, rel=0.05)
    assert draws[:, 1].std() == pytest.approx(expected_sigma, rel=0.05)


def test_noise_correlation_tracks_configured_rho():
    cfg = LabelNoiseConfig(
        enable=True, edv_sigma_ml=15.0, esv_sigma_ml=12.0, rho=0.8,
        enforce_edv_ge_esv=False,
    )
    rng = np.random.default_rng(99)
    draws = np.array([
        perturb_normalised_targets(0.0, 0.0, cfg, 40.0, rng) for _ in range(20000)
    ])
    assert np.corrcoef(draws[:, 0], draws[:, 1])[0, 1] == pytest.approx(0.8, abs=0.03)


def test_level_presets_resolve_to_documented_sigmas():
    """Level names must resolve to the sigmas recorded in the run logs."""
    high = resolve_noise_config({"noise": {"level": "high"}})
    assert (high.enable, high.edv_sigma_ml, high.esv_sigma_ml) == (True, 24.0, 18.0)
    medium = resolve_noise_config({"noise": {"level": "medium"}})
    assert (medium.enable, medium.edv_sigma_ml, medium.esv_sigma_ml) == (True, 15.0, 12.0)
    off = resolve_noise_config({"noise": {"level": "off"}})
    assert off.enable is False


# --------------------------------------------------------------------------
# Level 2: the dataset
# --------------------------------------------------------------------------

def _dataset(manifest: Path, npz_dir: Path, split: str, noise, vol_norm):
    return EchoNetFineTuneDataset(
        npz_dir=npz_dir,
        manifest=manifest,
        split=split,
        vol_norm_edv=vol_norm,
        vol_norm_esv=vol_norm,
        mode="middle",  # deterministic temporal sampling isolates the label path
        label_noise_cfg=noise,
        augmentation=None,
        seed=42,
    )


def test_dataset_targets_differ_between_noise_off_and_on(
    synthetic_dataset, labelled_manifest, vol_norm
):
    npz_dir = synthetic_dataset / "npz"
    clean = _dataset(labelled_manifest, npz_dir, "TRAIN", None, vol_norm)
    noisy = _dataset(
        labelled_manifest, npz_dir, "TRAIN",
        {"level": "high", "rho": 0.8}, vol_norm,
    )

    assert clean.noise_active is False
    assert noisy.noise_active is True

    clean_targets = [(clean[i][1]["edv_norm"], clean[i][1]["esv_norm"]) for i in range(len(clean))]
    noisy_targets = [(noisy[i][1]["edv_norm"], noisy[i][1]["esv_norm"]) for i in range(len(noisy))]

    assert clean_targets != noisy_targets, (
        "enabling label noise changed no normalised target, so the perturbation is "
        "not reaching the values the loss consumes"
    )
    moved = sum(c != n for c, n in zip(clean_targets, noisy_targets))
    assert moved == len(clean_targets), f"only {moved}/{len(clean_targets)} targets perturbed"

    # Raw labels feed metrics and logging and must be unchanged.
    for i in range(len(clean)):
        assert clean[i][1]["edv"] == noisy[i][1]["edv"]
        assert clean[i][1]["esv"] == noisy[i][1]["esv"]


def test_noise_never_applied_to_val_split(synthetic_dataset, labelled_manifest, vol_norm):
    """VAL targets must stay clean, since the selection metric is computed on them."""
    npz_dir = synthetic_dataset / "npz"
    val_clean = _dataset(labelled_manifest, npz_dir, "VAL", None, vol_norm)
    val_noise_requested = _dataset(
        labelled_manifest, npz_dir, "VAL", {"level": "high", "rho": 0.8}, vol_norm
    )
    assert val_noise_requested.noise_active is False
    for i in range(len(val_clean)):
        assert val_clean[i][1]["edv_norm"] == pytest.approx(val_noise_requested[i][1]["edv_norm"])
        assert val_clean[i][1]["esv_norm"] == pytest.approx(val_noise_requested[i][1]["esv_norm"])


def test_dataset_reports_noise_in_provenance(synthetic_dataset, labelled_manifest, vol_norm):
    noisy = _dataset(
        labelled_manifest, synthetic_dataset / "npz", "TRAIN",
        {"level": "medium", "rho": 0.8}, vol_norm,
    )
    prov = noisy.manifest_provenance
    assert prov["label_noise_enabled"] is True
    assert prov["label_noise_edv_sigma_ml"] == 15.0
    assert prov["label_noise_esv_sigma_ml"] == 12.0


# --------------------------------------------------------------------------
# Level 3: the training loop actually consumes the perturbed field
# --------------------------------------------------------------------------

def test_training_loop_feeds_normalised_targets_to_the_loss():
    """Targets must be read from y["edv_norm"]/y["esv_norm"], not re-encoded."""
    source = TRAIN_SCRIPT.read_text()

    # The loss is called with edv_t/esv_t; find how those are built.
    assert 'multi_target_pinball(out["edv_q"], out["esv_q"], edv_t, esv_t, taus_t)' in source, (
        "the pinball-loss call site changed; update this test to track the new "
        "target variables"
    )

    edv_assign = re.search(r"^\s*edv_t\s*=\s*(.+)$", source, re.MULTILINE)
    esv_assign = re.search(r"^\s*esv_t\s*=\s*(.+)$", source, re.MULTILINE)
    assert edv_assign and esv_assign, "could not locate edv_t/esv_t assignment"

    for name, match in (("edv", edv_assign), ("esv", esv_assign)):
        rhs = match.group(1)
        assert f'y["{name}_norm"]' in rhs, (
            f"{name}_t is built from {rhs!r}; it must read y['{name}_norm'], the field "
            f"label noise perturbs"
        )
        assert "vol_norm.encode" not in rhs, (
            f"{name}_t re-encodes a raw label ({rhs!r}), discarding label noise"
        )
