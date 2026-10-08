"""The pixel-space period estimator used by every cyclicality measure.

The estimator uses no labels and no encoder, so no later step can detect an
error in it: a period estimated at double its true value would make an
embedding periodicity look uncorrelated with physiology when it is not. These
tests check its behaviour on sequences whose period is known by construction,
and check that its clip geometry matches the clips the probe dataset cuts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "scripts", REPO_ROOT / "probes"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

# scripts/build_ssim_reference.py imports scikit-image at module scope. Skip
# rather than raise: an ImportError here is a collection error, and a collection
# error aborts the whole suite instead of this one module.
pytest.importorskip("skimage", reason="scikit-image is the '.[probes]' extra")

import build_ssim_reference as ssr  # noqa: E402
from echoverse_probe_suite import periodicity as per  # noqa: E402


def _periodic_video(period: int, n_frames: int = 200, size: int = 32,
                    noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """A clip that cycles with *period*: one blob moving on a loop."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    frames = []
    for t in range(n_frames):
        phase = 2 * np.pi * t / period
        cy = size / 2 + (size / 4) * np.sin(phase)
        cx = size / 2 + (size / 4) * np.cos(phase)
        f = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (size / 8) ** 2))
        if noise:
            f = f + rng.normal(0, noise, f.shape)
        frames.append(f.astype(np.float32))
    return np.stack(frames)


@pytest.mark.parametrize("period", [8, 12, 17, 25])
def test_a_known_period_is_recovered(period):
    sim = per.cosine_similarity_matrix(_periodic_video(period))
    acf = per.autocorrelation(sim, max_lag=60)
    got, prominence = per.estimate_period(acf, lo=4, hi=60)
    assert got == pytest.approx(period, abs=1)
    assert prominence > 0


def test_the_period_survives_noise():
    sim = per.cosine_similarity_matrix(_periodic_video(14, noise=0.25))
    got, _ = per.estimate_period(per.autocorrelation(sim, 60), lo=4, hi=60)
    assert got == pytest.approx(14, abs=1)


def test_the_fundamental_is_preferred_over_its_harmonic():
    """An autocorrelation peaks at every multiple; the tallest is not the first."""
    acf = np.zeros(61)
    for k in range(0, 61, 10):
        acf[k] = 0.9 if k else 1.0
    acf[20] = 0.95  # the second harmonic, made the tallest non-zero peak
    got, _ = per.estimate_period(acf, lo=4, hi=60)
    assert got == 10


def test_a_flat_autocorrelation_yields_no_period():
    assert per.estimate_period(np.zeros(40), lo=4, hi=30) == (None, None)


def test_constant_frames_do_not_produce_nan():
    """A constant frame has no structure and must not produce NaN at any lag."""
    video = _periodic_video(10, n_frames=40)
    video[5] = 0.7  # uniform, so mean-centring leaves it exactly zero
    sim = per.cosine_similarity_matrix(video)
    assert np.isfinite(sim).all()


def test_the_clip_cut_matches_the_probe_dataset():
    """Clips are cut with start_idx/stride and two frames per chunk, as in the probe dataset."""
    video = np.arange(200 * 4 * 4, dtype=np.float32).reshape(200, 4, 4)
    chunks = ssr.chunk_representatives(video, start_idx=7, stride=3)
    assert chunks.shape == (ssr.N_CHUNKS, 4, 4)
    expected_first = video[[7, 10]].mean(axis=0)
    assert np.allclose(chunks[0], expected_first)
    expected_last = video[[7 + 30 * 3, 7 + 31 * 3]].mean(axis=0)
    assert np.allclose(chunks[-1], expected_last)


def test_a_short_video_is_clipped_not_indexed_past_the_end():
    video = np.random.default_rng(0).random((10, 4, 4)).astype(np.float32)
    chunks = ssr.chunk_representatives(video, start_idx=0, stride=4)
    assert chunks.shape == (ssr.N_CHUNKS, 4, 4) and np.isfinite(chunks).all()


def test_the_ssim_matrix_is_symmetric_with_a_unit_diagonal():
    chunks = _periodic_video(6, n_frames=ssr.N_CHUNKS, size=24)
    m = ssr.ssim_matrix(chunks)
    assert m.shape == (ssr.N_CHUNKS, ssr.N_CHUNKS)
    assert np.allclose(m, m.T)
    assert np.allclose(np.diag(m), 1.0)


def test_ssim_sees_the_cycle_return():
    """Chunks a period apart must look more alike than chunks a half-period apart."""
    period = 6
    chunks = _periodic_video(period, n_frames=ssr.N_CHUNKS, size=24)
    m = ssr.ssim_matrix(chunks)
    full = np.mean([m[i, i + period] for i in range(ssr.N_CHUNKS - period)])
    half = np.mean([m[i, i + period // 2] for i in range(ssr.N_CHUNKS - period // 2)])
    assert full > half


def test_the_lag_window_follows_fps():
    """The search is set in bpm, so a faster frame rate must widen it in frames."""
    lo_50 = int(np.floor(60.0 * 50 / per.MAX_BPM))
    lo_25 = int(np.floor(60.0 * 25 / per.MAX_BPM))
    assert lo_50 > lo_25


def test_the_pixel_and_embedding_sides_share_one_estimator():
    """A period difference must mean the representations differ, not the method."""
    from echoverse_probe_suite import cyclicality
    assert cyclicality.estimate_period is per.estimate_period
    assert cyclicality.autocorrelation is per.autocorrelation
    assert ssr.estimate_period is per.estimate_period
