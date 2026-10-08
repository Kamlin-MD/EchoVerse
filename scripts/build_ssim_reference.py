#!/usr/bin/env python3
"""Pixel-space temporal reference for the probe suite: no encoder, no labels.

Why this exists
---------------
Every probe that asks whether an encoder represents the *cardiac cycle* runs
into the same confound: the encoder is handed a fixed sinusoidal positional
code, and sinusoids are themselves cyclic. A ring in embedding space, or a
recoverable chunk order, can come from the positional code alone. The control
that breaks the tie is that **the cardiac period varies from study to study
while the positional code does not** — so an embedding periodicity that tracks
each study's own period is cardiac, and one that is constant is positional.

That control needs a per-study period, and the obvious source is wrong. The
ED->ES interval is *systole*, not a half-cycle: systole occupies roughly a third
of the cycle at rest, so ``2 x |ES - ED|`` implies a median 94 bpm across this
cohort against 62 bpm for ``3 x``. Worse, the systolic fraction is not fixed —
diastole shortens preferentially as heart rate rises — so any constant
multiplier carries a heart-rate-dependent bias, which is exactly the axis the
control is measured along. Regressing embedding periodicity on an ED/ES-derived
period could manufacture a correlation or hide one.

So the period is measured from the pixels instead, with no physiological
assumption and no annotation:

``period_frames``
    From the *whole recording*, not the 32-frame probe clip. A clip spans only
    one to two cardiac cycles, which is too thin to estimate a period from; the
    full video runs to a median 151 frames and around four cycles. Frames are
    mean-centred and L2-normalised, their Gram matrix is the frame-to-frame
    cosine similarity, and its mean k-th off-diagonal is the autocorrelation at
    lag k. The period is the strongest peak inside a physiological lag window.

``ssim_clip``
    A 16x16 structural-similarity matrix over the probe clip's chunks, chunk
    representatives being the mean of their two frames — the same pooling the
    encoder's chunk embeddings use, so the two matrices are comparable. This is
    the null model for embedding similarity: if the encoder's chunk-similarity
    structure is a monotone function of this one, it has added nothing beyond
    appearance, and the residual is what pretraining contributed.

Both are also a normaliser for Suite A, which currently does not correct for the
fact that a study with more motion shifts more under chunk shuffling for reasons
that have nothing to do with cardiac phase.

Validation is built in rather than deferred: the period is converted to bpm with
each study's own FPS and the fraction landing in a physiological 40-100 is
reported. That check runs before any encoder is involved, so a bad estimator is
caught here rather than downstream.

Run::

    python scripts/build_ssim_reference.py \\
        --candidates data/echonet_dynamic/probe_candidates_split_honest_train.csv \\
                     data/echonet_dynamic/probe_candidates_split_honest_val.csv \\
        --npz_dir    data/echonet_dynamic_npz \\
        --filelist   data/echonet_dynamic/FileList.csv \\
        --out_dir    outputs/probe_results/ssim_reference
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "probes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "probes"))

# Shared with the embedding side, so a difference between the two periods is a
# difference in the representations and never in how they were measured.
from echoverse_probe_suite.periodicity import (  # noqa: E402
    MAX_BPM,
    MIN_BPM,
    autocorrelation,
    cosine_similarity_matrix,
    estimate_period,
)

# The probe clip: 32 frames cut at the row's start_idx/stride, pooled two frames
# to a chunk. Mirrors probes/echoverse_probe_suite/data.py.
TOTAL_FRAMES = 32
FRAMES_PER_CHUNK = 2
N_CHUNKS = TOTAL_FRAMES // FRAMES_PER_CHUNK

@dataclass
class StudyReference:
    stem: str
    n_frames: int
    fps: Optional[float]
    stride: int
    period_frames: Optional[float]
    period_chunks: Optional[float]
    bpm: Optional[float]
    peak_prominence: Optional[float]
    n_cycles_in_video: Optional[float]
    n_cycles_in_clip: Optional[float]
    status: str


def chunk_representatives(video: np.ndarray, start_idx: int,
                          stride: int) -> np.ndarray:
    """The probe clip's 16 chunks, each the mean of its two frames.

    The same cut and the same pooling the probe dataset and encoder apply, so
    this matrix and the embedding matrix describe the same 16 objects.
    """
    idx = np.clip(start_idx + np.arange(TOTAL_FRAMES) * stride, 0, len(video) - 1)
    clip = video[idx]
    return clip.reshape(N_CHUNKS, FRAMES_PER_CHUNK, *clip.shape[1:]).mean(axis=1)


def ssim_matrix(chunks: np.ndarray) -> np.ndarray:
    """Symmetric 16x16 SSIM over chunk representatives."""
    n = len(chunks)
    out = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = structural_similarity(
                chunks[i], chunks[j], data_range=1.0)
    return out


def process_study(row: Dict, npz_dir: str) -> tuple[StudyReference,
                                                     Optional[np.ndarray],
                                                     Optional[np.ndarray],
                                                     Optional[np.ndarray]]:
    stem, stride = str(row["stem"]), int(row.get("stride", 1) or 1)
    fps = row.get("FPS")
    fps = float(fps) if fps is not None and not pd.isna(fps) else None
    blank = StudyReference(stem, 0, fps, stride, None, None, None, None, None,
                           None, "missing_npz")

    path = Path(npz_dir) / f"{stem}.npz"
    if not path.exists():
        return blank, None, None, None

    with np.load(path, allow_pickle=False) as z:
        video = z["video"].astype(np.float32)
    # (N, H, W, 1) on disk; the trailing channel is not spatial structure.
    video = np.squeeze(video, axis=-1) if video.ndim == 4 else video
    n_frames = len(video)

    # Without FPS the lag window cannot be set in physiological units. Falling
    # back to a fixed window would silently change what the estimate means, so
    # the study is reported unresolved instead.
    if fps is None or fps <= 0:
        return (StudyReference(stem, n_frames, fps, stride, None, None, None,
                               None, None, None, "no_fps"), None, None, None)

    lo = int(np.floor(60.0 * fps / MAX_BPM))
    hi = int(np.ceil(60.0 * fps / MIN_BPM))
    sim = cosine_similarity_matrix(video)
    # Beyond about half the recording an off-diagonal averages too few pairs to
    # be worth trusting, whatever the physiological window allows.
    max_lag = min(hi, n_frames - 2, n_frames // 2)
    status = "ok"
    period = prominence = acf = None
    if max_lag <= lo:
        status = "video_too_short"
    else:
        acf = autocorrelation(sim, max_lag)
        period, prominence = estimate_period(acf, lo, max_lag)
        if period is None:
            # Distinguished so the two are countable apart: nothing peaked at
            # all, versus something peaked but did not clear its surroundings.
            status = "weak_peak" if prominence is not None else "no_peak"

    chunks = chunk_representatives(video, int(row.get("start_idx", 0) or 0), stride)
    ssim = ssim_matrix(chunks)
    corr = cosine_similarity_matrix(chunks)

    ref = StudyReference(
        stem=stem, n_frames=n_frames, fps=fps, stride=stride,
        period_frames=period,
        period_chunks=(period / (stride * FRAMES_PER_CHUNK)) if period else None,
        bpm=(60.0 * fps / period) if period else None,
        peak_prominence=prominence,
        n_cycles_in_video=(n_frames / period) if period else None,
        n_cycles_in_clip=((TOTAL_FRAMES * stride) / period) if period else None,
        status=status,
    )
    return ref, ssim.astype(np.float32), corr.astype(np.float32), \
        (acf.astype(np.float32) if status == "ok" else None)


def _worker(args):
    return process_study(*args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", required=True,
                    help="Probe candidate CSVs (train and val).")
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--filelist", required=True,
                    help="EchoNet FileList.csv, for per-study FPS.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="First N studies only, for a quick check.")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    frames = []
    for csv in args.candidates:
        d = pd.read_csv(csv)
        d["source_csv"] = os.path.basename(csv)
        frames.append(d)
    cand = pd.concat(frames, ignore_index=True).drop_duplicates(subset="stem")

    fl = pd.read_csv(args.filelist)[["FileName", "FPS"]]
    cand = cand.merge(fl, left_on="stem", right_on="FileName", how="left")
    if args.limit:
        cand = cand.head(args.limit)
    print(f"[ssim] {len(cand)} studies; FPS resolved for {cand.FPS.notna().sum()}")

    rows = cand.to_dict("records")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, out in enumerate(ex.map(_worker, [(r, args.npz_dir) for r in rows],
                                       chunksize=8), 1):
            results.append(out)
            if i % 200 == 0:
                print(f"[ssim] {i}/{len(rows)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    refs = pd.DataFrame([asdict(r) for r, _, _, _ in results])
    refs.to_csv(out_dir / "period_reference.csv", index=False)

    np.savez_compressed(
        out_dir / "similarity_matrices.npz",
        stems=np.array([r.stem for r, _, _, _ in results]),
        ssim=np.stack([s if s is not None else np.full((N_CHUNKS, N_CHUNKS), np.nan,
                                                       dtype=np.float32)
                       for _, s, _, _ in results]),
        corr=np.stack([c if c is not None else np.full((N_CHUNKS, N_CHUNKS), np.nan,
                                                       dtype=np.float32)
                       for _, _, c, _ in results]),
    )

    ok = refs[refs.status == "ok"]
    in_range = ((ok.bpm >= 40) & (ok.bpm <= 100)).mean() if len(ok) else float("nan")
    summary = {
        "n_studies": int(len(refs)),
        "n_resolved": int(len(ok)),
        "status_counts": refs.status.value_counts().to_dict(),
        "bpm_median": float(ok.bpm.median()) if len(ok) else None,
        "bpm_iqr": [float(ok.bpm.quantile(.25)), float(ok.bpm.quantile(.75))]
                   if len(ok) else None,
        "frac_bpm_40_100": float(in_range),
        "period_chunks_median": float(ok.period_chunks.median()) if len(ok) else None,
        "period_chunks_iqr": [float(ok.period_chunks.quantile(.25)),
                              float(ok.period_chunks.quantile(.75))] if len(ok) else None,
        "frac_full_cycle_in_clip": float((ok.n_cycles_in_clip >= 1).mean())
                                   if len(ok) else None,
        "median_cycles_in_video": float(ok.n_cycles_in_video.median()) if len(ok) else None,
    }
    (out_dir / "period_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n[ssim] resolved {summary['n_resolved']}/{summary['n_studies']}")
    if summary["n_resolved"]:
        print(f"  bpm            median {summary['bpm_median']:.0f} "
              f"IQR {summary['bpm_iqr'][0]:.0f}-{summary['bpm_iqr'][1]:.0f}")
        print(f"  in 40-100 bpm  {100 * summary['frac_bpm_40_100']:.0f}%   "
              "<- the validation: the estimator is checked before any encoder is")
        print(f"  period(chunks) median {summary['period_chunks_median']:.1f} "
              f"IQR {summary['period_chunks_iqr'][0]:.1f}-"
              f"{summary['period_chunks_iqr'][1]:.1f}")
        print(f"  full cycle inside the probe clip: "
              f"{100 * summary['frac_full_cycle_in_clip']:.0f}% of studies")
        print(f"  cycles per recording, median {summary['median_cycles_in_video']:.1f}")
    print(f"\n[ssim] wrote period_reference.csv, similarity_matrices.npz, "
          f"period_summary.json to {out_dir}")


if __name__ == "__main__":
    main()
