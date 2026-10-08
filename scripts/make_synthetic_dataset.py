#!/usr/bin/env python3
"""Generate a small synthetic dataset for smoke testing.

Produces NPZ clips, flow sidecars and manifests with the same shapes, dtypes and
key names as the real preprocessed data, so the pipeline (preprocess, pretrain,
export, finetune, evaluate) can be exercised without licensed data.

The clips are a moving synthetic ellipse whose area oscillates on a fixed period;
EDV/ESV labels are derived from that area so a training run has a learnable
signal. They are not echocardiograms and are not valid for reporting a result.

Usage
-----
    python scripts/make_synthetic_dataset.py --out_dir data/synthetic --n_records 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import sha256_file  # noqa: E402

FRAME_HW = 112
CLIP_FRAMES = 40  # > 32 so temporal windowing has room to move


def synth_clip(rng: np.random.Generator, n_frames: int, size: int) -> tuple[np.ndarray, float, float]:
    """One synthetic clip and its maximum/minimum area, standing in for EDV/ESV.

    A bright ellipse on a dark speckled background, with sinusoidally oscillating
    semi-axes.
    """
    period = float(rng.uniform(12.0, 22.0))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    base_r = float(rng.uniform(0.18, 0.30)) * size
    amplitude = float(rng.uniform(0.25, 0.45))  # fractional radius swing
    cy = size / 2.0 + float(rng.uniform(-4, 4))
    cx = size / 2.0 + float(rng.uniform(-4, 4))
    aspect = float(rng.uniform(0.7, 1.3))

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    frames = np.empty((n_frames, size, size), dtype=np.float32)
    areas = np.empty(n_frames, dtype=np.float64)

    for t in range(n_frames):
        scale = 1.0 + amplitude * np.sin(2.0 * np.pi * t / period + phase)
        ry = base_r * scale
        rx = base_r * scale * aspect
        radial = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        # Soft edge so frame differencing registers motion.
        interior = np.clip(1.5 - radial, 0.0, 1.0)
        speckle = rng.normal(0.0, 0.04, size=(size, size)).astype(np.float32)
        frames[t] = np.clip(0.12 + 0.75 * interior + speckle, 0.0, 1.0)
        areas[t] = np.pi * ry * rx

    # Scale pixel area to a plausible millilitre range so z-scoring and the
    # EDV >= ESV constraint behave as on real data.
    to_ml = 150.0 / float(np.pi * (0.30 * size) ** 2 * 1.45)
    edv = float(areas.max() * to_ml)
    esv = float(areas.min() * to_ml)
    return frames, edv, esv


def flow_magnitude(frames: np.ndarray) -> np.ndarray:
    """Frame-to-frame absolute difference, standing in for flow magnitude.

    Shape (T-1, H, W) float32, matching scripts/compute_flow_raw.py. Flow-guided
    masking consumes only a per-pixel motion score, so a full optical-flow field
    (and an OpenCV build providing it) is not required here.
    """
    return np.abs(np.diff(frames, axis=0)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", type=Path, required=True, help="Root for the synthetic dataset.")
    ap.add_argument("--n_records", type=int, default=12,
                    help="Total records. Split 50/25/25 into TRAIN/VAL/TEST.")
    ap.add_argument("--frames", type=int, default=CLIP_FRAMES)
    ap.add_argument("--size", type=int, default=FRAME_HW)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_groups", type=int, default=None,
                    help="Spread group_id over this many groups, for exercising "
                         "group-disjoint fold generation. Default: n_records // 2.")
    args = ap.parse_args()

    if args.n_records < 4:
        ap.error("--n_records must be at least 4 so every split is non-empty")

    npz_dir = args.out_dir / "npz"
    flow_dir = args.out_dir / "flow"
    manifest_dir = args.out_dir / "manifests"
    for d in (npz_dir, flow_dir, manifest_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n_groups = args.n_groups if args.n_groups is not None else max(2, args.n_records // 2)

    rows = []
    n_train = max(2, int(round(args.n_records * 0.5)))
    n_val = max(1, int(round(args.n_records * 0.25)))

    for i in range(args.n_records):
        stem = f"SYNTH{i:04d}"
        frames, edv, esv = synth_clip(rng, args.frames, args.size)

        # Same on-disk format as preprocess_to_npz.py: key "video",
        # shape (T, H, W, 1), float32 in [0, 1].
        np.savez_compressed(npz_dir / f"{stem}.npz", video=frames[..., None].astype(np.float32))
        np.save(flow_dir / f"{stem}.npy", flow_magnitude(frames))

        if i < n_train:
            split = "TRAIN"
        elif i < n_train + n_val:
            split = "VAL"
        else:
            split = "TEST"

        rows.append({
            "stem": stem,
            "edv_ml": round(edv, 3),
            "esv_ml": round(esv, 3),
            "split": split,
            "group_id": f"gsynth{i % n_groups:03d}",
        })

    import pandas as pd

    df = pd.DataFrame(rows)

    labelled = manifest_dir / "synthetic_labelled.csv"
    df.to_csv(labelled, index=False)

    # TRAIN-only pretraining manifest, for exercising split-restricted pretraining.
    pretrain_train_only = manifest_dir / "synthetic_pretrain_trainonly.csv"
    df[df["split"] == "TRAIN"][["stem", "split", "group_id"]].to_csv(pretrain_train_only, index=False)

    # Unlabelled manifest over every record, for the transductive regime.
    pretrain_all = manifest_dir / "synthetic_pretrain_all.csv"
    df[["stem", "split", "group_id"]].to_csv(pretrain_all, index=False)

    counts = df["split"].value_counts().sort_index().to_dict()
    print(f"Synthetic dataset written to {args.out_dir}")
    print(f"  records : {len(df)}  ({counts})")
    print(f"  groups  : {df['group_id'].nunique()}")
    print(f"  clips   : {npz_dir}  ({args.frames} frames, {args.size}x{args.size})")
    print(f"  flow    : {flow_dir}")
    for m in (labelled, pretrain_train_only, pretrain_all):
        print(f"  manifest: {m.relative_to(args.out_dir)}  sha256={sha256_file(m)[:16]}...")
    print("\nSynthetic geometry, not echocardiograms; not valid for reporting results.")


if __name__ == "__main__":
    main()
