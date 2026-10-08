"""
Compute raw TV-L1 optical flow magnitude from preprocessed NPZ video sequences.

Produces per-study .npy sidecar files of shape (T-1, H, W) float32 containing
frame-to-frame flow magnitude √(u² + v²). These are consumed at training time
by the pretrain dataset for on-the-fly flow-guided masking.

Usage:
    # EchoNet Dynamic
    python scripts/compute_flow_raw.py \
        --npz_dir data/echonet_dynamic_npz \
        --flow_dir data/echonet_dynamic_flow_raw

    # MIMIC
    python scripts/compute_flow_raw.py \
        --npz_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz \
        --flow_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/flow_raw

    # Resume interrupted run (skip existing)
    python scripts/compute_flow_raw.py \
        --npz_dir data/echonet_dynamic_npz \
        --flow_dir data/echonet_dynamic_flow_raw \
        --no-overwrite
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_video_gray(npz_path: Path) -> np.ndarray:
    """
    Load full-length video from NPZ with key "video".

    Returns:
        video: (T, H, W) float32 [0, 1]
    """
    z = np.load(npz_path)

    if "video" not in z:
        raise KeyError(
            f"{npz_path.name}: expected key 'video', found {list(z.keys())}"
        )

    v = z["video"]

    # Normalise to 3-D (T, H, W)
    if v.ndim == 4 and v.shape[-1] == 1:
        v = v[..., 0]
    elif v.ndim == 4 and v.shape[0] == 1:
        v = v[0]

    if v.ndim != 3:
        raise ValueError(f"{npz_path.name}: unexpected shape after squeeze: {v.shape}")

    v = v.astype(np.float32)
    if v.max() > 1.0:
        v /= 255.0

    return v


# ---------------------------------------------------------------------------
# TV-L1 optical flow
# ---------------------------------------------------------------------------

def _make_tvl1():
    """Create TV-L1 optical flow estimator (requires opencv-contrib-python)."""
    if hasattr(cv2, "optflow") and hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
        return cv2.optflow.DualTVL1OpticalFlow_create()
    if hasattr(cv2, "DualTVL1OpticalFlow_create"):
        return cv2.DualTVL1OpticalFlow_create()
    raise RuntimeError(
        "TV-L1 not available. Install: pip install opencv-contrib-python"
    )


def compute_flow_magnitude(video: np.ndarray) -> np.ndarray:
    """
    Compute TV-L1 optical flow magnitude for a full video sequence.

    Args:
        video: (T, H, W) float32 [0, 1]

    Returns:
        flow_mag: (T-1, H, W) float32, magnitude between consecutive frames
    """
    T = video.shape[0]
    frames_u8 = np.clip(video * 255.0, 0, 255).astype(np.uint8)

    tvl1 = _make_tvl1()
    mags = []

    for t in range(T - 1):
        flow = tvl1.calc(frames_u8[t], frames_u8[t + 1], None)  # (H, W, 2)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).astype(np.float32)
        mags.append(mag)

    return np.stack(mags, axis=0)  # (T-1, H, W)


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_one(npz_path: Path, flow_dir: Path, overwrite: bool) -> str:
    """
    Compute and save flow magnitude for a single NPZ file.

    Returns:
        Status string: "ok", "skipped", or error message.
    """
    out_path = flow_dir / f"{npz_path.stem}.npy"

    if out_path.exists() and not overwrite:
        return "skipped"

    video = load_video_gray(npz_path)
    flow_mag = compute_flow_magnitude(video)
    np.save(out_path, flow_mag)
    return "ok"


def main():
    parser = argparse.ArgumentParser(
        description="Compute TV-L1 optical flow magnitude from NPZ video sequences."
    )
    parser.add_argument(
        "--npz_dir", type=Path, required=True,
        help="Directory containing preprocessed .npz files with 'video' key.",
    )
    parser.add_argument(
        "--flow_dir", type=Path, required=True,
        help="Output directory for .npy flow magnitude sidecars.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", default=True,
        help="Overwrite existing flow files (default: True).",
    )
    parser.add_argument(
        "--no-overwrite", dest="overwrite", action="store_false",
        help="Skip NPZs that already have a flow file.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N files (for testing).",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="Restrict processing to the records named by this manifest, instead of "
             "every .npz in --npz_dir.",
    )
    args = parser.parse_args()

    npz_dir: Path = args.npz_dir
    flow_dir: Path = args.flow_dir

    if not npz_dir.exists():
        raise FileNotFoundError(f"NPZ directory not found: {npz_dir}")

    flow_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest is not None:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from echoverse_mae.data.manifest import read_manifest_frame

        stems = read_manifest_frame(args.manifest)["stem"].astype(str).tolist()
        by_stem = {p.stem: p for p in npz_dir.rglob("*.npz")}
        missing = [s for s in stems if s not in by_stem]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(stems)} manifest records have no NPZ under "
                f"{npz_dir} (e.g. {missing[:5]})."
            )
        npz_files = [by_stem[s] for s in stems]
        print(f"Selected {len(npz_files)} records from manifest {args.manifest.name}")
    else:
        npz_files = sorted(npz_dir.rglob("*.npz"))

    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")

    if args.limit:
        npz_files = npz_files[: args.limit]

    print(f"NPZ directory : {npz_dir}  ({len(npz_files)} files)")
    print(f"Output directory: {flow_dir}")
    print(f"Overwrite      : {args.overwrite}")
    print()

    counts = {"ok": 0, "skipped": 0, "failed": 0}

    for p in tqdm(npz_files, desc="Computing flow magnitude"):
        try:
            status = process_one(p, flow_dir, args.overwrite)
            counts[status] += 1
        except Exception as e:
            counts["failed"] += 1
            tqdm.write(f"[FAIL] {p.stem}: {type(e).__name__}: {e}")

    print()
    print("=" * 60)
    print(f"Done.  ok={counts['ok']}  skipped={counts['skipped']}  failed={counts['failed']}")
    print(f"Output: {flow_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
