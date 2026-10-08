"""Standardise echocardiogram studies into the model's NPZ input contract.

Output contract
---------------
One file per study, ``<stem>.npz``, holding key ``"video"`` of shape
``(T, 112, 112, 1)``, float32 in ``[0, 1]``.

``T`` is the study's **native frame count and is preserved exactly**. This is not
incidental: the encoder consumes a fixed 32-frame window, but the window is
selected at load time by the datasets in ``src/echoverse_mae/data/`` under a
length-dependent temporal stride (stride 1 / 2 / 4 for ``T < 64`` /
``64 <= T < 160`` / ``T >= 160``), and evaluation tiles overlapping windows and
ranks them by selector entropy. Both need the full-length sequence on disk. A
preprocessing step that resampled every study to exactly 32 frames would collapse
the stride to 1, leave a single window to choose from, and change the temporal
content the model sees -- so this script refuses to do it. See
``docs/preprocessing.md``.

Region of interest
------------------
Echocardiograms carry burned-in scanner chrome: ECG traces, scale bars, probe
markers, vendor text. Left in place these are a shortcut for representation
learning and, in the case of text, an identifiability risk. The published
pipeline removed them with a U-Net scan-sector segmenter, released as EchoROI:

    https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation

``--source avi`` applies that model directly (``--roi_onnx``), which is the path
used for EchoNet-Dynamic. For DICOM, PNG frames, or any other vendor's export,
run EchoROI's own CLI or its dataset-preprocessing notebook first to obtain
ROI-masked NPZ, then bring the result here with ``--source npz``.

Record selection
----------------
``--manifest`` restricts processing to an explicit record list, which is the
recommended path: it makes the preprocessed set a stated quantity rather than
whatever happened to be in a directory. ``--input_dir`` alone still works for the
initial pass over a freshly downloaded dataset, where no manifest exists yet.

``--write_manifest`` emits a manifest of what was produced, ready to hand to
scripts/build_manifest.py. A ``.provenance.json`` sidecar records the settings and
the SHA-256 of the ROI model, so the preprocessed set is attributable.

Examples
--------
EchoNet-Dynamic (AVI in, EchoROI masking):

    python scripts/preprocess_to_npz.py \
      --source avi \
      --input_dir  data/echonet_dynamic/Videos \
      --output_dir data/echonet_dynamic_npz \
      --roi_onnx   models/echoroi_unified.onnx \
      --write_manifest manifests/preprocessed.csv

Already-ROI-masked NPZ (MIMIC-IV-ECHO, or your own EchoROI output):

    python scripts/preprocess_to_npz.py \
      --source npz \
      --input_dir  data/mimic_iv_echo/npz \
      --output_dir data/mimic_iv_echo/npz_112
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import cv2
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

OUT_SIZE = 112
AVI_SUFFIXES = (".avi", ".mp4", ".mov", ".mkv")

# The ROI segmenter is a fully convolutional U-Net trained at 256x256; masks are
# predicted at that size and resized to the source frame before being applied.
ROI_INPUT_SIZE = 256
ROI_THRESHOLD = 0.5

# Worker-local ONNX session. Each process builds one on first use: an
# InferenceSession is not picklable, so it cannot be passed through the pool.
_ROI_SESSION = None
_ROI_IO: Tuple[str, str] = ("", "")


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Record selection
# ---------------------------------------------------------------------------

def find_inputs(input_dir: Path, source: str) -> List[Path]:
    """Every candidate input under input_dir. Used when no manifest is supplied."""
    if source == "avi":
        files = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AVI_SUFFIXES]
    else:
        files = [p for p in input_dir.rglob("*.npz") if p.is_file()]
    return sorted(files)


def find_inputs_from_manifest(input_dir: Path, manifest_path: Path, source: str) -> List[Path]:
    """Resolve the manifest's records to source files, failing on any that are absent.

    A missing source is an error rather than a skip: quietly preprocessing a
    subset would make every downstream count wrong while leaving the manifest
    hash unchanged.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from echoverse_mae.data.manifest import read_manifest_frame

    stems = read_manifest_frame(manifest_path)["stem"].astype(str).tolist()
    by_stem = {p.stem: p for p in find_inputs(input_dir, source)}
    paths, missing = [], []
    for stem in stems:
        if stem in by_stem:
            paths.append(by_stem[stem])
        else:
            missing.append(stem)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(stems)} manifest records have no source file under "
            f"{input_dir} (e.g. {missing[:5]})."
        )
    return paths


# ---------------------------------------------------------------------------
# Frame readers
# ---------------------------------------------------------------------------

def read_video_frames(video_path: Path) -> np.ndarray:
    """Read every frame of a video file. Returns (T, H, W, 3) uint8 BGR.

    Reads to exhaustion rather than trusting CAP_PROP_FRAME_COUNT, which several
    codecs report incorrectly, and which would silently change T.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return np.stack(frames, axis=0)


def read_npz_frames(npz_path: Path, in_key: Optional[str] = None) -> np.ndarray:
    """Read a stored sequence as (T, H, W) or (T, H, W, C), native dtype.

    Accepts the layouts the source datasets actually use: (T,H,W), (T,H,W,1),
    (T,H,W,3), (1,T,H,W) and (T,1,H,W).
    """
    z = np.load(npz_path)
    if in_key is not None:
        if in_key not in z:
            raise KeyError(f"Missing key '{in_key}' in {npz_path.name}. Keys: {list(z.keys())}")
        x = z[in_key]
    else:
        for key in ("video", "frames"):
            if key in z:
                x = z[key]
                break
        else:
            raise KeyError(
                f"{npz_path.name} has neither 'video' nor 'frames'. Keys: {list(z.keys())}. "
                "Pass --in_key to name the array explicitly."
            )

    if x.ndim == 3:                                   # (T,H,W)
        return x
    if x.ndim == 4:
        if x.shape[-1] in (1, 3):                     # (T,H,W,C)
            return x
        if x.shape[0] == 1:                           # (1,T,H,W)
            return x[0]
        if x.shape[1] == 1:                           # (T,1,H,W)
            return x[:, 0]
    raise ValueError(f"{npz_path.name}: unsupported video shape {x.shape}")


# ---------------------------------------------------------------------------
# ROI masking
# ---------------------------------------------------------------------------

def _roi_session(roi_onnx: Path):
    """Build (once per process) and return the ONNX session and its IO names."""
    global _ROI_SESSION, _ROI_IO
    if _ROI_SESSION is None:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(roi_onnx), providers=["CPUExecutionProvider"])
        _ROI_SESSION = sess
        _ROI_IO = (sess.get_inputs()[0].name, sess.get_outputs()[0].name)
    return _ROI_SESSION, _ROI_IO


def predict_roi_mask(gray_frame: np.ndarray, roi_onnx: Path, threshold: float) -> np.ndarray:
    """Predict a binary scan-sector mask from one grayscale frame.

    Returns a (ROI_INPUT_SIZE, ROI_INPUT_SIZE) uint8 mask in {0, 1}.
    """
    sess, (in_name, out_name) = _roi_session(roi_onnx)

    x = cv2.resize(gray_frame, (ROI_INPUT_SIZE, ROI_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    x = (x.astype(np.float32) / 255.0)[None, :, :, None]

    y = np.squeeze(sess.run([out_name], {in_name: x})[0]).astype(np.float32)
    # Exported checkpoints differ in whether the final sigmoid is baked in.
    if y.min() < -0.1 or y.max() > 1.1:
        y = 1.0 / (1.0 + np.exp(-y))
    return (np.clip(y, 0.0, 1.0) >= threshold).astype(np.uint8)


def apply_roi_mask(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero every pixel outside the scan sector, across all frames.

    One mask is broadcast over the whole study rather than segmented per frame:
    the sector geometry is fixed by the probe and the display for the duration of
    a recording, so per-frame segmentation would only add frame-to-frame mask
    jitter to an otherwise static boundary.
    """
    H, W = frames.shape[1], frames.shape[2]
    mask_hw = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if frames.ndim == 4:
        return frames * mask_hw[None, :, :, None]
    return frames * mask_hw[None, :, :]


# ---------------------------------------------------------------------------
# Spatial and intensity standardisation
# ---------------------------------------------------------------------------

def to_grayscale(frames: np.ndarray) -> np.ndarray:
    """(T,H,W,3) BGR or (T,H,W,1) or (T,H,W) -> (T,H,W), dtype preserved."""
    if frames.ndim == 3:
        return frames
    if frames.shape[-1] == 1:
        return frames[..., 0]
    if frames.shape[-1] == 3:
        return np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0)
    raise ValueError(f"Cannot convert shape {frames.shape} to grayscale")


def resize_frames(gray: np.ndarray, letterbox: bool) -> np.ndarray:
    """(T,H,W) float32 in [0,1] -> (T,112,112) float32 in [0,1].

    Resizing happens after intensity normalisation, not before. On a source that
    is not already 112x112 the two orders differ by up to 0.5/255 per pixel,
    because resizing 8-bit data quantises the interpolated result. Normalising
    first is what produced the published external-cohort clips (verified
    bit-identical on that cohort; a no-op for EchoNet-Dynamic, whose frames arrive
    at 112x112 already).

    Default is a direct resize, which is what the published run used: both source
    cohorts are square after their ROI stage (EchoNet 112x112, MIMIC 256x256), so
    a direct resize and an aspect-preserving one are the same operation there.

    ``--letterbox`` preserves aspect ratio and zero-pads to centre the content,
    matching ``preprocess_video_spatial`` in ``src/echoverse_mae/data/eval_dataset.py``
    and EchoROI's own convention. Use it for non-square sources, where a direct
    resize would anisotropically stretch the sector and distort chamber geometry.
    """
    T = gray.shape[0]
    out = np.zeros((T, OUT_SIZE, OUT_SIZE), dtype=np.float32)

    if letterbox:
        H, W = gray.shape[1], gray.shape[2]
        scale = OUT_SIZE / max(H, W)
        new_h, new_w = max(1, int(H * scale)), max(1, int(W * scale))
        top, left = (OUT_SIZE - new_h) // 2, (OUT_SIZE - new_w) // 2
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        for t in range(T):
            out[t, top:top + new_h, left:left + new_w] = cv2.resize(
                gray[t], (new_w, new_h), interpolation=interp
            )
        return out

    for t in range(T):
        h, w = gray[t].shape[:2]
        interp = cv2.INTER_AREA if (h > OUT_SIZE or w > OUT_SIZE) else cv2.INTER_LINEAR
        out[t] = cv2.resize(gray[t], (OUT_SIZE, OUT_SIZE), interpolation=interp)
    return out


def to_float32_01(frames: np.ndarray) -> np.ndarray:
    """uint8 [0,255], uint16, or float [0,1] -> float32 [0,1]."""
    if frames.dtype == np.uint16:
        return np.clip(frames.astype(np.float32) / 65535.0, 0.0, 1.0)
    x = frames.astype(np.float32)
    if x.max() > 1.5:
        x /= 255.0
    return np.clip(x, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Per-record pipeline
# ---------------------------------------------------------------------------

def process_one(
    path: Path,
    out_dir: Path,
    source: str,
    in_key: Optional[str],
    roi_onnx: Optional[Path],
    roi_threshold: float,
    letterbox: bool,
    overwrite: bool,
) -> Tuple[str, str, str, int]:
    """Preprocess one study. Returns (stem, source_path, out_path, n_frames)."""
    stem = path.stem
    out_path = out_dir / f"{stem}.npz"

    if out_path.exists() and not overwrite:
        with np.load(out_path) as z:
            return stem, str(path), str(out_path), int(z["video"].shape[0])

    frames = read_video_frames(path) if source == "avi" else read_npz_frames(path, in_key)
    n_native = int(frames.shape[0])

    if roi_onnx is not None:
        rep = to_grayscale(frames[n_native // 2 : n_native // 2 + 1])[0]
        if rep.dtype != np.uint8:  # the segmenter was trained on 8-bit input
            rep = np.clip(rep.astype(np.float32) * (255.0 if rep.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        frames = apply_roi_mask(frames, predict_roi_mask(rep, roi_onnx, roi_threshold))

    # Normalise before resizing: see resize_frames.
    gray = to_float32_01(to_grayscale(frames))
    video = np.clip(resize_frames(gray, letterbox), 0.0, 1.0)[..., None]

    # The invariant this script exists to hold.
    if video.shape[0] != n_native:
        raise AssertionError(
            f"{stem}: frame count changed {n_native} -> {video.shape[0]}. "
            "Preprocessing must preserve native length; windowing is a load-time step."
        )
    if video.shape[1:] != (OUT_SIZE, OUT_SIZE, 1) or video.dtype != np.float32:
        raise AssertionError(f"{stem}: expected (T,112,112,1) float32, got {video.shape} {video.dtype}")

    np.savez_compressed(out_path, video=video)
    return stem, str(path), str(out_path), n_native


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", choices=["avi", "npz"], required=True,
                    help="avi: decode video files (EchoNet-Dynamic). "
                         "npz: read stored frame arrays (MIMIC-IV-ECHO, EchoROI output).")
    ap.add_argument("--input_dir", type=str, required=True,
                    help="Directory of source files (searched recursively).")
    ap.add_argument("--output_dir", type=str, required=True,
                    help="Directory for standardised output .npz files.")
    ap.add_argument("--manifest", type=str, default=None,
                    help="Restrict processing to the records named by this manifest. "
                         "Recommended: makes the preprocessed set explicit.")
    ap.add_argument("--in_key", type=str, default=None,
                    help="NPZ array key. Default: 'video', else 'frames'.")
    ap.add_argument("--roi_onnx", type=str, default=None,
                    help="EchoROI scan-sector U-Net (ONNX). Required for --source avi "
                         "unless --no_roi is given. Omit for inputs already ROI-masked.")
    ap.add_argument("--roi_threshold", type=float, default=ROI_THRESHOLD,
                    help=f"Mask probability threshold (default {ROI_THRESHOLD}).")
    ap.add_argument("--no_roi", action="store_true",
                    help="Skip ROI masking. Only correct when the input is already "
                         "masked, or when reproducing a no-ROI ablation.")
    ap.add_argument("--letterbox", action="store_true",
                    help="Aspect-preserving resize with zero padding instead of a "
                         "direct resize. Use for non-square sources.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Reprocess records that already have an output file.")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_files", type=int, default=None)
    ap.add_argument("--write_manifest", type=str, default=None)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not input_dir.exists():
        ap.error(f"--input_dir does not exist: {input_dir}")
    ensure_dir(out_dir)

    roi_onnx: Optional[Path] = None
    if not args.no_roi:
        if args.roi_onnx:
            roi_onnx = Path(args.roi_onnx)
            if not roi_onnx.exists():
                ap.error(f"--roi_onnx does not exist: {roi_onnx}")
        elif args.source == "avi":
            ap.error(
                "--source avi needs --roi_onnx (EchoROI scan-sector model) so that burned-in "
                "overlays are removed, or an explicit --no_roi. See docs/preprocessing.md."
            )

    if args.manifest:
        files = find_inputs_from_manifest(input_dir, Path(args.manifest), args.source)
        print(f"Selected {len(files)} records from manifest {Path(args.manifest).name}")
    else:
        files = find_inputs(input_dir, args.source)
        print(f"Found {len(files)} {args.source} input(s) under {input_dir}")
        print("[note] no --manifest given: processing every file in the directory. "
              "Pass --write_manifest so the produced set is recorded.")
    if not files:
        ap.error(f"No {args.source} inputs found under {input_dir}")

    if args.max_files is not None:
        files = files[: int(args.max_files)]
        print(f"Truncated to {len(files)} files (--max_files)")

    if roi_onnx is None:
        print("[note] ROI masking disabled: inputs are assumed already scan-sector masked.")
    else:
        print(f"ROI model: {roi_onnx.name}  sha256={sha256_file(roi_onnx)[:16]}...  "
              f"threshold={args.roi_threshold}")

    work = dict(
        out_dir=out_dir, source=args.source, in_key=args.in_key, roi_onnx=roi_onnx,
        roi_threshold=float(args.roi_threshold), letterbox=bool(args.letterbox),
        overwrite=bool(args.overwrite),
    )

    rows: List[Tuple[str, str, str, int]] = []
    failures: List[Tuple[str, str]] = []

    if args.num_workers <= 1:
        for p in tqdm(files, desc=f"Preprocess {args.source}→NPZ"):
            try:
                rows.append(process_one(p, **work))
            except Exception as exc:
                failures.append((p.name, str(exc)))
    else:
        with ProcessPoolExecutor(max_workers=int(args.num_workers)) as ex:
            futs = {ex.submit(process_one, p, **work): p for p in files}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Preprocess {args.source}→NPZ"):
                try:
                    rows.append(fut.result())
                except Exception as exc:
                    failures.append((futs[fut].name, str(exc)))

    for name, msg in failures:
        print(f"[FAIL] {name}: {msg}")

    if not rows:
        raise SystemExit("Nothing was written; every record failed.")

    lengths = sorted(r[3] for r in rows)
    n_short = sum(1 for n in lengths if n < 32)
    print(f"\nWrote {len(rows)} records to {out_dir}  ({len(failures)} failed)")
    print(f"Native frame count: min={lengths[0]}  median={lengths[len(lengths) // 2]}  max={lengths[-1]}")
    if n_short:
        print(f"[warn] {n_short} record(s) have fewer than 32 frames. The datasets zero-pad "
              f"these; pass --min_frames 32 to build_manifest.py to exclude them instead.")

    if args.write_manifest:
        manifest = Path(args.write_manifest)
        ensure_dir(manifest.parent)
        with open(manifest, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stem", "source_path", "out_npz", "n_frames"])
            for r in sorted(rows, key=lambda x: x[0]):
                w.writerow(list(r))
        print("Wrote manifest:", manifest)

        sidecar = manifest.with_suffix(manifest.suffix + ".provenance.json")
        sidecar.write_text(json.dumps({
            "stage": "preprocess",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": args.source,
            "input_dir": str(input_dir),
            "output_dir": str(out_dir),
            "record_manifest": str(args.manifest) if args.manifest else None,
            "n_records_written": len(rows),
            "n_records_failed": len(failures),
            "output_contract": {
                "key": "video", "shape": ["T", OUT_SIZE, OUT_SIZE, 1],
                "dtype": "float32", "range": [0.0, 1.0],
                "temporal_resampling": "none; native frame count preserved",
            },
            "roi": {
                "applied": roi_onnx is not None,
                "model": roi_onnx.name if roi_onnx else None,
                "model_sha256": sha256_file(roi_onnx) if roi_onnx else None,
                "threshold": float(args.roi_threshold),
                "mask_scope": "single representative (middle) frame, broadcast over the study",
                "tool": "EchoROI (https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation)",
            },
            "spatial": {"resize": "letterbox+zeropad" if args.letterbox else "direct", "size": OUT_SIZE},
            "frame_counts": {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]},
        }, indent=2) + "\n")
        print("Wrote provenance:", sidecar)

    if failures:
        raise SystemExit(f"{len(failures)} record(s) failed; see [FAIL] lines above.")
    print("Done.")


if __name__ == "__main__":
    main()
