# src/echoverse_mae/data/eval_dataset.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

# Import temporal sampling utilities
from echoverse_mae.data.finetune_dataset import get_indices
from echoverse_mae.data.manifest import DatasetManifest, load_manifest


# ═══════════════════════════════════════════════════════════════════════════════
# The encoder's fixed temporal input length. Windowed datasets sample this many
# frames from a full-length clip; NPZEvalDataset requires it already.
CLIP_FRAMES = 32

# Spatial preprocessing: aspect-ratio preserving resize + center padding to 112x112
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_video_spatial(
    video: np.ndarray,
    target_size: int = 112,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Resize and pad video frames to target_size x target_size while preserving aspect ratio.
    Also normalizes pixel values to [0, 1] if needed.
    
    Args:
        video: (T, H, W, C) or (T, H, W) input video
        target_size: Output spatial size (default 112)
        interpolation: OpenCV interpolation flag
    
    Returns:
        (T, target_size, target_size, C) preprocessed video, float32 in [0,1]
    """
    # Handle both (T, H, W, C) and (T, H, W) formats
    if video.ndim == 3:
        video = video[..., np.newaxis]  # Add channel dim
    
    T, H, W, C = video.shape
    
    # ─── Normalize pixel values to [0, 1] ───
    # Handle uint8 [0, 255], uint16, or already-normalized float
    if video.dtype == np.uint8:
        video = video.astype(np.float32) / 255.0
    elif video.dtype == np.uint16:
        video = video.astype(np.float32) / 65535.0
    elif video.dtype in (np.float32, np.float64):
        # Check if already normalized or needs normalization
        if video.max() > 1.5:  # Likely [0, 255] stored as float
            video = video.astype(np.float32) / 255.0
        else:
            video = video.astype(np.float32)
    else:
        video = video.astype(np.float32)
    
    # Skip spatial resize if already correct size
    if H == target_size and W == target_size:
        return video
    
    # Compute scaling factor to fit within target_size while preserving aspect ratio
    scale = target_size / max(H, W)
    new_h = int(H * scale)
    new_w = int(W * scale)
    
    # Preallocate output
    output = np.zeros((T, target_size, target_size, C), dtype=np.float32)
    
    # Compute padding offsets to center the resized content
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    
    for t in range(T):
        frame = video[t]  # (H, W, C)
        
        # Resize
        if C == 1:
            resized = cv2.resize(frame[:, :, 0], (new_w, new_h), interpolation=interpolation)
            resized = resized[..., np.newaxis]
        else:
            resized = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)
        
        # Place in center
        output[t, pad_top:pad_top + new_h, pad_left:pad_left + new_w, :] = resized
    
    return output


def _resolve_manifest(
    manifest: DatasetManifest | Path | str,
    split: Optional[str],
    fold: Optional[int],
    require_labels: bool,
    max_files: Optional[int],
) -> DatasetManifest:
    """Resolve a manifest argument, requiring a split for labelled evaluation.

    ``split=None`` is permitted only with ``require_labels=False``, for label-free
    inference.
    """
    if isinstance(manifest, DatasetManifest):
        return manifest
    if require_labels and split is None:
        raise ValueError(
            "Labelled evaluation requires an explicit split. Pass split='TEST' "
            "(or 'VAL'/'TRAIN', or a --fold) so the evaluated record set is "
            "stated and checkable. For label-free inference use "
            "require_labels=False."
        )
    return load_manifest(
        Path(manifest),
        split=split,
        fold=fold,
        require_labels=require_labels,
        max_rows=max_files,
    )


def _rows_from_manifest(manifest: DatasetManifest, npz_dir: Path) -> List["EvalRow"]:
    """Build eval rows. A manifest record with no NPZ on disk is an error, since
    dropping it would change the reported denominator without changing the
    manifest hash.
    """
    rows: List[EvalRow] = []
    missing: List[str] = []
    has_labels = "edv_ml" in manifest.rows.columns and "esv_ml" in manifest.rows.columns
    for rec in manifest.rows.itertuples(index=False):
        stem = str(getattr(rec, "stem"))
        if not (npz_dir / f"{stem}.npz").exists():
            missing.append(stem)
            continue
        if has_labels:
            edv = float(getattr(rec, "edv_ml"))
            esv = float(getattr(rec, "esv_ml"))
        else:
            edv = esv = float("nan")
        rows.append(EvalRow(stem=stem, edv_ml=edv, esv_ml=esv))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {manifest.n_rows} manifest records have no NPZ under "
            f"{npz_dir} (e.g. {missing[:5]}). Preprocess the missing records, or "
            "rebuild the manifest with scripts/build_manifest.py."
        )
    if not rows:
        raise FileNotFoundError(
            f"Manifest {manifest.path.name} split={manifest.split} selected no usable rows."
        )
    return rows


@dataclass
class EvalRow:
    stem: str
    edv_ml: float  # can be np.nan
    esv_ml: float  # can be np.nan


class NPZEvalDataset(Dataset):
    """
    Generic evaluation dataset.

    Expects clips that are ALREADY cropped to the model input length:
      - npz_dir/<stem>.npz with key "video" shape (32,112,112,1) float32 in [0,1]
      - an explicit manifest (see echoverse_mae.data.manifest) with a stem column
        and, for labelled evaluation, EDV/ESV plus a split column

    This is not the reproduction path. ``scripts/preprocess_to_npz.py`` stores clips
    at native length, because window selection is a load-time step; use
    ``NPZWindowedEvalDataset`` (``eval_curve_mil.py --window ...``) for those. This
    class exists for externally supplied pre-cropped clips, and rejects anything
    that is not 32 frames rather than passing a wrong-length tensor to the encoder.

    Labelled evaluation requires an explicit ``split`` (or ``fold``).

    Returns:
      video: torch.float32 (1,32,112,112)
      y: dict with "edv_ml", "esv_ml" (float32, can be NaN)
      stem: str
    """

    def __init__(
        self,
        npz_dir: Path,
        manifest: DatasetManifest | Path | str,
        split: Optional[str] = None,
        fold: Optional[int] = None,
        require_labels: bool = True,
        max_files: Optional[int] = None,
    ):
        self.npz_dir = Path(npz_dir)
        if not self.npz_dir.exists():
            raise FileNotFoundError(f"Missing npz_dir: {self.npz_dir}")

        self.manifest = _resolve_manifest(manifest, split, fold, require_labels, max_files)
        self.rows = _rows_from_manifest(self.manifest, self.npz_dir)

    @property
    def manifest_provenance(self) -> Dict[str, Any]:
        return dict(self.manifest.provenance())

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        p = self.npz_dir / f"{r.stem}.npz"
        z = np.load(p)
        
        # Support both "video" and "frames" keys (MIMIC uses "frames")
        if "video" in z:
            v = z["video"]  # (32,H,W,1) or (32,H,W)
        elif "frames" in z:
            v = z["frames"]  # MIMIC format
        else:
            raise KeyError(f"npz {p.name} has neither 'video' nor 'frames' key. Keys: {list(z.keys())}")
        
        # Ensure 4D: (T, H, W, C)
        if v.ndim == 3:
            v = v[..., np.newaxis]
        
        # Spatial preprocessing: resize/pad to 112x112 if needed
        v = preprocess_video_spatial(v, target_size=112)

        if v.shape[0] != CLIP_FRAMES:
            raise ValueError(
                f"{p.name} has {v.shape[0]} frames; this dataset requires exactly "
                f"{CLIP_FRAMES}. Clips produced by scripts/preprocess_to_npz.py keep "
                f"their native length, so temporal windowing has to happen here: run "
                f"eval_curve_mil.py with --window entropy (the reported protocol) or "
                f"--window middle (the compute-matched baseline). See docs/preprocessing.md."
            )

        video = torch.from_numpy(v).permute(3, 0, 1, 2).contiguous().float()  # (1,32,112,112)

        y = {
            "edv_ml": np.float32(r.edv_ml),
            "esv_ml": np.float32(r.esv_ml),
        }
        return video, y, r.stem


class NPZWindowedEvalDataset(Dataset):
    """
    Windowed evaluation dataset for full-length videos.
    
    Expects:
      - npz_dir/<stem>.npz with key "video" shape (T,112,112,1) where T is variable
      - an explicit manifest (see echoverse_mae.data.manifest); labelled use
        requires an explicit split/fold selection
    
    Applies temporal sampling with specified window mode (start/middle/end).
    Uses the same physiology-aware stride selection as training.
    
    Returns:
      video: torch.float32 (1,32,112,112)
      y: dict with "edv_ml", "esv_ml" (float32, can be NaN)
      meta: dict with "stem", "window", "T_original", "stride", "start_frame"
    """

    def __init__(
        self,
        npz_dir: Path,
        manifest: DatasetManifest | Path | str,
        window: Literal["start", "middle", "end"] = "middle",
        split: Optional[str] = None,
        fold: Optional[int] = None,
        require_labels: bool = True,
        max_files: Optional[int] = None,
    ):
        self.npz_dir = Path(npz_dir)
        self.window = window

        if not self.npz_dir.exists():
            raise FileNotFoundError(f"Missing npz_dir: {self.npz_dir}")
        if window not in ("start", "middle", "end"):
            raise ValueError(f"Invalid window: {window}")

        self.manifest = _resolve_manifest(manifest, split, fold, require_labels, max_files)
        self.rows = _rows_from_manifest(self.manifest, self.npz_dir)

    @property
    def manifest_provenance(self) -> Dict[str, Any]:
        return dict(self.manifest.provenance())

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        p = self.npz_dir / f"{r.stem}.npz"
        z = np.load(p)
        
        # Support both "video" and "frames" keys (MIMIC uses "frames")
        if "video" in z:
            v = z["video"]  # (T,H,W,1) or (T,H,W) - full length
        elif "frames" in z:
            v = z["frames"]  # MIMIC format
        else:
            raise KeyError(f"npz {p.name} has neither 'video' nor 'frames' key. Keys: {list(z.keys())}")

        # Ensure 4D: (T, H, W, C)
        if v.ndim == 3:
            v = v[..., np.newaxis]
        
        if v.ndim != 4:
            raise ValueError(f"Bad video shape {v.shape} in {p.name}; expected (T,H,W,1) or (T,H,W)")

        T, H, W, C = v.shape
        
        # Spatial preprocessing: resize/pad to 112x112 if needed
        v = preprocess_video_spatial(v, target_size=112)

        # Apply temporal sampling with specified window mode
        if T < 32:
            # Pad video with zeros
            pad_frames = 32 - T
            pad_v = np.zeros((pad_frames, 112, 112, 1), dtype=v.dtype)
            v = np.concatenate([v, pad_v], axis=0)
            indices = list(range(32))
            stride = 1
            start_frame = 0
        else:
            # Physiology-aware stride-based sampling
            indices, stride = get_indices(T, mode=self.window, L=32)
            start_frame = indices[0]

        # Extract and reshape: (32,112,112,1) → (1,32,112,112)
        video_clip = v[indices]
        x = torch.from_numpy(video_clip).permute(3, 0, 1, 2).contiguous().float()

        y = {
            "edv_ml": np.float32(r.edv_ml),
            "esv_ml": np.float32(r.esv_ml),
        }

        meta = {
            "stem": r.stem,
            "window": self.window,
            "T_original": T,
            "stride": stride,
            "start_frame": start_frame,
        }

        return x, y, meta
