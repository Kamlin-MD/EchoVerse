from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, List, Tuple, Literal, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from echoverse_mae.data.augmentation import TemporallyCoherentAugmentation
from echoverse_mae.data.manifest import DatasetManifest, load_manifest


# ============================================================
# Temporal sampling utilities
# ============================================================

def get_stride(T: int, threshold: int = 160) -> int:
    """
    Determine stride based on video length.
    
    Clinical rationale:
        Stride selection balances temporal resolution with coverage:
        - Short videos (T < 64): stride=1 captures full cardiac cycle
        - Medium videos (64 ≤ T < 160): stride=2 spans ~2 cycles at 30fps
        - Long videos (T ≥ 160): stride=4 enables multi-cycle sampling
    
    Args:
        T: Total number of frames in original video
        threshold: Transition point for stride=4 (default 160)
    
    Returns:
        Stride value (1, 2, or 4)
    """
    if T < 64:
        return 1
    elif T < threshold:
        return 2
    else:
        return 4


def compute_span(stride: int, L: int = 32) -> int:
    """
    Compute temporal span for L frames with given stride.
    
    Args:
        stride: Frame sampling stride
        L: Number of frames to sample (default 32)
    
    Returns:
        Total span in original video timeline: 1 + (L-1) * stride
        
    Example:
        L=32, stride=2 → span=63 (covers ~2.1 seconds at 30fps)
    """
    return 1 + (L - 1) * stride


def align_start(start: int, stride: int) -> int:
    """
    Align start index to even positions when stride is even.
    
    Purpose:
        For stride=2 or stride=4, ensures sampling from even frames only,
        which improves temporal consistency when flow is computed between
        consecutive even frames (0→2, 2→4, etc.).
    
    Args:
        start: Candidate start frame index
        stride: Sampling stride
    
    Returns:
        Aligned start index (unchanged if stride is odd)
    """
    if stride % 2 == 0:
        return start - (start % 2)
    return start


def sample_start(T: int, span: int, mode: Literal["random", "middle", "start", "end"]) -> int:
    """
    Sample start index based on mode.
    
    Args:
        T: Total number of frames
        span: Required temporal span
        mode: Sampling strategy
            - "random": Uniform random start (training)
            - "middle": Center of video (validation)
            - "start": Beginning of video (test)
            - "end": End of video (test)
    
    Returns:
        Start frame index in [0, max_start]
    """
    max_start = max(0, T - span)
    
    if mode == "random":
        return random.randint(0, max_start)
    elif mode == "middle":
        return max_start // 2
    elif mode == "start":
        return 0
    elif mode == "end":
        return max_start
    else:
        raise ValueError(f"Unknown mode: {mode}")


def get_indices(T: int, mode: Literal["random", "middle", "start", "end"] = "random", L: int = 32) -> Tuple[List[int], int]:
    """
    Get frame indices for temporal sampling with physiology-aware stride.
    
    Pipeline:
        1. Determine stride based on video length (get_stride)
        2. Compute required temporal span (compute_span)
        3. Handle edge case: span > T (fallback to stride=1)
        4. Sample start frame based on mode (sample_start)
        5. Align start to even frames if stride is even (align_start)
        6. Generate L evenly-spaced indices with given stride
    
    Args:
        T: Total frames in video
        mode: Sampling mode (random/middle/start/end)
        L: Number of frames to sample (default 32)
    
    Returns:
        indices: List of L frame indices in [0, T)
        stride: Stride value used for sampling
        
    Example:
        T=200, mode="random", L=32
        → stride=4, span=125, start=37 (aligned to even)
        → indices=[37, 41, 45, ..., 161] (32 frames spanning 124 frames)
    """
    stride = get_stride(T)
    span = compute_span(stride, L)
    
    # Fallback: if span exceeds video length, use stride=1
    if span > T:
        stride = 1
        span = compute_span(stride, L)
    
    # Sample start frame
    start = sample_start(T, span, mode)
    start = align_start(start, stride)
    
    # Final bounds check: ensure we don't exceed video length
    if start + span > T:
        start = max(0, T - span)
        start = align_start(start, stride)
    
    # Generate indices
    indices = [start + i * stride for i in range(L)]
    
    # Sanity check
    assert all(0 <= idx < T for idx in indices), f"Index out of bounds: {indices} for T={T}"
    assert len(indices) == L, f"Expected {L} indices, got {len(indices)}"
    
    return indices, stride


# ============================================================
# Pretraining dataset with on-the-fly temporal sampling
# ============================================================

class EchoNetPretrainDataset(Dataset):
    """
    Pretraining dataset for EchoVerse-MAE with dynamic temporal sampling.
    
    **Input expectations:**
        - npz_dir: Contains <stem>.npz with key "video" shaped (T, 112, 112, 1)
          where T is the full video length (variable across samples)
        - flow_dir: Contains <stem>.npy with flow magnitude shaped (T-1, 112, 112)
          computed between consecutive frames (flow[i] = magnitude between frame i and i+1)
    
    **Output per sample:**
        - video_clip: (1, 32, 112, 112) torch.float32 - Temporally sampled video clip
        - flow_clip: (32, 112, 112) torch.float32 - Aligned flow magnitude (last frame duplicated)
        - meta: Dict with sampling metadata:
            - stem: str - Video filename stem
            - T: int - Original video length
            - stride: int - Stride used for sampling (1, 2, or 4)
            - start: int - Start frame index
            - end: int - End frame index
            - mode: str - Sampling mode used
    
    **Temporal sampling:**
        - Training (mode="random"): Random start frame per epoch for diversity
        - Validation (mode="middle"): Fixed center crop for reproducibility
        - Test (mode="start"/"end"): Fixed endpoints for comprehensive evaluation
        
    **Stride selection (physiology-aware):**
        - T < 64: stride=1 (captures single cardiac cycle)
        - 64 ≤ T < 160: stride=2 (spans ~2 cycles at 30fps)
        - T ≥ 160: stride=4 (enables multi-cycle sampling)
        
    **Flow alignment:**
        Flow magnitude at frame t corresponds to motion between frames t and t+1.
        Last frame flow is duplicated (flow[T-2] → flow[T-1]) to maintain alignment.
    
    Args:
        npz_dir: Directory containing .npz video files
        flow_dir: Directory containing .npy flow magnitude files
        manifest: Explicit manifest (or path) naming the records to pretrain on
        mode: Sampling mode ("random", "middle", "start", "end")
        split: Optional split to select from the manifest (None = all manifest rows)
        max_files: Optional limit on number of files (for debugging)
        augmentation: Optional TemporallyCoherentAugmentation for spatial transforms

    Example:
        >>> ds = EchoNetPretrainDataset(npz_dir, flow_dir, manifest_path, mode="random")
        >>> video, flow, meta = ds[0]
        >>> print(video.shape, flow.shape, meta["stride"])
        torch.Size([1, 32, 112, 112]) torch.Size([32, 112, 112]) 2
    """

    def __init__(
        self,
        npz_dir: Path,
        flow_dir: Path,
        manifest: DatasetManifest | Path | str,
        mode: Literal["random", "middle", "start", "end"] = "random",
        split: Optional[str] = None,
        max_files: Optional[int] = None,
        augmentation: Optional[TemporallyCoherentAugmentation] = None,
    ):
        """
        Args:
            npz_dir: Directory holding <stem>.npz preprocessed clips.
            flow_dir: Directory holding <stem>.npy flow-magnitude sidecars.
            manifest: Manifest (or path) listing the stems to pretrain on. Its
                hash is recorded in the run provenance.
            mode: Temporal sampling mode.
            split: Optional split to select from the manifest. None uses every
                row, for a manifest that is itself the pretraining set.
            max_files: Truncate the selection, for debugging.
            augmentation: Optional spatial augmentation.
        """
        self.npz_dir = Path(npz_dir)
        self.flow_dir = Path(flow_dir)
        self.mode = mode
        self.augmentation = augmentation

        if not self.npz_dir.exists():
            raise FileNotFoundError(f"Missing npz_dir: {self.npz_dir}")
        if not self.flow_dir.exists():
            raise FileNotFoundError(f"Missing flow_dir: {self.flow_dir}")

        if isinstance(manifest, DatasetManifest):
            self.manifest = manifest
        else:
            self.manifest = load_manifest(
                Path(manifest), split=split, require_labels=False, max_rows=max_files
            )

        self.stems: List[str] = self.manifest.stems
        self.paths: List[Path] = [self.npz_dir / f"{s}.npz" for s in self.stems]

        missing = [p.name for p in self.paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} manifest record(s) have no NPZ under {self.npz_dir} "
                f"(e.g. {missing[:5]}). Preprocess them, or rebuild the manifest with "
                "scripts/build_manifest.py so it matches the data on disk."
            )

    @property
    def manifest_provenance(self) -> Dict[str, Any]:
        """Manifest fields for the run provenance record."""
        return dict(self.manifest.provenance())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, any]]:
        p = self.paths[idx]
        stem = p.stem

        # --- Load full video ---
        z = np.load(p)
        v = z["video"]  # (T, 112, 112, 1) - full sequence
        
        if v.ndim != 4 or v.shape[-1] != 1:
            raise ValueError(f"Bad video shape {v.shape} in {p.name}; expected (T,112,112,1)")
        
        T = int(v.shape[0])

        # --- Load flow magnitude ---
        flow_path = self.flow_dir / f"{stem}.npy"
        if not flow_path.exists():
            raise FileNotFoundError(f"Missing flow file: {flow_path}")
        
        flow_raw = np.load(flow_path)  # (T-1, 112, 112)
        
        if flow_raw.ndim != 3:
            raise ValueError(f"Bad flow shape {flow_raw.shape} in {flow_path.name}; expected (T-1,112,112)")
        
        # Duplicate last frame to get (T, 112, 112) for alignment
        if flow_raw.shape[0] == T - 1:
            flow_T = np.concatenate([flow_raw, flow_raw[-1:]], axis=0)
        else:
            # Handle edge case: precomputed flow might already be length T
            flow_T = flow_raw[:T]
        
        # --- Handle short videos (T < 32) ---
        if T < 32:
            # Pad video with zeros
            pad_frames = 32 - T
            pad_v = np.zeros((pad_frames, 112, 112, 1), dtype=v.dtype)
            v = np.concatenate([v, pad_v], axis=0)
            
            # Pad flow with zeros
            pad_f = np.zeros((pad_frames, 112, 112), dtype=flow_T.dtype)
            flow_T = np.concatenate([flow_T, pad_f], axis=0)
            
            # Use all frames sequentially
            indices = list(range(32))
            stride = 1
        else:
            # --- Temporal sampling with physiology-aware stride ---
            indices, stride = get_indices(T, mode=self.mode, L=32)
        
        # --- Apply identical temporal sampling to video and flow ---
        video_clip = v[indices]      # (32, 112, 112, 1)
        flow_clip = flow_T[indices]  # (32, 112, 112)
        
        # --- Convert to PyTorch tensors ---
        # Video: (32,112,112,1) → (1,32,112,112)
        x = torch.from_numpy(video_clip).permute(3, 0, 1, 2).contiguous().float()
        
        # Flow: (32,112,112) → (32,112,112)
        f = torch.from_numpy(flow_clip).contiguous().float()
        
        # --- Apply augmentation (spatial translation for pretraining) ---
        # Applied BEFORE returning so both video and reconstruction target are augmented
        # Augmentation operates on (T, C, H, W) format
        if self.augmentation is not None:
            # x is (1, 32, 112, 112) = (C, T, H, W)
            # Augmentation expects (T, C, H, W), so permute
            x_aug = x.permute(1, 0, 2, 3)  # (32, 1, 112, 112)
            x_aug = self.augmentation(x_aug)  # (32, 1, 112, 112)
            x = x_aug.permute(1, 0, 2, 3)  # (1, 32, 112, 112)
        
        # --- Metadata ---
        meta = {
            "stem": stem,
            "T": T,  # Original video length
            "stride": stride,
            "start": indices[0],
            "end": indices[-1],
            "mode": self.mode,
        }
        
        return x, f, meta