from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, List, Literal
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from echoverse_mae.utils.normalization import ZScoreNorm
from echoverse_mae.data.manifest import DatasetManifest, load_manifest
from echoverse_mae.utils.label_noise import (
    LabelNoiseConfig,
    perturb_normalised_targets,
    resolve_noise_config,
)

# ============================================================
# On-the-fly spatial resize utility
# ============================================================

TARGET_HW = (112, 112)  # Model input resolution


def _resize_tensor_with_pad(x: torch.Tensor, target_hw: Tuple[int, int] = TARGET_HW) -> torch.Tensor:
    """
    Resize a (1, T, H, W) float32 tensor to target_hw using letterbox padding
    so the original aspect ratio is preserved.  Uses torch.nn.functional.interpolate
    so no additional dependencies (e.g. cv2) are required.

    Added for MIMIC compatibility: MIMIC NPZ files store raw 256×256 frames
    under the 'frames' key, whereas EchoNet stores pre-resized 112×112 frames
    under the 'video' key.  Calling this at dataset load time avoids any
    offline preprocessing step.

    Args:
        x:         (1, T, H, W) float32 tensor in [0, 1].
        target_hw: (height, width) target resolution, default (112, 112).

    Returns:
        (1, T, target_h, target_w) float32 tensor in [0, 1], zero-padded.
    """
    _, T, H, W = x.shape
    th, tw = target_hw

    if H == th and W == tw:
        return x

    scale = min(th / H, tw / W)
    new_h = int(round(H * scale))
    new_w = int(round(W * scale))
    pad_top = (th - new_h) // 2
    pad_left = (tw - new_w) // 2

    # Treat frames as a (T, 1, H, W) batch for F.interpolate
    x_resized = F.interpolate(
        x.squeeze(0).unsqueeze(1),          # (T, 1, H, W)
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1).unsqueeze(0)              # back to (1, T, new_h, new_w)

    out = torch.zeros(1, T, th, tw, dtype=x.dtype)
    out[:, :, pad_top:pad_top + new_h, pad_left:pad_left + new_w] = x_resized
    return out


# ============================================================
# Temporal sampling utilities (shared with pretraining)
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
    """
    return 1 + (L - 1) * stride


def align_start(start: int, stride: int) -> int:
    """
    Align start index to even positions when stride is even.
    
    Purpose:
        For stride=2 or stride=4, ensures sampling from even frames only,
        improving temporal consistency.
    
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
# Finetuning dataset with temporal sampling + augmentation
# ============================================================

class EchoNetFineTuneDataset(Dataset):
    """
    Finetuning dataset with physiology-aware temporal sampling and augmentation.
    
    **Input expectations:**
        - npz_dir: Contains <stem>.npz with key "video" shaped (T, 112, 112, 1)
          where T is the full video length (variable across samples)
        - manifest: a manifest file or pre-loaded DatasetManifest with columns
          stem/FileName, EDV, ESV and a split column; see
          echoverse_mae.data.manifest
    
    **Output per sample:**
        - video_clip: (1, 32, 112, 112) torch.float32 - Temporally sampled, optionally augmented
        - y: Dict with:
            - edv_norm, esv_norm: float32 scalars (normalized)
            - edv, esv: float32 scalars (original, for metrics/logging)
        - stem: str - Video filename stem
    
    **Temporal sampling:**
        - Training (mode="random"): Random start frame per epoch for diversity
        - Validation (mode="middle"): Fixed center crop for reproducibility
        - Test (mode="start"/"end"): Fixed endpoints for comprehensive evaluation
        
    **Stride selection (physiology-aware):**
        - T < 64: stride=1 (captures single cardiac cycle)
        - 64 ≤ T < 160: stride=2 (spans ~2 cycles at 30fps)
        - T ≥ 160: stride=4 (enables multi-cycle sampling)
    
    **Augmentation:**
        - Applied only during training (split.upper() == "TRAIN")
        - Augmentation instance applied before label noise
        - Series of temporally coherent transforms
    
    **Label noise:**
        - Correlated Gaussian perturbation of the normalised EDV/ESV targets,
          applied only when split == "TRAIN".
        - Perturbed values are returned as y["edv_norm"]/y["esv_norm"], which the
          training loop passes to the pinball loss. The unperturbed
          y["edv"]/y["esv"] are used for metrics and logging.

    Args:
        npz_dir: Directory containing .npz video files
        manifest: DatasetManifest, or path to a manifest CSV
        split: Dataset split (TRAIN/VAL/TEST); required and used to select rows
        vol_norm_edv: ZScoreNorm for EDV normalization
        vol_norm_esv: ZScoreNorm for ESV normalization
        mode: Temporal sampling mode (default "middle" for val/test, "random" for train)
        max_files: Optional limit on number of rows (debug only; recorded in provenance)
        label_noise_cfg: LabelNoiseConfig, or a dict accepted by resolve_noise_config
        augmentation: TemporallyCoherentAugmentation instance or None
        fold: Optional CV fold index; when given, split is derived from the fold column
        seed: Run seed; makes label-noise draws reproducible and worker-independent

    Example:
        >>> aug = get_augmentation_light()
        >>> ds = EchoNetFineTuneDataset(
        ...     npz_dir, manifest_path, "TRAIN", norm_edv, norm_esv,
        ...     mode="random",
        ...     augmentation=aug
        ... )
        >>> video, y, stem = ds[0]
        >>> print(video.shape)
        torch.Size([1, 32, 112, 112])
    """

    def __init__(
        self,
        npz_dir: Path | str,
        manifest: DatasetManifest | Path | str,
        split: str,
        vol_norm_edv: ZScoreNorm,
        vol_norm_esv: ZScoreNorm,
        mode: Literal["random", "middle", "start", "end"] | None = None,
        max_files: int | None = None,
        label_noise_cfg: dict | LabelNoiseConfig | None = None,
        augmentation=None,
        fold: int | None = None,
        seed: int = 42,
    ):
        self.npz_dir = Path(npz_dir)
        self.split = split.upper()
        self.vol_norm_edv = vol_norm_edv
        self.vol_norm_esv = vol_norm_esv
        self.augmentation = augmentation
        self.seed = int(seed)

        # Accepts a resolved LabelNoiseConfig or a dict for resolve_noise_config.
        if label_noise_cfg is None:
            self.noise_cfg = LabelNoiseConfig(
                enable=False, edv_sigma_ml=0.0, esv_sigma_ml=0.0, rho=0.0
            )
        elif isinstance(label_noise_cfg, LabelNoiseConfig):
            self.noise_cfg = label_noise_cfg
        else:
            self.noise_cfg = resolve_noise_config({"noise": dict(label_noise_cfg)})

        # Training-split only: VAL/TEST targets must stay unperturbed so the
        # selection metric and reported results are computed against clean labels.
        self.noise_active = bool(self.noise_cfg.enable) and self.split == "TRAIN"

        # Auto-select mode if not specified
        if mode is None:
            self.mode = "random" if self.split == "TRAIN" else "middle"
        else:
            self.mode = mode

        if not self.npz_dir.exists():
            raise FileNotFoundError(f"Missing npz_dir: {self.npz_dir}")

        # Records come from a manifest selection; its hash is recorded in run outputs.
        if isinstance(manifest, DatasetManifest):
            self.manifest = manifest
        else:
            self.manifest = load_manifest(
                Path(manifest),
                split=self.split,
                fold=fold,
                require_labels=True,
                max_rows=max_files,
            )

        rows = self.manifest.rows
        self.stems: List[str] = rows["stem"].astype(str).tolist()
        self.edv_vals: List[float] = rows["edv_ml"].astype(float).tolist()
        self.esv_vals: List[float] = rows["esv_ml"].astype(float).tolist()

    @property
    def manifest_provenance(self) -> Dict[str, object]:
        """Manifest fields for the run provenance record."""
        prov = dict(self.manifest.provenance())
        prov["label_noise_enabled"] = self.noise_active
        if self.noise_active:
            prov["label_noise_edv_sigma_ml"] = float(self.noise_cfg.edv_sigma_ml)
            prov["label_noise_esv_sigma_ml"] = float(self.noise_cfg.esv_sigma_ml)
            prov["label_noise_rho"] = float(self.noise_cfg.rho)
        return prov

    def _rng_for(self, idx: int, epoch_salt: int = 0) -> np.random.Generator:
        """Per-sample RNG seeded from (run seed, record index).

        Independent of DataLoader worker count, unlike a global ``np.random`` draw
        in a forked worker.
        """
        return np.random.default_rng((self.seed, idx, epoch_salt))

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, float], str]:
        stem = self.stems[idx]
        edv = float(self.edv_vals[idx])
        esv = float(self.esv_vals[idx])

        # --- Load full video ---
        npz_path = self.npz_dir / f"{stem}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing video file: {npz_path}")

        z = np.load(npz_path)
        # Support 'video' key (EchoNet, pre-resized 112×112 float32) and
        # 'frames' key (MIMIC, raw 256×256 uint8) — normalise and resize on the fly.
        if "video" in z:
            v = z["video"]                          # (T, H, W, 1) float32 [0,1]
        elif "frames" in z:
            v = z["frames"]                         # (T, H, W, 1) uint8 [0,255]
        else:
            raise KeyError(f"NPZ {npz_path.name} has neither 'video' nor 'frames' key. Found: {list(z.keys())}")

        if v.ndim != 4 or v.shape[-1] != 1:
            raise ValueError(f"Bad video shape {v.shape} in {npz_path.name}; expected (T,H,W,1)")

        # Normalise to float32 [0, 1] if raw uint8
        if v.dtype != np.float32:
            v = v.astype(np.float32) / 255.0

        T = int(v.shape[0])

        # --- Temporal sampling ---
        if T < 32:
            # Pad video with zeros
            pad_frames = 32 - T
            pad_v = np.zeros((pad_frames, v.shape[1], v.shape[2], 1), dtype=np.float32)
            v = np.concatenate([v, pad_v], axis=0)
            
            # Use all frames sequentially
            indices = list(range(32))
        else:
            # Physiology-aware stride-based sampling
            indices, stride = get_indices(T, mode=self.mode, L=32)

        # Extract selected frames: (32, H, W, 1)
        video_clip = v[indices]

        # Reshape: (32, H, W, 1) → (1, 32, H, W)
        x = torch.from_numpy(video_clip).permute(3, 0, 1, 2).contiguous().float()

        # --- On-the-fly resize to 112×112 with letterbox padding (MIMIC) ---
        # MIMIC frames are 256×256; EchoNet is already 112×112 and skips this branch.
        if x.shape[2] != TARGET_HW[0] or x.shape[3] != TARGET_HW[1]:
            x = _resize_tensor_with_pad(x)  # (1, 32, H, W) → (1, 32, 112, 112)

        # --- Apply augmentation (training only) ---
        if self.augmentation is not None and self.split == "TRAIN":
            # x is (C=1, T=32, H, W); augmentation expects (T, C, H, W)
            x = x.permute(1, 0, 2, 3)   # (1,32,H,W) → (32,1,H,W)
            x = self.augmentation(x)     # (32,1,H,W)
            x = x.permute(1, 0, 2, 3)   # (32,1,H,W) → (1,32,H,W)

        # --- Normalize volumes ---
        edv_norm = float(self.vol_norm_edv.encode(edv))
        esv_norm = float(self.vol_norm_esv.encode(esv))

        # --- Stochastic label noise (TRAIN only) ---
        # Perturbs edv_norm/esv_norm, the fields the training loop feeds to the
        # pinball loss. The raw edv/esv below stay unperturbed for metrics.
        if self.noise_active:
            edv_norm, esv_norm = perturb_normalised_targets(
                edv_norm,
                esv_norm,
                self.noise_cfg,
                vol_std=float(self.vol_norm_edv.std),
                rng=self._rng_for(idx),
            )

        y = {
            "edv_norm": edv_norm,
            "esv_norm": esv_norm,
            "edv": edv,
            "esv": esv,
        }

        return x, y, stem