"""Clip loading and batched window forwards for the post-hoc curve analyses.

One implementation, so that two analyses of the same checkpoint cannot differ in
how a clip was read or how a window was fed to the model. Everything here is
inference-only: no gradients, no training-time augmentation, and the spatial
preprocessing is the evaluation path's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from echoverse_mae.data.eval_dataset import preprocess_video_spatial

#: Fields pulled off the model output. ``v_q`` is the latent volume-time curve
#: in normalised volume space; the pooled extrema are the reported predictions.
OUTPUT_KEYS = ("v_q", "edv_q", "esv_q", "w_ed", "w_es")


def load_clip(npz_path: Path, target_size: int = 112) -> np.ndarray:
    """Read a preprocessed clip as ``(T, H, W, C)`` float, spatially normalised."""
    with np.load(npz_path) as archive:
        video = archive["video"] if "video" in archive else archive["frames"]
        video = np.asarray(video)
    if video.ndim == 3:
        video = video[..., None]
    return preprocess_video_spatial(video, target_size=target_size)


@torch.inference_mode()
def forward_windows(model, clips: Sequence[np.ndarray], device: torch.device,
                    batch_size: int = 16,
                    keys: Sequence[str] = OUTPUT_KEYS) -> List[Dict[str, np.ndarray]]:
    """Run ``clips`` through the model, returning one array dict per clip.

    Clips may come from different studies as long as they share a shape, which
    lets a per-study window and its shifted copies go through together. Autocast
    is used on CUDA, matching the evaluation path; the float16 tolerances that
    implies are recorded in docs/temporal_curve_audit.md.
    """
    results: List[Dict[str, np.ndarray]] = []
    for start in range(0, len(clips), batch_size):
        chunk = clips[start:start + batch_size]
        batch = torch.stack([
            torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous().float()
            for clip in chunk
        ], dim=0).to(device)
        if device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out = model(batch)
        else:
            out = model(batch)
        for i in range(len(chunk)):
            results.append({
                key: out[key][i].float().cpu().numpy()
                for key in keys if key in out and out[key] is not None
            })
    return results
