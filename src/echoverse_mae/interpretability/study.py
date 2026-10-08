"""Model-derived geometry and reproducible single-window attention inputs."""
from __future__ import annotations

import numpy as np
import torch

from echoverse_mae.data.eval_dataset import preprocess_video_spatial
from echoverse_mae.inference.windows import compute_entropy_score, generate_strided_windows


def model_token_grid(model) -> dict:
    encoder = model.encoder_module
    if not (encoder.include_cls and encoder.use_cls_in_sequence):
        raise ValueError("Curve-MIL GSA requires one CLS prefix token")
    return {
        "t_chunks": encoder.t_tokens,
        "s_tokens": encoder.s_tokens,
        "grid_hw": [encoder.h_tokens, encoder.w_tokens],
        "attention_width": 1 + encoder.N,
    }


@torch.no_grad()
def select_study_window(model, video, device, med_idx=2, frame_indices=None):
    """Preprocess as evaluation does; return clip, source indices and score.

    Explicit source indices permit paired checkpoint comparisons on identical
    frames. Otherwise select the first highest-scoring entropy window, using
    the same enumeration and tie handling as the population GSA audit.
    """
    channels, length, height, width = model.encoder_module.input_shape
    if channels != 1 or height != width:
        raise ValueError("GSA preprocessing requires single-channel square model inputs")
    if not 0 <= med_idx < model.num_quantiles:
        raise ValueError("median quantile index is outside the model output")
    video = preprocess_video_spatial(np.asarray(video), target_size=height)
    if video.shape[-1] != channels or not np.isfinite(video).all():
        raise ValueError("video must contain finite single-channel frames")
    if frame_indices is None:
        candidates = [indices for _, _, indices in
                      generate_strided_windows(len(video), L=length)]
    else:
        indices = np.asarray(frame_indices)
        if (indices.shape != (length,) or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= len(video))
                or np.any(np.diff(indices) <= 0)):
            raise ValueError(f"frame_indices must be {length} increasing valid integers")
        candidates = [indices.tolist()]
    if not candidates:
        raise ValueError(f"clip of {len(video)} frames admits no {length}-frame window")
    best_score, best_clip, best_indices = -np.inf, None, None
    for indices in candidates:
        clip = torch.from_numpy(video[indices]).permute(3, 0, 1, 2).float().unsqueeze(0)
        out = model(clip.to(device))
        score = compute_entropy_score(
            out["w_ed"][0].cpu().numpy(), out["w_es"][0].cpu().numpy(), med_idx=med_idx
        )
        if np.isfinite(score) and score > best_score:
            best_score, best_clip, best_indices = score, clip, indices
    if best_clip is None:
        raise ValueError("all candidate windows have non-finite selector entropy")
    return best_clip.to(device), np.asarray(best_indices, dtype=np.int64), best_score


def validate_head_config(model, config):
    """Reject stale geometry or head selections from an incompatible model."""
    grid = model_token_grid(model)
    if config["token_grid"] != grid:
        raise ValueError(f"head token grid {config['token_grid']} != model grid {grid}")
    blocks = model.encoder_module.encoder
    heads = config["heads"]
    if not heads:
        raise ValueError("no heads given")
    pairs = [(int(spec["layer"]), int(spec["head"])) for spec in heads]
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate layer/head selection")
    for layer, head in pairs:
        if not 0 <= layer < len(blocks) or not 0 <= head < blocks[layer].num_heads:
            raise ValueError(f"selected layer/head ({layer}, {head}) is outside model")
    weights = np.asarray([spec["gate_weight_norm"] for spec in heads])
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0)):
        raise ValueError("selected gate weights must be non-negative and sum to one")
    scope = config.get("readout", {}).get("query_tokens", "all")
    if scope not in {"all", "patch"}:
        raise ValueError(f"unknown query_tokens {scope!r}")
    return scope