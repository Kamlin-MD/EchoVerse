from __future__ import annotations

import torch


# ============================================================
# Uniform random masking (primary ablation baseline)
# ============================================================

def uniform_random_masking_indices(
    B: int,
    N: int,
    mask_ratio: float,
    grid_shape: tuple[int, int, int],
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uniform random masking — the standard MAE baseline.

    Every token is equally likely to be masked. This is the reference point for
    the flow-guided strategy: it holds the mask ratio, the architecture and the
    optimisation fixed and removes only the motion prior, so a difference
    between the two is attributable to *where* the masking looks rather than to
    how much of the clip is hidden.

    Contrast with ``random_center_biased_masking_indices``, which keeps a spatial
    prior (mask the middle of the frame more often, where the ventricle usually
    sits) while still ignoring optical flow. That is the harder control; this is
    the conventional one.

    Args:
        B: Batch size
        N: Total number of tokens (e.g. 3136)
        mask_ratio: Fraction to mask (e.g. 0.75)
        grid_shape: (Ttok, Htok, Wtok) token grid, used only to shape the
            returned score grid
        device: Torch device

    Returns:
        ids_keep, ids_mask, ids_restore, scores_grid (dummy zeros)
    """
    Ttok, Htok, Wtok = grid_shape

    rand_scores = torch.rand(B, N, device=device)

    # Sort descending — highest scores get masked, matching the other strategies.
    rank_idx = torch.argsort(rand_scores, dim=1, descending=True)
    num_mask = N - int(round((1 - mask_ratio) * N))

    ids_mask = rank_idx[:, :num_mask]
    ids_keep = rank_idx[:, num_mask:]
    ids_restore = torch.argsort(rank_idx, dim=1)

    # Dummy scores grid (no flow information)
    scores_grid = torch.zeros(B, Ttok, Htok, Wtok, device=device)

    return ids_keep, ids_mask, ids_restore, scores_grid


# ============================================================
# Random center-biased masking (secondary ablation baseline)
# ============================================================

def random_center_biased_masking_indices(
    B: int,
    N: int,
    mask_ratio: float,
    grid_shape: tuple[int, int, int],
    center_weight: float = 2.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Random masking with center bias — ablation baseline for flow-guided masking.

    Generates masking indices using spatially weighted random scores that
    bias masking toward the center of the frame (where the heart typically
    sits in A4C views) without using optical flow information.

    Args:
        B: Batch size
        N: Total number of tokens (e.g. 3136)
        mask_ratio: Fraction to mask (e.g. 0.75)
        grid_shape: (Ttok, Htok, Wtok) token grid (e.g. (16, 14, 14))
        center_weight: Multiplicative weight for center tokens (default 2.0)
        device: Torch device

    Returns:
        ids_keep, ids_mask, ids_restore, scores_grid (dummy zeros)
    """
    Ttok, Htok, Wtok = grid_shape

    # Build 2-D spatial Gaussian centered on the frame
    cy, cx = (Htok - 1) / 2.0, (Wtok - 1) / 2.0
    yy = torch.arange(Htok, device=device, dtype=torch.float32)
    xx = torch.arange(Wtok, device=device, dtype=torch.float32)
    gy = torch.exp(-((yy - cy) ** 2) / (2 * (Htok / 3) ** 2))
    gx = torch.exp(-((xx - cx) ** 2) / (2 * (Wtok / 3) ** 2))
    spatial_weight = gy[:, None] * gx[None, :]  # (Htok, Wtok) in [0,1]

    # Normalize so mean weight = 1, peak ≈ center_weight
    spatial_weight = spatial_weight / spatial_weight.mean()
    spatial_weight = 1.0 + (center_weight - 1.0) * (spatial_weight / spatial_weight.max())

    # Broadcast to full token grid and flatten
    weight = spatial_weight[None, None, :, :].expand(1, Ttok, Htok, Wtok)  # (1, T, H, W)
    weight_flat = weight.reshape(1, N).expand(B, N)  # (B, N)

    # Weighted random scores
    rand_scores = torch.rand(B, N, device=device) * weight_flat

    # Sort descending — highest scores get masked
    rank_idx = torch.argsort(rand_scores, dim=1, descending=True)
    num_mask = N - int(round((1 - mask_ratio) * N))

    ids_mask = rank_idx[:, :num_mask]
    ids_keep = rank_idx[:, num_mask:]
    ids_restore = torch.argsort(rank_idx, dim=1)

    # Dummy scores grid (no flow information)
    scores_grid = torch.zeros(B, Ttok, Htok, Wtok, device=device)

    return ids_keep, ids_mask, ids_restore, scores_grid


# ============================================================
# Flow-to-token score conversion (on-the-fly)
# ============================================================

def flow_to_token_scores(
    flow_clip: torch.Tensor,
    PT: int = 2,
    PH: int = 8,
    PW: int = 8
) -> torch.Tensor:
    """
    Convert flow magnitude clip to per-tubelet motion scores via spatial pooling.
    
    Clinical context:
        Optical flow magnitude captures myocardial motion intensity. Pooling to tubelet
        resolution provides motion saliency at the token level, enabling preferential
        masking of high-motion regions (e.g., systolic wall thickening, valve motion).
    
    Args:
        flow_clip: (B, T, H, W) or (T, H, W) optical flow magnitude
                   Expected shapes: (B, 32, 112, 112) or (32, 112, 112)
        PT: Temporal tubelet size (default 2, spans ~60ms at 30fps)
        PH, PW: Spatial patch size (default 8×8, ~6.4mm at typical echo resolution)
    
    Returns:
        scores: (B, Ttok, Htok, Wtok) or (Ttok, Htok, Wtok)
                Mean flow magnitude per tubelet token
                Higher values indicate more motion (e.g., contracting myocardium)
    
    Implementation:
        Reshape into tubelet grid (B, Ttok, PT, Htok, PH, Wtok, PW) and average
        over spatiotemporal patch dimensions. This matches the tokenization scheme
        used by TubeletEmbedding for video encoding.
    
    Example:
        >>> flow = torch.rand(2, 32, 112, 112)  # Batch of 2 videos
        >>> scores = flow_to_token_scores(flow, PT=2, PH=8, PW=8)
        >>> scores.shape
        torch.Size([2, 16, 14, 14])  # 3136 tokens per sample
    """
    # Handle unbatched input
    if flow_clip.ndim == 3:
        flow_clip = flow_clip.unsqueeze(0)  # Add batch dim
        squeeze_output = True
    else:
        squeeze_output = False
    
    B, T, H, W = flow_clip.shape
    
    # Validate dimensions
    if not (T % PT == 0 and H % PH == 0 and W % PW == 0):
        raise ValueError(
            f"Flow dimensions ({T}, {H}, {W}) must be divisible by patch size ({PT}, {PH}, {PW})"
        )
    
    Ttok = T // PT   # Temporal tokens (e.g., 32/2 = 16)
    Htok = H // PH   # Height tokens (e.g., 112/8 = 14)
    Wtok = W // PW   # Width tokens (e.g., 112/8 = 14)
    
    # Reshape into tubelet grid and pool
    x = flow_clip.view(B, Ttok, PT, Htok, PH, Wtok, PW)
    scores = x.mean(dim=(2, 4, 6))  # Mean over PT, PH, PW → (B, Ttok, Htok, Wtok)
    
    if squeeze_output:
        scores = scores.squeeze(0)
    
    return scores


# ============================================================
# Batch-safe stochastic masking (validated in notebook 02b)
# ============================================================

def rank_tokens_batch(
    scores: torch.Tensor,
    score_noise_std: float = 0.02,
    normalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rank tokens by motion score (descending) with controlled Gaussian perturbations.
    
    Clinical rationale:
        Hard top-k masking would deterministically target the same anatomical regions
        (e.g., always mask septum during systole), allowing the model to learn narrow
        reconstruction shortcuts. Moderate noise (σ=0.02) introduces epoch-to-epoch
        diversity while maintaining ~85-95% overlap with deterministic baseline,
        forcing generalization across different cardiac substructures.
    
    Args:
        scores: (B, Ttok, Htok, Wtok) or (B, N) token motion scores
        score_noise_std: Gaussian noise standard deviation for stochastic ranking
                         σ=0.0: deterministic (debugging)
                         σ=0.02: conservative stochasticity (recommended, validated in 02b)
                         σ>0.05: high diversity (may dilute motion guidance)
        normalize: If True, per-sample min-max normalize to [0,1] before adding noise
                   Ensures consistent noise scaling across samples with varying flow magnitudes
    
    Returns:
        flat_scores: (B, N) flattened original scores (unnormalized)
        rank_idx: (B, N) token indices sorted by descending perturbed score
                  Top-ranked indices correspond to highest motion (masked first)
    
    Implementation:
        1. Flatten spatial dimensions to (B, N)
        2. Normalize scores to [0,1] per sample (if normalize=True)
        3. Add Gaussian noise: s' = s + σ·N(0,1)
        4. Sort descending: rank[0] = highest motion token (mask first)
    
    Example:
        >>> scores = torch.rand(2, 16, 14, 14)  # Batch of 2 videos
        >>> flat_scores, rank_idx = rank_tokens_batch(scores, score_noise_std=0.02)
        >>> flat_scores.shape, rank_idx.shape
        (torch.Size([2, 3136]), torch.Size([2, 3136]))
    """
    # Flatten to (B, N)
    if scores.ndim > 2:
        s = scores.flatten(start_dim=1)  # (B, N)
    else:
        s = scores
    
    # Store original scores for debugging/visualization
    flat_scores = s.clone()
    
    # Per-sample normalization for consistent noise scaling
    if normalize:
        s_min = s.min(dim=1, keepdim=True)[0]
        s_max = s.max(dim=1, keepdim=True)[0]
        s_norm = torch.where(
            s_max > s_min,
            (s - s_min) / (s_max - s_min + 1e-8),
            s  # Handle edge case: uniform motion (no normalization needed)
        )
    else:
        s_norm = s
    
    # Add Gaussian noise for stochasticity
    if score_noise_std > 0.0:
        s_noisy = s_norm + score_noise_std * torch.randn_like(s_norm)
    else:
        s_noisy = s_norm
    
    # Rank by perturbed scores (descending = mask high motion first)
    rank_idx = torch.argsort(s_noisy, dim=1, descending=True)
    
    return flat_scores, rank_idx


def flow_guided_masking_indices(
    flow_clip: torch.Tensor,
    mask_ratio: float,
    PT: int = 2,
    PH: int = 8,
    PW: int = 8,
    score_noise_std: float = 0.02,
    normalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute masking indices from flow clip using stochastic flow-guided ranking.
    
    Masking policy: Preferentially mask high-motion tokens (wall thickening, valves)
    while keeping low-motion tokens visible (background, static structures).
    
    Clinical motivation:
        - High-motion regions contain most diagnostic information (contractility, flow)
        - Forcing reconstruction of dynamic events from static context encourages
          learning temporal dependencies rather than memorizing spatial texture
        - Stochasticity prevents overfitting to fixed anatomical patterns
    
    Args:
        flow_clip: (B, T, H, W) optical flow magnitude
                   Expected: (B, 32, 112, 112) for standard EchoNet preprocessing
        mask_ratio: Fraction of tokens to mask (default 0.90 = 2,822/3,136 tokens)
        PT, PH, PW: Tubelet dimensions (default 2, 8, 8)
        score_noise_std: Stochastic perturbation strength (σ=0.02 recommended)
        normalize: Per-sample min-max normalize scores before noise (default True)
    
    Returns:
        ids_keep: (B, N_keep) indices of visible tokens (low motion)
        ids_mask: (B, N_mask) indices of masked tokens (high motion)
        ids_restore: (B, N) unshuffle indices for restoring original token order
        scores_grid: (B, Ttok, Htok, Wtok) motion score heatmap for visualization
    
    Example:
        >>> flow = torch.rand(2, 32, 112, 112)
        >>> ids_keep, ids_mask, ids_restore, scores = flow_guided_masking_indices(
        ...     flow, mask_ratio=0.90, score_noise_std=0.02
        ... )
        >>> ids_keep.shape, ids_mask.shape
        (torch.Size([2, 314]), torch.Size([2, 2822]))
        
    Usage in training:
        With mask_ratio=0.90 and N=3,136:
        - ids_mask: 2,822 tokens (highest motion) → masked during encoding
        - ids_keep: 314 tokens (lowest motion) → visible to encoder
        - Decoder reconstructs all 3,136 tokens from visible subset + learned mask tokens
    """
    # 1. Compute token-level motion scores
    scores_grid = flow_to_token_scores(flow_clip, PT=PT, PH=PH, PW=PW)  # (B, Ttok, Htok, Wtok)
    
    # 2. Rank with stochasticity
    _, rank_idx = rank_tokens_batch(scores_grid, score_noise_std=score_noise_std, normalize=normalize)  # (B, N)
    
    B, N = rank_idx.shape
    num_keep = int(round((1 - mask_ratio) * N))
    num_mask = N - num_keep
    
    # 3. Top-ranked = high motion = mask
    ids_mask = rank_idx[:, :num_mask]
    ids_keep = rank_idx[:, num_mask:]
    
    # 4. Compute restore indices (unshuffle back to original spatial order)
    ids_restore = torch.argsort(rank_idx, dim=1)
    
    return ids_keep, ids_mask, ids_restore, scores_grid