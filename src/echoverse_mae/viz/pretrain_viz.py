import numpy as np
import torch
from typing import Optional, Literal


def _to_uint8_gray(x_2d: np.ndarray) -> np.ndarray:
    """
    Convert float array to uint8 grayscale.
    
    Args:
        x_2d: (H, W) float array, assumed ~[0, 1]
    
    Returns:
        (H, W) uint8 array in [0, 255]
    """
    x = np.clip(x_2d, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def _gray_to_rgb(u8: np.ndarray) -> np.ndarray:
    """
    Convert grayscale to RGB by duplicating channels.
    
    Args:
        u8: (H, W) uint8 grayscale image
    
    Returns:
        (H, W, 3) uint8 RGB image
    """
    return np.stack([u8, u8, u8], axis=-1)


def _overlay_red(gt_u8: np.ndarray, mask_bin: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """
    Overlay red mask on grayscale image.
    
    Args:
        gt_u8: (H, W) uint8 grayscale base image
        mask_bin: (H, W) float binary mask {0, 1}
        alpha: Transparency of red overlay (0=transparent, 1=opaque)
    
    Returns:
        (H, W, 3) uint8 RGB image with red mask overlay
    """
    base = _gray_to_rgb(gt_u8).astype(np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255.0  # Red channel only

    m = mask_bin[..., None].astype(np.float32)  # (H, W, 1)
    out = base * (1.0 - alpha * m) + red * (alpha * m)
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_colormap(score_map: np.ndarray, cmap: Literal["magma", "viridis"] = "magma") -> np.ndarray:
    """
    Apply colormap to normalized score map (headless, no matplotlib).
    
    Uses simple linear interpolation between color stops for magma/viridis.
    
    Args:
        score_map: (H, W) float array in [0, 1]
        cmap: Colormap name ("magma" or "viridis")
    
    Returns:
        (H, W, 3) uint8 RGB heatmap
    """
    score_norm = np.clip(score_map, 0.0, 1.0)
    
    # Simple 4-stop approximations (good enough for visualization)
    if cmap == "magma":
        # Magma: black → purple → orange → white
        colors = np.array([
            [0, 0, 4],       # Black (low motion)
            [106, 16, 126],  # Purple
            [214, 96, 77],   # Orange
            [252, 253, 191], # Near-white (high motion)
        ], dtype=np.float32)
    else:  # viridis
        # Viridis: purple → blue → green → yellow
        colors = np.array([
            [68, 1, 84],     # Purple (low motion)
            [59, 82, 139],   # Blue
            [33, 145, 140],  # Green
            [253, 231, 37],  # Yellow (high motion)
        ], dtype=np.float32)
    
    # Linear interpolation between stops
    n_stops = len(colors)
    stop_positions = np.linspace(0, 1, n_stops)
    
    rgb = np.zeros((*score_norm.shape, 3), dtype=np.float32)
    for c in range(3):  # R, G, B channels
        rgb[..., c] = np.interp(score_norm.ravel(), stop_positions, colors[:, c]).reshape(score_norm.shape)
    
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_recon_panel_image(
    gt_video: np.ndarray,
    pred_video: np.ndarray,
    mask_up: np.ndarray,
    every: int = 4,
    show_raw_pred: bool = False,
    flow_clip: Optional[np.ndarray] = None,
    scores_grid: Optional[np.ndarray] = None,
    PT: int = 2,
    PH: int = 8,
    PW: int = 8,
) -> np.ndarray:
    """
    Create a comprehensive reconstruction panel for W&B logging (headless).
    
    Displays temporal slices with:
        - Row 0: Original (ground truth video)
        - Row 1: Unmasked original + encoded masked (visible pixels shown, masked zeroed)
        - Row 2: Reconstructed image with original unmasked overlay (composite)
        - Row 3: Masked areas (red = masked regions)
        - Row 4: Optical flow overlay on original (optional, if flow_clip provided)
    
    Args:
        gt_video: (T, H, W) ground truth video in [0, 1]
        pred_video: (T, H, W) predicted video in [0, 1]
        mask_up: (T, H, W) binary pixel mask (1=masked, 0=visible)
        every: Temporal stride for frame selection (default 4 = show 8 frames from 32)
        show_raw_pred: Unused, kept for backward compatibility
        flow_clip: Optional (T, H, W) flow magnitude for visualization
        scores_grid: Optional (Ttok, Htok, Wtok) token-level motion scores (unused)
        PT, PH, PW: Tubelet dimensions (unused, kept for backward compatibility)
    
    Returns:
        (H_panel, W_panel, 3) uint8 RGB panel image
    """
    # Validate inputs
    assert gt_video.ndim == 3, f"Expected 3D video, got shape {gt_video.shape}"
    assert gt_video.shape == pred_video.shape == mask_up.shape, "Shape mismatch"
    
    T, H, W = gt_video.shape
    idxs = list(range(0, T, every))
    cols = len(idxs)
    
    # Determine number of rows
    rows = 4  # Base: Original, Visible input, Composite, Mask overlay
    if flow_clip is not None:
        rows += 1
    
    # Initialize panel
    panel = np.zeros((rows * H, cols * W, 3), dtype=np.uint8)
    
    # Render each time slice
    for j, t in enumerate(idxs):
        gt = gt_video[t]
        pred = pred_video[t]
        m = mask_up[t]
        m_bin = (m >= 0.5).astype(np.float32)
        
        # Visible input: original with masked regions zeroed out
        visible_input = gt * (1.0 - m_bin)
        
        # Composite: GT on visible pixels, prediction on masked pixels
        comp = gt * (1.0 - m_bin) + pred * m_bin
        
        # Convert to uint8
        gt_u8 = _to_uint8_gray(gt)
        visible_u8 = _to_uint8_gray(visible_input)
        comp_u8 = _to_uint8_gray(comp)
        overlay = _overlay_red(gt_u8, m_bin, alpha=0.6)
        
        # --- Layout rows ---
        row_idx = 0
        
        # Row 0: Original
        panel[row_idx*H:(row_idx+1)*H, j*W:(j+1)*W] = _gray_to_rgb(gt_u8)
        row_idx += 1
        
        # Row 1: Unmasked original + encoded masked (visible shown, masked zeroed)
        panel[row_idx*H:(row_idx+1)*H, j*W:(j+1)*W] = _gray_to_rgb(visible_u8)
        row_idx += 1
        
        # Row 2: Reconstructed image with original unmasked overlay (composite)
        panel[row_idx*H:(row_idx+1)*H, j*W:(j+1)*W] = _gray_to_rgb(comp_u8)
        row_idx += 1
        
        # Row 3: Masked areas (red = masked)
        panel[row_idx*H:(row_idx+1)*H, j*W:(j+1)*W] = overlay
        row_idx += 1
        
        # Row 4: Optical flow overlay on original (optional)
        if flow_clip is not None:
            flow_frame = flow_clip[t]
            # Percentile-based normalization for higher contrast
            f_lo = np.percentile(flow_clip, 2)
            f_hi = np.percentile(flow_clip, 98)
            if f_hi > f_lo:
                flow_norm = np.clip((flow_frame - f_lo) / (f_hi - f_lo), 0.0, 1.0)
            else:
                flow_norm = np.zeros_like(flow_frame)
            # Gamma correction to boost mid-range contrast
            flow_norm = flow_norm ** 0.5
            flow_rgb = _apply_colormap(flow_norm, cmap="viridis")
            # Blend: heavier flow weight for visibility
            gt_rgb = _gray_to_rgb(gt_u8).astype(np.float32)
            blended = (0.25 * gt_rgb + 0.75 * flow_rgb.astype(np.float32))
            panel[row_idx*H:(row_idx+1)*H, j*W:(j+1)*W] = np.clip(blended, 0, 255).astype(np.uint8)
            row_idx += 1
    
    return panel


def make_recon_panel_from_debug(
    video: torch.Tensor,
    debug: dict,
    every: int = 4,
    show_raw_pred: bool = True,
    flow_clip: Optional[torch.Tensor] = None,
    PT: int = 2,
    PH: int = 8,
    PW: int = 8,
    sample_idx: int = 0,
) -> np.ndarray:
    """
    Convenience wrapper to create panel directly from model debug output.
    
    Args:
        video: (B, 1, T, H, W) ground truth video tensor
        debug: Dict from EchoVerseMAE.forward() containing:
            - pred_video: (B, 1, T, H, W) prediction
            - mask_up: (B, 1, T, H, W) binary mask
            - scores_grid: (B, Ttok, Htok, Wtok) motion scores
        every: Temporal stride for frame selection
        show_raw_pred: Include raw prediction row
        flow_clip: Optional (B, T, H, W) flow magnitude tensor
        PT, PH, PW: Tubelet dimensions
        sample_idx: Batch index to visualize (default 0)
    
    Returns:
        (H_panel, W_panel, 3) uint8 RGB panel image
        
    Example:
        >>> loss, debug = model(video, flow_clip)
        >>> panel = make_recon_panel_from_debug(
        ...     video, debug, flow_clip=flow_clip, every=4
        ... )
        >>> wandb.log({"recon": wandb.Image(panel)})
    """
    # Extract numpy arrays for visualization
    gt = video[sample_idx, 0].detach().cpu().numpy()          # (T, H, W)
    pred = debug["pred_video"][sample_idx, 0].detach().cpu().numpy()
    mask = debug["mask_up"][sample_idx, 0].detach().cpu().numpy()
    
    flow = None
    if flow_clip is not None:
        flow = flow_clip[sample_idx].detach().cpu().numpy()  # (T, H, W)
    
    return make_recon_panel_image(
        gt_video=gt,
        pred_video=pred,
        mask_up=mask,
        every=every,
        flow_clip=flow,
    )