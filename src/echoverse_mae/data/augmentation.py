"""
Temporally-coherent augmentations for echocardiography videos.
Optimized for RTX 5090 / modern CUDA GPUs.

Design principles:
  - All augmentations apply identical transforms across all frames in a clip
  - Fully vectorized (no Python loops over batch)
  - GPU-native random number generation (avoid CPU-GPU sync)
  - Fused operations where possible
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from typing import Tuple


class TemporallyCoherentAugmentation:
    """
    GPU-optimized temporally coherent augmentations.
    
    Key optimizations:
      - torch.rand instead of np.random (stays on GPU)
      - Fully batched operations (no Python loops)
      - Minimized kernel launches
    """
    
    def __init__(
        self,
        spatial_translate_prob: float = 0.5,
        spatial_translate_amount: float = 0.1,
        spatial_pad_mode: str = "replicate",
        photometric_prob: float = 0.5,
        brightness_jitter: float = 0.15,
        contrast_jitter: Tuple[float, float] = (0.85, 1.15),
        echo_dropout_prob: float = 0.5,
        echo_dropout_ratio: float = 0.1,
        echo_dropout_blur_sigma: float = 8.0,
        echo_dropout_atten_range: Tuple[float, float] = (0.0, 0.4),
        noise_prob: float = 0.3,
        noise_std_static: float = 0.02,
        noise_std_dynamic: float = 0.005,
    ):
        self.spatial_translate_prob = spatial_translate_prob
        self.spatial_translate_amount = spatial_translate_amount
        self.spatial_pad_mode = spatial_pad_mode
        
        self.photometric_prob = photometric_prob
        self.brightness_jitter = brightness_jitter
        self.contrast_jitter = contrast_jitter
        
        self.echo_dropout_prob = echo_dropout_prob
        self.echo_dropout_ratio = echo_dropout_ratio
        self.echo_dropout_blur_sigma = echo_dropout_blur_sigma
        self.echo_dropout_atten_range = echo_dropout_atten_range
        
        self.noise_prob = noise_prob
        self.noise_std_static = noise_std_static
        self.noise_std_dynamic = noise_std_dynamic
        
        # Pre-compute kernel size (constant, no need to recompute)
        self._blur_kernel_size = max(3, int(echo_dropout_blur_sigma * 2) | 1)
    
    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentations to video clip.
        
        Args:
            video: (T, C, H, W) tensor in [0, 1] range
        
        Returns:
            Augmented video of same shape
        """
        # Handle input shape
        if video.dim() == 4:
            T, C, H, W = video.shape
            video = video.unsqueeze(0)  # (1, T, C, H, W)
            squeeze_batch = True
        elif video.dim() == 5:
            squeeze_batch = False
            _, T, C, H, W = video.shape
        else:
            raise ValueError(f"Expected 4D or 5D tensor, got {video.dim()}D")
        
        device = video.device
        
        # Generate all random decisions on GPU at once (single kernel)
        rand_decisions = torch.rand(4, device=device)
        
        # Apply augmentations based on pre-generated random values
        if rand_decisions[0] < self.spatial_translate_prob:
            video = self._spatial_translate(video, H, W)
        
        if rand_decisions[1] < self.photometric_prob:
            video = self._photometric_jitter(video)
        
        if rand_decisions[2] < self.echo_dropout_prob:
            video = self._echo_dropout(video)
        
        if rand_decisions[3] < self.noise_prob:
            video = self._additive_noise(video)
        
        if squeeze_batch:
            video = video.squeeze(0)
        
        return video
    
    def _spatial_translate(self, video: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Spatial translation - fully vectorized."""
        B, T, C, _, _ = video.shape
        device = video.device
        
        translate_px = max(1, int(H * self.spatial_translate_amount))
        max_off = 2 * translate_px + 1
        
        # Reshape for padding: (B*T, C, H, W)
        video_flat = video.reshape(B * T, C, H, W)
        
        # Pad
        if self.spatial_pad_mode == "constant":
            video_padded = F.pad(video_flat, (translate_px,) * 4, mode='constant', value=0)
        else:
            video_padded = F.pad(video_flat, (translate_px,) * 4, mode=self.spatial_pad_mode)
        
        # Random crop position - randint is cleaner for integer indices
        # Note: .item() still causes sync, but unavoidable for indexing
        h_start = torch.randint(0, max_off, (1,), device=device).item()
        w_start = torch.randint(0, max_off, (1,), device=device).item()
        
        # Crop and reshape
        video_cropped = video_padded[:, :, h_start:h_start+H, w_start:w_start+W]
        return video_cropped.reshape(B, T, C, H, W)
    
    def _photometric_jitter(self, video: torch.Tensor) -> torch.Tensor:
        """Photometric jitter - fused brightness + contrast."""
        device = video.device
        
        # Sample parameters on GPU
        params = torch.rand(2, device=device)
        brightness_delta = (params[0] - 0.5) * 2 * self.brightness_jitter
        contrast_factor = self.contrast_jitter[0] + params[1] * (self.contrast_jitter[1] - self.contrast_jitter[0])
        
        # Fused operation: (v - 0.5) * contrast + 0.5 + brightness
        # Rewrite as: v * contrast + (0.5 * (1 - contrast) + brightness)
        # Single multiply-add instead of multiple ops
        bias = 0.5 * (1.0 - contrast_factor) + brightness_delta
        video = video * contrast_factor + bias
        
        return video.clamp_(0.0, 1.0)  # In-place clamp
    
    def _echo_dropout(self, video: torch.Tensor) -> torch.Tensor:
        """
        EchoDropout - FULLY BATCHED (no Python loop).
        
        Creates all masks in single kernel launch.
        Multiplier broadcasts over T (time) and C (channels).
        """
        B, T, C, H, W = video.shape
        device = video.device
        dtype = video.dtype
        
        # Generate all random masks at once: (B, 1, H, W)
        masks = torch.rand(B, 1, H, W, device=device, dtype=torch.float32)
        
        # Apply Gaussian blur to all masks in batch
        masks = TF.gaussian_blur(
            masks,
            kernel_size=[self._blur_kernel_size, self._blur_kernel_size],
            sigma=[self.echo_dropout_blur_sigma, self.echo_dropout_blur_sigma]
        )
        
        # Threshold to get dropout regions: (B, 1, H, W)
        threshold = 1.0 - self.echo_dropout_ratio
        is_dropout = (masks > threshold).to(dtype)  # (B, 1, H, W)
        
        # Sample attenuation factors: (B, 1, 1, 1)
        atten_min, atten_max = self.echo_dropout_atten_range
        atten_factors = torch.rand(B, 1, 1, 1, device=device, dtype=dtype) * (atten_max - atten_min) + atten_min
        
        # Compute multiplier in 4D: (B, 1, H, W)
        # 1.0 outside dropout, atten_factor inside dropout
        multiplier = 1.0 - is_dropout * (1.0 - atten_factors)  # (B, 1, H, W)
        
        # Expand to 5D for broadcasting: (B, 1, 1, H, W)
        # This broadcasts over T (dim 1) and C (dim 2)
        multiplier = multiplier.unsqueeze(1)  # (B, 1, 1, H, W)
        
        # video: (B, T, C, H, W) * multiplier: (B, 1, 1, H, W) -> broadcasts correctly
        return video * multiplier
    
    def _additive_noise(self, video: torch.Tensor) -> torch.Tensor:
        """Additive noise - optimized memory access pattern."""
        B, T, C, H, W = video.shape
        device = video.device
        dtype = video.dtype
        
        # Allocate output (avoid in-place on input for autograd safety)
        if self.noise_std_static > 0:
            # Static noise: (B, 1, C, H, W) -> broadcast to (B, T, C, H, W)
            noise_static = torch.randn(B, 1, C, H, W, device=device, dtype=dtype)
            noise_static = noise_static.expand(B, T, C, H, W) * self.noise_std_static
            video = video + noise_static
        
        if self.noise_std_dynamic > 0:
            # Dynamic noise: (B, T, C, H, W)
            noise_dynamic = torch.randn(B, T, C, H, W, device=device, dtype=dtype) * self.noise_std_dynamic
            video = video + noise_dynamic
        
        return video.clamp_(0.0, 1.0)


# ============================================================================
# Presets (unchanged API)
# ============================================================================

def get_augmentation_light() -> TemporallyCoherentAugmentation:
    """Light augmentation (recommended for finetuning)."""
    return TemporallyCoherentAugmentation(
        spatial_translate_prob=0.3,
        spatial_translate_amount=0.08,
        spatial_pad_mode="replicate",
        photometric_prob=0.3,
        brightness_jitter=0.10,
        contrast_jitter=(0.90, 1.10),
        echo_dropout_prob=0.2,
        echo_dropout_ratio=0.05,
        echo_dropout_atten_range=(0.1, 0.4),
        noise_prob=0.2,
        noise_std_static=0.015,
        noise_std_dynamic=0.004,
    )


def get_augmentation_medium() -> TemporallyCoherentAugmentation:
    """Medium augmentation."""
    return TemporallyCoherentAugmentation(
        spatial_translate_prob=0.5,
        spatial_translate_amount=0.10,
        spatial_pad_mode="replicate",
        photometric_prob=0.5,
        brightness_jitter=0.15,
        contrast_jitter=(0.85, 1.15),
        echo_dropout_prob=0.4,
        echo_dropout_ratio=0.10,
        echo_dropout_atten_range=(0.0, 0.4),
        noise_prob=0.3,
        noise_std_static=0.02,
        noise_std_dynamic=0.005,
    )


def get_augmentation_strong() -> TemporallyCoherentAugmentation:
    """Strong augmentation (use with caution)."""
    return TemporallyCoherentAugmentation(
        spatial_translate_prob=0.7,
        spatial_translate_amount=0.15,
        spatial_pad_mode="replicate",
        photometric_prob=0.7,
        brightness_jitter=0.20,
        contrast_jitter=(0.80, 1.20),
        echo_dropout_prob=0.6,
        echo_dropout_ratio=0.15,
        echo_dropout_atten_range=(0.0, 0.3),
        noise_prob=0.5,
        noise_std_static=0.025,
        noise_std_dynamic=0.006,
    )


def get_augmentation_pretrain() -> TemporallyCoherentAugmentation:
    """
    Minimal augmentation for MAE pretraining (spatial translation only).
    
    Rationale:
        - Pretraining is self-supervised reconstruction with heavy masking (90%)
        - Masking already provides strong regularization
        - Spatial translation helps with position invariance without 
          corrupting reconstruction signal
        - No photometric/noise augmentation to preserve reconstruction target quality
    
    Conservative parameters:
        - Low probability (0.3) to avoid excessive augmentation
        - Small translation (6% of image = ~7 pixels on 112x112)
        - Replicate padding to avoid black borders
    """
    return TemporallyCoherentAugmentation(
        spatial_translate_prob=0.3,
        spatial_translate_amount=0.06,
        spatial_pad_mode="replicate",
        # Disable all other augmentations
        photometric_prob=0.0,
        brightness_jitter=0.0,
        contrast_jitter=(1.0, 1.0),
        echo_dropout_prob=0.0,
        echo_dropout_ratio=0.0,
        echo_dropout_atten_range=(1.0, 1.0),
        noise_prob=0.0,
        noise_std_static=0.0,
        noise_std_dynamic=0.0,
    )