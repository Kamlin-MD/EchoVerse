"""
Label noise configuration utilities.

Maps categorical noise levels to sigma values for EDV/ESV perturbation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class LabelNoiseConfig:
    """Configuration for correlated label noise injection."""
    enable: bool
    edv_sigma_ml: float
    esv_sigma_ml: float
    rho: float
    clamp_min_ml: float = 0.0
    enforce_edv_ge_esv: bool = True


# Noise level presets: (edv_sigma, esv_sigma)
NOISE_LEVEL_PRESETS = {
    "off": (0.0, 0.0),
    "mild": (8.0, 6.0),
    "medium": (15.0, 12.0),
    "high": (24.0, 18.0),
}


def resolve_noise_config(cfg_labels: dict) -> LabelNoiseConfig:
    """
    Resolve label noise config from either:
      - level: "off" | "mild" | "medium" | "high"
      - explicit edv_sigma_ml / esv_sigma_ml
    
    Returns LabelNoiseConfig with resolved sigma values.
    """
    noise_cfg = cfg_labels.get("noise", {})
    
    # Check if using level-based config
    level = noise_cfg.get("level", None)
    
    if level is not None:
        if level not in NOISE_LEVEL_PRESETS:
            raise ValueError(f"Unknown noise level: {level}. Choose from {list(NOISE_LEVEL_PRESETS.keys())}")
        
        edv_sigma, esv_sigma = NOISE_LEVEL_PRESETS[level]
        enable = level != "off"
    else:
        # Explicit sigma values
        enable = noise_cfg.get("enable", False)
        edv_sigma = noise_cfg.get("edv_sigma_ml", 15.0)
        esv_sigma = noise_cfg.get("esv_sigma_ml", 12.0)
    
    return LabelNoiseConfig(
        enable=enable,
        edv_sigma_ml=edv_sigma,
        esv_sigma_ml=esv_sigma,
        rho=noise_cfg.get("rho", 0.8),
        clamp_min_ml=noise_cfg.get("clamp_min_ml", 0.0),
        enforce_edv_ge_esv=noise_cfg.get("enforce_edv_ge_esv", True),
    )


def perturb_normalised_targets(
    edv_norm: float,
    esv_norm: float,
    config: LabelNoiseConfig,
    vol_std: float,
    rng: np.random.Generator,
    clip_abs: float = 5.0,
) -> Tuple[float, float]:
    """Apply correlated Gaussian noise to one pair of normalised targets.

    Sigmas are specified in millilitres and converted to z-scored volume space
    using the shared volume standard deviation ``vol_std``.

    Correlation is induced as ``z_edv ~ N(0, 1)`` and
    ``z_esv = rho * z_edv + sqrt(1 - rho^2) * eps``.

    Returns the pair unchanged when ``config.enable`` is false.
    """
    if not config.enable:
        return float(edv_norm), float(esv_norm)

    if vol_std <= 0:
        raise ValueError(f"vol_std must be positive, got {vol_std}")

    edv_sigma_norm = float(config.edv_sigma_ml) / float(vol_std)
    esv_sigma_norm = float(config.esv_sigma_ml) / float(vol_std)
    rho = float(config.rho)
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho}")

    z1 = float(rng.standard_normal())
    z2 = float(rng.standard_normal())
    noise_edv = edv_sigma_norm * z1
    noise_esv = esv_sigma_norm * (rho * z1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z2)

    edv_noisy = float(edv_norm) + noise_edv
    esv_noisy = float(esv_norm) + noise_esv

    if config.enforce_edv_ge_esv and esv_noisy > edv_noisy:
        edv_noisy, esv_noisy = esv_noisy, edv_noisy

    return (
        float(np.clip(edv_noisy, -clip_abs, clip_abs)),
        float(np.clip(esv_noisy, -clip_abs, clip_abs)),
    )
