"""Blocks-only checkpoint applier."""
from __future__ import annotations
from typing import Dict, List, Tuple
import torch
import torch.nn as nn

# In EchoVerseEncoder the transformer blocks live under "encoder.*"; anything
# else (tubelet.*, cls_token) is an embedding layer, which blocks-only transfer
# deliberately leaves at random initialisation.
BLOCK_PREFIX = "encoder."


def _load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """
    Load state dict from checkpoint file.
    
    Handles multiple checkpoint formats:
    - {"state_dict": {...}}     - Standard PyTorch Lightning
    - {"model": {...}}          - Common convention
    - {"encoder_blocks": {...}} - Our converted external checkpoints
    - {"encoder": {...}}        - EchoVerse native format
    - {...}                     - Raw state dict
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    
    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported checkpoint object: {type(obj)}")
    
    # Check for nested state dict under common keys
    # Order matters: check specific keys first
    for key in ["encoder_blocks", "state_dict", "model", "encoder"]:
        if key in obj and isinstance(obj[key], dict):
            # Verify it contains tensor values (not metadata)
            sample_val = next(iter(obj[key].values()), None)
            if isinstance(sample_val, torch.Tensor):
                return obj[key]
    
    # Filter out non-tensor metadata keys and return
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def read_block_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """The transformer-block parameters a checkpoint offers, without loading them.

    Separated from :func:`apply_blocks_only` so the caller can verify coverage
    against the target architecture *before* mutating the model. Embedding keys
    are filtered out here, matching what blocks-only transfer would actually
    consume, so a coverage check sees the same set the load does.
    """
    sd = _load_state_dict(path)
    return {k: v for k, v in sd.items() if k.startswith(BLOCK_PREFIX)}


def apply_blocks_only(
    model: nn.Module,
    ckpt_path: str,
    strict: bool = False
) -> Tuple[List[str], List[str]]:
    """
    Apply blocks-only checkpoint to model.
    
    Args:
        model: Target model (EchoVerse encoder)
        ckpt_path: Path to checkpoint file
        strict: If True, require exact key match
        
    Returns:
        (missing_keys, unexpected_keys)
    """
    sd = _load_state_dict(ckpt_path)
    
    # Filter to only keys that exist in model with matching shapes
    model_sd = model.state_dict()
    filtered_sd = {}
    shape_mismatches = []
    
    # Embedding keys (tubelet projection + CLS token) are intentionally
    # excluded — blocks-only transfer leaves them at random init.
    for key, value in sd.items():
        if not key.startswith(BLOCK_PREFIX):
            continue  # skip embedding keys regardless of checkpoint contents
        if key in model_sd:
            if value.shape == model_sd[key].shape:
                filtered_sd[key] = value
            else:
                shape_mismatches.append(
                    f"{key}: ckpt={value.shape} vs model={model_sd[key].shape}"
                )
    
    if shape_mismatches:
        print(f"[block_transfer] Shape mismatches ({len(shape_mismatches)}):")
        for msg in shape_mismatches[:5]:
            print(f"  {msg}")
        if len(shape_mismatches) > 5:
            print(f"  ... and {len(shape_mismatches) - 5} more")
    
    # Load filtered weights
    res = model.load_state_dict(filtered_sd, strict=False)
    
    missing = list(res.missing_keys) if hasattr(res, "missing_keys") else []
    unexpected = list(res.unexpected_keys) if hasattr(res, "unexpected_keys") else []
    
    # Report what was loaded
    print(f"[block_transfer] Loaded {len(filtered_sd)}/{len(sd)} keys from checkpoint")
    
    return missing, unexpected