"""Checkpoint save, export and load.

Encoder transfer from MAE pretraining to a downstream model goes through one path:

    MAE training  --save_encoder_only_checkpoint-->  encoder-only file
                  --load_encoder_checkpoint-------->  EchoVerseEncoder

Encoder-only files are self-describing::

    {"format": "echoverse-encoder-only/1",
     "encoder": <EchoVerseEncoder state_dict>,
     "meta": {...}}

``read_encoder_only_checkpoint`` accepts that format and rejects full model
checkpoints. Converting a full checkpoint is done by
``scripts/export_encoder_checkpoint.py``, which verifies the exported weights
reproduce the source encoder's embeddings before writing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

ENCODER_ONLY_FORMAT = "echoverse-encoder-only/1"

# The published encoder configuration has 147 tensors (12 blocks, tubelet, CLS).
# A much smaller state dict indicates the wrong object was passed to the exporter.
_MIN_ENCODER_TENSORS = 10


def save_checkpoint(
    path: Path,
    epoch: int,
    step: int,
    best_loss: float,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Optional[Dict[str, Any]] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> None:
    """Save a full training checkpoint (model + optimizer + metadata).

    Args:
        path: Output path for checkpoint file
        epoch: Current epoch number
        step: Current global step
        best_loss: Best loss seen so far
        model: The model (e.g., EchoVerseMAE)
        optimizer: The optimizer
        cfg: Optional effective config dict to save alongside the weights
        scaler: Optional AMP GradScaler
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "step": step,
        "best_loss": best_loss,
        "model": model.state_dict(),
        "opt": optimizer.state_dict(),
        "cfg": cfg,
        "model_class": type(model).__name__,
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    torch.save(ckpt, path)


def save_encoder_only_checkpoint(
    path: Path,
    model: nn.Module,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export the encoder of a model owning ``encoder_module``.

    Args:
        path: Output path for the encoder-only checkpoint
        model: Model with an ``encoder_module`` attribute
        meta: Optional provenance to embed (source checkpoint hash, epoch, ...)

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    encoder_module = getattr(model, "encoder_module", None)
    if encoder_module is None:
        raise ValueError(
            f"{type(model).__name__} has no 'encoder_module'. Encoder export is only "
            "defined for models that own their encoder as a single submodule."
        )

    encoder_sd = encoder_module.state_dict()
    if len(encoder_sd) < _MIN_ENCODER_TENSORS:
        raise ValueError(
            f"Encoder state dict has only {len(encoder_sd)} tensors, expected at least "
            f"{_MIN_ENCODER_TENSORS}. Keys: {list(encoder_sd)[:10]}"
        )

    payload = {
        "format": ENCODER_ONLY_FORMAT,
        "encoder": encoder_sd,
        "meta": dict(meta or {}),
    }
    torch.save(payload, path)

    print(f"Saved encoder-only checkpoint: {path}")
    print(f"  Format: {ENCODER_ONLY_FORMAT}")
    print(f"  Tensors: {len(encoder_sd)}")
    print(f"  Size: {path.stat().st_size / 1024 / 1024:.2f} MB")
    return path


def read_encoder_only_checkpoint(path: Path) -> Dict[str, Any]:
    """Read an encoder-only checkpoint.

    Raises on a full MAE or downstream checkpoint rather than inferring which
    keys hold the encoder.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    blob = torch.load(path, map_location="cpu", weights_only=False)

    if not isinstance(blob, dict):
        raise ValueError(
            f"{path.name} is a {type(blob).__name__}, not a checkpoint dict."
        )

    if blob.get("format") == ENCODER_ONLY_FORMAT:
        return {"encoder": blob["encoder"], "meta": blob.get("meta", {})}

    # Pre-format encoder-only files: {"encoder": state_dict}
    if "encoder" in blob and isinstance(blob["encoder"], dict):
        return {"encoder": blob["encoder"], "meta": blob.get("meta", {})}

    if "model" in blob or "state_dict" in blob:
        raise ValueError(
            f"{path.name} is a FULL model checkpoint, not an encoder-only checkpoint.\n"
            "Transferring an encoder out of a full checkpoint by key-prefix scraping is "
            "not supported, because it cannot be verified in-place. Convert it first:\n"
            "    python scripts/export_encoder_checkpoint.py \\\n"
            f"        --src {path} --dst <encoder_only.pt> --config <pretrain config.yaml>\n"
            "That step verifies the exported encoder reproduces the source embeddings "
            "before writing."
        )

    if all(isinstance(v, torch.Tensor) for v in blob.values()) and blob:
        # A bare state_dict. Accept it, but it carries no provenance.
        return {"encoder": blob, "meta": {"warning": "bare state_dict; no embedded provenance"}}

    raise ValueError(
        f"Unrecognised checkpoint format in {path.name}. Top-level keys: {list(blob)[:10]}"
    )


def load_encoder_checkpoint(path: Path, encoder: nn.Module, strict: bool = True) -> Dict[str, Any]:
    """Load encoder weights from an encoder-only checkpoint.

    Args:
        path: Path to encoder-only checkpoint
        encoder: ``EchoVerseEncoder`` instance to load weights into
        strict: Require an exact key match. Set False when an architectural
            difference is expected, e.g. a probe built without a CLS token.

    Returns:
        The embedded ``meta`` dict from the checkpoint (may be empty).
    """
    payload = read_encoder_only_checkpoint(path)
    state_dict = payload["encoder"]

    result = encoder.load_state_dict(state_dict, strict=strict)
    if not strict:
        if result.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys in encoder checkpoint {Path(path).name}: "
                f"{result.unexpected_keys[:10]}"
            )
        if result.missing_keys:
            print(
                f"[encoder load] {len(result.missing_keys)} key(s) not present in "
                f"checkpoint and left at initialisation: {result.missing_keys[:10]}"
            )

    print(f"Loaded encoder from {Path(path).name} ({len(state_dict)} tensors)")
    return payload["meta"]


@torch.no_grad()
def encoder_embeddings(encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Encoder forward in eval mode, used to compare embeddings across a round trip."""
    was_training = encoder.training
    encoder.eval()
    try:
        out = encoder(x)
        if isinstance(out, tuple):
            out = out[0]
        return out.detach()
    finally:
        encoder.train(was_training)
