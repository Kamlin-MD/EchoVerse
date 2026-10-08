"""Checkpoint loading for the MIL curve model.

Constructor arguments come from the checkpoint's own ``cfg["model"]`` rather than
from the caller, so a checkpoint cannot be silently loaded into a differently
shaped model. Loading is strict apart from the ``alpha`` buffer, which older
checkpoints saved as non-persistent.
"""
from __future__ import annotations

from pathlib import Path

import torch

from echoverse_mae.models.vivit_curve_mil import EchoVerseViViTQuantileCurveMIL


def load_curve_mil_model(
    ckpt_path: Path,
    device: torch.device,
    verbose: bool = True,
) -> torch.nn.Module:
    """Build the model described by a checkpoint and restore its weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg")
    if cfg is None:
        raise ValueError(f"Checkpoint at {ckpt_path} has no 'cfg' key.")
    mcfg = cfg["model"]

    # alpha is a buffer, not a constructor argument; alpha_init seeds it.
    model = EchoVerseViViTQuantileCurveMIL(
        tubelet=tuple(mcfg.get("tubelet", (2, 8, 8))),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg.get("enc_dim", 768)),
        enc_depth=int(mcfg.get("enc_depth", 12)),
        enc_heads=int(mcfg.get("enc_heads", 12)),
        enc_mlp=int(mcfg.get("enc_mlp", 3072)),
        enc_dropout=float(mcfg.get("enc_dropout", 0.1)),
        enc_attn_dropout=float(mcfg.get("enc_attn_dropout", 0.1)),
        enc_mlp_dropout=float(mcfg.get("enc_mlp_dropout", 0.1)),
        enc_resid_dropout=float(mcfg.get("enc_resid_dropout", 0.1)),
        enc_droplayer=float(mcfg.get("enc_droplayer", 0.0)),
        head_hidden=int(mcfg.get("head_hidden", 512)),
        head_dropout=float(mcfg.get("head_dropout", 0.1)),
        num_quantiles=int(mcfg.get("num_quantiles", 5)),
        alpha_init=float(mcfg.get("alpha_init", 2.0)),
        return_pool_weights=bool(mcfg.get("return_pool_weights", True)),
    ).to(device)

    state = ckpt.get("model", ckpt)
    result = model.load_state_dict(state, strict=False)

    missing = [k for k in result.missing_keys if k != "alpha"]
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys}")
    if missing:
        raise RuntimeError(f"Missing keys in checkpoint (excluding alpha): {missing}")
    if "alpha" in result.missing_keys and verbose:
        print("[info] checkpoint has no 'alpha' buffer (legacy format); "
              "set it from the CLI argument")

    model.eval()
    if verbose:
        print(f"Loaded MIL curve model from {ckpt_path.name}")
    return model


def load_readout_model(
    ckpt_path: Path,
    device: torch.device,
    verbose: bool = True,
) -> torch.nn.Module:
    """Build and restore any read-out arm from its checkpoint.

    Dispatches on ``cfg["model"]["head"]``, which the trainer writes into every
    checkpoint. A checkpoint with no ``head`` key predates the read-out
    ablation and is the reported shared-volume MIL model, so it loads through
    ``load_curve_mil_model`` unchanged — this function is additive and does not
    reinterpret any existing file.
    """
    from echoverse_mae.models.readout_ablation import (  # local: avoids an import cycle
        SHARED_MIL,
        build_readout_model,
        head_spec,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg")
    if cfg is None:
        raise ValueError(f"Checkpoint at {ckpt_path} has no 'cfg' key.")
    head = str(cfg["model"].get("head", SHARED_MIL))
    if head == SHARED_MIL:
        return load_curve_mil_model(ckpt_path, device, verbose=verbose)

    spec = head_spec(head)
    mcfg = cfg["model"]
    model = build_readout_model(
        head=head,
        tubelet=tuple(mcfg.get("tubelet", (2, 8, 8))),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg.get("enc_dim", 768)),
        enc_depth=int(mcfg.get("enc_depth", 12)),
        enc_heads=int(mcfg.get("enc_heads", 12)),
        enc_mlp=int(mcfg.get("enc_mlp", 3072)),
        enc_dropout=float(mcfg.get("enc_dropout", 0.1)),
        enc_attn_dropout=float(mcfg.get("enc_attn_dropout", 0.1)),
        enc_mlp_dropout=float(mcfg.get("enc_mlp_dropout", 0.1)),
        enc_resid_dropout=float(mcfg.get("enc_resid_dropout", 0.1)),
        enc_droplayer=float(mcfg.get("enc_droplayer", 0.0)),
        head_hidden=int(mcfg.get("head_hidden", 512)),
        head_dropout=float(mcfg.get("head_dropout", 0.1)),
        num_quantiles=int(mcfg.get("num_quantiles", 5)),
        alpha_init=float(mcfg.get("alpha_init", 2.0)),
        return_pool_weights=bool(mcfg.get("return_pool_weights", True)),
    ).to(device)

    state = ckpt.get("model", ckpt)
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k != "alpha"]
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in checkpoint: {result.unexpected_keys}")
    if missing:
        raise RuntimeError(f"Missing keys in checkpoint (excluding alpha): {missing}")

    model.eval()
    if verbose:
        print(f"Loaded read-out arm '{head}' from {ckpt_path.name} — {spec.description}")
    return model
