#!/usr/bin/env python3
"""Export an encoder-only checkpoint from a full MAE checkpoint.

Before writing, the script:

1. rebuilds the MAE from the config and loads the full checkpoint,
2. exports ``encoder_module`` via
   ``echoverse_mae.utils.checkpointing.save_encoder_only_checkpoint``,
3. loads that export into a fresh ``EchoVerseEncoder``,
4. checks the reloaded encoder produces identical embeddings to the encoder in
   the source MAE on a fixed random input.

Step 4 guards against transferring parameters that were not the ones trained.

Usage
-----
    python scripts/export_encoder_checkpoint.py \
        --src outputs/pretrain/75_masking/checkpoints/last_pretrain.pt \
        --dst outputs/pretrain/75_masking/checkpoints/final_encoder_only.pt \
        --config configs/base/pretrain_full_75_masking.yaml

``--config`` may be omitted when the source checkpoint embeds its own ``cfg``
(checkpoints written by ``scripts/train_pretrain.py`` do).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import sha256_file  # noqa: E402
from echoverse_mae.models.encoder import EchoVerseEncoder  # noqa: E402
from echoverse_mae.models.mae import EchoVerseMAE, remap_legacy_mae_state_dict  # noqa: E402
from echoverse_mae.utils.checkpointing import (  # noqa: E402
    encoder_embeddings,
    load_encoder_checkpoint,
    save_encoder_only_checkpoint,
)

# Two identical float32 state dicts on the same input should agree exactly; the
# tolerance allows only for non-determinism in fused kernels.
EMBEDDING_ATOL = 1e-6


def build_mae_from_cfg(cfg: Dict[str, Any]) -> EchoVerseMAE:
    mcfg = cfg["model"]
    return EchoVerseMAE(
        tubelet=tuple(mcfg["tubelet"]),
        mask_ratio=float(mcfg["mask_ratio"]),
        enc_dim=int(mcfg["enc_dim"]),
        enc_depth=int(mcfg["enc_depth"]),
        enc_heads=int(mcfg["enc_heads"]),
        enc_mlp=int(mcfg["enc_mlp"]),
        enc_dropout=float(mcfg["enc_dropout"]),
        enc_attn_dropout=float(mcfg["enc_attn_dropout"]),
        enc_droplayer=float(mcfg.get("enc_droplayer", 0.0)),
        dec_dim=int(mcfg["dec_dim"]),
        dec_depth=int(mcfg["dec_depth"]),
        dec_heads=int(mcfg["dec_heads"]),
        dec_mlp=int(mcfg["dec_mlp"]),
        dec_dropout=float(mcfg["dec_dropout"]),
        dec_attn_dropout=float(mcfg["dec_attn_dropout"]),
        dec_droplayer=float(mcfg.get("dec_droplayer", 0.0)),
        recon_latent=int(mcfg.get("recon_latent", 128)),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        masking_strategy=str(mcfg.get("masking_strategy", "flow_guided")),
    )


def build_encoder_from_cfg(cfg: Dict[str, Any]) -> EchoVerseEncoder:
    mcfg = cfg["model"]
    return EchoVerseEncoder(
        tubelet=tuple(mcfg["tubelet"]),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg["enc_dim"]),
        enc_depth=int(mcfg["enc_depth"]),
        enc_heads=int(mcfg["enc_heads"]),
        enc_mlp=int(mcfg["enc_mlp"]),
        enc_dropout=float(mcfg["enc_dropout"]),
        enc_attn_dropout=float(mcfg["enc_attn_dropout"]),
        enc_droplayer=float(mcfg.get("enc_droplayer", 0.0)),
        include_cls=True,
        use_cls_in_sequence=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="Full MAE checkpoint (.pt).")
    ap.add_argument("--dst", type=Path, required=True, help="Output encoder-only checkpoint (.pt).")
    ap.add_argument("--config", type=Path, default=None,
                    help="Pretraining YAML. Optional if the checkpoint embeds 'cfg'.")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing --dst.")
    ap.add_argument("--skip_verify", action="store_true",
                    help="Skip the embedding round-trip check. Not recommended.")
    args = ap.parse_args()

    if not args.src.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {args.src}")
    if args.dst.exists() and not args.force:
        raise FileExistsError(f"{args.dst} exists. Pass --force to overwrite.")

    blob = torch.load(args.src, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "model" not in blob:
        raise ValueError(
            f"{args.src.name} is not a full MAE checkpoint (no 'model' key). "
            f"Top-level keys: {list(blob) if isinstance(blob, dict) else type(blob).__name__}"
        )

    if args.config is not None:
        cfg = yaml.safe_load(args.config.read_text())
    else:
        cfg = blob.get("cfg")
        if cfg is None:
            raise ValueError(
                f"{args.src.name} embeds no 'cfg'; pass --config <pretrain config.yaml>."
            )
        print("Using the config embedded in the checkpoint.")

    print(f"Source : {args.src}  (sha256 {sha256_file(args.src)[:16]}...)")
    print(f"Epoch  : {blob.get('epoch')}  step: {blob.get('step')}")

    mae = build_mae_from_cfg(cfg)

    # Older checkpoints stored the tubelet/CLS twice; fold the trained copies onto
    # encoder_module for the current layout.
    state = remap_legacy_mae_state_dict(blob["model"])
    if state is not blob["model"] and len(state) != len(blob["model"]):
        print(
            f"Remapped a legacy MAE state dict: {len(blob['model'])} -> {len(state)} tensors "
            "(top-level tubelet/cls_token folded onto encoder_module)."
        )

    result = mae.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected keys in source checkpoint: {result.unexpected_keys[:10]}")
    if result.missing_keys:
        raise RuntimeError(f"Missing keys in source checkpoint: {result.missing_keys[:10]}")
    mae.eval()
    print(f"Loaded MAE ({len(state)} tensors)")

    meta = {
        "stage": "export_encoder_only",
        "source_checkpoint": args.src.name,
        "source_sha256": sha256_file(args.src),
        "source_epoch": blob.get("epoch"),
        "source_step": blob.get("step"),
        "mask_ratio": float(cfg["model"]["mask_ratio"]),
        "masking_strategy": str(cfg["model"].get("masking_strategy", "flow_guided")),
        "config_source": str(args.config.name) if args.config else "embedded-in-checkpoint",
    }
    if isinstance(blob.get("cfg"), dict):
        run_cfg = blob["cfg"].get("run", {})
        meta["source_run_name"] = run_cfg.get("name")
        meta["source_seed"] = run_cfg.get("seed")

    save_encoder_only_checkpoint(args.dst, mae, meta=meta)

    if args.skip_verify:
        print("\n[!] Verification skipped (--skip_verify).")
    else:
        print("\nVerifying export/import equivalence...")
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(
            2, *tuple(cfg["model"].get("input_shape", (1, 32, 112, 112))),
            generator=generator,
        )
        reference = encoder_embeddings(mae.encoder_module, x)

        fresh = build_encoder_from_cfg(cfg)
        load_encoder_checkpoint(args.dst, fresh, strict=True)
        roundtrip = encoder_embeddings(fresh, x)

        if reference.shape != roundtrip.shape:
            raise RuntimeError(
                f"Shape mismatch after round-trip: {tuple(reference.shape)} vs {tuple(roundtrip.shape)}"
            )
        max_abs = float((reference - roundtrip).abs().max())
        if max_abs > EMBEDDING_ATOL:
            raise RuntimeError(
                f"Exported encoder does not reproduce the source embeddings "
                f"(max |diff| = {max_abs:.3e} > {EMBEDDING_ATOL:.1e})."
            )
        print(f"  Embeddings match: max |diff| = {max_abs:.3e} (tol {EMBEDDING_ATOL:.1e})")
        print(f"  Shape: {tuple(roundtrip.shape)}")

    sidecar = args.dst.with_suffix(args.dst.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(
        {**meta, "export_sha256": sha256_file(args.dst),
         "verified_embedding_equivalence": not args.skip_verify},
        indent=2, default=str,
    ))
    print(f"\nWrote  : {args.dst}  (sha256 {sha256_file(args.dst)[:16]}...)")
    print(f"Sidecar: {sidecar}")


if __name__ == "__main__":
    main()
