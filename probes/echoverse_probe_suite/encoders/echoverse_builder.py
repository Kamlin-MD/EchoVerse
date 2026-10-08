"""EchoVerse encoder construction hook.

Transfer is verified, not assumed
---------------------------------
Every arm of the probe suite is the same architecture with different weights, so
a checkpoint that fails to populate part of it does not error — it silently
leaves those parameters at their random or zero initialisation and the sweep
still produces a ranking. That happened: a converter that could not find
VideoMAE's BEiT-style attention bias emitted 132 of 144 block keys, so both
VideoMAE arms ran with a zero query/value bias while ViT and ViViT received
theirs, and nothing in the run said so.

:func:`assert_transfer_coverage` therefore states, per transfer mode, exactly
which parameters the checkpoint is required to supply, and raises when one is
missing. The parameters a mode deliberately leaves random — the tubelet
embedding and CLS token under ``blocks_only`` — are excluded by name rather than
by tolerance, so "intended to be random" and "failed to load" cannot be
confused. The report is returned so the runner can record it.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional
from pathlib import Path
import torch
import torch.nn as nn

from .block_transfer import apply_blocks_only, read_block_state_dict

# Parameters outside the transformer blocks. Named explicitly so a mode can
# declare which of them it requires and which it leaves at random init.
TUBELET_KEYS = ("tubelet.proj.weight", "tubelet.proj.bias")
CLS_KEY = "cls_token"


def block_keys(model_state_dict: Dict[str, Any]) -> List[str]:
    """The transformer-block parameters of an EchoVerse encoder."""
    return sorted(k for k in model_state_dict if k.startswith("encoder."))


def assert_transfer_coverage(
    encoder: nn.Module,
    incoming: Dict[str, torch.Tensor],
    mode: str,
    source: str,
) -> Dict[str, Any]:
    """Fail unless *incoming* supplies every parameter *mode* promises to load.

    Args:
        encoder: The target encoder, for its key and shape contract.
        incoming: The state dict actually offered by the checkpoint.
        mode: ``blocks_only``, ``full`` or ``native``.
        source: Checkpoint name, for the error message.

    Returns:
        A report recording which optional parameters were transferred, suitable
        for writing into the run manifest.
    """
    model_sd = encoder.state_dict()
    blocks = block_keys(model_sd)

    required = list(blocks)
    if mode == "full":
        required += [k for k in TUBELET_KEYS if k in model_sd]
    elif mode == "native":
        required += [k for k in (*TUBELET_KEYS, CLS_KEY) if k in model_sd]

    missing = [k for k in required if k not in incoming]
    if missing:
        raise RuntimeError(
            f"{source}: transfer mode {mode!r} requires {len(required)} "
            f"parameters but the checkpoint supplies {len(required) - len(missing)}. "
            f"Missing, e.g.: {missing[:4]}.\n"
            "Those parameters would stay at their random or zero initialisation, "
            "which handicaps this arm against the others without any sign of it "
            "in the results. Regenerate the checkpoint "
            "(scripts/convert_external_encoders.py for external sources) rather "
            "than proceeding."
        )

    mismatched = [
        f"{k}: ckpt={tuple(incoming[k].shape)} model={tuple(model_sd[k].shape)}"
        for k in required
        if incoming[k].shape != model_sd[k].shape
    ]
    if mismatched:
        raise RuntimeError(
            f"{source}: shape mismatch under transfer mode {mode!r}:\n  "
            + "\n  ".join(mismatched[:6])
        )

    # Left random by design under blocks_only; absent from some sources (VideoMAE
    # has no CLS token) under full. Recorded rather than required.
    optional = {
        "tubelet_transferred": all(k in incoming for k in TUBELET_KEYS),
        "cls_transferred": CLS_KEY in incoming,
    }
    return {
        "mode": mode,
        "n_required": len(required),
        "n_block_keys": len(blocks),
        **optional,
    }


class EncoderWrapper(nn.Module):
    """Wrapper that provides PE toggle and extracts tokens from encoder output."""
    
    def __init__(self, base_encoder: nn.Module, cfg: Dict[str, Any]):
        super().__init__()
        self.base = base_encoder
        self.cfg = cfg
        self._pe_enabled = True
        # Get the actual encoder from the wrapper
        if hasattr(base_encoder, 'encoder'):
            self._encoder = base_encoder.encoder
        else:
            self._encoder = base_encoder
        
    def set_pe(self, enabled: bool):
        """Toggle positional encoding ON/OFF."""
        self._pe_enabled = enabled
        
    @property
    def pe_enabled(self) -> bool:
        return self._pe_enabled
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning all tokens as a tensor (B, N, D).
        
        Handles multiple encoder output formats:
        - Tensor: return as-is
        - Tuple (tokens, ...): return first element
        - Dict with 'tokens' key: return tokens
        """
        out = self.base(x)
        
        # Handle tuple output: (tokens, cls) or (tokens, aux_dict)
        if isinstance(out, tuple):
            out = out[0]
        
        # Handle dict output: {"tokens": ..., "cls": ...}
        if isinstance(out, dict):
            if "tokens" in out:
                out = out["tokens"]
            elif "last_hidden_state" in out:
                out = out["last_hidden_state"]
            else:
                # Take first tensor value
                for v in out.values():
                    if isinstance(v, torch.Tensor):
                        out = v
                        break
        
        return out


def build_echoverse_encoder(
    cfg: Dict[str, Any],
    checkpoint: Optional[str] = None,
    transfer_mode: str = "auto",
    ablation: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """
    Build EchoVerse encoder from config.

    Args:
        cfg: Config dict with 'model' section
        checkpoint: Optional path to pretrained weights
        ablation: Optional component ablations applied after loading; see
            :func:`_apply_ablation`.
        transfer_mode: Weight transfer strategy:
            - "auto"        Infer from filename (*_blocks_only.pt → blocks-only,
                            *_full.pt → full, else native).
            - "blocks_only" Load transformer blocks only; tubelet & CLS stay random.
                            (Tier 1 probe protocol)
            - "full"        Load blocks + adapted tubelet embedding + CLS token.
                            (Tier 2 probe protocol)
            - "native"      Native EchoVerse checkpoint (load all keys).
        
    Returns:
        EncoderWrapper with weights loaded
    """
    from echoverse_mae.models.encoder_probe import EncoderProbeWrapper
    
    model_cfg = cfg.get("model", {})
    
    # Extract architecture params with defaults
    embed_dim = model_cfg.get("embed_dim", 768)
    enc_depth = model_cfg.get("enc_depth", 12)
    enc_heads = model_cfg.get("enc_heads", 12)
    enc_mlp = model_cfg.get("enc_mlp", 3072)
    tubelet = tuple(model_cfg.get("tubelet", [2, 8, 8]))
    input_shape = tuple(model_cfg.get("input_shape", [1, 32, 112, 112]))
    
    # Build base encoder
    base = EncoderProbeWrapper(
        tubelet=tubelet,
        input_shape=input_shape,
        enc_dim=embed_dim,
        enc_depth=enc_depth,
        enc_heads=enc_heads,
        enc_mlp=enc_mlp,
        enc_dropout=0.0,
        enc_attn_dropout=0.0,
        enc_mlp_dropout=0.0,
        enc_resid_dropout=0.0,
        enc_droplayer=0.0,
        include_cls=True,
        use_cls_in_sequence=True,
    )
    
    # Load checkpoint if provided
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if ckpt_path.exists():
            print(f"[echoverse_builder] Loading checkpoint: {ckpt_path.name}")
            
            # Resolve transfer mode
            mode = transfer_mode
            if mode == "auto":
                ckpt_name = ckpt_path.name.lower()
                if "_full." in ckpt_name:
                    mode = "full"
                elif "blocks_only" in ckpt_name:
                    mode = "blocks_only"
                else:
                    mode = "native"
            
            print(f"[echoverse_builder] Transfer mode: {mode}")
            
            if mode == "blocks_only":
                # Tier 1: transformer blocks only; tubelet & CLS stay random by
                # design, so the contract requires the blocks and nothing else.
                incoming = read_block_state_dict(str(ckpt_path))
                report = assert_transfer_coverage(
                    base.encoder, incoming, mode, ckpt_path.name)
                missing, unexpected = apply_blocks_only(base.encoder, str(ckpt_path))
                print(f"[echoverse_builder] Blocks-only transfer: "
                      f"{report['n_block_keys']} block keys verified; tubelet and "
                      f"CLS left at random init")

            elif mode == "full":
                # Tier 2: blocks + adapted tubelet embedding, plus the CLS token
                # where the source has one.
                ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "encoder_full" in ckpt_data:
                    full_sd = ckpt_data["encoder_full"]
                else:
                    full_sd = {k: v for k, v in ckpt_data.items()
                               if isinstance(v, torch.Tensor)}

                report = assert_transfer_coverage(
                    base.encoder, full_sd, mode, ckpt_path.name)
                missing, unexpected = base.encoder.load_state_dict(full_sd, strict=False)
                print(f"[echoverse_builder] Full transfer: "
                      f"{report['n_required']} required parameters verified; "
                      f"cls={'loaded' if report['cls_transferred'] else 'random (source has none)'}")

            else:
                # Native EchoVerse checkpoint - load directly
                state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                
                # Handle different formats
                if isinstance(state_dict, dict):
                    if "encoder" in state_dict:
                        encoder_state = state_dict["encoder"]
                    elif "model" in state_dict:
                        # Full model checkpoint — extract encoder_module keys
                        encoder_state = {
                            k.replace("encoder_module.", ""): v
                            for k, v in state_dict["model"].items()
                            if k.startswith("encoder_module.")
                        }
                    elif "state_dict" in state_dict:
                        encoder_state = state_dict["state_dict"]
                    else:
                        encoder_state = state_dict
                else:
                    encoder_state = state_dict
                
                # A native EchoVerse export must supply the whole encoder: blocks,
                # tubelet and CLS. The 50%-of-keys heuristic this replaces would
                # pass a checkpoint that had lost every attention bias.
                report = assert_transfer_coverage(
                    base.encoder, encoder_state, mode, ckpt_path.name)
                missing, unexpected = base.encoder.load_state_dict(
                    encoder_state, strict=False
                )
                if unexpected:
                    print(f"[echoverse_builder] WARNING: unexpected keys: {unexpected[:5]}")
                print(f"[echoverse_builder] Native transfer: "
                      f"{report['n_required']} parameters verified")
        else:
            # Warning-and-continue would hand back a randomly initialised
            # encoder under a pretrained arm's name, and the sweep would rank it
            # as though the checkpoint had loaded.
            raise FileNotFoundError(
                f"Probe encoder checkpoint not found: {ckpt_path}. Configure the "
                "path, or set `checkpoint: null` if a random encoder is what this "
                "arm is meant to be."
            )
    else:
        print("[echoverse_builder] Random initialization")
        report = {"mode": "random_init", "n_required": 0}

    _apply_ablation(base, ablation or {})

    # Set to eval mode and freeze
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    wrapper = EncoderWrapper(base, cfg)
    # Carried on the wrapper so the runner can write it into the run manifest:
    # what a sweep actually loaded is part of the result, not a log line.
    wrapper.transfer_report = report
    return wrapper


def _apply_ablation(base: nn.Module, ablation: Dict[str, Any]) -> None:
    """Apply component ablations to a built encoder, in place.

    These isolate which part of a pretrained encoder carries the phase signal.
    They run after weight loading, so each one removes a component the
    checkpoint had just supplied.

    Recognised keys:
        positional_embedding: false | "flat" | "grid" | "grid_no_time"
            The positional code the read-out sees. ``false`` removes it,
            ``"flat"`` is the pretrained default, ``"grid"`` re-parameterises it
            as independent sinusoids over t, h and w, and ``"grid_no_time"`` is
            that grid with the temporal slice zeroed.

            All of these are test-time interventions, not transfer ablations:
            every checkpoint is pretrained with the flat code either way, so a
            drop shows the read-out depends on the code it was trained with, not
            that pretraining ignored position. The informative comparison is
            ``"grid"`` against ``"grid_no_time"`` — same parameterisation,
            differing only in whether temporal position is present — because
            each against ``"flat"`` also changes the parameterisation.
        cls_token: "random"
            Re-randomise the CLS token after loading. The probe reads patch
            tokens, so this should be inert; it is a control on that claim.

    Unknown keys raise, rather than being ignored — a silently misspelled
    ablation would produce an unablated run wearing an ablation's name.
    """
    if not ablation:
        return

    known = {"positional_embedding", "cls_token"}
    unknown = sorted(set(ablation) - known)
    if unknown:
        raise ValueError(
            f"Unknown probe ablation key(s) {unknown}. Recognised: {sorted(known)}. "
            "Input-level ablations such as chunk shuffling are applied by the "
            "dataset, not here."
        )

    encoder = base.encoder if hasattr(base, "encoder") else base

    if "positional_embedding" in ablation:
        setting = ablation["positional_embedding"]
        if not hasattr(encoder, "use_pos_embed"):
            raise AttributeError(
                "Encoder has no use_pos_embed flag; the positional ablation "
                "cannot be honoured. Update echoverse_mae.models.encoder."
            )

        if setting is False or setting is True:
            encoder.use_pos_embed = bool(setting)
            encoder.pos_embed_mode = "flat"
            state = "ON (flat)" if setting else "OFF"
        else:
            modes = ("flat", "grid", "grid_no_time")
            if setting not in modes:
                raise ValueError(
                    f"positional_embedding must be a bool or one of {modes}; "
                    f"got {setting!r}."
                )
            if not hasattr(encoder, "pos_embed_mode"):
                raise AttributeError(
                    "Encoder has no pos_embed_mode; the positional "
                    "re-parameterisation cannot be honoured. Update "
                    "echoverse_mae.models.encoder."
                )
            encoder.use_pos_embed = True
            encoder.pos_embed_mode = setting
            state = f"ON ({setting})"
        print(f"[echoverse_builder] Ablation: positional embedding {state}")

    if ablation.get("cls_token") == "random":
        if getattr(encoder, "cls_token", None) is None:
            raise AttributeError("Encoder has no CLS token to randomise.")
        with torch.no_grad():
            nn.init.trunc_normal_(encoder.cls_token, std=0.02)
        print("[echoverse_builder] Ablation: CLS token re-randomised")