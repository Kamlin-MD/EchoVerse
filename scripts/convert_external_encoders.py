#!/usr/bin/env python3
"""Convert third-party video/image transformers into EchoVerse encoder checkpoints.

The probe suite compares echo-specific pretraining against generic video and
image pretraining. To make that comparison mean anything, the external weights
have to be read out through *the same* architecture, so this script rewrites
each published checkpoint into EchoVerse's own encoder state-dict layout and
emits the two transfer tiers the suite consumes:

``{name}_blocks_only.pt``  (Sweep B, Tier 1)
    Transformer blocks only. The tubelet embedding and CLS token stay randomly
    initialised, so every encoder — external or EchoVerse — is read out through
    an identical tokenisation. This discards the tokeniser the external model
    learned, which is a handicap, but it removes the lossy embedding adaptation
    below.

``{name}_full.pt``  (Sweep A, Tier 2)
    Blocks plus an adapted tubelet embedding and, where the source has one, its
    CLS token. Closer to how the model would actually be used, at the cost of an
    adaptation that is genuinely lossy. The two sweeps handicap the external
    models in opposite directions; a conclusion that survives both is the one to
    report.

Both tiers are written from the same raw source in one pass, so they cannot
drift apart.

Why this script exists
----------------------
The converted checkpoints used to be produced by two separate scripts, only one
of which survived, and the blocks-only conversion had no script at all. That
made Sweep B's basis unverifiable, and it hid a defect: see below.

The attention-bias defect this script fixes
-------------------------------------------
EchoVerse blocks hold attention parameters in ``nn.MultiheadAttention``, which
packs the query/key/value bias into one ``in_proj_bias`` of shape (3D,). HF ViT
and ViViT store ``query.bias``/``key.bias``/``value.bias`` and concatenate
cleanly. HF VideoMAE does not: following BEiT it keeps a learnable ``q_bias``
and ``v_bias`` and a *fixed zero* key bias, so a converter that looks for
``{query,key,value}.bias`` finds nothing and silently emits no bias at all.

``nn.MultiheadAttention`` zero-initialises ``in_proj_bias``, so both VideoMAE
arms previously ran with q/v bias identically zero in all 12 layers while ViT
and ViViT received theirs — 132 of 144 block keys against 144 of 144. The
dropped biases are not small: ``norm(q_bias)`` is 11-18 per layer, against
2.7-6.7 for ViT's query bias and value-projection row norms near 1.3. That
handicapped the closest comparator EchoVerse has (a video MAE trained with the
same objective family), in both sweeps.

The correct reconstruction is the one VideoMAE itself performs at runtime::

    in_proj_bias = cat([q_bias, zeros_like(q_bias), v_bias])

``verify_block_coverage`` now asserts that every family delivers *all* expected
block keys, so an omission of this shape fails the conversion instead of
quietly producing an unfair sweep.

What is deliberately not transferred
------------------------------------
``embeddings.position_embeddings``
    EchoVerse uses fixed sinusoidal positional embeddings generated on the fly,
    so there is no target parameter to load into. Dropped for every family.
``layernorm.{weight,bias}`` (the final pre-head norm)
    EchoVerse's encoder has no final norm. Dropped for every family, so the
    omission is symmetric across the external arms rather than favouring one.
``pooler.*``, classifier heads
    Task heads, irrelevant to a frozen-representation probe.

Usage
-----
    python scripts/convert_external_encoders.py \\
        --external_dir checkpoints/external \\
        --out_dir      checkpoints/converted

    # check already-written checkpoints without rewriting them
    python scripts/convert_external_encoders.py --verify_only

Source checkpoints are not redistributable and are not in this release; obtain
them from their original publishers. See DATA_AND_MODEL_AVAILABILITY.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# EchoVerse's tokeniser: Conv3d(1, 768, kernel=stride=(2, 8, 8)).
TARGET_TUBELET_SHAPE = (768, 1, 2, 8, 8)
TARGET_BIAS_SHAPE = (768,)
TARGET_DEPTH = 12
TARGET_DIM = 768

# Per-source facts. ``qkv_bias`` names how the source stores the attention bias:
#   "split"  - separate query/key/value bias tensors (HF ViT, ViViT)
#   "beit"   - learnable q_bias and v_bias with an implicit zero key bias
#              (HF VideoMAE); see the module docstring.
SOURCES: Dict[str, dict] = {
    "videomae_base_k400": dict(
        family="videomae",
        hf_model="MCG-NJU/videomae-base-finetuned-kinetics",
        qkv_bias="beit",
        cls_key=None,
        is_2d=False,
    ),
    "videomae_base_ssv2": dict(
        family="videomae",
        hf_model="MCG-NJU/videomae-base-finetuned-ssv2",
        qkv_bias="beit",
        cls_key=None,
        is_2d=False,
    ),
    "vivit_base_kinetics": dict(
        family="vivit",
        hf_model="google/vivit-b-16x2-kinetics400",
        qkv_bias="split",
        cls_key="embeddings.cls_token",
        is_2d=False,
    ),
    "vit_base_imagenet": dict(
        family="vit",
        hf_model="google/vit-base-patch16-224-in21k",
        qkv_bias="split",
        cls_key="embeddings.cls_token",
        is_2d=True,
    ),
}

PATCH_WEIGHT_KEY = "embeddings.patch_embeddings.projection.weight"
PATCH_BIAS_KEY = "embeddings.patch_embeddings.projection.bias"


# ──────────────────────────────────────────────────────────────────────
# Target contract
# ──────────────────────────────────────────────────────────────────────

def expected_block_keys(depth: int = TARGET_DEPTH) -> Tuple[str, ...]:
    """Every transformer-block key an EchoVerse encoder of *depth* layers holds.

    Named explicitly rather than read off a constructed model, so the contract
    is visible in the diff when it changes and a conversion cannot be declared
    complete against a model that itself lost a parameter.
    """
    per_layer = (
        "norm1.weight", "norm1.bias",
        "attn.in_proj_weight", "attn.in_proj_bias",
        "attn.out_proj.weight", "attn.out_proj.bias",
        "norm2.weight", "norm2.bias",
        "fc1.weight", "fc1.bias",
        "fc2.weight", "fc2.bias",
    )
    return tuple(f"encoder.{i}.{suffix}" for i in range(depth) for suffix in per_layer)


def target_state_dict_shapes() -> Dict[str, torch.Size]:
    """Shapes of the encoder the probe suite builds, for shape checking."""
    from echoverse_mae.models.encoder_probe import EncoderProbeWrapper

    model = EncoderProbeWrapper(
        tubelet=(2, 8, 8),
        input_shape=(1, 32, 112, 112),
        enc_dim=TARGET_DIM,
        enc_depth=TARGET_DEPTH,
        enc_heads=12,
        enc_mlp=4 * TARGET_DIM,
        enc_dropout=0.0,
        enc_attn_dropout=0.0,
        enc_mlp_dropout=0.0,
        enc_resid_dropout=0.0,
        enc_droplayer=0.0,
        include_cls=True,
        use_cls_in_sequence=True,
    )
    return {k: v.shape for k, v in model.encoder.state_dict().items()}


def verify_block_coverage(state_dict: Dict[str, torch.Tensor], name: str) -> None:
    """Fail unless *state_dict* carries every expected block key, correctly shaped.

    This is the guard that the previous converter lacked. A family whose
    attention bias is stored unusually silently contributed 132 of 144 keys and
    ran with a zero bias; the sweep still completed and still printed a ranking.
    """
    expected = expected_block_keys()
    shapes = target_state_dict_shapes()

    missing = [k for k in expected if k not in state_dict]
    if missing:
        raise SystemExit(
            f"[{name}] conversion is incomplete: {len(missing)} of {len(expected)} "
            f"block keys absent, e.g. {missing[:4]}.\n"
            "A partial block transfer runs with those parameters at their random "
            "or zero initialisation, which silently handicaps this arm against "
            "the others. Fix the key mapping rather than relaxing this check."
        )

    wrong = [
        f"{k}: got {tuple(state_dict[k].shape)}, want {tuple(shapes[k])}"
        for k in expected
        if k in shapes and state_dict[k].shape != shapes[k]
    ]
    if wrong:
        raise SystemExit(f"[{name}] shape mismatches:\n  " + "\n  ".join(wrong[:8]))


# ──────────────────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────────────────

def load_raw(path: Path) -> Dict[str, torch.Tensor]:
    """Load a published checkpoint and unwrap the usual nesting."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise SystemExit(f"{path.name}: expected a dict checkpoint, got {type(obj)}")

    for key in ("state_dict", "model"):
        inner = obj.get(key)
        if isinstance(inner, dict) and isinstance(next(iter(inner.values()), None), torch.Tensor):
            return inner
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


# ──────────────────────────────────────────────────────────────────────
# Blocks
# ──────────────────────────────────────────────────────────────────────

def convert_attention_bias(
    raw: Dict[str, torch.Tensor], prefix: str, qkv_bias: str
) -> Optional[torch.Tensor]:
    """Rebuild ``in_proj_bias`` (3D,) for one layer from the source's layout.

    ``split`` concatenates the three published biases. ``beit`` reconstructs the
    key bias as zeros, which is exactly what the source model does at runtime —
    the zero is structural, not missing data, so materialising it here is
    faithful rather than a substitution.
    """
    attn = f"{prefix}attention.attention."

    if qkv_bias == "split":
        keys = [f"{attn}query.bias", f"{attn}key.bias", f"{attn}value.bias"]
        if not all(k in raw for k in keys):
            return None
        return torch.cat([raw[k] for k in keys], dim=0)

    if qkv_bias == "beit":
        q, v = raw.get(f"{attn}q_bias"), raw.get(f"{attn}v_bias")
        if q is None or v is None:
            return None
        return torch.cat([q, torch.zeros_like(q), v], dim=0)

    raise ValueError(f"Unknown qkv_bias layout: {qkv_bias!r}")


def convert_blocks(raw: Dict[str, torch.Tensor], spec: dict, name: str) -> Dict[str, torch.Tensor]:
    """Rewrite the source's transformer blocks into EchoVerse key names.

    Both sides are pre-LN with the same residual ordering
    (``layernorm_before`` -> attention, ``layernorm_after`` -> MLP), so the
    mapping is a rename, not an approximation.
    """
    out: Dict[str, torch.Tensor] = {}

    for i in range(TARGET_DEPTH):
        src = f"encoder.layer.{i}."
        dst = f"encoder.{i}."
        attn = f"{src}attention.attention."

        renames = {
            f"{dst}norm1.weight": f"{src}layernorm_before.weight",
            f"{dst}norm1.bias": f"{src}layernorm_before.bias",
            f"{dst}norm2.weight": f"{src}layernorm_after.weight",
            f"{dst}norm2.bias": f"{src}layernorm_after.bias",
            f"{dst}attn.out_proj.weight": f"{src}attention.output.dense.weight",
            f"{dst}attn.out_proj.bias": f"{src}attention.output.dense.bias",
            f"{dst}fc1.weight": f"{src}intermediate.dense.weight",
            f"{dst}fc1.bias": f"{src}intermediate.dense.bias",
            f"{dst}fc2.weight": f"{src}output.dense.weight",
            f"{dst}fc2.bias": f"{src}output.dense.bias",
        }
        for target_key, source_key in renames.items():
            if source_key in raw:
                out[target_key] = raw[source_key].clone()

        qkv_w = [f"{attn}query.weight", f"{attn}key.weight", f"{attn}value.weight"]
        if all(k in raw for k in qkv_w):
            out[f"{dst}attn.in_proj_weight"] = torch.cat([raw[k] for k in qkv_w], dim=0)

        bias = convert_attention_bias(raw, src, spec["qkv_bias"])
        if bias is not None:
            out[f"{dst}attn.in_proj_bias"] = bias

    verify_block_coverage(out, name)
    return out


# ──────────────────────────────────────────────────────────────────────
# Embeddings (Tier 2 only)
# ──────────────────────────────────────────────────────────────────────

def adapt_patch_embed(
    weight: torch.Tensor, bias: Optional[torch.Tensor], is_2d: bool
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, str]]:
    """Adapt a published patch/tubelet projection to EchoVerse's tokeniser.

    Three reshapes, each lossy, which is why Sweep B exists as the counterweight:

    1. Channel   3-channel RGB -> 1-channel grayscale, by mean over inputs. The
       mean (not sum) keeps the response scale of a grayscale input comparable
       to the RGB input the filter was trained on.
    2. Temporal  a 2D image kernel becomes t=2 by replication, halved so the
       convolution's magnitude survives being summed over two frames. Sources
       already 3D at t=2 pass through; any other depth is interpolated.
    3. Spatial   16x16 -> 8x8 by bilinear interpolation per filter.
    """
    notes: Dict[str, str] = {}
    D = weight.shape[0]

    if is_2d:
        # (D, C, H, W) -> (D, C, 2, H, W); halve so summing over the two
        # replicated frames reproduces the original response magnitude.
        w = weight.unsqueeze(2).expand(-1, -1, 2, -1, -1).clone() / 2.0
        notes["temporal"] = "2D kernel replicated to t=2 and halved"
    else:
        w = weight.clone()
        notes["temporal"] = "native 3D kernel"

    _, c_in, t_src, h_src, w_src = w.shape

    w = w.mean(dim=1, keepdim=True)
    notes["channel"] = f"mean over {c_in} input channel(s) -> 1"

    if t_src != 2:
        w = F.interpolate(w, size=(2, h_src, w_src), mode="trilinear", align_corners=False)
        notes["temporal"] = f"trilinear t={t_src} -> 2"

    if (h_src, w_src) != (8, 8):
        t_cur = w.shape[2]
        w = F.interpolate(
            w.reshape(D * t_cur, 1, h_src, w_src), size=(8, 8),
            mode="bilinear", align_corners=False,
        ).reshape(D, 1, t_cur, 8, 8)
    notes["spatial"] = f"bilinear ({h_src}, {w_src}) -> (8, 8)"

    if tuple(w.shape) != TARGET_TUBELET_SHAPE:
        raise SystemExit(
            f"Adapted tubelet has shape {tuple(w.shape)}, expected "
            f"{TARGET_TUBELET_SHAPE}."
        )

    adapted_bias = None
    if bias is not None:
        if tuple(bias.shape) != TARGET_BIAS_SHAPE:
            raise SystemExit(
                f"Patch-embedding bias has shape {tuple(bias.shape)}, expected "
                f"{TARGET_BIAS_SHAPE}."
            )
        adapted_bias = bias.clone()

    return w, adapted_bias, notes


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

def convert_one(name: str, spec: dict, external_dir: Path, out_dir: Path) -> Dict[str, object]:
    src_path = external_dir / f"{name}.pt"
    if not src_path.exists():
        raise SystemExit(f"[{name}] source checkpoint not found: {src_path}")

    raw = load_raw(src_path)
    blocks = convert_blocks(raw, spec, name)

    common = {
        "source_encoder_id": name,
        "source_family": spec["family"],
        "source_hf_model": spec["hf_model"],
        "pe_policy": "echoverse_sinusoidal",
        "converted_by": "scripts/convert_external_encoders.py",
        "converted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    blocks_path = out_dir / f"{name}_blocks_only.pt"
    torch.save(
        {
            "encoder_blocks": blocks,
            "transfer_policy": "blocks_only",
            "embed_policy": "echoverse_tubelet_random_init",
            "num_keys": len(blocks),
            **common,
        },
        blocks_path,
    )

    # ── Tier 2: blocks plus adapted embeddings ────────────────────────
    patch_w = raw.get(PATCH_WEIGHT_KEY)
    if patch_w is None:
        raise SystemExit(
            f"[{name}] no patch-embedding weight at {PATCH_WEIGHT_KEY}; the "
            "full-transfer tier cannot be built."
        )
    adapted_w, adapted_b, notes = adapt_patch_embed(
        patch_w, raw.get(PATCH_BIAS_KEY), spec["is_2d"]
    )

    full = dict(blocks)
    full["tubelet.proj.weight"] = adapted_w
    if adapted_b is not None:
        full["tubelet.proj.bias"] = adapted_b

    cls_transferred = False
    cls_key = spec["cls_key"]
    if cls_key and cls_key in raw:
        cls = raw[cls_key]
        if tuple(cls.shape) == (1, 1, TARGET_DIM):
            full["cls_token"] = cls.clone()
            cls_transferred = True
        else:
            print(f"  [{name}] CLS token shape {tuple(cls.shape)} unusable; left random")

    notes["cls_token"] = "copied" if cls_transferred else "random init (source has none)"
    notes["positional_encoding"] = "not transferred (EchoVerse uses fixed sinusoidal)"
    notes["final_layernorm"] = "not transferred (EchoVerse encoder has no final norm)"

    full_path = out_dir / f"{name}_full.pt"
    torch.save(
        {
            "encoder_full": full,
            "transfer_policy": "full",
            "embed_policy": "adapted_from_source",
            "adaptation_notes": notes,
            "num_keys": len(full),
            **common,
        },
        full_path,
    )

    n_embed = len(full) - len(blocks)
    print(f"  [{name}] {len(blocks)} block keys + {n_embed} embedding key(s); "
          f"cls={'copied' if cls_transferred else 'random'}")
    return {
        "source_encoder_id": name,
        "source_family": spec["family"],
        "source_hf_model": spec["hf_model"],
        "qkv_bias_layout": spec["qkv_bias"],
        "n_block_keys": len(blocks),
        "n_full_keys": len(full),
        "cls_token_transferred": cls_transferred,
        "adaptation_notes": notes,
        "blocks_only": blocks_path.name,
        "full": full_path.name,
    }


def verify_existing(name: str, out_dir: Path) -> None:
    """Re-check written checkpoints against the block contract."""
    for suffix, payload_key in (("blocks_only", "encoder_blocks"), ("full", "encoder_full")):
        path = out_dir / f"{name}_{suffix}.pt"
        if not path.exists():
            print(f"  [{name}] {suffix}: absent")
            continue
        obj = torch.load(path, map_location="cpu", weights_only=False)
        sd = obj.get(payload_key, obj)
        verify_block_coverage(sd, f"{name}_{suffix}")
        print(f"  [{name}] {suffix}: {len(sd)} keys, all {len(expected_block_keys())} "
              "block keys present")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--external_dir", type=Path, default=REPO_ROOT / "checkpoints/external",
                    help="Directory of published checkpoints, one {name}.pt per source.")
    ap.add_argument("--out_dir", type=Path, default=REPO_ROOT / "checkpoints/converted",
                    help="Where the converted checkpoints are written.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Convert only these source names (default: all).")
    ap.add_argument("--verify_only", action="store_true",
                    help="Check already-written checkpoints against the block "
                         "contract without rewriting them.")
    args = ap.parse_args()

    names = args.only or list(SOURCES)
    unknown = sorted(set(names) - set(SOURCES))
    if unknown:
        ap.error(f"unknown source(s) {unknown}; known: {sorted(SOURCES)}")

    if args.verify_only:
        print("Verifying converted checkpoints against the block contract:")
        for name in names:
            verify_existing(name, args.out_dir)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting {len(names)} external checkpoint(s) -> {args.out_dir}")

    records = [convert_one(n, SOURCES[n], args.external_dir, args.out_dir) for n in names]

    provenance = {
        "stage": "convert_external_encoders",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "external_dir": str(args.external_dir),
        "target_architecture": {
            "depth": TARGET_DEPTH,
            "dim": TARGET_DIM,
            "tubelet": [2, 8, 8],
            "input_shape": [1, 32, 112, 112],
            "n_expected_block_keys": len(expected_block_keys()),
        },
        "sources": records,
    }
    path = args.out_dir / "conversion.provenance.json"
    path.write_text(json.dumps(provenance, indent=2) + "\n")
    try:
        shown = path.relative_to(REPO_ROOT)
    except ValueError:  # --out_dir outside the repo, e.g. a scratch directory
        shown = path
    print(f"\nWrote {shown}")


if __name__ == "__main__":
    main()
