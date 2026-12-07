#!/usr/bin/env python3
"""Materialise the pretraining-ablation baseline encoders as native checkpoints.

The downstream pipeline (``scripts/train_finetune_curve_mil.py``, Phase 1) loads
its encoder through ``load_encoder_checkpoint(..., strict=True)``, which accepts
exactly one layout: ``{"format": "echoverse-encoder-only/1", "encoder": ...}``.
Neither baseline arm is stored in that layout, so each is converted here, once,
into a file the training script can load without a special case.

Why the encoders are converted rather than special-cased in training
--------------------------------------------------------------------
The ablation requires the three arms to differ *only* in the encoder weights.
Arm-specific branches on the training path would introduce other differences.
Converting the encoders beforehand keeps one code path: every arm is a strict
load of a 147-tensor encoder-only checkpoint.

Each baseline is also a hashable artefact with embedded provenance, so a later
re-run can be verified to use the same encoder.

The arms
--------
``random_init``
    An untrained ``EchoVerseEncoder`` at its own initialisation, seeded. Phase 1
    freezes it, so this arm measures what the downstream heads can extract from
    random features, which is the lower bound for any pretraining. Passing
    ``pretrained_encoder_ckpt: null`` would train the same model, but the
    encoder would exist only inside that run; exporting it makes the comparison
    reproducible and uses the same strict-load path as the other arms.

``videomae_base_k400_full`` / ``videomae_base_ssv2_full``
    VideoMAE-Base pretrained on Kinetics-400 and on Something-Something V2,
    rewritten into EchoVerse's encoder layout by
    ``scripts/convert_external_encoders.py``. The ``full`` transfer tier is used
    (transformer blocks plus a tubelet embedding adapted from the source), which
    is the tier that corresponds most closely to how the EchoVerse arms are
    loaded.

The CLS token
-------------
EchoVerse's encoder has a ``cls_token``; VideoMAE has none, so under ``full``
transfer that one parameter stays at random initialisation for the external
arms. The MIL head pools over chunk embeddings and never reads the CLS position
(see ``EchoVerseViViTQuantileCurveMIL``: "CLS kept only for checkpoint
compatibility; not used downstream"), so this is not expected to affect the
result. It is recorded in every checkpoint's ``meta.left_random``. 146 of 147
tensors transfer.

Verification
------------
Every export is read back into a fresh ``EchoVerseEncoder`` and required to
reproduce the source encoder's embeddings on a fixed input before the file is
accepted. This guards against the failure described in
``scripts/convert_external_encoders.py``: a checkpoint that populates most of
an architecture and silently leaves the rest at initialisation still produces
outputs, but they are wrong.

Usage
-----
    python scripts/export_baseline_encoders.py --all
    python scripts/export_baseline_encoders.py --arm random_init
    python scripts/export_baseline_encoders.py --all --verify_only
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
# The transfer-coverage check is defined in the probe suite and reused here so
# that the two stay consistent.
sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_mae.data.manifest import sha256_file  # noqa: E402
from echoverse_mae.models.encoder import EchoVerseEncoder  # noqa: E402
from echoverse_mae.models.vivit_curve_mil import (  # noqa: E402
    EchoVerseViViTQuantileCurveMIL,
)
from echoverse_mae.utils.checkpointing import (  # noqa: E402
    encoder_embeddings,
    load_encoder_checkpoint,
    save_encoder_only_checkpoint,
)
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

from echoverse_probe_suite.encoders.echoverse_builder import (  # noqa: E402
    assert_transfer_coverage,
)

# Two identical float32 state dicts on the same input agree exactly on CPU; the
# tolerance allows only for non-determinism in fused kernels. Matches
# scripts/export_encoder_checkpoint.py.
EMBEDDING_ATOL = 1e-6

# The arms this ablation contrasts against the reported encoder (uniform_90).
#
# ``state_key`` names where the converted file keeps its state dict.
# ``scripts/convert_external_encoders.py`` writes ``encoder_full`` for the full
# tier and ``encoder_blocks`` for blocks-only; the blocks-only tier is not used
# here, because leaving the tubelet embedding random would confound the effect
# of generic video pretraining with the loss of the pretrained tokeniser.
ARMS: Dict[str, Dict[str, Any]] = {
    "random_init": dict(
        source=None,
        state_key=None,
        transfer_mode="random",
        description=(
            "untrained EchoVerse encoder; the no-pretraining floor"
        ),
    ),
    "videomae_base_k400_full": dict(
        source="checkpoints/converted/videomae_base_k400_full.pt",
        state_key="encoder_full",
        transfer_mode="full",
        description=(
            "VideoMAE-Base pretrained on Kinetics-400; general video, "
            "action-recognition domain"
        ),
    ),
    "videomae_base_ssv2_full": dict(
        source="checkpoints/converted/videomae_base_ssv2_full.pt",
        state_key="encoder_full",
        transfer_mode="full",
        description=(
            "VideoMAE-Base pretrained on Something-Something V2; general video, "
            "temporal-reasoning domain"
        ),
    ),
}

# Read-out-only arms: exported for the encoder-only attention read-out (Fig. 2,
# c4 pointing). They are not part of the pretraining ablation and are never
# fine-tuned, because their frozen temporal probes are at the random-
# initialisation level. Both sources own a CLS token, which is copied, so all
# 147 tensors transfer. Kept apart so ARMS stays exactly the ablation arm list.
READOUT_ONLY_ARMS: Dict[str, Dict[str, Any]] = {
    "vivit_base_kinetics_full": dict(
        source="checkpoints/converted/vivit_base_kinetics_full.pt",
        state_key="encoder_full",
        transfer_mode="full",
        description=(
            "ViViT-Base (google/vivit-b-16x2-kinetics400); general video, "
            "supervised action recognition"
        ),
    ),
    "vit_base_imagenet_full": dict(
        source="checkpoints/converted/vit_base_imagenet_full.pt",
        state_key="encoder_full",
        transfer_mode="full",
        description=(
            "ViT-Base (google/vit-base-patch16-224-in21k); still images, "
            "2D patch kernel inflated to t=2"
        ),
    ),
}
ALL_ARMS: Dict[str, Dict[str, Any]] = {**ARMS, **READOUT_ONLY_ARMS}


def _rel(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise.

    Output roots are overridable, so a path outside the repo is valid.
    """
    path = Path(path)
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_encoder(cfg: Dict[str, Any], seed: int) -> EchoVerseViViTQuantileCurveMIL:
    """A downstream model at initialisation, built from the Phase-1 config.

    The full MIL model is constructed rather than a bare ``EchoVerseEncoder`` so
    that the random arm's encoder is initialised in exactly the context Phase 1
    would initialise it in, under the same seed.
    """
    set_global_seed(seed)
    mcfg = cfg["model"]
    return EchoVerseViViTQuantileCurveMIL(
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
    )


def read_converted(path: Path, state_key: str) -> Dict[str, Any]:
    """Pull the state dict and provenance out of a converted external checkpoint."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or state_key not in blob:
        raise ValueError(
            f"{path.name} has no {state_key!r} key. Top-level keys: "
            f"{list(blob)[:10] if isinstance(blob, dict) else type(blob).__name__}. "
            "Regenerate it with scripts/convert_external_encoders.py."
        )
    state = blob[state_key]
    source_meta = {
        k: v for k, v in blob.items()
        if k != state_key and not isinstance(v, torch.Tensor)
    }
    return {"state": state, "source_meta": source_meta}


def verify_roundtrip(
    exported: Path,
    reference: torch.nn.Module,
    cfg: Dict[str, Any],
) -> Dict[str, float]:
    """Require the exported file to reproduce *reference*'s embeddings.

    Builds a fresh encoder, loads the export into it strictly, and compares
    outputs on a fixed input. A strict load verifies that every key is present;
    this check verifies the values.
    """
    mcfg = cfg["model"]
    fresh = EchoVerseEncoder(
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
    )
    load_encoder_checkpoint(exported, fresh, strict=True)

    # Fixed input and seed, so the comparison is deterministic.
    gen = torch.Generator().manual_seed(0)
    shape = (2, *tuple(mcfg.get("input_shape", (1, 32, 112, 112))))
    x = torch.randn(*shape, generator=gen)

    a = encoder_embeddings(reference.cpu(), x)
    b = encoder_embeddings(fresh, x)
    if a.shape != b.shape:
        raise RuntimeError(
            f"{exported.name}: round-trip changed the embedding shape "
            f"{tuple(a.shape)} -> {tuple(b.shape)}"
        )
    max_abs = float((a - b).abs().max())
    if max_abs > EMBEDDING_ATOL:
        raise RuntimeError(
            f"{exported.name}: reloaded encoder does not reproduce the source "
            f"embeddings (max |diff| = {max_abs:.3e} > {EMBEDDING_ATOL:.0e}). "
            "The export did not capture the weights that were loaded."
        )
    return {"max_abs_embedding_diff": max_abs, "atol": EMBEDDING_ATOL}


def export_arm(
    arm: str,
    cfg: Dict[str, Any],
    out_root: Path,
    seed: int,
) -> Dict[str, Any]:
    spec = ALL_ARMS[arm]
    out_path = out_root / arm / "final_encoder_only.pt"

    print(f"\n── {arm} — {spec['description']}")
    model = build_encoder(cfg, seed)
    encoder = model.encoder_module

    left_random: List[str] = []
    coverage: Dict[str, Any] = {}
    source_meta: Dict[str, Any] = {}
    source_sha: Optional[str] = None
    source_rel: Optional[str] = None

    if spec["source"] is not None:
        source = (REPO_ROOT / spec["source"]).resolve()
        if not source.exists():
            raise FileNotFoundError(
                f"{arm}: missing converted checkpoint {spec['source']}.\n"
                "Produce it with:\n"
                "    python scripts/fetch_external_encoders.py\n"
                "    python scripts/convert_external_encoders.py"
            )
        source_rel = spec["source"]
        source_sha = sha256_file(source)
        payload = read_converted(source, spec["state_key"])
        state, source_meta = payload["state"], payload["source_meta"]

        # Fails loudly if the checkpoint does not supply every parameter the
        # transfer mode promises, rather than leaving them at init.
        coverage = assert_transfer_coverage(
            encoder, state, mode=spec["transfer_mode"], source=source.name
        )

        result = encoder.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(
                f"{arm}: checkpoint carries keys the encoder does not have: "
                f"{result.unexpected_keys[:10]}"
            )
        left_random = sorted(result.missing_keys)
        print(f"   transferred {len(state)}/{len(encoder.state_dict())} tensors")
        if left_random:
            print(f"   left at random init: {left_random}")
    else:
        print(f"   no source; encoder stays at initialisation (seed {seed})")
        # All 147 parameters are random in this arm; they are not listed
        # individually to keep downstream logs short.
        left_random = ["<all parameters>"]

    meta = {
        "stage": "baseline",
        "arm": arm,
        "description": spec["description"],
        "transfer_mode": spec["transfer_mode"],
        "seed": seed,
        "pretrained_on_echo": False,
        "source_checkpoint": source_rel,
        "source_sha256": source_sha,
        "source_meta": source_meta,
        "coverage": coverage,
        "left_random": left_random,
        "n_transferred": len(state) if spec["source"] is not None else 0,
        "n_encoder_tensors": len(encoder.state_dict()),
        "geometry_config": "configs/finetune_curve_mil_phase1.yaml",
        "exported_by": "scripts/export_baseline_encoders.py",
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    save_encoder_only_checkpoint(out_path, model, meta=meta)
    check = verify_roundtrip(out_path, encoder, cfg)
    print(f"   round-trip ok (max |diff| = {check['max_abs_embedding_diff']:.2e})")

    return {
        "arm": arm,
        "path": _rel(out_path),
        "sha256": sha256_file(out_path),
        "verification": check,
        "meta": meta,
    }


def verify_arm(arm: str, cfg: Dict[str, Any], out_root: Path) -> Dict[str, Any]:
    """Check an already-written export without rewriting it."""
    out_path = out_root / arm / "final_encoder_only.pt"
    if not out_path.exists():
        raise FileNotFoundError(f"{arm}: nothing exported at {out_path}")

    mcfg = cfg["model"]
    fresh = EchoVerseEncoder(
        tubelet=tuple(mcfg.get("tubelet", (2, 8, 8))),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg.get("enc_dim", 768)),
        enc_depth=int(mcfg.get("enc_depth", 12)),
        enc_heads=int(mcfg.get("enc_heads", 12)),
        enc_mlp=int(mcfg.get("enc_mlp", 3072)),
    )
    meta = load_encoder_checkpoint(out_path, fresh, strict=True)
    print(f"── {arm}: strict load ok")
    print(f"   transfer_mode={meta.get('transfer_mode')} "
          f"left_random={meta.get('left_random')}")
    return {"arm": arm, "path": _rel(out_path),
            "sha256": sha256_file(out_path), "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--arm", action="append", default=[], choices=sorted(ALL_ARMS),
                    help="Arm to export. Repeatable. Default: --all.")
    ap.add_argument("--all", action="store_true", help="Export every arm.")
    ap.add_argument("--config", type=Path,
                    default=REPO_ROOT / "configs/finetune_curve_mil_phase1.yaml",
                    help="Config supplying the encoder geometry. Must be the "
                         "one Phase 1 will run, or the strict load will fail.")
    ap.add_argument("--out_root", type=Path,
                    default=REPO_ROOT / "outputs/baseline_encoders")
    ap.add_argument("--seed", type=int, default=42,
                    help="Initialisation seed. Default matches run.seed in the "
                         "fine-tuning configs.")
    ap.add_argument("--verify_only", action="store_true",
                    help="Check existing exports without rewriting them.")
    args = ap.parse_args()

    arms = sorted(ARMS) if (args.all or not args.arm) else args.arm
    cfg = yaml.safe_load(args.config.read_text())

    print(f"config   : {_rel(args.config)}")
    print(f"out_root : {args.out_root}")
    print(f"arms     : {' '.join(arms)}")

    records = [
        verify_arm(a, cfg, args.out_root) if args.verify_only
        else export_arm(a, cfg, args.out_root, args.seed)
        for a in arms
    ]

    if not args.verify_only:
        # Merge by arm, so exporting a subset keeps earlier arms' records.
        prov = args.out_root / "export.provenance.json"
        merged: Dict[str, Any] = {}
        if prov.exists():
            merged = {r["arm"]: r for r in json.loads(prov.read_text())}
        merged.update({r["arm"]: r for r in records})
        prov.write_text(json.dumps(list(merged.values()), indent=2, default=str))
        print(f"\nprovenance: {_rel(prov)}")

    print(f"\n{len(records)} arm(s) ok")


if __name__ == "__main__":
    main()
