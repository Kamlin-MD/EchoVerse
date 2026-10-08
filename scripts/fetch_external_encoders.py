#!/usr/bin/env python3
"""Download the third-party comparison encoders from Hugging Face.

The probe suite compares echo-specific pretraining against generic video and
image pretraining. Those comparison weights are published by other groups under
their own licences and are not redistributed with this release, so this script
fetches them and writes one raw state dict per source into
``checkpoints/external/``. ``scripts/convert_external_encoders.py`` then rewrites
them into EchoVerse's encoder layout.

Two scripts rather than one, deliberately: fetching needs network access and is
the step a reproducer may have to do by hand behind a proxy or from a local
mirror, while conversion is offline, deterministic and the part that has to be
auditable. Splitting them means the conversion can be re-run and re-verified
without re-downloading 1.4 GB.

What is saved
-------------
The *base* model's state dict — the encoder tower without any task head — taken
from the ``…Model`` class rather than a ``…ForVideoClassification`` wrapper, so
the keys are unprefixed (``embeddings.…``, ``encoder.layer.N.…``). The converter
depends on that layout. Classifier heads are irrelevant to a frozen-encoder
probe and are not saved.

Sources
-------
============================  =========================================
Local name                    Hugging Face repository
============================  =========================================
``videomae_base_k400``        ``MCG-NJU/videomae-base-finetuned-kinetics``
``videomae_base_ssv2``        ``MCG-NJU/videomae-base-finetuned-ssv2``
``vivit_base_kinetics``       ``google/vivit-b-16x2-kinetics400``
``vit_base_imagenet``         ``google/vit-base-patch16-224-in21k``
============================  =========================================

All four are ViT-Base sized (12 layers, 768 dim, 12 heads), which is what makes
them loadable into the EchoVerse encoder at all. Check each repository's card
for its licence and citation before publishing a comparison against it.

Usage
-----
    python scripts/fetch_external_encoders.py
    python scripts/fetch_external_encoders.py --only vit_base_imagenet
    python scripts/fetch_external_encoders.py --cache_dir /path/to/hf-cache

Then:

    python scripts/convert_external_encoders.py

Offline reproducers can pre-populate the Hugging Face cache and export
``HF_HUB_OFFLINE=1``; the loader will read from the cache without a network
round trip.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# ``loader`` names the transformers class that yields the bare encoder tower.
# Using the task-specific wrapper instead would prefix every key with the model
# name and add a classifier the probe never reads.
SOURCES: Dict[str, dict] = {
    "videomae_base_k400": dict(
        repo="MCG-NJU/videomae-base-finetuned-kinetics",
        loader="VideoMAEModel",
        expected_keys=182,
    ),
    "videomae_base_ssv2": dict(
        repo="MCG-NJU/videomae-base-finetuned-ssv2",
        loader="VideoMAEModel",
        expected_keys=182,
    ),
    "vivit_base_kinetics": dict(
        repo="google/vivit-b-16x2-kinetics400",
        loader="VivitModel",
        expected_keys=200,
    ),
    "vit_base_imagenet": dict(
        repo="google/vit-base-patch16-224-in21k",
        loader="ViTModel",
        expected_keys=200,
    ),
}


def load_model_class(name: str):
    try:
        import transformers
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit(
            "transformers is required to fetch the external encoders "
            f"({exc}). Install it with `pip install transformers`, or obtain the "
            "checkpoints by hand and place them in checkpoints/external/."
        ) from exc

    cls = getattr(transformers, name, None)
    if cls is None:
        raise SystemExit(
            f"transformers {transformers.__version__} has no {name}. Upgrade "
            "transformers, or pin the version in requirements-lock.txt."
        )
    return cls


def fetch_one(name: str, spec: dict, out_dir: Path, cache_dir: Path | None,
              overwrite: bool) -> dict:
    out_path = out_dir / f"{name}.pt"
    if out_path.exists() and not overwrite:
        print(f"  [{name}] already present at {out_path.name}; --overwrite to refetch")
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        sd = obj.get("state_dict", obj)
        return {"source_encoder_id": name, "repo": spec["repo"],
                "n_keys": len(sd), "fetched": False}

    model_cls = load_model_class(spec["loader"])
    print(f"  [{name}] {spec['repo']} via {spec['loader']}")
    model = model_cls.from_pretrained(
        spec["repo"],
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # A key count that has drifted means the upstream architecture changed, and
    # the converter's key mapping is written against the layout recorded here.
    if len(state_dict) != spec["expected_keys"]:
        print(f"  [{name}] warning: {len(state_dict)} keys, expected "
              f"{spec['expected_keys']}. The converter's key mapping may no "
              "longer apply; check scripts/convert_external_encoders.py.")

    torch.save(
        {
            "state_dict": state_dict,
            "source_encoder_id": name,
            "source_hf_model": spec["repo"],
            "loader_class": spec["loader"],
            "n_keys": len(state_dict),
            "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        out_path,
    )
    print(f"  [{name}] wrote {out_path.name} ({len(state_dict)} keys)")
    return {"source_encoder_id": name, "repo": spec["repo"],
            "n_keys": len(state_dict), "fetched": True}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out_dir", type=Path, default=REPO_ROOT / "checkpoints/external",
                    help="Where the raw state dicts are written.")
    ap.add_argument("--cache_dir", type=Path, default=None,
                    help="Hugging Face cache directory (default: the HF default).")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Fetch only these source names (default: all).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Refetch sources that are already present.")
    args = ap.parse_args()

    names = args.only or list(SOURCES)
    unknown = sorted(set(names) - set(SOURCES))
    if unknown:
        ap.error(f"unknown source(s) {unknown}; known: {sorted(SOURCES)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(names)} external encoder(s) -> {args.out_dir}")

    records = [fetch_one(n, SOURCES[n], args.out_dir, args.cache_dir, args.overwrite)
               for n in names]

    provenance = {
        "stage": "fetch_external_encoders",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": records,
        "note": "Third-party weights, redistributed by their original publishers "
                "under their own licences. Check each model card before "
                "publishing a comparison.",
    }
    (args.out_dir / "fetch.provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print("\nNext: python scripts/convert_external_encoders.py")


if __name__ == "__main__":
    main()
