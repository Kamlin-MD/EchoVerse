#!/usr/bin/env python3
"""Encode a manifest split with each frozen encoder, for readout-free analysis.

``scripts/probe_frozen_volume_signal.py`` asks whether an arm's *frozen*
features carry per-study volume signal, and answers it with ridge regression.
It reads the probe suite's embedding cache, which covers the probe dataset --
EchoNet studies with exactly matched phase annotations, on probe windowing --
so the control is reported on 205 VAL studies while the collapse it explains is
reported on 1,277 TEST studies. That is a seam worth closing.

This closes it. The window here is the *evaluator's* ``middle`` policy, taken
from ``NPZWindowedEvalDataset`` rather than reimplemented, so the clips are the
ones the ablation's matched-baseline evaluation fed the fine-tuned models. That
needs no phase annotation, so every study in a split is encoded rather than the
annotated subset, and TEST becomes available.

Encoders are built through the probe suite's own
``build_echoverse_encoder``, so tubelet adaptation, positional-encoding
interpolation, CLS handling and the query/value-bias reconstruction are the
same code path the probe results came from. A second conversion
implementation here would be a second thing to get wrong.

Output is the probe suite's cache format -- ``z`` [N, chunks, dim], ``ed``,
``es``, ``stems`` -- so the analysis script reads both sources with one loader.
``ed``/``es`` are written as -1: this path has no phase labels and the volume
probe does not use them. Anything that needs phases must use the probe cache.

    python scripts/encode_frozen_embeddings.py --splits TRAIN VAL TEST
    python scripts/encode_frozen_embeddings.py --arms echoverse_uniform_90 --splits TEST
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from echoverse_mae.data.eval_dataset import NPZWindowedEvalDataset  # noqa: E402
from probes.echoverse_probe_suite.config import load_yaml, resolve_paths  # noqa: E402
from probes.echoverse_probe_suite.encoders.echoverse_builder import (  # noqa: E402
    build_echoverse_encoder,
)
from probes.echoverse_probe_suite.heads import EMBEDDING_CACHE_FORMAT  # noqa: E402
from probes.echoverse_probe_suite.tokens import chunk_embed_mean, reshape_tokens  # noqa: E402

def rel(path: Path) -> str:
    """Repo-relative where possible, absolute otherwise (e.g. a /tmp smoke run)."""
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


DEFAULT_ARMS = (
    "echoverse_uniform_90",
    "echoverse_random",
    "videomae_base_k400_full",
    "videomae_base_ssv2_full",
    "vivit_base_kinetics_full",
    "vit_base_imagenet_full",
)


def registry_entry(cfg: Dict, arm: str) -> Dict:
    for enc in cfg["encoders"]:
        if enc["id"] == arm:
            return enc
    raise SystemExit(
        f"{arm} is not in the registry. Available: "
        f"{[e['id'] for e in cfg['encoders']]}")


@torch.inference_mode()
def encode(model, loader, t_chunks: int, tokens_per_chunk: int,
           device: str, desc: str):
    zs: List[torch.Tensor] = []
    stems: List[str] = []
    for x, _y, meta in tqdm(loader, desc=desc, leave=False):
        tokens = model(x.to(device))
        zs.append(chunk_embed_mean(
            reshape_tokens(tokens, t_chunks, tokens_per_chunk)).cpu())
        stems.extend(meta["stem"])
    return torch.cat(zs), stems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REPO / "probes/configs/registry.yaml")
    ap.add_argument("--manifest", type=Path, default=REPO / "manifests/echonet_labelled.csv")
    ap.add_argument("--npz_dir", type=Path, default=REPO / "data/echonet_dynamic_npz")
    ap.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    ap.add_argument("--splits", nargs="+", default=["TRAIN", "VAL", "TEST"])
    ap.add_argument("--window", default="middle", choices=["start", "middle", "end"],
                    help="Evaluator window policy. 'middle' is the ablation's "
                         "model-independent matched baseline and the default here; "
                         "'entropy' is deliberately unavailable, being model-dependent "
                         "and so not a common footing for comparing arms.")
    ap.add_argument("--max_train", type=int, default=None,
                    help="Cap the TRAIN split, which is the ridge fit set. The full "
                         "split is ~7k studies per arm and the fit does not need it.")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", type=Path,
                    default=REPO / "outputs/paper/frozen_volume_probe/embeddings")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = resolve_paths(load_yaml(str(args.registry)), REPO)
    model_cfg = cfg.get("model", {})
    t_chunks = int(model_cfg.get("t_chunks", 16))
    tokens_per_chunk = int(model_cfg.get("tokens_per_chunk", 196))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for arm in args.arms:
        enc = registry_entry(cfg, arm)
        model = None
        for split in args.splits:
            path = args.out_dir / f"{arm}__{split.lower()}__{args.window}.pt"
            if path.exists() and not args.overwrite:
                print(f"[skip] {path.name} exists")
                written.append(rel(path))
                continue

            if model is None:
                # Built once per arm and reused across splits: the weights do not
                # depend on the split, and construction reports the transfer.
                torch.manual_seed(0)
                model = build_echoverse_encoder(
                    cfg, checkpoint=enc.get("checkpoint"),
                    transfer_mode=enc.get("transfer_mode", "auto"),
                    ablation=dict(enc.get("ablation") or {}),
                ).to(args.device)
                model.eval()
                report = getattr(model, "transfer_report", {})
                print(f"\n{arm}: {enc.get('checkpoint')} "
                      f"mode={enc.get('transfer_mode', 'auto')} {report}")

            dataset = NPZWindowedEvalDataset(
                npz_dir=args.npz_dir, manifest=args.manifest, window=args.window,
                split=split, require_labels=True,
                max_files=args.max_train if split == "TRAIN" else None)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
            z, stems = encode(model, loader, t_chunks, tokens_per_chunk,
                              args.device, f"{arm} {split}")
            torch.save({
                "z": z,
                # No phase labels on this path; -1 is the sentinel, and the
                # volume probe never reads these.
                "ed": torch.full((len(stems),), -1, dtype=torch.long),
                "es": torch.full((len(stems),), -1, dtype=torch.long),
                "stems": stems,
                "format": EMBEDDING_CACHE_FORMAT,
                "source": {
                    "script": "scripts/encode_frozen_embeddings.py",
                    "manifest": args.manifest.name,
                    "split": split, "window": args.window,
                    "checkpoint": enc.get("checkpoint"),
                    "transfer_mode": enc.get("transfer_mode", "auto"),
                    "max_files": args.max_train if split == "TRAIN" else None,
                },
            }, path)
            print(f"  wrote {path.name}  z={tuple(z.shape)}")
            written.append(rel(path))
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    (args.out_dir / "index.json").write_text(json.dumps({
        "window": args.window, "splits": args.splits, "arms": args.arms,
        "manifest": args.manifest.name, "files": written,
        "note": ("ed/es are -1 sentinels: this path has no phase labels. "
                 "Phase probes must use the probe suite's own cache."),
    }, indent=2))
    print(f"\n{len(written)} embedding file(s) under {args.out_dir}")


if __name__ == "__main__":
    main()
