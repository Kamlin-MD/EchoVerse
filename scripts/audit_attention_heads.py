"""Select the attention heads used for gated structural attention.

The default encoder has 12 layers x 12 heads; the audit uses every layer and head
actually returned by the loaded model. A subset is chosen once, on validation
data, and reused for every later read-out.
Two criteria, combined multiplicatively:

    focus              1 - normalised spatial entropy, averaged over chunks. A
                       diffuse head cannot localise anything.
    discriminativeness total-variation distance between the head's map at the
                       predicted ED chunk and at the predicted ES chunk. A head
                       with the same map at both phases is not tracking motion.

Both are min-max normalised across all heads before multiplying, so neither
dominates on scale alone. ``--layer_depth_bonus`` adds a small term rising with
depth, breaking ties toward task-adapted later layers.

The selected heads and their gate weights are written as JSON for
scripts/analyse_gsa_maps.py to consume. This is a post-hoc audit of a trained
model: it selects nothing about the model itself and changes no prediction.

Each forward pass with attention returns 12 x (1, 12, 3137, 3137) matrices, which
is why this is a script processing one study at a time rather than a batched job.

Example
-------
    python scripts/audit_attention_heads.py \
      --ckpt      outputs/release/phase2_selected/checkpoints/<run>/best_finetune.pt \
      --npz_dir   data/echonet_dynamic_npz \
      --manifest  manifests/echonet_labelled.csv \
      --split     VAL \
      --out_dir   outputs/analysis/head_audit \
      --max_studies 150 --top_k 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.interpretability import (  # noqa: E402
    chunk_attention_map,
    normalise_gate_weights,
    normalised_spatial_entropy,
    rank_heads,
    total_variation,
)
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.interpretability.study import model_token_grid, select_study_window
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402


@torch.no_grad()
def best_window(model, video: np.ndarray, device: torch.device, med_idx: int) -> torch.Tensor:
    """Return the lowest-selector-entropy window, as the reported protocol does."""
    return select_study_window(model, video, device, med_idx)[0]


@torch.no_grad()
def audit_study(model, clip: torch.Tensor, t_chunks: int, s_tokens: int,
                grid_hw, med_idx: int, query_tokens: str = "all"):
    """Per-head mean entropy and ED/ES discriminativeness for one study."""
    out = model(clip, return_attn=True)
    attn_layers = out["attn"]
    n_layers = len(attn_layers)
    n_heads = attn_layers[0].shape[1]

    ed_chunk = int(out["w_ed"][0, med_idx].argmax().item())
    es_chunk = int(out["w_es"][0, med_idx].argmax().item())

    entropy = np.zeros((n_layers, n_heads), dtype=np.float32)
    discrim = np.zeros((n_layers, n_heads), dtype=np.float32)

    for layer in range(n_layers):
        attn = attn_layers[layer].squeeze(0)
        for head in range(n_heads):
            maps = [
                chunk_attention_map(attn[head], t, t_chunks, s_tokens, grid_hw, query_tokens)
                for t in range(t_chunks)
            ]
            entropy[layer, head] = float(np.mean([
                normalised_spatial_entropy(m) for m in maps
            ]))
            # Identical ED and ES chunks carry no phase contrast to measure.
            discrim[layer, head] = (
                total_variation(maps[ed_chunk], maps[es_chunk])
                if ed_chunk != es_chunk else 0.0
            )
    return entropy, discrim, ed_chunk, es_chunk


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", default="VAL",
                    help="Manifest split to audit. Head selection is a model "
                         "selection step, so it belongs on validation data.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--max_studies", type=int, default=150)
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--layer_depth_bonus", type=float, default=0.0)
    ap.add_argument("--tubelet", type=int, nargs=3, default=None,
                    help="Optional assertion against checkpoint geometry")
    ap.add_argument("--input_shape", type=int, nargs=4, default=None,
                    help="Optional assertion against checkpoint geometry")
    ap.add_argument("--query_tokens", choices=["all", "patch"], default="all")
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow_non_val_split", action="store_true",
                    help="Audit a split other than validation. Recorded in the output.")
    args = ap.parse_args()

    if args.split.upper() not in {"VAL", "VALID", "VALIDATION"} and not args.allow_non_val_split:
        ap.error(
            f"--split {args.split} is not a validation split. Selecting heads on "
            "train or test data makes the later read-out a fit to the cohort it is "
            "shown on. Pass --allow_non_val_split to override deliberately."
        )
    if args.top_k < 1:
        ap.error("--top_k must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device(args.device)

    model = load_curve_mil_model(args.ckpt, device)
    encoder = model.encoder_module
    for name, actual in (("tubelet", encoder.tubelet_cfg), ("input_shape", encoder.input_shape)):
        requested = getattr(args, name)
        if requested is not None and tuple(requested) != tuple(actual):
            ap.error(f"--{name} {requested} disagrees with checkpoint {actual}")
    grid = model_token_grid(model)
    t_chunks, s_tokens = grid["t_chunks"], grid["s_tokens"]
    grid_hw = tuple(grid["grid_hw"])
    print(f"Token grid: {t_chunks} chunks x {s_tokens} spatial "
          f"({grid_hw[0]}x{grid_hw[1]}); attention width {1 + t_chunks * s_tokens}")

    manifest = load_manifest(args.manifest, split=args.split.upper(),
                             max_rows=args.max_studies)
    stems = manifest.stems
    print(f"Studies: {len(stems)} from split {args.split.upper()}")

    entropies: List[np.ndarray] = []
    discrims: List[np.ndarray] = []
    per_study = []
    failures = []

    for i, stem in enumerate(stems, start=1):
        path = args.npz_dir / f"{stem}.npz"
        try:
            with np.load(path) as z:
                video = z["video"] if "video" in z else z["frames"]
            if video.ndim == 3:
                video = video[..., None]
            clip = best_window(model, video, device, args.median_q_idx)
            entropy, discrim, ed_chunk, es_chunk = audit_study(
                model, clip, t_chunks, s_tokens, grid_hw, args.median_q_idx, args.query_tokens
            )
        except Exception as exc:
            failures.append((stem, str(exc)))
            continue

        entropies.append(entropy)
        discrims.append(discrim)
        per_study.append({"stem": stem, "ed_chunk": ed_chunk, "es_chunk": es_chunk})
        if i % 25 == 0 or i == len(stems):
            print(f"  {i}/{len(stems)} audited")

    for stem, message in failures:
        print(f"[fail] {stem}: {message}")
    if not entropies:
        raise SystemExit("No study was audited successfully.")

    mean_entropy = np.mean(entropies, axis=0)
    mean_discrim = np.mean(discrims, axis=0)

    heads = normalise_gate_weights(
        rank_heads(mean_entropy, mean_discrim, args.top_k, args.layer_depth_bonus)
    )

    print(f"\nTop {len(heads)} heads of {mean_entropy.size}:")
    for h in heads:
        print(f"  L{h['layer']:>2d}H{h['head']:>2d}  score {h['combined_score']:.4f}  "
              f"entropy {h['mean_entropy']:.4f}  TV {h['mean_discriminativeness']:.4f}  "
              f"gate {h['gate_weight_norm']:.4f}")

    grid = pd.DataFrame([
        {"layer": l, "head": h,
         "mean_normalised_entropy": float(mean_entropy[l, h]),
         "mean_discriminativeness": float(mean_discrim[l, h])}
        for l in range(mean_entropy.shape[0]) for h in range(mean_entropy.shape[1])
    ])
    grid.to_csv(args.out_dir / "head_grid.csv", index=False)
    pd.DataFrame(per_study).to_csv(args.out_dir / "per_study_phase.csv", index=False)
    np.savez_compressed(
        args.out_dir / "head_audit.npz",
        mean_normalised_entropy=mean_entropy,
        mean_discriminativeness=mean_discrim,
    )

    config = {
        "readout": {"query_tokens": args.query_tokens, "key_tokens": "patch",
                "normalisation": "per head, per key chunk, before gating"},
        "architecture": {"layers": len(encoder.encoder),
                 "heads_per_layer": [block.num_heads for block in encoder.encoder]},
        "selection": {
            "criteria": "(1 - minmax(normalised spatial entropy)) * "
                        "minmax(ED/ES total variation) + linear depth bonus",
            "top_k": args.top_k,
            "layer_depth_bonus": args.layer_depth_bonus,
            "split": args.split.upper(),
            "split_override": bool(args.allow_non_val_split),
            "n_studies_audited": len(entropies),
            "n_studies_failed": len(failures),
            "window": "lowest selector entropy per study",
        },
        "token_grid": {
            "t_chunks": t_chunks, "s_tokens": s_tokens,
            "grid_hw": list(grid_hw), "attention_width": 1 + t_chunks * s_tokens,
        },
        "heads": heads,
    }
    (args.out_dir / "gsa_heads.json").write_text(json.dumps(config, indent=2) + "\n")

    RunProvenance(
        stage="audit_attention_heads",
        seed=args.seed,
        effective_config={k: (str(v) if isinstance(v, Path) else v)
                          for k, v in vars(args).items()},
    ).with_dataset(manifest.provenance()).with_checkpoint(
        args.ckpt, role="model"
    ).write(args.out_dir)

    print(f"\nWrote gsa_heads.json, head_grid.csv, per_study_phase.csv, "
          f"head_audit.npz, run_provenance.json to {args.out_dir}")


if __name__ == "__main__":
    main()
