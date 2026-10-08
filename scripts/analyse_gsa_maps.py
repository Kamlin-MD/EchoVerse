"""Population structure of gated structural attention, per temporal chunk.

Consumes the head selection from scripts/audit_attention_heads.py and, for every
study in a split, forms the gate-weighted spatial attention map of each temporal
chunk. Three descriptors per chunk:

    entropy_norm  normalised spatial entropy; 0 focused, 1 uniform
    centre_bias   mean attention in the centred 8x8 block minus the surrounding
                  ring, i.e. cavity-directed minus periphery-directed
    apex_band     mean attention in the top two rows, the near-field region

Aggregating these across a cohort is what distinguishes a chunk-dependent spatial
pattern from a per-study idiosyncrasy. Mean maps per chunk, and pooled over a
near-field and a later band, are written for inspection.

Interpretation limits, which the outputs cannot enforce:

  - Maps are normalised within each chunk, so cross-chunk comparison is of shape,
    not magnitude. Do not compare normalised maps across conditions that add or
    remove tokens: renormalisation moves every remaining cell on its own.
  - Attention mass is not evidence of information. A region receiving attention
    may contribute nothing to the prediction; establishing contribution needs an
    ablation, not a heatmap.
  - This is a post-hoc audit of a trained model. It changes no prediction.

Example
-------
    python scripts/analyse_gsa_maps.py \
      --ckpt      outputs/release/phase2_selected/checkpoints/<run>/best_finetune.pt \
      --heads     outputs/analysis/head_audit/gsa_heads.json \
      --npz_dir   data/echonet_dynamic_npz \
      --manifest  manifests/echonet_labelled.csv \
      --split     VAL \
      --out_dir   outputs/analysis/gsa_maps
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
    apex_band,
    centre_bias,
    gated_attention_maps,
    normalised_spatial_entropy,
)
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.interpretability.study import select_study_window, validate_head_config
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402


@torch.no_grad()
def study_maps(model, video: np.ndarray, heads, t_chunks: int, s_tokens: int,
               grid_hw, med_idx: int, device: torch.device, query_tokens: str = "all"):
    """Gate-weighted maps for the study's lowest-entropy window."""
    best_clip, _, _ = select_study_window(model, video, device, med_idx)
    out = model(best_clip, return_attn=True)
    maps = gated_attention_maps(out["attn"], heads, t_chunks, s_tokens, grid_hw, query_tokens)
    ed_chunk = int(out["w_ed"][0, med_idx].argmax().item())
    es_chunk = int(out["w_es"][0, med_idx].argmax().item())
    return maps, ed_chunk, es_chunk


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--heads", required=True, type=Path,
                    help="gsa_heads.json from scripts/audit_attention_heads.py")
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", default="VAL")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--near_field_chunks", type=int, default=3,
                    help="Chunks [0, N) pooled as the near-field band; the rest "
                         "form the later band. Descriptive only.")
    ap.add_argument("--centre_inner", type=int, default=8)
    ap.add_argument("--apex_rows", type=int, default=2)
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device(args.device)

    head_cfg = json.loads(args.heads.read_text())
    heads = head_cfg["heads"]
    grid = head_cfg["token_grid"]
    t_chunks, s_tokens = int(grid["t_chunks"]), int(grid["s_tokens"])
    grid_hw = tuple(int(x) for x in grid["grid_hw"])
    print(f"Heads: {[(h['layer'], h['head']) for h in heads]}")
    print(f"Token grid: {t_chunks} chunks x {s_tokens} spatial {grid_hw}")

    manifest = load_manifest(args.manifest, split=args.split.upper(),
                             max_rows=args.max_studies)
    stems = manifest.stems
    print(f"Studies: {len(stems)} from split {args.split.upper()}")

    model = load_curve_mil_model(args.ckpt, device)
    query_tokens = validate_head_config(model, head_cfg)

    rows: List[dict] = []
    accumulated = np.zeros((t_chunks, *grid_hw), dtype=np.float64)
    n_ok = 0
    failures = []

    for i, stem in enumerate(stems, start=1):
        try:
            with np.load(args.npz_dir / f"{stem}.npz") as z:
                video = z["video"] if "video" in z else z["frames"]
            if video.ndim == 3:
                video = video[..., None]
            maps, ed_chunk, es_chunk = study_maps(
                model, video, heads, t_chunks, s_tokens, grid_hw,
                args.median_q_idx, device, query_tokens,
            )
        except Exception as exc:
            failures.append((stem, str(exc)))
            continue

        accumulated += maps
        n_ok += 1
        for chunk in range(t_chunks):
            rows.append({
                "stem": stem,
                "chunk": chunk,
                "entropy_norm": normalised_spatial_entropy(maps[chunk]),
                "centre_bias": centre_bias(maps[chunk], inner=args.centre_inner),
                "apex_band": apex_band(maps[chunk], n_rows=args.apex_rows),
                "is_ed_chunk": chunk == ed_chunk,
                "is_es_chunk": chunk == es_chunk,
            })
        if i % 50 == 0 or i == len(stems):
            print(f"  {i}/{len(stems)} processed")

    for stem, message in failures:
        print(f"[fail] {stem}: {message}")
    if n_ok == 0:
        raise SystemExit("No study was processed successfully.")

    profiles = pd.DataFrame(rows)
    profiles.to_csv(args.out_dir / "chunk_profiles.csv", index=False)

    aggregate = (profiles.groupby("chunk")[["entropy_norm", "centre_bias", "apex_band"]]
                 .agg(["mean", "std", "count"]))
    aggregate.columns = ["_".join(c) for c in aggregate.columns]
    aggregate = aggregate.reset_index()
    aggregate.to_csv(args.out_dir / "chunk_aggregate.csv", index=False)

    mean_per_chunk = (accumulated / n_ok).astype(np.float32)
    split_at = min(max(args.near_field_chunks, 1), t_chunks - 1)
    np.savez_compressed(
        args.out_dir / "mean_maps.npz",
        mean_map_per_chunk=mean_per_chunk,
        mean_map_near_field=mean_per_chunk[:split_at].mean(axis=0),
        mean_map_later=mean_per_chunk[split_at:].mean(axis=0),
        near_field_chunks=np.arange(split_at),
        later_chunks=np.arange(split_at, t_chunks),
    )

    uniform = 1.0 / s_tokens
    print(f"\nPer-chunk means over {n_ok} studies "
          f"(uniform apex_band would be {uniform:.5f}):")
    print(f"  {'chunk':>5s} {'entropy_norm':>13s} {'centre_bias':>12s} {'apex_band':>10s}")
    for r in aggregate.itertuples(index=False):
        print(f"  {int(r.chunk):>5d} {r.entropy_norm_mean:>13.4f} "
              f"{r.centre_bias_mean:>+12.6f} {r.apex_band_mean:>10.5f}")

    summary = {
        "n_studies": n_ok,
        "n_failed": len(failures),
        "split": args.split.upper(),
        "heads": heads,
        "token_grid": grid,
        "readout": {"query_tokens": query_tokens, "key_tokens": "patch"},
        "descriptors": {
            "entropy_norm": "normalised spatial entropy (0 focused, 1 uniform)",
            "centre_bias": f"mean(centred {args.centre_inner}x{args.centre_inner}) "
                           f"- mean(surrounding ring)",
            "apex_band": f"mean of the top {args.apex_rows} row(s)",
            "uniform_apex_band": uniform,
        },
        "bands": {
            "near_field_chunks": list(range(split_at)),
            "later_chunks": list(range(split_at, t_chunks)),
        },
        "caveats": [
            "maps are normalised within each chunk; cross-chunk comparison is of "
            "shape, not magnitude",
            "attention mass is not evidence of information; contribution requires "
            "an ablation",
            "post-hoc audit of a trained model; changes no prediction",
        ],
    }
    (args.out_dir / "gsa_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    RunProvenance(
        stage="analyse_gsa_maps",
        seed=args.seed,
        effective_config={k: (str(v) if isinstance(v, Path) else v)
                          for k, v in vars(args).items()},
    ).with_dataset(manifest.provenance()).with_checkpoint(
        args.ckpt, role="model"
    ).write(args.out_dir)

    print(f"\nWrote chunk_profiles.csv, chunk_aggregate.csv, mean_maps.npz, "
          f"gsa_summary.json, run_provenance.json to {args.out_dir}")


if __name__ == "__main__":
    main()
