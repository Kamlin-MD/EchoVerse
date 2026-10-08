"""Does gated structural attention land on the myocardium, and does it beat chance?

``analyse_gsa_maps.py`` describes the *shape* of the attention map per temporal
chunk across a cohort. This script asks the anatomical question instead: at the
chunk the selector calls end-diastole, and again at end-systole, how much of the
gate-weighted attention falls inside the left ventricle — and how much would fall
there by chance, given how much of the frame the structure occupies.

Two regions, both derived from the ``VolumeTracings`` polygon:

    cavity     the filled polygon: the blood pool, which is echo-*poor* and dark
    wall ring  the polygon dilated outward by ``--wall_dilation`` pixels minus
               the cavity: the bright myocardium

The wall ring is the primary region. The model is supervised on volume change,
which is carried by wall motion, so its read-out has no reason to be organised
around the dark lumen; scoring only against the cavity would measure the wrong
structure and under-report localisation. Both are reported.

Two scores per region, both at the encoder's native 14x14 patch resolution
rather than at upsampled pixel resolution, because upsampling invents structure
that the attention does not have:

    pointing game   is the single highest-attention patch inside the region?
    mass fraction   what share of the total attention falls inside it?

The null for both is the region's own patch coverage — the score a uniform map
would get. It is computed per study and reported alongside, because a large
ventricle makes both scores easier and a cohort mean without the null is
uninterpretable.

The ``--mask_dir`` archives are built from ``VolumeTracings.csv`` and
``FileList.csv`` by ``scripts/build_tracing_masks.py``.

Masks are optional. Without ``--mask_dir`` the script still exports the per-study
maps and the selector's ED/ES chunk indices, which is what the overlay figures
need on a cohort with no tracings.

Interpretation limits, which the outputs cannot enforce:

  - **Attention mass is not information.** A region can dominate the map and
    contribute nothing to the prediction. Showing contribution needs an
    ablation, not a heatmap. This is an audit of where the read-out looks.
  - Maps are normalised within a chunk, so comparison across chunks is of shape,
    not magnitude, and maps must not be compared across conditions that add or
    remove tokens.
  - The tracing is annotated on two frames of the study. The attention map comes
    from the window the entropy protocol selected, whose ED/ES frames need not
    be the traced ones; the comparison assumes the ventricle has not moved
    spatially between them. That holds for a fixed probe and fails under probe
    motion, which is a source of pessimism here, not optimism.

Example
-------
    python scripts/eval_gsa_spatial.py \
      --ckpt     outputs/.../phase2/checkpoints/<run>/best_finetune.pt \
      --heads    outputs/paper/head_audit/zs/gsa_heads.json \
      --npz_dir  data/echonet_dynamic_npz \
      --manifest manifests/echonet_labelled.csv \
      --split    TEST \
      --mask_dir data/echonet_dynamic_probe_masks_npz \
      --temporal_csv outputs/paper/temporal_localisation/temporal_localisation.csv \
      --out_dir  outputs/paper/gsa_spatial/test_zs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation, binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.eval_dataset import preprocess_video_spatial  # noqa: E402
from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.inference.windows import (  # noqa: E402
    compute_entropy_score,
    generate_strided_windows,
)
from echoverse_mae.interpretability import (  # noqa: E402
    apex_band,
    centre_bias,
    gated_attention_maps,
    normalised_spatial_entropy,
)
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.interpretability.study import validate_head_config
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

L = 32
_DILATION_STRUCTURE = np.ones((3, 3), dtype=bool)


# --------------------------------------------------------------------------
# Regions
# --------------------------------------------------------------------------

def mask_to_patches(mask: np.ndarray, grid: int, threshold: float) -> np.ndarray:
    """Coarsen a ``(S, S)`` binary mask to ``(grid, grid)`` patch occupancy."""
    side = mask.shape[0] // grid
    if side * grid != mask.shape[0]:
        raise ValueError(f"mask of {mask.shape[0]} px does not tile into {grid} patches")
    coverage = mask.reshape(grid, side, grid, side).mean(axis=(1, 3))
    return coverage >= threshold


def fill_cavity(cavity: np.ndarray) -> np.ndarray:
    """Fallback cavity from a rasterised chord mask. **Prefer the polygon.**

    ``VolumeTracings`` is a *fan of chords*, not a closed outline,
    and the gaps between adjacent chords are open at the ends rather than
    enclosed — so ``binary_fill_holes`` finds no hole and returns the input
    unchanged. Measured: ``fill_cavity(c).sum() == c.sum()`` exactly, on every
    study checked.

    The consequences were that the "cavity" was the chord fan rather than the
    blood pool, and roughly 17 % of the "wall ring" — the dilation minus those
    chords — actually lay inside the cavity, because the inter-chord gaps were
    counted as myocardium.

    ``cavity_from_tracings`` reconstructs the real cavity instead and is used
    whenever ``--tracings`` is supplied. This function remains only so a run
    without the tracings CSV still produces something, and such a run is
    flagged in the provenance. See docs/interpretability.md.
    """
    return binary_fill_holes(cavity)


def cavity_polygon(frame_rows: pd.DataFrame) -> np.ndarray:
    """Closed cavity outline from one frame's Simpson's-discs rows.

    ``VolumeTracings`` stores, per traced frame, the long axis first and then
    the perpendicular discs apex-to-base. Each disc contributes one endpoint on
    each side of the cavity, so walking the ``(X1, Y1)`` endpoints down one wall
    and the ``(X2, Y2)`` endpoints back up the other closes the boundary that
    the discs were measuring across. The long axis supplies the apex vertex.

    Validated by rasterising the result and checking it contains the chord mask
    the same frame rasterises to: 96-97 % of chord pixels fall inside.
    """
    discs = frame_rows.iloc[1:]
    if len(discs) < 3:
        raise ValueError("need at least three discs to close a cavity outline")
    left = np.column_stack([discs["X1"].to_numpy(float), discs["Y1"].to_numpy(float)])
    right = np.column_stack([discs["X2"].to_numpy(float), discs["Y2"].to_numpy(float)])
    apex = frame_rows.iloc[0][["X1", "Y1"]].to_numpy(float)
    return np.vstack([apex[None, :], left, right[::-1]])


def cavity_from_tracings(frame_rows: pd.DataFrame, shape: Tuple[int, int]) -> np.ndarray:
    """Rasterise the cavity polygon onto a ``shape`` grid, pixel centres inside."""
    from matplotlib.path import Path as _Path

    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    points = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    inside = _Path(cavity_polygon(frame_rows)).contains_points(points)
    return inside.reshape(height, width)


def cavity_for(stem: str, original_frame: int, chord_mask: np.ndarray,
               tracings: Optional[Dict[str, Dict[int, pd.DataFrame]]]) -> np.ndarray:
    """The cavity region: polygon when the tracings are available, else chords.

    Falling back silently is the thing to avoid here, so the caller counts the
    fallbacks and the provenance records them; a run with no tracings at all
    also says so in its effective config.
    """
    if tracings is not None:
        rows = tracings.get(stem, {}).get(int(original_frame))
        if rows is not None and len(rows) >= 4:
            return cavity_from_tracings(rows, chord_mask.shape)
        _CAVITY_FALLBACKS.append(f"{stem}@{original_frame}")
    return fill_cavity(chord_mask)


_CAVITY_FALLBACKS: List[str] = []


def load_tracings(path: Path) -> Dict[str, Dict[int, pd.DataFrame]]:
    """``{stem: {original_frame_index: rows}}`` from VolumeTracings.csv.

    The frame key matches ``frame_ed_original`` / ``frame_es_original`` in the
    mask archives exactly, so no nearest-frame matching is needed.
    """
    frame = pd.read_csv(path)
    missing = {"FileName", "X1", "Y1", "X2", "Y2", "Frame"} - set(frame.columns)
    if missing:
        raise ValueError(f"VolumeTracings is missing columns: {sorted(missing)}")
    frame["stem"] = frame["FileName"].astype(str).str.replace(".avi", "", regex=False)
    return {stem: {int(f): rows for f, rows in per_stem.groupby("Frame")}
            for stem, per_stem in frame.groupby("stem")}


def wall_ring(cavity: np.ndarray, dilation_px: int) -> np.ndarray:
    """Myocardium approximated by dilating the cavity outward and subtracting it.

    At 8 px on a 112 px frame the ring is about one patch wide, which is the
    order of a normal wall thickness at EchoNet's spatial scale. It is a
    geometric proxy for the wall, not a segmentation of it.
    """
    cavity = fill_cavity(cavity)
    dilated = binary_dilation(cavity, structure=_DILATION_STRUCTURE, iterations=dilation_px)
    return dilated & ~cavity


def region_scores(attention: np.ndarray, patches: np.ndarray) -> Dict[str, float]:
    """Pointing game, mass fraction and the chance level for one region."""
    total = float(attention.sum()) + 1e-12
    peak_y, peak_x = np.unravel_index(int(np.argmax(attention)), attention.shape)
    return {
        "pointing": float(patches[peak_y, peak_x]),
        "mass_frac": float((attention * patches).sum() / total),
        "null_frac": float(patches.mean()),
    }


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

@torch.no_grad()
class EncoderOnly(torch.nn.Module):
    """Adapter so a bare encoder answers the same call as the MIL model.

    Only ``attn`` is produced. There are no selector weights, because there is
    no MIL head — which is the point: this mode asks what the *representation*
    attends to, before any volume supervision exists to organise it.
    """

    def __init__(self, encoder: torch.nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, clip, return_attn: bool = False):
        if not return_attn:
            raise ValueError("encoder-only mode is for attention read-out")
        _, attn = self.encoder(clip, return_attn=True)
        return {"attn": attn}


def build_encoder_only(ckpt: Path, config_path: Path, device: torch.device):
    """Load an ``echoverse-encoder-only/1`` checkpoint into a fresh encoder.

    Geometry comes from the same config the exporter used, so every arm is read
    out through an identical tokeniser and the maps are directly comparable.
    """
    import yaml
    from echoverse_mae.models.encoder import EchoVerseEncoder
    from echoverse_mae.utils.checkpointing import load_encoder_checkpoint

    mcfg = yaml.safe_load(config_path.read_text())["model"]
    encoder = EchoVerseEncoder(
        tubelet=tuple(mcfg.get("tubelet", (2, 8, 8))),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg.get("enc_dim", 768)),
        enc_depth=int(mcfg.get("enc_depth", 12)),
        enc_heads=int(mcfg.get("enc_heads", 12)),
        enc_mlp=int(mcfg.get("enc_mlp", 3072)),
    )
    meta = load_encoder_checkpoint(ckpt, encoder, strict=True)
    return EncoderOnly(encoder).to(device).eval(), meta


def equal_weight_heads(n_layers: int, n_heads: int) -> List[Dict[str, float]]:
    """Every head, equally weighted.

    Head *selection* scores a head by the total variation between its maps at
    the model's predicted ED and ES chunks, so it needs MIL selectors and
    cannot be run on a bare encoder. Rather than invent a substitute criterion,
    this mode drops selection entirely: with all 144 heads at equal weight
    there is nothing to select and nothing to confound a comparison across
    encoders.
    """
    weight = 1.0 / float(n_layers * n_heads)
    return [{"layer": layer, "head": head, "gate_weight_norm": weight}
            for layer in range(n_layers) for head in range(n_heads)]


def window_covering(n_frames: int, required: Sequence[int]) -> Optional[List[int]]:
    """First strided window whose sampled frames span every required frame.

    Used when the phase comes from the annotation rather than a selector: the
    window has to contain the traced ED and ES frames for the comparison to
    mean anything. Studies with no such window are skipped and counted, never
    snapped to the nearest boundary.
    """
    for _, _, indices in generate_strided_windows(n_frames, L=L):
        lo, hi = int(indices[0]), int(indices[-1])
        if all(lo <= int(f) <= hi for f in required):
            return list(indices)
    return None


def annotated_chunk(window: Sequence[int], frame: int, tubelet_t: int) -> int:
    """Chunk index of an original frame within a sampled window."""
    position = int(np.argmin([abs(int(w) - int(frame)) for w in window]))
    return position // tubelet_t


def study_maps(model, video: np.ndarray, heads, t_chunks: int, s_tokens: int,
               grid_hw: Tuple[int, int], med_idx: int, device: torch.device,
               window: Optional[List[int]] = None, query_tokens: str = "all",
               chunks: Optional[Tuple[int, int]] = None):
    """Gate-weighted maps for one window, plus the selector's ED/ES chunks.

    ``window`` fixes the frame indices; when it is None the study's
    lowest-entropy window is found first, matching the inference protocol.
    """
    if window is None:
        windows = generate_strided_windows(video.shape[0], L=L)
        if not windows:
            raise ValueError(f"clip of {video.shape[0]} frames admits no {L}-frame window")
        best_score, window = -np.inf, windows[0][2]
        for _, _, indices in windows:
            clip = torch.from_numpy(video[indices]).permute(3, 0, 1, 2).float().unsqueeze(0)
            out = model(clip.to(device))
            score = compute_entropy_score(
                out["w_ed"][0].float().cpu().numpy(),
                out["w_es"][0].float().cpu().numpy(),
                med_idx=med_idx,
            )
            if score > best_score:
                best_score, window = score, indices

    clip = torch.from_numpy(video[window]).permute(3, 0, 1, 2).float().unsqueeze(0)
    out = model(clip.to(device), return_attn=True)
    maps = gated_attention_maps(out["attn"], heads, t_chunks, s_tokens, grid_hw, query_tokens)
    if chunks is not None:
        # Phase supplied by the annotation. Nothing in the forward pass chooses
        # it, which is what makes this a measure of the representation rather
        # than of the selector.
        ed_chunk, es_chunk = int(chunks[0]), int(chunks[1])
    else:
        ed_chunk = int(out["w_ed"][0, med_idx].argmax().item())
        es_chunk = int(out["w_es"][0, med_idx].argmax().item())
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return maps, ed_chunk, es_chunk, list(window)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator,
                      ci: float = 0.95) -> Tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    tail = (1.0 - ci) / 2.0
    lo, hi = np.percentile(draws, [tail * 100, (1 - tail) * 100])
    return float(values.mean()), float(lo), float(hi)


def _load_video(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as z:
        video = z["video"] if "video" in z else z["frames"]
        video = np.asarray(video)
    if video.ndim == 3:
        video = video[..., None]
    return preprocess_video_spatial(video, target_size=112)


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", type=Path,
                    help="Fine-tuned MIL checkpoint. Required unless --encoder_only.")
    ap.add_argument("--heads", required=True, type=Path,
                    help="gsa_heads.json from scripts/audit_attention_heads.py")
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", default="TEST")
    ap.add_argument("--fold", type=int, default=None,
                    help="Derive the split from the fold column; use with --split VAL to "
                         "score a fold's held-out rows.")
    ap.add_argument("--encoder_only", type=Path, default=None,
                    help="An echoverse-encoder-only/1 checkpoint. Reads attention "
                         "straight off the encoder, with no MIL head. Implies "
                         "all-head equal weighting and annotation-supplied phase, "
                         "so --ckpt is not used.")
    ap.add_argument("--geometry_config", type=Path,
                    default=Path("configs/finetune_curve_mil_phase1.yaml"),
                    help="Model geometry for --encoder_only; must match the export.")
    ap.add_argument("--tracings", type=Path, default=None,
                    help="EchoNet VolumeTracings.csv. Strongly recommended with "
                         "--mask_dir: the cavity is then reconstructed as the "
                         "Simpson's-discs polygon rather than the rasterised "
                         "chord fan. Without it the regions are approximations; "
                         "see docs/interpretability.md.")
    ap.add_argument("--mask_dir", type=Path, default=None,
                    help="Per-study tracing masks, built by scripts/build_tracing_masks.py. "
                         "Omit on a cohort with no tracings: "
                         "maps are still exported, anatomical scores are skipped.")
    ap.add_argument("--temporal_csv", type=Path, default=None,
                    help="Output of eval_temporal_localisation.py. Reuses the window it "
                         "selected and restricts to temporally correct studies.")
    ap.add_argument("--max_tubelet_error", type=int, default=1,
                    help="With --temporal_csv, keep studies whose ED and ES chunks are "
                         "within this many tubelets of the annotation.")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--wall_dilation", type=int, default=8)
    ap.add_argument("--patch_threshold", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--save_maps", type=int, default=60,
                    help="Per-study 14x14 maps written to maps.npz, for the overlays. "
                         "0 writes none; -1 writes every study.")
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if (args.ckpt is None) == (args.encoder_only is None):
        ap.error("give exactly one of --ckpt or --encoder_only")
    if args.encoder_only is not None and args.mask_dir is None:
        ap.error("--encoder_only scores against annotated phase; --mask_dir is required")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    med = args.median_q_idx

    head_cfg = json.loads(args.heads.read_text())
    heads = head_cfg["heads"]
    grid = head_cfg["token_grid"]
    if args.encoder_only is not None:
        # Selection needs MIL selectors, so there is none here; every head
        # contributes equally. The head file is still read, for its geometry.
        n_layers = int(head_cfg.get("selection", {}).get("n_layers", 12))
        n_heads_per = int(head_cfg.get("selection", {}).get("n_heads", 12))
        heads = equal_weight_heads(n_layers, n_heads_per)
    t_chunks, s_tokens = int(grid["t_chunks"]), int(grid["s_tokens"])
    grid_hw = tuple(int(x) for x in grid["grid_hw"])
    print(f"Heads: {[(h['layer'], h['head']) for h in heads]}")
    print(f"Token grid: {t_chunks} chunks x {s_tokens} spatial {grid_hw}")

    # With --fold the split is derived from the fold column: VAL is the fold's
    # held-out rows. Selecting every row instead would read studies the model
    # trained on, so the split is always passed explicitly.
    manifest = load_manifest(args.manifest, split=args.split.upper(), fold=args.fold)
    stems = list(manifest.stems)
    train_stems = set(manifest.stems_for_split("TRAIN"))
    leaked = set(stems) & train_stems
    if leaked:
        raise SystemExit(f"{len(leaked)} selected stems are in TRAIN; refusing to write.")

    # Reuse the window the temporal run selected, so the map and the reported
    # localisation describe the same forward pass.
    fixed_windows: Dict[str, List[int]] = {}
    fixed_chunks: Dict[str, Tuple[int, int]] = {}
    if args.temporal_csv is not None:
        temporal = pd.read_csv(args.temporal_csv)
        temporal["stem"] = temporal["stem"].astype(str)
        if args.max_tubelet_error is not None and args.max_tubelet_error >= 0:
            before = len(temporal)
            temporal = temporal[
                (temporal["ent_win_ed_tub_diff"] <= args.max_tubelet_error)
                & (temporal["ent_win_es_tub_diff"] <= args.max_tubelet_error)
            ]
            print(f"Temporally correct within {args.max_tubelet_error} tubelet(s): "
                  f"{len(temporal)}/{before}")
        for record in temporal.itertuples(index=False):
            start, stride = int(record.ent_win_start), int(record.ent_win_stride)
            fixed_windows[str(record.stem)] = [start + i * stride for i in range(L)]
            fixed_chunks[str(record.stem)] = (int(record.ent_win_ed_tubelet),
                                              int(record.ent_win_es_tubelet))
        stems = [s for s in stems if s in fixed_windows]

    if args.mask_dir is not None:
        available = {p.stem for p in args.mask_dir.glob("*.npz")}
        before = len(stems)
        stems = [s for s in stems if s in available]
        print(f"With tracing masks: {len(stems)}/{before}")

    tracings = None
    if args.tracings is not None:
        tracings = load_tracings(args.tracings)
        print(f"Tracings loaded: {len(tracings)} studies; cavity = "
              f"Simpson's-discs polygon")
    elif args.mask_dir is not None:
        print("WARNING: no --tracings; cavity falls back to the rasterised chord "
              "fan and the ring will include the inter-chord gaps. "
              "See docs/interpretability.md.")

    if args.max_studies:
        stems = stems[:args.max_studies]
    if not stems:
        raise SystemExit("No study qualifies after filtering.")
    print(f"Studies: {len(stems)}")

    encoder_meta: Dict[str, Any] = {}
    if args.encoder_only is not None:
        model, encoder_meta = build_encoder_only(
            args.encoder_only, args.geometry_config, device)
        query_tokens = str(head_cfg.get("selection", {}).get("query_tokens", "all"))
        print(f"Encoder-only: {len(heads)} heads at equal weight; "
              f"phase from annotation; arm={encoder_meta.get('arm', '?')}")
    else:
        model = load_curve_mil_model(args.ckpt, device)
        model.eval()
        query_tokens = validate_head_config(model, head_cfg)

    save_budget = len(stems) if args.save_maps < 0 else int(args.save_maps)
    rows: List[Dict[str, Any]] = []
    chunk_rows: List[Dict[str, Any]] = []
    exported: Dict[str, np.ndarray] = {}
    accumulated = np.zeros((t_chunks, *grid_hw), dtype=np.float64)
    n_ok = 0
    failures: List[Tuple[str, str]] = []

    tubelet_t = int(L // t_chunks)
    no_window = 0

    for n, stem in enumerate(stems, start=1):
        try:
            video = _load_video(args.npz_dir / f"{stem}.npz")
            window, ann_chunks = fixed_windows.get(stem), None
            if args.encoder_only is not None:
                # The window must contain both traced frames, and the phase
                # comes from them rather than from a selector the encoder
                # does not have.
                with np.load(args.mask_dir / f"{stem}.npz") as z:
                    want = (int(z["frame_ed_original"]), int(z["frame_es_original"]))
                window = window_covering(video.shape[0], want)
                if window is None:
                    no_window += 1
                    failures.append((stem, "no 32-frame window spans both traced frames"))
                    continue
                ann_chunks = (annotated_chunk(window, want[0], tubelet_t),
                              annotated_chunk(window, want[1], tubelet_t))
            maps, ed_chunk, es_chunk, window = study_maps(
                model, video, heads, t_chunks, s_tokens, grid_hw, med, device,
                window=window, query_tokens=query_tokens, chunks=ann_chunks,
            )
        except Exception as exc:
            failures.append((stem, str(exc)))
            continue

        if stem in fixed_chunks:
            ed_chunk, es_chunk = fixed_chunks[stem]

        accumulated += maps
        n_ok += 1

        for chunk in range(t_chunks):
            chunk_rows.append({
                "stem": stem,
                "chunk": chunk,
                "entropy_norm": normalised_spatial_entropy(maps[chunk]),
                "centre_bias": centre_bias(maps[chunk]),
                "apex_band": apex_band(maps[chunk]),
                "is_ed_chunk": chunk == ed_chunk,
                "is_es_chunk": chunk == es_chunk,
            })

        row: Dict[str, Any] = {"stem": stem, "ed_chunk": ed_chunk, "es_chunk": es_chunk,
                               "window_start": window[0],
                               "window_stride": (window[1] - window[0]) if len(window) > 1 else 1}

        if args.mask_dir is not None:
            with np.load(args.mask_dir / f"{stem}.npz") as z:
                masks = np.asarray(z["masks"]).astype(bool)
                frame_ed, frame_es = int(z["frame_ed"]), int(z["frame_es"])
                original = {"ed": int(z["frame_ed_original"]),
                            "es": int(z["frame_es_original"])}
            regions = {}
            for event, frame in (("ed", frame_ed), ("es", frame_es)):
                cavity = cavity_for(stem, original[event], masks[frame], tracings)
                regions[f"{event}_cav"] = mask_to_patches(
                    cavity, grid_hw[0], args.patch_threshold)
                regions[f"{event}_ring"] = mask_to_patches(
                    wall_ring(cavity, args.wall_dilation), grid_hw[0], args.patch_threshold)
            for event, chunk in (("ed", ed_chunk), ("es", es_chunk)):
                for region in ("cav", "ring"):
                    scores = region_scores(maps[chunk], regions[f"{event}_{region}"])
                    for key, value in scores.items():
                        row[f"{event}_{region}_{key}"] = value
            row["mask_frame_ed"] = frame_ed
            row["mask_frame_es"] = frame_es

        rows.append(row)

        if save_budget > 0:
            exported[f"{stem}/maps"] = maps.astype(np.float32)
            exported[f"{stem}/chunks"] = np.array([ed_chunk, es_chunk], dtype=np.int16)
            exported[f"{stem}/window"] = np.asarray(window, dtype=np.int32)
            if args.mask_dir is not None:
                with np.load(args.mask_dir / f"{stem}.npz") as z:
                    masks = np.asarray(z["masks"]).astype(bool)
                    frame_ed, frame_es = int(z["frame_ed"]), int(z["frame_es"])
                    orig_ed = int(z["frame_ed_original"])
                    orig_es = int(z["frame_es_original"])
                # Export the region that was actually scored, so an overlay
                # drawn from this archive cannot disagree with the numbers.
                exported[f"{stem}/cavity_ed"] = cavity_for(
                    stem, orig_ed, masks[frame_ed], tracings)
                exported[f"{stem}/cavity_es"] = cavity_for(
                    stem, orig_es, masks[frame_es], tracings)
            # Two frames of the clip, for the overlay background.
            exported[f"{stem}/frame_ed"] = video[window[2 * ed_chunk]][..., 0].astype(np.float32)
            exported[f"{stem}/frame_es"] = video[window[2 * es_chunk]][..., 0].astype(np.float32)
            save_budget -= 1

        if n % 50 == 0 or n == len(stems):
            print(f"  {n}/{len(stems)} processed")

    for stem, message in failures[:20]:
        print(f"[fail] {stem}: {message}")
    if n_ok == 0:
        raise SystemExit("No study was processed successfully.")

    studies = pd.DataFrame(rows)
    studies.to_csv(args.out_dir / "gsa_spatial_studies.csv", index=False)

    profiles = pd.DataFrame(chunk_rows)
    profiles.to_csv(args.out_dir / "chunk_profiles.csv", index=False)
    aggregate = (profiles.groupby("chunk")[["entropy_norm", "centre_bias", "apex_band"]]
                 .agg(["mean", "std", "count"]))
    aggregate.columns = ["_".join(c) for c in aggregate.columns]
    aggregate.reset_index().to_csv(args.out_dir / "chunk_aggregate.csv", index=False)

    mean_per_chunk = (accumulated / n_ok).astype(np.float32)
    np.savez_compressed(args.out_dir / "mean_maps.npz",
                        mean_map_per_chunk=mean_per_chunk)
    if exported:
        np.savez_compressed(args.out_dir / "maps.npz", **exported)

    metrics: Dict[str, Any] = {
        "n_studies": int(n_ok),
        "n_failed": int(len(failures)),
        "heads": [{"layer": int(h["layer"]), "head": int(h["head"])} for h in heads],
        "patch_grid": list(grid_hw),
        "patch_threshold": float(args.patch_threshold),
        "wall_dilation_px": int(args.wall_dilation),
        "cavity_source": ("simpsons_discs_polygon" if args.tracings
                          else "rasterised_chord_fan"),
        "read_out": ("encoder_only_all_heads" if args.encoder_only
                     else "selected_heads_mil"),
        "phase_source": ("annotation" if args.encoder_only else "mil_selector"),
        "encoder_meta": encoder_meta,
        "n_no_covering_window": int(no_window),
        "cavity_polygon_fallbacks": list(_CAVITY_FALLBACKS),
    }

    if args.mask_dir is not None:
        bootstrap_rows = []
        print(f"\n{'metric':<34}{'mean':>9}{'95% CI':>20}{'null':>9}{'gain':>9}")
        print("-" * 81)
        for event in ("ed", "es"):
            for region, label in (("ring", "wall ring"), ("cav", "cavity")):
                for score in ("pointing", "mass_frac"):
                    column = f"{event}_{region}_{score}"
                    mean, lo, hi = bootstrap_mean_ci(
                        studies[column].to_numpy(), args.bootstrap, rng)
                    null = float(studies[f"{event}_{region}_null_frac"].mean())
                    name = f"{event.upper()} {label} — {score}"
                    bootstrap_rows.append({
                        "event": event.upper(), "region": label, "score": score,
                        "mean": mean, "ci_lo": lo, "ci_hi": hi, "null": null,
                        "gain_pp": 100.0 * (mean - null), "n": int(len(studies)),
                    })
                    print(f"{name:<34}{mean*100:>8.1f}%"
                          f"  [{lo*100:>5.1f}, {hi*100:>5.1f}]"
                          f"{null*100:>8.1f}%{100*(mean-null):>8.1f}")
        bootstrap = pd.DataFrame(bootstrap_rows)
        bootstrap.to_csv(args.out_dir / "gsa_spatial_bootstrap_ci.csv", index=False)
        metrics["anatomical"] = bootstrap.to_dict(orient="records")
        metrics["bootstrap_resamples"] = int(args.bootstrap)

    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    provenance = (
        RunProvenance(stage="eval_gsa_spatial", seed=args.seed,
                      effective_config={
                          "split": args.split.upper(),
                          "fold": args.fold,
                          "median_q_idx": med,
                          "patch_threshold": args.patch_threshold,
                          "wall_dilation_px": args.wall_dilation,
                          "bootstrap": args.bootstrap,
                          "mask_dir": str(args.mask_dir) if args.mask_dir else None,
                          "tracings": str(args.tracings) if args.tracings else None,
                          "temporal_csv": str(args.temporal_csv) if args.temporal_csv else None,
                          "max_tubelet_error": args.max_tubelet_error,
                          "heads_file": args.heads.name,
                      })
        .with_dataset(manifest.provenance())
        .with_checkpoint(args.ckpt if args.ckpt is not None else args.encoder_only,
                         role="model" if args.ckpt is not None else "encoder")
        .add(n_studies=int(n_ok),
             n_failed=int(len(failures)),
             failures=[{"stem": s, "reason": r} for s, r in failures[:50]],
             head_selection=head_cfg.get("provenance", head_cfg.get("metadata")),
             split_isolation={
                 "split_isolation_checked": True,
                 "n_train_rows_in_manifest": len(train_stems),
                 "n_evaluated_rows_also_in_train": 0,
             })
    )
    provenance.write(args.out_dir)
    print(f"\nWrote {args.out_dir}")


if __name__ == "__main__":
    main()
