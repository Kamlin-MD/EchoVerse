"""Measure where in the clip the MIL selector places end-diastole and end-systole.

The model is supervised on two volumes per study and never on a frame index, so
the temporal position of its soft extrema is an unsupervised by-product. This
script measures it against the ``VolumeTracings`` ED/ES frame annotations, under
two window protocols:

    gt_win   a deterministic window centred on the ED/ES midpoint, so both
             annotated frames fall inside the 32-frame span. This measures
             whether the selector finds the events *when they are present*.
    ent_win  the reported inference protocol: overlapping windows ranked by
             selector entropy, best one kept. This measures what the deployed
             pipeline localises, with no access to the annotations.

The two should be read together. ``gt_win`` is an upper bound on localisation
given a favourable window; ``ent_win`` is the operational result, and is scored
against annotations that may lie outside the window it chose, which counts as
localisation error.

Distances are reported in original-video frames. The selector indexes *tubelets*
of two sampled frames, so a tubelet is mapped to the midpoint of the original
frames it covers, and an annotated frame is mapped to its nearest tubelet
midpoint; ``*_tub_diff`` is the residual in tubelet units and is the resolution
floor of the measurement, not an error.

Outputs
-------
    temporal_localisation.csv   one row per study, scalar columns
    temporal_curves.npz         per study: the latent volume-time curve in mL
                                and the two selector weight vectors, for both
                                protocols, with the frame indices each window
                                sampled. This is the input to the temporal
                                figures and the only output that stores the
                                curves.
    window_shift.csv            localisation under a window displaced by
                                +/- 4, 8 and 16 frames, on a subsample
    metrics.json                cohort summary, including window containment
                                (see ``window_containment``)
    run_provenance.json         manifest hash, split isolation, checkpoint hash

Interpretation limits
---------------------
  - The annotations are two traced frames per study, chosen by a human as
    representative. They are not a dense phase label, and a neighbouring frame
    is often indistinguishable; treat a distance of a few frames as agreement.
  - This is a post-hoc measurement of a trained model. It changes no prediction
    and selects nothing.

Example
-------
    python scripts/eval_temporal_localisation.py \
      --ckpt     outputs/.../phase2/checkpoints/<run>/best_finetune.pt \
      --norms    outputs/.../phase2/checkpoints/<run>/norms.pt \
      --npz_dir  data/echonet_dynamic_npz \
      --manifest manifests/echonet_labelled.csv \
      --ed_es_csv data/echonet_dynamic/echonet_ed_es_with_filelist.csv \
      --split    TEST \
      --out_dir  outputs/paper/temporal_localisation

Window containment can be recomputed from an existing per-study table, without
a model or GPU:

    python scripts/eval_temporal_localisation.py \
      --summarise_csv outputs/paper/temporal_localisation/temporal_localisation.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.eval_dataset import preprocess_video_spatial  # noqa: E402
from echoverse_mae.data.finetune_dataset import (  # noqa: E402
    align_start,
    compute_span,
    get_stride,
)
from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.inference.windows import (  # noqa: E402
    compute_entropy_score,
    frame_to_tubelet,
    generate_strided_windows,
    tubelet_midpoints,
    tubelet_to_frame,
)
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.utils.normalization import ZScoreNorm  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

L = 32
TUBELET_T = 2
N_TUBELETS = L // TUBELET_T


# --------------------------------------------------------------------------
# Window construction
# --------------------------------------------------------------------------

def build_gt_centred_window(
    T: int,
    ed_frame: int,
    es_frame: int,
    length: int = L,
) -> Tuple[List[int], int, int]:
    """A window centred on the ED/ES midpoint, sampled as in training.

    The stride is the study's own length-dependent stride, so the window matches
    the windows the model saw in training; only its placement differs.
    If the annotated events do not both fall inside the span at that stride the
    call retries at stride 1, which always covers the shortest possible span.

    Returns ``(frame_indices, stride, start_frame)``.
    """
    stride = get_stride(T)
    span = compute_span(stride, length)
    if span > T:
        stride = 1
        span = compute_span(stride, length)

    ed_frame, es_frame = int(ed_frame), int(es_frame)
    midpoint = (ed_frame + es_frame) // 2

    ideal_start = midpoint - (length // 2) * stride
    max_start = max(0, T - span)
    start = align_start(max(0, min(ideal_start, max_start)), stride)
    if start + span > T:
        start = align_start(max(0, T - span), stride)

    indices = [start + i * stride for i in range(length)]

    if stride > 1:
        covered = indices[0] <= ed_frame <= indices[-1] and indices[0] <= es_frame <= indices[-1]
        if not covered:
            # Retry at stride 1 by shortening the span rather than dropping the
            # study; recursion terminates because the branch cannot be re-entered.
            stride, span = 1, compute_span(1, length)
            max_start = max(0, T - span)
            start = max(0, min(midpoint - (length // 2), max_start))
            indices = [start + i for i in range(length)]

    indices = [min(max(i, 0), T - 1) for i in indices]
    return indices, stride, indices[0]


def shift_window(indices: List[int], delta: int, T: int) -> Optional[List[int]]:
    """Translate a window by ``delta`` original frames, or None if it leaves the clip."""
    shifted = [i + delta for i in indices]
    if shifted[0] < 0 or shifted[-1] >= T:
        return None
    return shifted


# The tubelet/frame mapping lives in echoverse_mae.inference.windows so that
# this script and scripts/eval_cycle_pairs.py use the same mapping from chunk
# to original frame.


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

@torch.inference_mode()
def _forward(model, video: np.ndarray, index_batches: List[List[int]],
             device: torch.device, batch_size: int) -> List[Dict[str, np.ndarray]]:
    """Run one or more windows of the same clip, returning per-window arrays."""
    results: List[Dict[str, np.ndarray]] = []
    use_amp = device.type == "cuda"

    for start in range(0, len(index_batches), batch_size):
        chunk = index_batches[start:start + batch_size]
        clips = [
            torch.from_numpy(video[idx]).permute(3, 0, 1, 2).contiguous().float()
            for idx in chunk
        ]
        batch = torch.stack(clips, dim=0).to(device)
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out = model(batch)
        else:
            out = model(batch)
        for j in range(len(chunk)):
            results.append({
                "edv_q": out["edv_q"][j].float().cpu().numpy(),
                "esv_q": out["esv_q"][j].float().cpu().numpy(),
                "v_q": out["v_q"][j].float().cpu().numpy(),
                "w_ed": out["w_ed"][j].float().cpu().numpy(),
                "w_es": out["w_es"][j].float().cpu().numpy(),
            })
    return results


def _localise(out: Dict[str, np.ndarray], indices: List[int], med_idx: int,
              ed_frame_gt: int, es_frame_gt: int) -> Dict[str, Any]:
    """Selector argmaxes for one window, mapped into original-frame space."""
    t_ed = int(np.argmax(out["w_ed"][med_idx]))
    t_es = int(np.argmax(out["w_es"][med_idx]))
    ed_pred = tubelet_to_frame(t_ed, indices)
    es_pred = tubelet_to_frame(t_es, indices)
    ed_gt_tub, _ = frame_to_tubelet(ed_frame_gt, indices)
    es_gt_tub, _ = frame_to_tubelet(es_frame_gt, indices)
    score, h_ed, h_es = compute_entropy_score(
        out["w_ed"], out["w_es"], med_idx=med_idx, return_components=True
    )
    return {
        "ed_pred_frame": ed_pred,
        "es_pred_frame": es_pred,
        "ed_dist": abs(ed_pred - ed_frame_gt),
        "es_dist": abs(es_pred - es_frame_gt),
        "ed_tubelet": t_ed,
        "es_tubelet": t_es,
        "ed_gt_tubelet": ed_gt_tub,
        "es_gt_tubelet": es_gt_tub,
        "ed_tub_diff": abs(t_ed - ed_gt_tub),
        "es_tub_diff": abs(t_es - es_gt_tub),
        "ed_before_es": bool(t_ed < t_es),
        "entropy": score,
        "h_ed": h_ed,
        "h_es": h_es,
    }


def _load_video(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as z:
        video = z["video"] if "video" in z else z["frames"]
        video = np.asarray(video)
    if video.ndim == 3:
        video = video[..., None]
    return preprocess_video_spatial(video, target_size=112)


# --------------------------------------------------------------------------

def window_containment(results: pd.DataFrame, prefix: str = "ent_win",
                       window_frames: int = L) -> Dict[str, float]:
    """Fraction of studies whose annotated frames lie inside the chosen window.

    A window samples frames ``start + i * stride`` for ``i < window_frames``. An
    annotated frame is inside it when ``start <= frame <= start + (window_frames
    - 1) * stride``, both ends inclusive. Exact matches count only annotations
    that are inside the window and whose nearest tubelet is the one the selector
    chose (``*_tub_diff == 0``); an annotation outside the window counts as a
    failed match.
    """
    start = results[f"{prefix}_start"].to_numpy(dtype=np.int64)
    last = start + (window_frames - 1) * results[f"{prefix}_stride"].to_numpy(dtype=np.int64)
    out: Dict[str, float] = {"n_studies": int(len(results))}
    inside = {}
    for event in ("ed", "es"):
        frame = results[f"{event}_frame_gt"].to_numpy(dtype=np.int64)
        inside[event] = (frame >= start) & (frame <= last)
        exact = inside[event] & (results[f"{prefix}_{event}_tub_diff"].to_numpy() == 0)
        out[f"{prefix}_{event}_in_window_frac"] = float(inside[event].mean())
        out[f"{prefix}_{event}_exact_in_window_frac"] = float(exact.mean())
    out[f"{prefix}_both_in_window_frac"] = float((inside["ed"] & inside["es"]).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--norms", type=Path)
    ap.add_argument("--npz_dir", type=Path)
    ap.add_argument("--manifest", type=Path,
                    help="Manifest defining the split; its TRAIN rows are excluded.")
    ap.add_argument("--ed_es_csv", type=Path,
                    help="Per-study EDFrame/ESFrame annotations with NumFrames.")
    ap.add_argument("--split", default="TEST")
    ap.add_argument("--out_dir", type=Path)
    ap.add_argument("--position_stride", type=int, default=16,
                    help="Window start spacing for the entropy protocol.")
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--shift_deltas", default="-16,-8,-4,4,8,16",
                    help="Window displacements in frames for the sensitivity check.")
    ap.add_argument("--shift_max_studies", type=int, default=200,
                    help="Subsample size for the shift sensitivity check; 0 skips it.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--summarise_csv", type=Path, default=None,
                    help="Print window containment for an existing "
                         "temporal_localisation.csv and exit; no model is loaded.")
    args = ap.parse_args()

    if args.summarise_csv is not None:
        print(json.dumps(window_containment(pd.read_csv(args.summarise_csv)), indent=2))
        return
    missing = [flag for flag in ("ckpt", "norms", "npz_dir", "manifest", "ed_es_csv", "out_dir")
               if getattr(args, flag) is None]
    if missing:
        ap.error("the following arguments are required: "
                 + ", ".join(f"--{flag}" for flag in missing))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    device = torch.device(args.device)
    med = args.median_q_idx

    # ---- split discipline -------------------------------------------------
    manifest = load_manifest(args.manifest, split=args.split.upper())
    selected = set(manifest.stems)
    train_stems = set(manifest.stems_for_split("TRAIN"))
    leaked = selected & train_stems
    if leaked:
        raise SystemExit(
            f"{len(leaked)} evaluated stems are in TRAIN; refusing to write. "
            f"First few: {sorted(leaked)[:5]}"
        )

    annotations = pd.read_csv(args.ed_es_csv)
    annotations["stem"] = annotations["stem"].astype(str)
    annotations = annotations[annotations["stem"].isin(selected)].reset_index(drop=True)
    for column in ("NumFrames", "EDFrame", "ESFrame"):
        if column not in annotations.columns:
            raise SystemExit(f"{args.ed_es_csv.name} has no '{column}' column")
    if args.max_studies:
        annotations = annotations.head(args.max_studies)

    print(f"Split {args.split.upper()}: {len(selected)} stems in manifest, "
          f"{len(annotations)} with ED/ES annotations")
    if annotations.empty:
        raise SystemExit("No annotated study in this split.")

    # ---- model ------------------------------------------------------------
    model = load_curve_mil_model(args.ckpt, device)
    model.eval()
    norms = torch.load(args.norms, map_location="cpu")
    if "vol_norm" not in norms:
        raise SystemExit(f"{args.norms.name} has no 'vol_norm'; this script needs the MIL norms.")
    vol_norm = ZScoreNorm(**norms["vol_norm"])

    deltas = [int(d) for d in str(args.shift_deltas).split(",") if str(d).strip()]

    rows: List[Dict[str, Any]] = []
    curves: Dict[str, np.ndarray] = {}
    shift_rows: List[Dict[str, Any]] = []
    shift_budget = int(args.shift_max_studies)
    skipped: List[Tuple[str, str]] = []

    for n, record in enumerate(annotations.itertuples(index=False), start=1):
        stem = str(record.stem)
        npz_path = args.npz_dir / f"{stem}.npz"
        if not npz_path.exists():
            skipped.append((stem, "no npz"))
            continue
        try:
            video = _load_video(npz_path)
        except Exception as exc:  # a corrupt clip should not end the run
            skipped.append((stem, f"load failed: {exc}"))
            continue

        T = int(min(int(record.NumFrames), video.shape[0]))
        ed_gt, es_gt = int(record.EDFrame), int(record.ESFrame)
        if not (0 <= ed_gt < T and 0 <= es_gt < T):
            skipped.append((stem, "annotated frame outside clip"))
            continue

        # --- GT-centred protocol ------------------------------------------
        gt_indices, gt_stride, gt_start = build_gt_centred_window(T, ed_gt, es_gt)
        gt_out = _forward(model, video, [gt_indices], device, args.batch_size)[0]
        gt_loc = _localise(gt_out, gt_indices, med, ed_gt, es_gt)

        # --- entropy protocol ---------------------------------------------
        windows = generate_strided_windows(T, L=L, position_stride=args.position_stride)
        if not windows:
            skipped.append((stem, "no 32-frame window fits"))
            continue
        ent_outs = _forward(model, video, [w[2] for w in windows], device, args.batch_size)
        scores = [
            compute_entropy_score(o["w_ed"], o["w_es"], med_idx=med) for o in ent_outs
        ]
        best = int(np.argmax(scores))
        ent_start, ent_stride, ent_indices = windows[best]
        ent_out = ent_outs[best]
        ent_loc = _localise(ent_out, ent_indices, med, ed_gt, es_gt)

        row: Dict[str, Any] = {
            "stem": stem,
            "T": T,
            "ed_frame_gt": ed_gt,
            "es_frame_gt": es_gt,
            "ed_before_es_gt": bool(ed_gt < es_gt),
            "n_windows": len(windows),
        }
        for label in ("EF", "EDV", "ESV"):
            if hasattr(record, label):
                row[f"{label.lower()}_true"] = float(getattr(record, label))

        for prefix, loc, start, stride, out in (
            ("gt_win", gt_loc, gt_start, gt_stride, gt_out),
            ("ent_win", ent_loc, ent_start, ent_stride, ent_out),
        ):
            for key, value in loc.items():
                row[f"{prefix}_{key}"] = value
            row[f"{prefix}_start"] = int(start)
            row[f"{prefix}_stride"] = int(stride)
            edv_ml = float(vol_norm.decode(out["edv_q"][med]))
            esv_ml = float(vol_norm.decode(out["esv_q"][med]))
            row[f"{prefix}_edv_ml"] = edv_ml
            row[f"{prefix}_esv_ml"] = esv_ml
            row[f"{prefix}_ef_pred"] = (
                100.0 * (edv_ml - esv_ml) / edv_ml if edv_ml > 0 else np.nan
            )

        rows.append(row)

        # Curves are the figure input: the decoded latent volume-time vector
        # and the two selector weight vectors, per protocol.
        curves[f"{stem}/gt_win/v_ml"] = vol_norm.decode(gt_out["v_q"]).astype(np.float32)
        curves[f"{stem}/gt_win/w_ed"] = gt_out["w_ed"].astype(np.float32)
        curves[f"{stem}/gt_win/w_es"] = gt_out["w_es"].astype(np.float32)
        curves[f"{stem}/gt_win/indices"] = np.asarray(gt_indices, dtype=np.int32)
        curves[f"{stem}/ent_win/v_ml"] = vol_norm.decode(ent_out["v_q"]).astype(np.float32)
        curves[f"{stem}/ent_win/w_ed"] = ent_out["w_ed"].astype(np.float32)
        curves[f"{stem}/ent_win/w_es"] = ent_out["w_es"].astype(np.float32)
        curves[f"{stem}/ent_win/indices"] = np.asarray(ent_indices, dtype=np.int32)

        # --- window-shift sensitivity, on the first N studies -------------
        if shift_budget > 0:
            candidates = [(d, shift_window(gt_indices, d, T)) for d in deltas]
            usable = [(d, idx) for d, idx in candidates if idx is not None]
            if usable:
                outs = _forward(model, video, [idx for _, idx in usable],
                                device, args.batch_size)
                for (delta, idx), out in zip(usable, outs):
                    loc = _localise(out, idx, med, ed_gt, es_gt)
                    shift_rows.append({
                        "stem": stem, "delta_frames": delta,
                        "ed_dist": loc["ed_dist"], "es_dist": loc["es_dist"],
                        "ed_tub_diff": loc["ed_tub_diff"],
                        "es_tub_diff": loc["es_tub_diff"],
                        "entropy": loc["entropy"],
                        "edv_ml": float(vol_norm.decode(out["edv_q"][med])),
                        "esv_ml": float(vol_norm.decode(out["esv_q"][med])),
                    })
            shift_rows.append({
                "stem": stem, "delta_frames": 0,
                "ed_dist": gt_loc["ed_dist"], "es_dist": gt_loc["es_dist"],
                "ed_tub_diff": gt_loc["ed_tub_diff"], "es_tub_diff": gt_loc["es_tub_diff"],
                "entropy": gt_loc["entropy"],
                "edv_ml": row["gt_win_edv_ml"], "esv_ml": row["gt_win_esv_ml"],
            })
            shift_budget -= 1

        if n % 100 == 0 or n == len(annotations):
            print(f"  {n}/{len(annotations)} studies")

    if not rows:
        raise SystemExit("No study was processed successfully.")

    results = pd.DataFrame(rows)
    results.to_csv(args.out_dir / "temporal_localisation.csv", index=False)
    np.savez_compressed(args.out_dir / "temporal_curves.npz", **curves)
    if shift_rows:
        pd.DataFrame(shift_rows).to_csv(args.out_dir / "window_shift.csv", index=False)

    # ---- summary ----------------------------------------------------------
    def _stats(prefix: str) -> Dict[str, float]:
        summary: Dict[str, float] = {}
        for event in ("ed", "es"):
            distance = results[f"{prefix}_{event}_dist"].to_numpy(dtype=float)
            tub = results[f"{prefix}_{event}_tub_diff"].to_numpy(dtype=float)
            summary[f"{prefix}_{event}_dist_mean"] = float(distance.mean())
            summary[f"{prefix}_{event}_dist_median"] = float(np.median(distance))
            summary[f"{prefix}_{event}_tub_diff_mean"] = float(tub.mean())
            summary[f"{prefix}_{event}_exact_tubelet_frac"] = float((tub == 0).mean())
            summary[f"{prefix}_{event}_within_1_tubelet_frac"] = float((tub <= 1).mean())
        summary[f"{prefix}_ed_before_es_frac"] = float(results[f"{prefix}_ed_before_es"].mean())
        if f"{prefix}_ef_pred" in results and "ef_true" in results:
            error = (results[f"{prefix}_ef_pred"] - results["ef_true"]).abs()
            summary[f"{prefix}_ef_mae"] = float(error.mean())
        return summary

    metrics: Dict[str, Any] = {
        "n_studies": int(len(results)),
        "n_skipped": int(len(skipped)),
        "position_stride": int(args.position_stride),
        "median_q_idx": med,
        **_stats("gt_win"),
        **_stats("ent_win"),
        **{k: v for k, v in window_containment(results, "ent_win").items()
           if k != "n_studies"},
    }
    metrics["ed_entropy_closer_frac"] = float(
        (results["ent_win_ed_dist"] < results["gt_win_ed_dist"]).mean()
    )
    metrics["es_entropy_closer_frac"] = float(
        (results["ent_win_es_dist"] < results["gt_win_es_dist"]).mean()
    )
    if shift_rows:
        shifts = pd.DataFrame(shift_rows)
        metrics["window_shift"] = {
            str(int(delta)): {
                "n": int(len(group)),
                "ed_tub_diff_mean": float(group["ed_tub_diff"].mean()),
                "es_tub_diff_mean": float(group["es_tub_diff"].mean()),
                "ed_within_1_frac": float((group["ed_tub_diff"] <= 1).mean()),
                "es_within_1_frac": float((group["es_tub_diff"] <= 1).mean()),
                "entropy_mean": float(group["entropy"].mean()),
            }
            for delta, group in shifts.groupby("delta_frames")
        }

    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    provenance = (
        RunProvenance(stage="eval_temporal_localisation", seed=args.seed,
                      effective_config={
                          "split": args.split.upper(),
                          "position_stride": args.position_stride,
                          "median_q_idx": med,
                          "batch_size": args.batch_size,
                          "shift_deltas": deltas,
                          "shift_max_studies": int(args.shift_max_studies),
                          "ed_es_csv": args.ed_es_csv.name,
                      })
        .with_dataset(manifest.provenance())
        .with_checkpoint(args.ckpt, role="model")
        .with_checkpoint(args.norms, role="norms")
        .add(n_studies=int(len(results)),
             n_skipped=int(len(skipped)),
             skipped=[{"stem": s, "reason": r} for s, r in skipped[:50]],
             split_isolation={
                 "split_isolation_checked": True,
                 "n_train_rows_in_manifest": len(train_stems),
                 "n_evaluated_rows_also_in_train": 0,
             })
    )
    provenance.write(args.out_dir)

    print(f"\nStudies: {len(results)}  skipped: {len(skipped)}")
    for prefix, label in (("gt_win", "GT-centred"), ("ent_win", "entropy-guided")):
        print(f"{label:>15}: ED {metrics[f'{prefix}_ed_dist_median']:.0f} frames median, "
              f"within 1 tubelet {metrics[f'{prefix}_ed_within_1_tubelet_frac']*100:.1f}%  |  "
              f"ES {metrics[f'{prefix}_es_dist_median']:.0f}, "
              f"{metrics[f'{prefix}_es_within_1_tubelet_frac']*100:.1f}%  |  "
              f"ED before ES {metrics[f'{prefix}_ed_before_es_frac']*100:.1f}%")
    print(f"\nWrote {args.out_dir}")


if __name__ == "__main__":
    main()
