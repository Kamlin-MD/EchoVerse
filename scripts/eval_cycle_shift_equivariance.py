"""Do the model's ED/ES candidates stay on the same original frames when the
window moves?

This asks nothing of the annotations and nothing of periodicity. It asks whether
the detected events are anchored to the *video* or to the *window*.

Shift the 32-frame window by a whole number of chunks, run the model again, and
map every candidate's chunk index back to the original frame it covers. If the
model has learned where systole is in the sequence, the recovered frames must be
the same frames. If it has instead learned a positional habit -- "end-diastole
is early in the input" -- the recovered frames move with the window by exactly
the shift. Those two hypotheses make numerically different predictions, and this
script measures which one holds.

Why whole-chunk shifts make the prediction exact
------------------------------------------------
A chunk covers ``tubelet_t * stride`` original frames. Window A starting at
``s`` puts chunk ``k`` at original-frame midpoint ``s + (2k + 0.5) * stride``;
window B starting at ``s + delta`` puts chunk ``j`` at
``s + delta + (2j + 0.5) * stride``. For both to name the same original frame,
``k - j = delta / (tubelet_t * stride)``. So when ``delta`` is a whole number of
chunks the chunk index shifts by exactly that many chunks and the recovered
frame is *identical* -- any disagreement is the model, not the binning. A
half-chunk shift is also run, where up to ``stride`` frames of disagreement is
pure quantisation; it is reported separately as the resolution floor rather than
mixed into the result.

What is compared, and where
---------------------------
Only events falling in the two windows' overlapping frame span, inset by one
chunk at each end so that no compared event is placed by a window edge in
either view. An event outside the overlap is not a disagreement -- it is a frame
one of the two windows never saw.

Two contrasts, because agreement alone is cheap
-----------------------------------------------
    window-locked   what a detector keyed to position in the input would give:
                    disagreement of exactly ``|delta|`` frames. Observed
                    disagreement must be far below this.
    random          events drawn uniformly in the overlap, which is what a
                    detector that fires anywhere would give. Observed
                    disagreement must be far below this too.

Passing both is the claim; passing neither alone means anything.

Outputs
-------
    shift_limbs.csv      one row per (study, shift, limb) matched across views
    shift_studies.csv    one row per (study, shift): agreement and the contrasts
    metrics.json         cohort summary, per shift
    run_provenance.json  checkpoint hashes, manifest hash, effective config

Limits
------
  - Equivariance is necessary for correct phase localisation, not sufficient: a
    detector locked to a fixed *frame* of the video would also pass. The
    annotation-based agreement in docs/temporal_analyses.md is what rules that
    out; the two results are complementary and neither replaces the other.
  - Shifts near a clip's ends do not fit and are dropped, with counts reported.
  - float16 autocast means two forwards of the same window in differently
    composed batches can differ slightly. That jitter is *not* measured
    separately here -- the unshifted window is the reference view, not a repeat
    measurement of it -- so it is folded into every reported disagreement. The
    half-chunk rows bound quantisation and jitter together, and the whole-chunk
    disagreement should be read as an upper bound on the model's own instability.

Example
-------
    python scripts/eval_cycle_shift_equivariance.py \
      --ckpt     outputs/.../phase2/checkpoints/<run>/best_finetune.pt \
      --norms    outputs/.../phase2/checkpoints/<run>/norms.pt \
      --npz_dir  data/echonet_dynamic_npz \
      --manifest manifests/echonet_labelled.csv --split TEST \
      --out_dir  outputs/paper/cycle_pairs/shift_equivariance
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.manifest import load_manifest  # noqa: E402
from echoverse_mae.data.pretrain_dataset import get_indices  # noqa: E402
from echoverse_mae.inference.cycles import decompose  # noqa: E402
from echoverse_mae.inference.forward import forward_windows, load_clip  # noqa: E402
from echoverse_mae.inference.windows import tubelet_to_frame  # noqa: E402
from echoverse_mae.models.loading import load_curve_mil_model  # noqa: E402
from echoverse_mae.utils.normalization import ZScoreNorm  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402
from echoverse_mae.utils.seed import set_global_seed  # noqa: E402

L = 32
TUBELET_T = 2


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def shifted_window(indices: Sequence[int], delta: int,
                   n_frames: int) -> Optional[List[int]]:
    """Translate a window by ``delta`` original frames, or None if it will not fit."""
    moved = [int(i) + int(delta) for i in indices]
    if moved[0] < 0 or moved[-1] >= n_frames:
        return None
    return moved


def window_limbs(curve: np.ndarray, indices: Sequence[int], min_prominence: float,
                 min_prominence_frac: float) -> List[Dict[str, Any]]:
    """Candidate limbs for one window, in original-frame coordinates."""
    result = decompose(curve, min_prominence, min_prominence_frac)
    return [
        {
            "rank": rank,
            "ed_frame": tubelet_to_frame(pair.ed_chunk, indices, TUBELET_T),
            "es_frame": tubelet_to_frame(pair.es_chunk, indices, TUBELET_T),
            "boundary": pair.boundary_anchored,
            "amplitude": pair.amplitude,
        }
        for rank, pair in enumerate(result.pairs, start=1)
    ]


def inset_overlap(base: Sequence[int], moved: Sequence[int],
                  stride: int) -> Tuple[float, float]:
    """Frames both windows saw, minus one chunk at each end."""
    margin = TUBELET_T * stride
    low = max(int(base[0]), int(moved[0])) + margin
    high = min(int(base[-1]), int(moved[-1])) - margin
    return float(low), float(high)


def comparable(limbs: Sequence[Dict[str, Any]],
               span: Tuple[float, float]) -> List[Dict[str, Any]]:
    """Limbs that are evidence: wholly interior and wholly inside the overlap.

    Both conditions are about the *limb*, not about its two events separately. A
    limb whose minimum sits on the window edge has that minimum placed by the
    truncation even when its maximum is a genuine interior turning point, and an
    earlier version of this script compared such a limb against a *different*
    limb in the other view -- manufacturing large disagreements out of pure
    geometry. A limb counts only when neither end is boundary-anchored and both
    ends lie inside the span the two windows share.
    """
    low, high = span
    return [
        limb for limb in limbs
        if not limb["boundary"]
        and low <= limb["ed_frame"] <= high
        and low <= limb["es_frame"] <= high
    ]


def match_limbs(base: Sequence[Dict[str, Any]], moved: Sequence[Dict[str, Any]],
                tolerance: float) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]],
                                           int, int]:
    """One-to-one nearest-ED assignment, plus the counts that failed to match.

    Greedy on ED distance, closest first, and a candidate further than
    ``tolerance`` is left unmatched rather than paired with whatever happens to
    be nearest. A limb seen in one view and not the other is an instability in
    its own right; folding it into a distance would disguise it as a small
    disagreement.

    Returns ``(matched, n_unmatched_base, n_unmatched_moved)``.
    """
    options = sorted(
        ((abs(a["ed_frame"] - b["ed_frame"]), i, j)
         for i, a in enumerate(base) for j, b in enumerate(moved)),
        key=lambda option: (option[0], option[1], option[2]),
    )
    used_base: set = set()
    used_moved: set = set()
    matched: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for distance, i, j in options:
        if distance > tolerance or i in used_base or j in used_moved:
            continue
        used_base.add(i)
        used_moved.add(j)
        matched.append((base[i], moved[j]))
    return matched, len(base) - len(used_base), len(moved) - len(used_moved)


def random_baseline(n: int, span: Tuple[float, float], n_events: int,
                    rng: np.random.Generator) -> float:
    """Mean nearest-neighbour distance for events placed uniformly in the span.

    The comparison a detector that fires anywhere would achieve, matched to this
    study's event count so the baseline is not made artificially easy.
    """
    low, high = span
    if high <= low or n <= 0 or n_events <= 0:
        return float("nan")
    draws = rng.uniform(low, high, size=(64, max(n_events, 1)))
    truth = rng.uniform(low, high, size=(64, n))
    distances = np.abs(truth[:, :, None] - draws[:, None, :]).min(axis=2)
    return float(distances.mean())


# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--norms", required=True, type=Path)
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--split", default="TEST")
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--window_mode", default="middle", choices=["start", "middle", "end"],
                    help="Deterministic base window the shifts are applied around.")
    ap.add_argument("--chunk_shifts", default="1,2",
                    help="Shift magnitudes in whole chunks; each is applied in both "
                         "directions. A whole-chunk shift makes the prediction exact: "
                         "the recovered original frame is identical. Magnitudes rather "
                         "than signed values, so a leading minus is never mistaken for "
                         "an option name.")
    ap.add_argument("--half_chunk_shift", action="store_true", default=True,
                    help="Also run +/- half a chunk, to measure the quantisation floor.")
    ap.add_argument("--no_half_chunk_shift", dest="half_chunk_shift",
                    action="store_false")
    ap.add_argument("--match_tolerance_chunks", type=float, default=2.0,
                    help="How far a limb may move and still be counted the same limb. "
                         "Beyond it the limb is reported unmatched rather than paired "
                         "with whatever is nearest.")
    ap.add_argument("--min_prominence_ml", type=float, default=2.0)
    ap.add_argument("--min_prominence_frac", type=float, default=0.10)
    ap.add_argument("--median_q_idx", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_studies", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    magnitudes = sorted({abs(int(v)) for v in str(args.chunk_shifts).split(",")
                         if str(v).strip()})
    if not magnitudes or magnitudes[0] == 0:
        ap.error("--chunk_shifts expects one or more non-zero chunk magnitudes")
    args.chunk_shifts = [-m for m in reversed(magnitudes)] + magnitudes
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    manifest = load_manifest(args.manifest, split=args.split.upper())
    stems = list(manifest.stems)
    train_stems = set(manifest.stems_for_split("TRAIN"))
    leaked = set(stems) & train_stems
    if leaked:
        raise SystemExit(f"{len(leaked)} evaluated stems are in TRAIN; refusing to "
                         f"write. First few: {sorted(leaked)[:5]}")
    if args.max_studies:
        stems = stems[:args.max_studies]
    print(f"Split {args.split.upper()}: {len(stems)} studies")

    model = load_curve_mil_model(args.ckpt, device)
    model.eval()
    norms = torch.load(args.norms, map_location="cpu")
    if "vol_norm" not in norms:
        raise SystemExit(f"{args.norms.name} has no 'vol_norm'.")
    vol_norm = ZScoreNorm(**norms["vol_norm"])

    event_rows: List[Dict[str, Any]] = []
    study_rows: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []
    unfitted = 0

    for n, stem in enumerate(stems, start=1):
        npz_path = args.npz_dir / f"{stem}.npz"
        if not npz_path.exists():
            skipped.append((stem, "no npz"))
            continue
        try:
            video = load_clip(npz_path)
        except Exception as exc:
            skipped.append((stem, f"load failed: {exc}"))
            continue
        n_frames = int(video.shape[0])
        try:
            base_indices, stride = get_indices(n_frames, mode=args.window_mode, L=L)
        except (ValueError, IndexError) as exc:
            skipped.append((stem, f"no window fits: {exc}"))
            continue
        if base_indices[-1] >= n_frames:
            skipped.append((stem, "window runs past the clip"))
            continue

        # The unshifted window is the reference every shifted view is compared
        # against. It is not compared against itself, so it measures no floor.
        deltas: List[Tuple[str, int]] = [("0", 0)]
        for chunks in args.chunk_shifts:
            deltas.append((str(chunks), chunks * TUBELET_T * int(stride)))
        if args.half_chunk_shift:
            deltas += [("-0.5", -int(stride)), ("0.5", int(stride))]

        windows: List[Tuple[str, int, List[int]]] = []
        for label, delta in deltas:
            moved = shifted_window(base_indices, delta, n_frames)
            if moved is None:
                unfitted += 1
                continue
            windows.append((label, delta, moved))
        if len(windows) < 2:
            skipped.append((stem, "no shifted window fits the clip"))
            continue

        outputs = forward_windows(model, [video[idx] for _, _, idx in windows],
                                  device, args.batch_size, keys=("v_q", "edv_q", "esv_q"))

        views: Dict[str, Dict[str, Any]] = {}
        for (label, delta, moved), out in zip(windows, outputs):
            curve = np.asarray(vol_norm.decode(out["v_q"]))[args.median_q_idx]
            views[label] = {
                "delta": delta,
                "indices": moved,
                "limbs": window_limbs(curve, moved, args.min_prominence_ml,
                                      args.min_prominence_frac),
                "edv_ml": float(vol_norm.decode(out["edv_q"])[args.median_q_idx]),
                "esv_ml": float(vol_norm.decode(out["esv_q"])[args.median_q_idx]),
            }

        base = views["0"]
        chunk_frames = TUBELET_T * int(stride)
        for label, view in views.items():
            if label == "0":
                continue
            span = inset_overlap(base["indices"], view["indices"], int(stride))
            left = comparable(base["limbs"], span)
            right = comparable(view["limbs"], span)
            # A limb may not move further than half a beat and still be the same
            # limb. Two chunks is well inside that and well outside the
            # quantisation floor, so it separates "same limb, small error" from
            # "different limb".
            matched, unmatched_base, unmatched_moved = match_limbs(
                left, right, tolerance=args.match_tolerance_chunks * chunk_frames)

            row: Dict[str, Any] = {
                "stem": stem, "shift_chunks": float(label),
                "shift_frames": view["delta"], "stride": int(stride),
                "chunk_frames": chunk_frames, "T": n_frames,
                "overlap_lo": span[0], "overlap_hi": span[1],
                "n_limbs_base": len(base["limbs"]),
                "n_limbs_shifted": len(view["limbs"]),
                "n_comparable_base": len(left),
                "n_comparable_shifted": len(right),
                "n_matched": len(matched),
                "n_unmatched_base": unmatched_base,
                "n_unmatched_shifted": unmatched_moved,
                "edv_delta_ml": abs(view["edv_ml"] - base["edv_ml"]),
                "esv_delta_ml": abs(view["esv_ml"] - base["esv_ml"]),
            }
            for event in ("ed", "es"):
                distances = [abs(a[f"{event}_frame"] - b[f"{event}_frame"])
                             for a, b in matched]
                row[f"{event}_mad_frames"] = (float(np.mean(distances))
                                              if distances else np.nan)
                row[f"{event}_exact_frac"] = (float(np.mean([d == 0 for d in distances]))
                                              if distances else np.nan)
                row[f"{event}_within_half_chunk"] = (
                    float(np.mean([d <= chunk_frames / 2 for d in distances]))
                    if distances else np.nan)
                row[f"{event}_random_mad_frames"] = random_baseline(
                    len(matched), span, max(len(right), 1), rng)
            for a, b in matched:
                event_rows.append({
                    "stem": stem, "shift_chunks": float(label),
                    "shift_frames": view["delta"], "chunk_frames": chunk_frames,
                    "base_rank": a["rank"], "shifted_rank": b["rank"],
                    "base_ed_frame": a["ed_frame"], "shifted_ed_frame": b["ed_frame"],
                    "base_es_frame": a["es_frame"], "shifted_es_frame": b["es_frame"],
                    "ed_abs_delta_frames": abs(a["ed_frame"] - b["ed_frame"]),
                    "es_abs_delta_frames": abs(a["es_frame"] - b["es_frame"]),
                })
            # The dominant beat: is the top-ranked limb of each view the same limb?
            if base["limbs"] and view["limbs"]:
                row["rank1_ed_delta_frames"] = abs(base["limbs"][0]["ed_frame"]
                                                   - view["limbs"][0]["ed_frame"])
                row["rank1_es_delta_frames"] = abs(base["limbs"][0]["es_frame"]
                                                   - view["limbs"][0]["es_frame"])
            study_rows.append(row)

        if n % 200 == 0 or n == len(stems):
            print(f"  {n}/{len(stems)} studies")

    if not study_rows:
        raise SystemExit("No study produced a comparable pair of windows.")

    studies = pd.DataFrame(study_rows)
    studies.to_csv(args.out_dir / "shift_studies.csv", index=False)
    pd.DataFrame(event_rows).to_csv(args.out_dir / "shift_limbs.csv", index=False)

    def summarise(group: pd.DataFrame) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "n_studies": int(group["stem"].nunique()),
            "shift_frames_mean_abs": float(group["shift_frames"].abs().mean()),
            "n_limbs_compared": int(group["n_matched"].sum()),
            # A limb present in one view and absent in the other. Reported, not
            # absorbed into a distance.
            "unmatched_limb_frac": float(
                (group["n_unmatched_base"].sum() + group["n_unmatched_shifted"].sum())
                / max(group["n_comparable_base"].sum()
                      + group["n_comparable_shifted"].sum(), 1)),
            "studies_with_nothing_comparable_frac": float(
                (group["n_matched"] == 0).mean()),
            "edv_delta_ml_mean": float(group["edv_delta_ml"].mean()),
            "esv_delta_ml_mean": float(group["esv_delta_ml"].mean()),
        }
        for event in ("ed", "es"):
            distances = group[f"{event}_mad_frames"].dropna()
            entry[event] = {
                "mad_frames_mean": float(distances.mean()) if len(distances) else None,
                "mad_frames_median": (float(distances.median())
                                      if len(distances) else None),
                "exact_frac": float(group[f"{event}_exact_frac"].dropna().mean()),
                "within_half_chunk": float(
                    group[f"{event}_within_half_chunk"].dropna().mean()),
                # What a detector keyed to input position would give, and what
                # one firing anywhere in the overlap would give.
                "window_locked_mad_frames": float(group["shift_frames"].abs().mean()),
                "random_mad_frames": float(
                    group[f"{event}_random_mad_frames"].dropna().mean()),
            }
            column = f"rank1_{event}_delta_frames"
            if column in group:
                values = group[column].dropna()
                entry[event]["rank1_same_limb_frac"] = (
                    float((values <= group.loc[values.index, "chunk_frames"]).mean())
                    if len(values) else None)
        return entry

    metrics: Dict[str, Any] = {
        "n_studies": int(studies["stem"].nunique()),
        "n_skipped": len(skipped),
        "n_windows_not_fitting": unfitted,
        "window_mode": args.window_mode,
        "min_prominence_ml": args.min_prominence_ml,
        "min_prominence_frac": args.min_prominence_frac,
        "by_shift": {
            str(shift): summarise(group)
            for shift, group in studies.groupby("shift_chunks")
        },
    }
    whole = studies[studies["shift_chunks"].abs() >= 1]
    if len(whole):
        metrics["whole_chunk_shifts_pooled"] = summarise(whole)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    provenance = (
        RunProvenance(stage="eval_cycle_shift_equivariance", seed=args.seed,
                      effective_config={
                          "split": args.split.upper(),
                          "window_mode": args.window_mode,
                          "chunk_shifts": args.chunk_shifts,
                          "half_chunk_shift": bool(args.half_chunk_shift),
                          "match_tolerance_chunks": args.match_tolerance_chunks,
                          "min_prominence_ml": args.min_prominence_ml,
                          "min_prominence_frac": args.min_prominence_frac,
                          "median_q_idx": args.median_q_idx,
                      })
        .with_dataset(manifest.provenance())
        .with_checkpoint(args.ckpt, role="model")
        .with_checkpoint(args.norms, role="norms")
        .add(n_studies=int(studies["stem"].nunique()),
             n_skipped=len(skipped),
             skipped=[{"stem": s, "reason": r} for s, r in skipped[:50]],
             split_isolation={"split_isolation_checked": True,
                              "n_train_rows_in_manifest": len(train_stems),
                              "n_evaluated_rows_also_in_train": 0})
    )
    provenance.write(args.out_dir)

    print(f"\nStudies: {studies['stem'].nunique()}  skipped: {len(skipped)}")
    print(f"{'shift':>7} {'limbs':>6} {'ED mad':>7} {'ES mad':>7} {'ED exact':>9} "
          f"{'unmatched':>10} {'locked':>7} {'random':>7}")
    for shift, group in studies.groupby("shift_chunks"):
        s = summarise(group)
        print(f"{shift:>7} {s['n_limbs_compared']:>6} "
              f"{s['ed']['mad_frames_mean'] or float('nan'):>7.2f} "
              f"{s['es']['mad_frames_mean'] or float('nan'):>7.2f} "
              f"{s['ed']['exact_frac'] * 100:>8.1f}% "
              f"{s['unmatched_limb_frac'] * 100:>9.1f}% "
              f"{s['ed']['window_locked_mad_frames']:>7.1f} "
              f"{s['ed']['random_mad_frames']:>7.1f}")
    print("\nDistances in original frames. 'locked' is what a detector keyed to "
          "position\nin the input would score; 'random' what one firing anywhere in "
          "the overlap would.")

    print(f"\nWrote {args.out_dir}")


if __name__ == "__main__":
    main()
