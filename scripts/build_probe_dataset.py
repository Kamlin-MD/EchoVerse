"""Build the frozen-encoder probe dataset from EchoNet-Dynamic annotations.

The probe suite (``probes/``) selects the pretrained encoder by asking whether a
frozen encoder's embeddings carry cardiac phase information. That needs, per
study, a deterministic 32-frame window in which *both* the end-diastolic (ED) and
end-systolic (ES) annotated frames appear, and their positions expressed as
tubelet chunk indices. This script produces exactly that table, which the probe
registry consumes as ``data.csv_path``.

Pipeline
--------
1. Read ``VolumeTracings.csv`` and keep traced frames with a plausible number of
   Simpson discs (default 18-22; the annotation protocol uses ~20). Frames with
   truncated tracings would give a meaningless area.
2. Compute a Simpson disc-summation area proxy per traced frame: each row is a
   disc with endpoints (X1,Y1),(X2,Y2), so width is the disc length and thickness
   comes from neighbouring disc midpoints along the long axis. Disc rows are used
   in file order, which is apex-to-base, and are deliberately not re-sorted.
3. Per study, ED is the maximum-area traced frame and ES the minimum. ED > ES in
   area therefore holds by construction; no ordering fix-up is possible or needed.
4. Join frame counts (and split labels) from ``FileList.csv``.
5. For each study, try window positions ``start``, ``middle``, ``end`` in order
   under the shared temporal sampler (``echoverse_mae.data.pretrain_dataset``) and
   keep the first position whose stride-sampled indices contain both ED and ES.
   Studies where no position works are dropped: the probe task is otherwise
   ill-posed, since the label refers to a frame the encoder never sees.
6. Convert in-clip frame positions to chunk indices (``t // tubelet_t``), giving
   the 16 temporal chunks the encoder emits for a 32-frame clip.
7. Partition into probe-train and probe-validation. Under the default
   ``--split_mode official`` a study's partition is the EchoNet-Dynamic split it
   already belongs to: TRAIN studies fit the probe heads, VAL studies score them.

Why the partition follows the official split
--------------------------------------------
The probe suite selects which pretrained encoder goes forward, so it is part of
model selection. If probe-validation studies also appear in encoder pretraining
or in the downstream training split, that selection is informed by data the
downstream evaluation treats as unseen. Inheriting the official split keeps one
partition boundary across every stage: TRAIN pretrains the encoder and fits the
probe heads, VAL scores the probes and selects the encoder, TEST is touched by
neither. Pass ``--splits TRAIN VAL`` so no TEST study enters the candidate pool
at all.

``--split_mode none`` emits the pooled table with no probe partition, which is
how a table is built over the held-out TEST split. That table is not for encoder
selection and cannot be: no probe head is fitted or scored on it. Its use is the
post-hoc cycle-pair measurement of an already-trained model
(``scripts/eval_cycle_pairs.py``, docs/temporal_analyses.md), which needs the
same deterministic window and chunk-label rule on a split that nothing upstream
has touched. ``official`` still refuses a TEST row outright, so the selection
path keeps its guard.

``--split_mode stratified`` restores the earlier behaviour, a ``--val_frac``
draw from the pooled candidates stratified by (window mode, ED chunk, ES chunk).
That mode mixes official TRAIN and VAL studies on both sides of the probe
partition; it is kept only to reproduce earlier runs.

Reproducibility
---------------
The candidate set is fully determined by the two input CSVs and the sampler, and
is reproduced exactly. Under ``official`` the partition is likewise determined by
the inputs alone and needs no seed. Under ``stratified`` it is drawn per stratum
from stem-sorted members under ``--seed``, which makes it independent of input
row order; the originally published partition was drawn in a row order that the
inputs do not determine, so it is not recoverable from the CSVs alone.
See docs/preprocessing.md.

Example
-------
    python scripts/build_probe_dataset.py \
      --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
      --filelist        data/echonet_dynamic/FileList.csv \
      --out_dir         data/echonet_dynamic \
      --prefix          probe_candidates_split_honest \
      --splits TRAIN VAL
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.pretrain_dataset import get_indices  # noqa: E402

WINDOW_MODES = ("start", "middle", "end")


def simpson_area_proxy(disc_rows: pd.DataFrame) -> float:
    """Disc-summation area proxy for one traced frame.

    Rows are used in file order (apex to base). Width is the disc length;
    thickness is the central difference of disc midpoints along the long axis,
    one-sided at the ends.
    """
    x1 = disc_rows["X1"].to_numpy(float)
    y1 = disc_rows["Y1"].to_numpy(float)
    x2 = disc_rows["X2"].to_numpy(float)
    y2 = disc_rows["Y2"].to_numpy(float)

    n = len(x1)
    if n < 3:
        return float("nan")

    width = np.hypot(x2 - x1, y2 - y1)
    y_mid = 0.5 * (y1 + y2)

    dy = np.zeros(n, dtype=float)
    dy[1:-1] = 0.5 * (y_mid[2:] - y_mid[:-2])
    dy[0] = y_mid[1] - y_mid[0]
    dy[-1] = y_mid[-1] - y_mid[-2]
    dy = np.abs(dy)

    # Degenerate tracings: fall back to uniform thickness rather than area 0.
    if not np.isfinite(dy).all() or np.nanmax(dy) == 0:
        span = float(np.max(y_mid) - np.min(y_mid))
        dy = np.full(n, span / n if span > 0 else 1.0)

    area = float(np.sum(width * dy))
    return area if np.isfinite(area) and area > 0 else float("nan")


def extract_ed_es(tracings: pd.DataFrame, min_discs: int, max_discs: int) -> pd.DataFrame:
    """Per study, the maximum- and minimum-area traced frames."""
    tracings = tracings.rename(columns={"FileName": "stem"})
    tracings["stem"] = tracings["stem"].astype(str).str.replace(".avi", "", regex=False)

    needed = ["stem", "Frame", "X1", "Y1", "X2", "Y2"]
    missing = [c for c in needed if c not in tracings.columns]
    if missing:
        raise ValueError(f"VolumeTracings is missing columns: {missing}")

    for c in ["Frame", "X1", "Y1", "X2", "Y2"]:
        tracings[c] = pd.to_numeric(tracings[c], errors="coerce")
    tracings = tracings.dropna(subset=needed).copy()
    tracings["Frame"] = tracings["Frame"].astype(int)

    counts = tracings.groupby(["stem", "Frame"], sort=False).size().reset_index(name="n_discs")
    plausible = counts[(counts.n_discs >= min_discs) & (counts.n_discs <= max_discs)]
    kept = tracings.merge(plausible[["stem", "Frame"]], on=["stem", "Frame"], how="inner")
    print(f"Traced frames retained: {len(plausible)} of {len(counts)} "
          f"({min_discs}-{max_discs} discs); {len(kept)} of {len(tracings)} disc rows")

    areas = [
        {"stem": stem, "Frame": frame, "area": simpson_area_proxy(group)}
        for (stem, frame), group in kept.groupby(["stem", "Frame"], sort=False)
    ]
    area_df = pd.DataFrame(areas).dropna(subset=["area"])

    rows = []
    for stem, g in area_df.groupby("stem", sort=True):
        if len(g) < 2:
            continue
        ed = g.loc[g["area"].idxmax()]
        es = g.loc[g["area"].idxmin()]
        rows.append({
            "stem": stem,
            "EDFrame": int(ed["Frame"]),
            "ESFrame": int(es["Frame"]),
            "ED_area_proxy": float(ed["area"]),
            "ES_area_proxy": float(es["area"]),
            "n_traced_frames": int(len(g)),
        })
    out = pd.DataFrame(rows)
    print(f"Studies with an ED/ES pair: {len(out)}")
    return out


def attach_filelist(ed_es: pd.DataFrame, filelist_path: Path) -> pd.DataFrame:
    """Add native frame count and official split from FileList.csv."""
    fl = pd.read_csv(filelist_path)
    name_col = next((c for c in ("FileName", "Filename", "stem") if c in fl.columns), None)
    if name_col is None:
        raise ValueError(f"{filelist_path.name} has no FileName/Filename/stem column")
    fl["stem"] = fl[name_col].astype(str).str.replace(".avi", "", regex=False)

    if "NumberOfFrames" not in fl.columns:
        raise ValueError(f"{filelist_path.name} has no NumberOfFrames column")
    fl["NumFrames"] = pd.to_numeric(fl["NumberOfFrames"], errors="coerce")

    cols = ["stem", "NumFrames"] + (["Split"] if "Split" in fl.columns else [])
    fl = fl[cols].dropna(subset=["stem", "NumFrames"])
    fl["NumFrames"] = fl["NumFrames"].astype(int)

    merged = ed_es.merge(fl, on="stem", how="inner")
    print(f"Joined FileList metadata: {len(merged)} studies")
    return merged


def _match_in_window(indices: List[int], frame: int, window_match: str,
                     tolerance: int) -> Optional[int]:
    """In-clip position of *frame*, or None if the window cannot represent it.

    ``exact``
        The frame must itself be one of the stride-sampled positions. The chunk
        label is then the frame the annotator traced, with no approximation.
    ``nearest``
        The nearest sampled position within *tolerance* frames stands in for it.
        The label becomes the chunk containing the nearest sampled frame, which
        may differ from the traced frame's true chunk.
    """
    if window_match == "exact":
        return indices.index(frame) if frame in indices else None

    offsets = [abs(idx - frame) for idx in indices]
    best = int(np.argmin(offsets))
    return best if offsets[best] <= tolerance else None


def build_candidates(meta: pd.DataFrame, frames: int, tubelet_t: int,
                     window_match: str = "exact",
                     match_tolerance: int = 2) -> pd.DataFrame:
    """Keep studies with a window position representing both ED and ES.

    Under ``--window_match exact`` a study qualifies only if the stride-sampled
    indices land exactly on both traced frames. That keeps every chunk label
    exactly right, and it is the primary table. It is also a *selective* filter:
    only about one study in six survives, and survival depends on whether the
    stride happens to divide the ED-to-ES interval, which correlates with video
    length and therefore with heart rate and acquisition settings.

    ``--window_match nearest`` accepts the nearest sampled frame within
    ``--match_tolerance`` frames instead, which admits most of the split and
    removes that selection effect at the cost of chunk labels that are nearest
    rather than exact. It exists so the gate decisions can be shown to survive
    on a table an order of magnitude larger; it is a sensitivity check, not the
    headline set. Report which one a number came from.
    """
    has_split = "Split" in meta.columns
    rows = []
    for r in meta.sort_values("stem").itertuples(index=False):
        n_frames, ed, es = int(r.NumFrames), int(r.EDFrame), int(r.ESFrame)
        if n_frames < frames:
            continue
        if not (0 <= ed < n_frames and 0 <= es < n_frames):
            continue

        for mode in WINDOW_MODES:
            try:
                indices, stride = get_indices(n_frames, mode=mode, L=frames)
            except (ValueError, IndexError):
                continue
            ed_t = _match_in_window(indices, ed, window_match, match_tolerance)
            es_t = _match_in_window(indices, es, window_match, match_tolerance)
            if ed_t is None or es_t is None:
                continue
            rows.append({
                "stem": str(r.stem),
                "echonet_split": str(r.Split).upper() if has_split else "",
                "NumFrames": n_frames,
                "EDFrame": ed,
                "ESFrame": es,
                "K_mode": mode,
                "stride": int(stride),
                "start_idx": int(indices[0]),
                "end_idx": int(indices[-1]),
                "ED_t": int(ed_t),
                "ES_t": int(es_t),
                "ED_chunk": int(ed_t // tubelet_t),
                "ES_chunk": int(es_t // tubelet_t),
                # 0 under exact matching. Under nearest matching, how far the
                # stand-in sampled frame is from the frame the annotator traced.
                "ED_match_err": int(abs(indices[ed_t] - ed)),
                "ES_match_err": int(abs(indices[es_t] - es)),
            })
            break

    df = pd.DataFrame(rows).drop_duplicates(subset=["stem"]).reset_index(drop=True)
    if df.empty:
        raise SystemExit("No study had a window position containing both ED and ES.")
    print(f"\nProbe candidates: {len(df)} studies  (window_match={window_match})")
    if window_match == "nearest":
        print(f"  match error : ED mean {df['ED_match_err'].mean():.2f} frames "
              f"(max {df['ED_match_err'].max()}), "
              f"ES mean {df['ES_match_err'].mean():.2f} "
              f"(max {df['ES_match_err'].max()})")
    print(f"  window mode : {df['K_mode'].value_counts().to_dict()}")
    print(f"  stride      : {df['stride'].value_counts().sort_index().to_dict()}")
    print(f"  ED chunk    : {df['ED_chunk'].min()}-{df['ED_chunk'].max()}"
          f"   ES chunk: {df['ES_chunk'].min()}-{df['ES_chunk'].max()}")
    coincident = int((df["ED_t"] == df["ES_t"]).sum())
    if coincident:
        print(f"  [warn] {coincident} studies place ED and ES on the same frame")
    return df


def official_split(df: pd.DataFrame) -> pd.Series:
    """Partition on the EchoNet-Dynamic split each study already belongs to.

    Probe heads are fitted on studies from the official TRAIN split and scored on
    studies from the official VAL split, so encoder selection never touches a
    study that the downstream evaluation holds out. Any TEST study reaching this
    point is an error: the caller filters them out before candidate building.
    """
    if "echonet_split" not in df.columns or not df["echonet_split"].any():
        raise SystemExit(
            "--split_mode official needs the Split column from FileList.csv. "
            "Re-run without --splits ALL, or use --split_mode stratified."
        )
    leaked = sorted(set(df["echonet_split"]) - {"TRAIN", "VAL"})
    if leaked:
        raise SystemExit(
            f"Probe candidates carry non-TRAIN/VAL splits {leaked}. Encoder "
            "selection must not see them; restrict --splits to TRAIN VAL."
        )
    return df["echonet_split"].map({"TRAIN": "train", "VAL": "val"})


def stratified_split(df: pd.DataFrame, val_frac: float, seed: int) -> pd.Series:
    """Per-stratum validation draw, independent of input row order.

    Strata are (window mode, ED chunk, ES chunk). Singleton strata stay in train:
    a stratum of one cannot be represented in both splits, and training is the
    more useful place for it.
    """
    stratum = (df["K_mode"].astype(str) + "_"
               + df["ED_chunk"].astype(str) + "_"
               + df["ES_chunk"].astype(str))
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)

    for key in sorted(stratum.unique()):
        members = df.index[stratum == key]
        # Sort by stem so the draw does not depend on how the inputs were ordered.
        members = np.asarray(sorted(members, key=lambda i: df.at[i, "stem"]))
        if len(members) < 2:
            continue
        n_val = max(1, int(round(len(members) * val_frac)))
        split.loc[rng.choice(members, size=n_val, replace=False)] = "val"

    print(f"  strata: {stratum.nunique()}")
    return split


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--volume_tracings", required=True, type=Path,
                    help="EchoNet-Dynamic VolumeTracings.csv")
    ap.add_argument("--filelist", required=True, type=Path,
                    help="EchoNet-Dynamic FileList.csv (frame counts and splits)")
    ap.add_argument("--out_dir", required=True, type=Path,
                    help="Directory for the candidate and split CSVs")
    ap.add_argument("--prefix", default="probe_candidates",
                    help="Output file prefix (default: probe_candidates)")
    ap.add_argument("--splits", nargs="*", default=["TRAIN", "VAL"],
                    help="Official EchoNet splits to draw from. Default TRAIN VAL, "
                         "which keeps the held-out TEST split out of encoder "
                         "selection. Pass --splits ALL to disable the filter.")
    ap.add_argument("--frames", type=int, default=32, help="Clip length (model input).")
    ap.add_argument("--tubelet_t", type=int, default=2, help="Tubelet temporal stride.")
    ap.add_argument("--min_discs", type=int, default=18)
    ap.add_argument("--max_discs", type=int, default=22)
    ap.add_argument("--window_match", choices=["exact", "nearest"], default="exact",
                    help="exact (default): a study qualifies only if the sampled "
                         "indices land on both traced frames, so every chunk label "
                         "is exact. This is the primary table. nearest: accept the "
                         "nearest sampled frame within --match_tolerance, which "
                         "admits most of the split and removes the stride-related "
                         "selection effect, at the cost of nearest-rather-than-"
                         "exact chunk labels. Use it as a sensitivity check.")
    ap.add_argument("--match_tolerance", type=int, default=2,
                    help="Frames of slack for --window_match nearest. Ignored "
                         "under exact matching.")
    ap.add_argument("--split_mode", choices=["official", "stratified", "none"],
                    default="official",
                    help="official (default): probe-train is the EchoNet TRAIN split and "
                         "probe-validation the VAL split, so the probe partition inherits "
                         "the study-level partition the downstream task uses. "
                         "stratified: draw a --val_frac validation set from the pooled "
                         "candidates, stratified by (window mode, ED chunk, ES chunk). "
                         "The stratified mode mixes TRAIN and VAL studies on both sides "
                         "and is kept only to reproduce earlier runs. "
                         "none: emit the pooled candidate table only, with no probe "
                         "partition. This is the mode for building a table over a split "
                         "that must never fit or score a probe head -- a post-hoc "
                         "measurement set for an already-trained model.")
    ap.add_argument("--val_frac", type=float, default=0.20,
                    help="Validation fraction for --split_mode stratified. Ignored otherwise.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for p in (args.volume_tracings, args.filelist):
        if not p.exists():
            ap.error(f"missing input: {p}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ed_es = extract_ed_es(pd.read_csv(args.volume_tracings), args.min_discs, args.max_discs)
    meta = attach_filelist(ed_es, args.filelist)

    wanted: Optional[List[str]] = None
    if args.splits and [s.upper() for s in args.splits] != ["ALL"]:
        wanted = [s.upper() for s in args.splits]
        if "Split" not in meta.columns:
            ap.error("--splits given but FileList.csv has no Split column")
        before = len(meta)
        meta = meta[meta["Split"].astype(str).str.upper().isin(wanted)]
        print(f"Split filter {wanted}: {before} -> {len(meta)} studies")
    else:
        print("[note] no split filter: the probe set may include the held-out TEST "
              "split, which then informs encoder selection. State it if you do this.")

    df = build_candidates(meta, args.frames, args.tubelet_t,
                          window_match=args.window_match,
                          match_tolerance=args.match_tolerance)
    if args.split_mode == "official":
        df["split"] = official_split(df)
    elif args.split_mode == "stratified":
        df["split"] = stratified_split(df, args.val_frac, args.seed)
    else:
        # No partition: nothing here fits or scores a probe head, so splitting
        # the table would only invite someone to use it as if it did.
        df["split"] = "none"

    train = df[df["split"] == "train"].drop(columns=["split"])
    val = df[df["split"] == "val"].drop(columns=["split"])
    if args.split_mode == "none":
        print("  no probe partition (--split_mode none)")
    else:
        print(f"  train: {len(train)}   val: {len(val)}")

    stem = args.out_dir / args.prefix
    df.drop(columns=["split"]).to_csv(f"{stem}.csv", index=False)
    if args.split_mode != "none":
        train.to_csv(f"{stem}_train.csv", index=False)
        val.to_csv(f"{stem}_val.csv", index=False)

    provenance = {
        "stage": "build_probe_dataset",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "volume_tracings": str(args.volume_tracings),
        "filelist": str(args.filelist),
        "echonet_splits_used": wanted or "ALL",
        "split_mode": args.split_mode,
        "frames": args.frames,
        "tubelet_t": args.tubelet_t,
        "disc_count_range": [args.min_discs, args.max_discs],
        "window_match": args.window_match,
        "match_tolerance": args.match_tolerance if args.window_match == "nearest" else 0,
        "match_err_frames": {
            "ED_mean": float(df["ED_match_err"].mean()),
            "ES_mean": float(df["ES_match_err"].mean()),
            "ED_max": int(df["ED_match_err"].max()),
            "ES_max": int(df["ES_match_err"].max()),
        },
        "val_frac": args.val_frac if args.split_mode == "stratified" else None,
        "seed": args.seed,
        "n_candidates": len(df),
        "n_train": len(train) if args.split_mode != "none" else None,
        "n_val": len(val) if args.split_mode != "none" else None,
        "window_mode_counts": df["K_mode"].value_counts().to_dict(),
        "echonet_split_counts": df["echonet_split"].value_counts().to_dict(),
        "stride_counts": {int(k): int(v) for k, v in df["stride"].value_counts().items()},
    }
    Path(f"{stem}.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    written = [f"{stem}.csv"]
    if args.split_mode != "none":
        written += [f"{stem}_train.csv", f"{stem}_val.csv"]
    print("\nWrote " + ", ".join(written + [f"{stem}.provenance.json"]))


if __name__ == "__main__":
    main()
