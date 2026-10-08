"""Derive per-study ED/ES frame labels for EchoNet-Dynamic from the tracings.

``eval_temporal_localisation.py --ed_es_csv`` and ``eval_cycle_pairs.py
--labels_csv`` read the table this script writes, one row per study:

    stem, NumFrames, Split, EF, ESV, EDV    from FileList.csv
    EDFrame, ESFrame                        traced frame indices (int)
    ED_area_proxy, ES_area_proxy            Simpson's-discs area proxy (px^2)
    n_traced_frames                         traced frames with a valid proxy
    ED_in_range, ES_in_range                frame index in [0, NumFrames-1]
    ED_before_ES                            EDFrame < ESFrame
    Delta_frames_ES_minus_ED                ESFrame - EDFrame

Pipeline
--------
1. Cleaning. ``FileName`` loses its ``.avi`` suffix; rows with a non-numeric
   ``Frame``/``X1``/``Y1``/``X2``/``Y2`` are dropped. Only traced frames with
   18-22 disc rows are kept.
2. Area proxy. Per traced frame, in file order: ``w_i`` is the chord length,
   ``y_i`` the chord mid-height, and ``dy_i`` the central difference of ``y``
   (one-sided at the ends), taken in absolute value. The proxy is
   ``sum_i w_i * dy_i``; frames with fewer than three discs or a non-positive
   proxy are invalid.
3. Phase. Among a study's valid traced frames, ED is the frame with the
   largest proxy and ES the frame with the smallest (first occurrence on a
   tie). Studies with fewer than two valid traced frames are dropped.
4. Merge. Inner join with ``FileList.csv`` on the stem (FileList order), then
   rows are sorted by ``ED_area_proxy`` (stable).

The per-study table is round-tripped through CSV text before the merge, so the
floats are those the original two-stage pipeline produced.

Example
-------
    python scripts/build_ed_es_labels.py \
      --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
      --filelist        data/echonet_dynamic/FileList.csv \
      --out             data/echonet_dynamic/echonet_ed_es_with_filelist.csv
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd

GOOD_MIN, GOOD_MAX = 18, 22
INT_COLUMNS = ("EDFrame", "ESFrame", "n_traced_frames", "Delta_frames_ES_minus_ED")


def simpson_area_proxy(group: pd.DataFrame) -> float:
    x1 = group["X1"].to_numpy(float)
    y1 = group["Y1"].to_numpy(float)
    x2 = group["X2"].to_numpy(float)
    y2 = group["Y2"].to_numpy(float)
    n = len(x1)
    if n < 3:
        return np.nan
    width = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    y_mid = 0.5 * (y1 + y2)
    dy = np.zeros(n, dtype=float)
    dy[1:-1] = 0.5 * (y_mid[2:] - y_mid[:-2])
    dy[0] = y_mid[1] - y_mid[0]
    dy[-1] = y_mid[-1] - y_mid[-2]
    dy = np.abs(dy)
    finite = np.isfinite(dy)
    if not finite.all() or not finite.any():
        dy = np.ones(n, dtype=float)
    elif np.max(dy[finite]) == 0:
        span = np.max(y_mid) - np.min(y_mid)
        dy = np.ones(n, dtype=float) * (span / n if span > 0 else 1.0)
    area = np.sum(width * dy)
    return float(area) if np.isfinite(area) and area > 0 else np.nan


def _extract_ed_es(row: pd.Series) -> pd.Series:
    frames = np.array(row["Frame"], dtype=int)
    areas = np.array(row["area_proxy"], dtype=float)
    valid = np.isfinite(areas) & (areas > 0)
    frames, areas = frames[valid], areas[valid]
    if len(frames) < 2:
        return pd.Series({"EDFrame": np.nan, "ESFrame": np.nan,
                          "ED_area_proxy": np.nan, "ES_area_proxy": np.nan,
                          "n_traced_frames": int(len(frames))})
    ed, es = int(np.argmax(areas)), int(np.argmin(areas))
    return pd.Series({"EDFrame": int(frames[ed]), "ESFrame": int(frames[es]),
                      "ED_area_proxy": float(areas[ed]),
                      "ES_area_proxy": float(areas[es]),
                      "n_traced_frames": int(len(frames))})


def per_study_frames(tracings: pd.DataFrame) -> pd.DataFrame:
    """ED/ES frame and area proxy per study, one row per traced stem."""
    tr = tracings.rename(columns={"FileName": "stem"})
    tr["stem"] = tr["stem"].astype(str).str.replace(".avi", "", regex=False)
    for c in ("Frame", "X1", "Y1", "X2", "Y2"):
        tr[c] = pd.to_numeric(tr[c], errors="coerce")
    tr = tr.dropna(subset=["stem", "Frame", "X1", "Y1", "X2", "Y2"]).copy()
    tr["Frame"] = tr["Frame"].astype(int)

    counts = tr.groupby(["stem", "Frame"]).size().reset_index(name="n_discs")
    good = counts[(counts.n_discs >= GOOD_MIN) & (counts.n_discs <= GOOD_MAX)]
    tr = tr.merge(good[["stem", "Frame"]], on=["stem", "Frame"], how="inner")

    areas = pd.DataFrame(
        [{"stem": stem, "Frame": frame, "area_proxy": simpson_area_proxy(g)}
         for (stem, frame), g in tr.groupby(["stem", "Frame"], sort=False)])
    summary = areas.groupby("stem", as_index=False).agg(
        {"Frame": list, "area_proxy": list})
    ed_es = summary.apply(_extract_ed_es, axis=1)
    return pd.concat([summary[["stem"]], ed_es], axis=1)


def build(tracings: pd.DataFrame, filelist: pd.DataFrame) -> pd.DataFrame:
    """The ED/ES label table for the given tracings and FileList."""
    text = per_study_frames(tracings).to_csv(index=False)
    ed_es = pd.read_csv(io.StringIO(text))

    fl = filelist.copy()
    fl["stem"] = fl["FileName"].astype(str).str.replace(".avi", "", regex=False)
    fl["NumFrames"] = pd.to_numeric(fl["NumberOfFrames"], errors="coerce")
    keep = ["stem", "NumFrames"] + [c for c in ("Split", "EF", "ESV", "EDV")
                                    if c in fl.columns]
    meta = fl[keep].dropna(subset=["stem", "NumFrames"]).copy()
    meta["NumFrames"] = meta["NumFrames"].astype(int)

    df = meta.merge(ed_es, on="stem", how="inner")
    df = df.dropna(subset=["EDFrame", "ESFrame"]).copy()
    last = df["NumFrames"] - 1
    df["ED_in_range"] = (df["EDFrame"] >= 0) & (df["EDFrame"] <= last)
    df["ES_in_range"] = (df["ESFrame"] >= 0) & (df["ESFrame"] <= last)
    df["ED_before_ES"] = df["EDFrame"] < df["ESFrame"]
    df["Delta_frames_ES_minus_ED"] = df["ESFrame"] - df["EDFrame"]
    for c in INT_COLUMNS:
        df[c] = df[c].astype(int)
    return df.sort_values("ED_area_proxy", kind="mergesort").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--volume_tracings", type=Path, required=True,
                    help="EchoNet-Dynamic VolumeTracings.csv")
    ap.add_argument("--filelist", type=Path, required=True,
                    help="EchoNet-Dynamic FileList.csv")
    ap.add_argument("--out", type=Path, required=True, help="output CSV")
    args = ap.parse_args()

    df = build(pd.read_csv(args.volume_tracings), pd.read_csv(args.filelist))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} studies to {args.out}")


if __name__ == "__main__":
    main()
