"""Rasterise EchoNet-Dynamic LV tracings into per-study 32-frame mask archives.

``eval_gsa_spatial.py --mask_dir`` scores attention against the left-ventricle
tracing. This script writes the archives it reads, one ``<stem>.npz`` per study:

    masks              uint8 (32, 112, 112); the traced cavity at the ED and ES
                       positions of the 32-frame resampled clip, zero elsewhere
    frame_ed, frame_es int64 scalars; ED/ES positions in the 32-frame clip
    frame_ed_original, int64 scalars; the traced frame indices in the source
    frame_es_original  video

The archives depend only on ``VolumeTracings.csv`` and the per-study frame
counts in ``FileList.csv``; no video pixels are read.

Pipeline
--------
1. Candidates. For each study with at least two traced frames and at least 32
   frames, take the first and last traced frames and keep the study if both lie
   within ``--tau`` frames of the uniform 32-frame sampling
   ``floor(linspace(0, F-1, 32))``.
2. Selection. Draw ``--n_select`` candidates with
   ``DataFrame.sample(random_state=--seed)``. On the public EchoNet-Dynamic
   release there are exactly 3,734 candidates, so the defaults keep all of them.
3. Rasterisation. Each traced frame's rows are flattened in file order into the
   point sequence (X1,Y1),(X2,Y2),... , truncated to int32 and filled with
   ``cv2.fillPoly`` on a 112x112 grid. Studies with other than exactly two traced
   frames, or an empty mask, are skipped.
4. Phase. The frame with the larger filled area is ED, the other ES (on a tie
   the later frame is ED).
5. Resampling. With ``pos = linspace(0, F-1, 32)``, a traced frame ``f`` maps to
   ``argmin |pos - f|``. If ED and ES map to the same position, the ES mask is
   the one kept there.

Steps 3-5 reproduce the polygon convention of the original probe pipeline,
which differs from the Simpson's-discs reconstruction ``eval_gsa_spatial.py``
applies when given ``--tracings``.

Example
-------
    python scripts/build_tracing_masks.py \
      --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
      --filelist        data/echonet_dynamic/FileList.csv \
      --out_dir         data/echonet_dynamic_probe_masks_npz
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

N_FRAMES = 32
SIZE = 112


def uniform_sample_indices(num_frames: int, n: int = N_FRAMES) -> Optional[np.ndarray]:
    if num_frames < n:
        return None
    return np.floor(np.linspace(0, num_frames - 1, n)).astype(int)


def load_tracings(path: Path) -> pd.DataFrame:
    vt = pd.read_csv(path)
    vt = vt.rename(columns={"FileName": "Filename", "Frame": "FrameIdx"})
    vt["Filename"] = vt["Filename"].str.replace(".avi", "", regex=False)
    return vt


def load_filelist(path: Path) -> pd.DataFrame:
    fl = pd.read_csv(path)
    fl = fl.rename(columns={"FileName": "Filename", "NumberOfFrames": "NumFrames"})
    fl["Filename"] = fl["Filename"].str.replace(".avi", "", regex=False)
    return fl.dropna(subset=["NumFrames"])


def candidate_table(filelist: pd.DataFrame, vt: pd.DataFrame,
                    n_frames: int = N_FRAMES, tau: int = 1) -> pd.DataFrame:
    """Studies whose first and last traced frames lie within ``tau`` of the sampling."""
    traced = vt.groupby("Filename")["FrameIdx"].apply(lambda s: sorted(set(map(int, s))))
    traced = traced[traced.apply(len) >= 2]
    ends = pd.DataFrame({"Filename": traced.index,
                         "ES_Frame": [f[0] for f in traced],
                         "ED_Frame": [f[-1] for f in traced]})
    df = filelist.merge(ends, on="Filename")
    rows = []
    for r in df.itertuples(index=False):
        F = int(r.NumFrames)
        sampled = uniform_sample_indices(F, n_frames)
        if sampled is None:
            continue
        ed, es = int(r.ED_Frame), int(r.ES_Frame)
        if (np.abs(sampled - ed).min() <= tau) and (np.abs(sampled - es).min() <= tau):
            rows.append({"Filename": r.Filename, "NumFrames": F})
    return pd.DataFrame(rows, columns=["Filename", "NumFrames"])


def polygon_mask(coords: pd.DataFrame, shape: Tuple[int, int] = (SIZE, SIZE)) -> np.ndarray:
    pts = coords[["X1", "Y1", "X2", "Y2"]].to_numpy().reshape(-1, 2).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def study_masks(tracings: pd.DataFrame, num_frames: int,
                n_frames: int = N_FRAMES) -> Optional[Dict[str, np.ndarray]]:
    """Archive contents for one study, or None if its tracings are unusable."""
    frames = sorted(tracings["FrameIdx"].unique())
    if len(frames) != 2:
        return None
    fa, fb = (int(f) for f in frames)
    ma = polygon_mask(tracings[tracings["FrameIdx"] == fa])
    mb = polygon_mask(tracings[tracings["FrameIdx"] == fb])
    aa, ab = int(ma.sum()), int(mb.sum())
    if aa == 0 or ab == 0:
        return None
    if aa > ab:
        (m_ed, f_ed), (m_es, f_es) = (ma, fa), (mb, fb)
    else:
        (m_ed, f_ed), (m_es, f_es) = (mb, fb), (ma, fa)
    pos = np.linspace(0, num_frames - 1, n_frames)
    t_ed = int(np.argmin(np.abs(pos - f_ed)))
    t_es = int(np.argmin(np.abs(pos - f_es)))
    masks = np.zeros((n_frames,) + m_ed.shape, dtype=np.uint8)
    masks[t_ed] = m_ed
    masks[t_es] = m_es
    return {"masks": masks,
            "frame_ed": np.int64(t_ed), "frame_es": np.int64(t_es),
            "frame_ed_original": np.int64(f_ed), "frame_es_original": np.int64(f_es)}


def build(volume_tracings: Path, filelist: Path, out_dir: Path,
          n_select: int = 3734, seed: int = 42, tau: int = 1) -> List[str]:
    vt = load_tracings(volume_tracings)
    cand = candidate_table(load_filelist(filelist), vt, N_FRAMES, tau)
    selected = cand.sample(n=min(n_select, len(cand)), random_state=seed)
    by_study = dict(tuple(vt.groupby("Filename", sort=False)))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for r in selected.itertuples(index=False):
        tr = by_study.get(r.Filename)
        if tr is None:
            continue
        arrays = study_masks(tr, int(r.NumFrames))
        if arrays is None:
            continue
        np.savez_compressed(out_dir / f"{r.Filename}.npz", **arrays)
        written.append(r.Filename)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--volume_tracings", type=Path, required=True,
                    help="EchoNet-Dynamic VolumeTracings.csv.")
    ap.add_argument("--filelist", type=Path, required=True,
                    help="EchoNet-Dynamic FileList.csv (frame counts, row order).")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n_select", type=int, default=3734,
                    help="Candidates drawn before rasterisation.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=int, default=1,
                    help="Candidate tolerance, in frames, to the 32-frame sampling.")
    args = ap.parse_args()
    written = build(args.volume_tracings, args.filelist, args.out_dir,
                    args.n_select, args.seed, args.tau)
    print(f"wrote {len(written)} archives to {args.out_dir}")


if __name__ == "__main__":
    main()
