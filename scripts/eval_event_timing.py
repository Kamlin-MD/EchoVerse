"""ED/ES event timing from the stitched latent curve, under the LMP protocol.

The correlation with segmented area (``eval_volume_time_consilience.py``) shows
the stitched curve has the right *shape*. This script asks the clinically
legible question that shape implies: does the curve put end-diastole and
end-systole at the frames a human traced, and by how many milliseconds does it
miss?

Protocol, matched to Latent Motion Profiling (Yang et al., MICCAI 2025,
arXiv:2507.05154), the closest published work: an unsupervised latent-trajectory
phase detector evaluated on the same EchoNet-Dynamic TEST split.
  * events are detected on the full-length curve, with no window or tolerance;
  * ED = local maxima, ES = local minima (largest cavity, smallest cavity);
  * each traced ED (ES) frame is matched to the temporally closest detected ED
    (ES) event; the score is the MAE in frames, plus ms. LMP converts with the
    dataset constant 19.42 ms/frame, so that is reported for comparability,
    next to each video's own frame interval.

Additions, so the number cannot be gamed and has a yardstick:
  * the detector's only free parameter (relative prominence, as a fraction of
    the curve's range: ``cycles.find_extrema``) is selected on VAL, not TEST.
    Nearest-event matching rewards over-detection, so events per second are
    reported next to the segmentation's;
  * the identical detector, separately tuned on VAL, is run on EchoNet-Dynamic's
    segmented LV area. That is the yardstick: a supervised segmentation model's
    own timing against the same traced frames;
  * signed errors (prediction minus traced; negative = early) give direction;
  * one ED and one ES per cycle: same-type events at least 0.7 of a cycle
    apart, with the cycle length estimated from each source's own
    autocorrelation. This stops ripple detection from buying a low MAE
    (see ``events``, which also records the two looser rules rejected first).

Turning points on the clip boundary are not events (the clip edge, not the
heart, decides them) and are excluded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.finetune_dataset import compute_span, get_stride  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402
from echoverse_mae.inference.stitch import stitch, subsample_starts  # noqa: E402

LMP_MS_PER_FRAME = 19.42
PROM_GRID = (0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30)


def parse_config(key: str):
    s, step, agg = key.split("|")
    s = s.split("=")[1]
    return (s if s == "native" else int(s)), int(step.split("=")[1]), agg


def stitched(z, cfg):
    T = int(z["T"])
    s = cfg[0]
    if s == "native":
        s = get_stride(T)
        s = 1 if compute_span(s, 32) > T else s
    starts = z[f"s{s}_starts"]
    if len(starts) == 0:
        return None
    keep = np.isin(starts, subsample_starts(starts, cfg[1]))
    return stitch(z[f"s{s}_v_q_ml"][keep, 2], starts[keep], s, T, cfg[2])["v"]


HR_RANGE_BPM = (30.0, 180.0)   # admissible cycle lengths for the period estimate
SPACING_FRAC = 0.7             # same-type events >= 0.7 cycle apart


def cycle_period(seg: np.ndarray, fps: float) -> float:
    """Cycle length in frames, from the signal's own autocorrelation.

    The first autocorrelation peak inside the 30–180 bpm band. It is
    label-free, and each source (curve or segmentation) supplies its own, so
    neither borrows the other's rhythm. Falls back to 1 s at 50 fps
    equivalents if no peak is found.
    """
    x = seg - np.linspace(seg[0], seg[-1], seg.size)        # remove linear drift
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[x.size - 1:]
    ac = ac / ac[0] if ac[0] > 0 else ac
    lo = int(np.floor(fps * 60.0 / HR_RANGE_BPM[1]))
    hi = min(x.size - 2, int(np.ceil(fps * 60.0 / HR_RANGE_BPM[0])))
    if hi <= lo + 1:
        return float(fps)
    peaks, _ = find_peaks(ac[lo:hi + 1])
    return float(lo + peaks[0]) if peaks.size else float(fps)


def events(curve: np.ndarray, frac: float, fps: float):
    """(ED frames, ES frames) on the finite span of ``curve``: one of each per cycle.

    Peaks (ED) and troughs (ES) need a prominence of at least ``frac`` of the
    curve's range, and must lie at least ``SPACING_FRAC`` of a cycle from the
    previous event of the same type. The cycle length comes from the source's
    own autocorrelation (``cycle_period``). Two looser rules were tried first
    and rejected, both because nearest-event matching rewards over-detection.
    With no spacing, the segmentation yields ~14 events/s and a meaningless
    1.6-frame MAE. With a fixed 0.3 s refractory it still yields ~4.7 events/s,
    about two per beat (diastasis notches, the atrial kick). find_peaks never
    returns the clip's end points, so boundary turning points are excluded.
    """
    idx = np.flatnonzero(np.isfinite(curve))
    if idx.size < 8:
        return np.array([]), np.array([])
    lo, hi = idx[0], idx[-1]
    seg = curve[lo:hi + 1]
    prom = frac * float(seg.max() - seg.min())
    dist = max(1, int(round(SPACING_FRAC * cycle_period(seg, fps))))
    ed, _ = find_peaks(seg, prominence=prom if prom > 0 else None, distance=dist)
    es, _ = find_peaks(-seg, prominence=prom if prom > 0 else None, distance=dist)
    return lo + ed, lo + es


def nearest(found: np.ndarray, target: int):
    if found.size == 0:
        return np.nan
    return float(found[np.argmin(np.abs(found - target))] - target)


def score(cache: Path, seg_npz, ann: pd.DataFrame, fps: pd.Series, cfgs) -> pd.DataFrame:
    rows = []
    for stem, a in ann.iterrows():
        p = cache / "windows" / f"{stem}.npz"
        if not p.exists() or stem not in seg_npz:
            continue
        z = np.load(p)
        T = int(z["T"])
        area = seg_npz[stem][:T].astype(float)
        sources = {"seg": area}
        for key, cfg in cfgs.items():
            v = stitched(z, cfg)
            if v is not None:
                sources[key] = v
        for src, curve in sources.items():
            f = float(fps.get(stem, 50.0))
            for frac in PROM_GRID:
                ed, es = events(curve, frac, f)
                rows.append({"stem": stem, "source": src, "prom": frac, "T": T,
                             "fps": float(fps.get(stem, np.nan)),
                             "ed_err": nearest(ed, int(a.EDFrame)),
                             "es_err": nearest(es, int(a.ESFrame)),
                             "events_per_s": (ed.size + es.size) / (T / float(fps.get(stem, 50.0)))})
    return pd.DataFrame(rows)


def boot_mae(x, n_boot, seed):
    x = np.abs(x[np.isfinite(x)])
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, x.size, (n_boot, x.size))].mean(1)
    return [float(x.mean()), *[float(v) for v in np.percentile(b, [2.5, 97.5])]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("outputs/paper/volume_time_consilience"))
    ap.add_argument("--ed_es_csv", type=Path,
                    default=Path("data/echonet_dynamic/echonet_ed_es_with_filelist.csv"))
    ap.add_argument("--filelist", type=Path, default=Path("data/echonet_dynamic/FileList.csv"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.root / "event_timing"
    out.mkdir(parents=True, exist_ok=True)

    rep = json.loads((args.root / "eval/report.json").read_text())
    cfgs = {"selected": parse_config(rep["selected_trajectory_config"]),
            "inference_geometry": parse_config(rep["reference"])}
    seg = np.load(args.root / "seg/lv_area.npz")
    seg = {k: seg[k] for k in seg.files}
    ann = pd.read_csv(args.ed_es_csv).set_index("stem")
    fl = pd.read_csv(args.filelist)
    fps = fl.assign(stem=fl.FileName.str.replace(".avi", "", regex=False)).set_index("stem").FPS

    frames = {}
    for split in ("VAL", "TEST"):
        df = score(args.root / f"cache_{split.lower()}", seg, ann[ann.Split == split], fps, cfgs)
        df.to_csv(out / f"per_study_{split.lower()}.csv.gz", index=False)
        frames[split] = df

    v = frames["VAL"]
    sel = (v.assign(m=(v.ed_err.abs() + v.es_err.abs()) / 2)
           .groupby(["source", "prom"]).m.mean().unstack())
    sel.to_csv(out / "val_prominence_sweep.csv")
    chosen = sel.idxmin(axis=1).to_dict()
    report = {"protocol": "LMP (arXiv:2507.05154): nearest detected event over full clip, MAE",
              "prominence_selected_on_val": chosen, "configs": rep["selected_trajectory_config"]}

    t = frames["TEST"]
    res = {}
    for src, frac in chosen.items():
        d = t[(t.source == src) & (t.prom == frac)]
        r = {"n": int(len(d)), "prominence": frac,
             "events_per_s_median": float(d.events_per_s.median())}
        for ev in ("ed", "es"):
            e = d[f"{ev}_err"].to_numpy()
            ms = e * 1000.0 / d.fps.to_numpy()
            r[f"{ev}_mae_frames"] = boot_mae(e, args.n_boot, args.seed)
            r[f"{ev}_mae_ms_lmp_constant"] = float(np.nanmean(np.abs(e)) * LMP_MS_PER_FRAME)
            r[f"{ev}_mae_ms_own_fps"] = float(np.nanmean(np.abs(ms)))
            r[f"{ev}_signed_mean_frames"] = float(np.nanmean(e))
            r[f"{ev}_signed_median_frames"] = float(np.nanmedian(e))
            r[f"{ev}_signed_q05_q25_q75_q95_ms"] = [float(x) for x in np.nanpercentile(ms, [5, 25, 75, 95])]
            r[f"{ev}_signed_median_ms"] = float(np.nanmedian(ms))
            for k in (1, 2, 3):
                r[f"{ev}_within_{k}_frames"] = float(np.nanmean(np.abs(e) <= k))
            r[f"{ev}_missing"] = int(np.isnan(e).sum())
        res[src] = r
    # paired: curve minus segmentation, per event, on TEST
    for src in cfgs:
        a = t[(t.source == src) & (t.prom == chosen[src])].set_index("stem")
        b = t[(t.source == "seg") & (t.prom == chosen["seg"])].set_index("stem")
        idx = a.index.intersection(b.index)
        for ev in ("ed", "es"):
            dd = (a.loc[idx, f"{ev}_err"].abs() - b.loc[idx, f"{ev}_err"].abs()).to_numpy()
            dd = dd[np.isfinite(dd)]
            rng = np.random.default_rng(args.seed)
            bb = dd[rng.integers(0, dd.size, (args.n_boot, dd.size))].mean(1)
            res[src][f"{ev}_mae_minus_seg_frames"] = [float(dd.mean()),
                                                       *[float(x) for x in np.percentile(bb, [2.5, 97.5])]]
    report["TEST"] = res
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
