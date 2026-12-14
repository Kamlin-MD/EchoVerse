"""Is the stitched latent curve a volume-time graph? Two independent checks.

Design record and pre-registered expectations: ``docs/volume_time_consilience.md``.
Inputs are produced by ``scripts/cache_dense_windows.py`` (GPU, per split) and
``scripts/segment_lv_area.py`` (GPU, EchoNet-Dynamic DeepLabV3). This script is
CPU-only.

For every configuration (frame stride x window step x aggregation) and study it
stitches the window curves onto the clip's frame axis
(:mod:`echoverse_mae.inference.stitch`) and measures:

Trajectory check — against the segmentation area curve A(f):
    r_pearson, r_spearman   within-study correlation of V(f) with A(f)
    lag, r_lag              lag (frames, +: A trails V) maximising r within ±max_lag
    r_null                  r of V_i against a *different* study's A_j (seeded
                            derangement) — the mismatched-study null
    r_intensity             |r| of the frame's mean pixel intensity with A(f) —
                            a trivial image statistic; |r| is generous to it
    spread_ml               mean across-window SD of the curve per frame — do
                            overlapping windows agree on the same frame?

Point check — against the traced ED/ES frames and their labelled volumes:
    v_ed, v_es              stitched curve at the annotated frames
    err_edv, err_esv        minus the labelled EDV / ESV (mL)
    ef_frames, err_ef       EF from the two point estimates, minus label EF
    ed_peak_offset          offset of the curve's local max within ±radius of
                            the traced ED frame (and min for ES); the same
                            offsets on A(f) are the segmentation yardstick

Amplitude, across studies:
    ef_range                (p95 - p5) / p95 of V — a clip-level ejection proxy
    fac_seg                 the same on A — fractional area change

Selection (VAL only, on the subset evaluable under every frame stride):
    trajectory config       highest median r_pearson
    point config            lowest MAE_EDV + MAE_ESV at the annotated frames
Each selected config is then evaluated once on TEST against the deployed-grid
reference (native stride, step 16, mean) and, for the point check, against the
reported soft-pooled prediction (``entropy_top3`` from the window-policy study).
The full TEST grid is written as a sensitivity table and is not used to choose.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.finetune_dataset import compute_span, get_stride  # noqa: E402
from echoverse_mae.inference.stitch import (  # noqa: E402
    best_lag_correlation,
    local_extremum_offset,
    pearson,
    spearman,
    stitch,
    subsample_starts,
    value_at,
)

REFERENCE = ("native", 16, "mean")
MEDIAN_Q = 2


def native_stride(T: int) -> int:
    """The stride the inference pipeline uses (generate_strided_windows)."""
    s = get_stride(T)
    return 1 if compute_span(s, 32) > T else s


def config_key(c) -> str:
    return f"s={c[0]}|step={c[1]}|{c[2]}"


def amplitude(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 8:
        return float("nan")
    hi, lo = np.percentile(x, 95), np.percentile(x, 5)
    return float((hi - lo) / hi) if hi > 0 else float("nan")


def study_rows(item, configs, max_lag, radius) -> List[Dict]:
    """All configs for one study. ``item`` carries paths and annotations."""
    stem, cache_path, area, area_null, ann = item
    z = np.load(cache_path)
    T = int(z["T"])
    a = area[:T].astype(np.float64)
    if a.size < T:  # AVI shorter than the npz: compare only shared frames
        a = np.concatenate([a, np.full(T - a.size, np.nan)])
    a_null = area_null.astype(np.float64)
    intensity = z["frame_mean_intensity"].astype(np.float64)
    r_int = abs(pearson(intensity, a))
    seg_ed = local_extremum_offset(a, ann["EDFrame"], radius, "max")
    seg_es = local_extremum_offset(a, ann["ESFrame"], radius, "min")
    fac = amplitude(a)

    rows = []
    for c in configs:
        s = native_stride(T) if c[0] == "native" else int(c[0])
        starts = z[f"s{s}_starts"] if f"s{s}_starts" in z else np.array([])
        base = {"stem": stem, "config": config_key(c), "frame_stride": str(c[0]),
                "step": c[1], "aggregation": c[2], "T": T, "s_used": s}
        if len(starts) == 0:
            rows.append({**base, "evaluable": False})
            continue
        keep = np.isin(starts, subsample_starts(starts, c[1]))
        out = stitch(z[f"s{s}_v_q_ml"][keep, MEDIAN_Q], starts[keep], s, T, c[2])
        v = out["v"]
        lag, r_lag = best_lag_correlation(v, a, max_lag)
        v_ed, ext_ed = value_at(v, ann["EDFrame"])
        v_es, ext_es = value_at(v, ann["ESFrame"])
        ef_frames = 100.0 * (v_ed - v_es) / v_ed if v_ed > 0 else np.nan
        rows.append({
            **base, "evaluable": True, "n_windows": int(keep.sum()),
            "frac_covered": float(np.isfinite(v).mean()),
            "r_pearson": pearson(v, a), "r_spearman": spearman(v, a),
            "lag": lag, "r_lag": r_lag, "r_null": pearson(v, a_null),
            "r_intensity": r_int,
            "spread_ml": float(np.nanmean(out["spread"])) if np.isfinite(out["spread"]).any() else np.nan,
            "v_ed": v_ed, "v_es": v_es, "ed_extrapolated": ext_ed, "es_extrapolated": ext_es,
            "err_edv": v_ed - ann["EDV"], "err_esv": v_es - ann["ESV"],
            "ef_frames": ef_frames, "err_ef": ef_frames - ann["EF"],
            "ed_peak_offset": local_extremum_offset(v, ann["EDFrame"], radius, "max"),
            "es_peak_offset": local_extremum_offset(v, ann["ESFrame"], radius, "min"),
            "seg_ed_peak_offset": seg_ed, "seg_es_peak_offset": seg_es,
            "ef_range": amplitude(v), "fac_seg": fac,
            "edv_true": ann["EDV"], "esv_true": ann["ESV"], "ef_true": ann["EF"],
        })
    return rows


def evaluate_split(cache_dir: Path, seg: Dict[str, np.ndarray], ann: pd.DataFrame,
                   configs, max_lag: int, radius: int, workers: int, seed: int) -> pd.DataFrame:
    stems = [s for s in ann.index if (cache_dir / "windows" / f"{s}.npz").exists() and s in seg]
    rng = np.random.default_rng(seed)
    # derangement: every study is paired with a different study's area curve
    perm = rng.permutation(len(stems))
    while len(stems) > 1 and np.any(perm == np.arange(len(stems))):
        perm = rng.permutation(len(stems))
    items = [(s, cache_dir / "windows" / f"{s}.npz", seg[s], seg[stems[perm[i]]],
              ann.loc[s].to_dict()) for i, s in enumerate(stems)]
    fn = partial(study_rows, configs=configs, max_lag=max_lag, radius=radius)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        chunks = list(ex.map(fn, items, chunksize=8))
    return pd.DataFrame([r for chunk in chunks for r in chunk])


def common_subset(df: pd.DataFrame) -> pd.DataFrame:
    ok = df.groupby("stem")["evaluable"].all()
    return df[df.stem.isin(ok[ok].index)]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    e = df[df.evaluable.astype(bool)]
    g = e.groupby("config")

    def q(col, p):
        return g[col].quantile(p)
    out = pd.DataFrame({
        "frame_stride": g.frame_stride.first(), "step": g.step.first(),
        "aggregation": g.aggregation.first(), "n": g.size(),
        "r_pearson_median": q("r_pearson", .5), "r_pearson_q25": q("r_pearson", .25),
        "r_pearson_q75": q("r_pearson", .75), "r_spearman_median": q("r_spearman", .5),
        "r_lag_median": q("r_lag", .5), "lag_median": q("lag", .5),
        "abs_lag_mean": g.lag.apply(lambda x: x.abs().mean()),
        "r_null_median": q("r_null", .5), "r_intensity_median": q("r_intensity", .5),
        "spread_ml_mean": g.spread_ml.mean(),
        "edv_mae": g.err_edv.apply(lambda x: x.abs().mean()), "edv_bias": g.err_edv.mean(),
        "esv_mae": g.err_esv.apply(lambda x: x.abs().mean()), "esv_bias": g.err_esv.mean(),
        "ef_mae": g.err_ef.apply(lambda x: x.abs().mean()), "ef_bias": g.err_ef.mean(),
        "ed_peak_offset_abs_median": g.ed_peak_offset.apply(lambda x: x.abs().median()),
        "es_peak_offset_abs_median": g.es_peak_offset.apply(lambda x: x.abs().median()),
        "seg_ed_peak_offset_abs_median": g.seg_ed_peak_offset.apply(lambda x: x.abs().median()),
        "seg_es_peak_offset_abs_median": g.seg_es_peak_offset.apply(lambda x: x.abs().median()),
        "corr_ef_range_vs_ef_true": g.apply(lambda d: d.ef_range.corr(d.ef_true)),
        "corr_ef_range_vs_fac_seg": g.apply(lambda d: d.ef_range.corr(d.fac_seg)),
        "frac_ed_or_es_extrapolated": g.apply(lambda d: (d.ed_extrapolated | d.es_extrapolated).mean()),
    })
    out["point_mae_sum"] = out.edv_mae + out.esv_mae
    return out.sort_values("r_pearson_median", ascending=False)


def paired_boot(a: np.ndarray, b: np.ndarray, stat, n_boot: int, seed: int) -> Tuple[float, float, float]:
    """stat(a) - stat(b) over paired studies, with a percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    point = stat(a) - stat(b)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_cache", required=True, type=Path)
    ap.add_argument("--test_cache", type=Path, default=None)
    ap.add_argument("--seg_dir", required=True, type=Path)
    ap.add_argument("--ed_es_csv", required=True, type=Path)
    ap.add_argument("--reported_val", type=Path, default=None,
                    help="window-policy policy_predictions.csv for VAL")
    ap.add_argument("--reported_test", type=Path, default=None)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--frame_strides", default="1,2,3,4,native")
    ap.add_argument("--steps", default="1,2,4,8,16,32")
    ap.add_argument("--aggregations", default="mean,taper,median")
    ap.add_argument("--max_lag", type=int, default=12)
    ap.add_argument("--peak_radius", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    strides = [x if x == "native" else int(x) for x in args.frame_strides.split(",")]
    configs = list(itertools.product(strides, [int(x) for x in args.steps.split(",")],
                                     args.aggregations.split(",")))
    if REFERENCE not in configs:
        configs.append(REFERENCE)
    seg = dict(np.load(args.seg_dir / "lv_area.npz"))
    ann = pd.read_csv(args.ed_es_csv)
    ann["stem"] = ann["stem"].astype(str)
    ann = ann.set_index("stem")[["NumFrames", "EDFrame", "ESFrame", "EDV", "ESV", "EF", "Split"]]

    report: Dict = {"configs": len(configs), "reference": config_key(REFERENCE)}
    frames = {}
    for split, cache in (("VAL", args.val_cache), ("TEST", args.test_cache)):
        if cache is None:
            continue
        a = ann[ann.Split == split]
        print(f"[{split}] evaluating {len(configs)} configs ...", flush=True)
        df = evaluate_split(cache, seg, a, configs, args.max_lag, args.peak_radius,
                            args.workers, args.seed)
        df.to_csv(args.out_dir / f"per_study_{split.lower()}.csv.gz", index=False)
        frames[split] = df
        cs = common_subset(df)
        summarise(df).to_csv(args.out_dir / f"summary_{split.lower()}_all_evaluable.csv")
        summarise(cs).to_csv(args.out_dir / f"summary_{split.lower()}_common.csv")
        report[f"{split}_n_studies"] = int(df.stem.nunique())
        report[f"{split}_n_common"] = int(cs.stem.nunique())

    # ---- selection on VAL (common subset) -----------------------------------
    sv = summarise(common_subset(frames["VAL"]))
    traj = sv.r_pearson_median.idxmax()
    point = sv.point_mae_sum.idxmin()
    report["selected_trajectory_config"] = traj
    report["selected_point_config"] = point
    report["val_r_pearson_median_range_over_grid"] = [float(sv.r_pearson_median.min()),
                                                      float(sv.r_pearson_median.max())]
    report["val_point_mae_sum_range_over_grid"] = [float(sv.point_mae_sum.min()),
                                                   float(sv.point_mae_sum.max())]
    print(f"selected on VAL: trajectory {traj}; point {point}")

    # ---- TEST: selected configs vs reference (and the reported prediction) --
    if "TEST" in frames:
        t = frames["TEST"]
        t = t[t.evaluable.astype(bool)]
        ref_key = config_key(REFERENCE)
        piv = {k: t[t.config == k].set_index("stem") for k in {traj, point, ref_key}}
        med = np.median
        mae = lambda x: np.mean(np.abs(x))  # noqa: E731
        res = {}
        for label, key in (("trajectory", traj), ("point", point), ("reference", ref_key)):
            d = piv[key]
            res[label] = {
                "config": key, "n": int(len(d)),
                "r_pearson_median": float(d.r_pearson.median()),
                "r_spearman_median": float(d.r_spearman.median()),
                "r_null_median": float(d.r_null.median()),
                "r_intensity_median": float(d.r_intensity.median()),
                "lag_median": float(d.lag.median()),
                "edv_mae": float(mae(d.err_edv)), "edv_bias": float(d.err_edv.mean()),
                "esv_mae": float(mae(d.err_esv)), "esv_bias": float(d.err_esv.mean()),
                "ef_mae": float(mae(d.err_ef)), "ef_bias": float(d.err_ef.mean()),
                "corr_ef_range_vs_ef_true": float(d.ef_range.corr(d.ef_true)),
                "corr_ef_range_vs_fac_seg": float(d.ef_range.corr(d.fac_seg)),
            }
            # vs null and vs intensity, same studies
            res[label]["r_minus_null_median"] = paired_boot(
                d.r_pearson.values, d.r_null.values, med, args.n_boot, args.seed)
            res[label]["r_minus_intensity_median"] = paired_boot(
                d.r_pearson.values, d.r_intensity.values, med, args.n_boot, args.seed)
        for label, key in (("trajectory", traj), ("point", point)):
            common = piv[key].index.intersection(piv[ref_key].index)
            a, b = piv[key].loc[common], piv[ref_key].loc[common]
            res[label]["vs_reference"] = {
                "r_pearson_median": paired_boot(a.r_pearson.values, b.r_pearson.values, med,
                                                args.n_boot, args.seed),
                "edv_mae": paired_boot(a.err_edv.values, b.err_edv.values, mae, args.n_boot, args.seed),
                "esv_mae": paired_boot(a.err_esv.values, b.err_esv.values, mae, args.n_boot, args.seed),
            }
        if args.reported_test and args.reported_test.exists():
            rp = pd.read_csv(args.reported_test)
            rp = rp[rp.policy == "entropy_top3"].assign(stem=lambda x: x.stem.astype(str)).set_index("stem")
            d = piv[point]
            common = d.index.intersection(rp.index)
            a, b = d.loc[common], rp.loc[common]
            res["point"]["vs_reported_soft_pooled"] = {
                "n": int(len(common)),
                "reported_edv_mae": float(mae(b.edv_error_ml)), "reported_esv_mae": float(mae(b.esv_error_ml)),
                "reported_ef_mae": float(mae(b.ef_error_pp)),
                "edv_mae": paired_boot(a.err_edv.values, b.edv_error_ml.values, mae, args.n_boot, args.seed),
                "esv_mae": paired_boot(a.err_esv.values, b.esv_error_ml.values, mae, args.n_boot, args.seed),
                "ef_mae": paired_boot(a.err_ef.values, b.ef_error_pp.values, mae, args.n_boot, args.seed),
            }
        report["TEST"] = res

    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (args.out_dir / "effective_config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
