"""Inference-stride ablation of the reported prediction, from the dense window cache.

Question: the volume-time consilience sweep found the full-clip trajectory
tracks the segmentation area best at frame stride 1. Should *prediction* also
decouple from the length-set training stride and use a VAL-chosen inference
stride? This script answers it without a forward pass: the cache from
``scripts/cache_dense_windows.py`` already holds every window's EDV/ESV
quantiles and selector concentration C at strides 1–4.

For each (frame stride, window step) the reported protocol is replayed exactly:
windows from frame 0 every ``step`` frames plus the last, even-aligned when the
stride is even (as ``generate_strided_windows``); top-three by C; volume
quantiles averaged; EF from the median volumes. ``native`` is the length-set
stride. ``native | 16`` is the reported configuration and reproduces the
manuscript's TEST EF MAE (4.600 here vs 4.596 published; the residual is the
duplicated-last-window case already disclosed).

Selection: lowest EF MAE on the VAL subset evaluable at every stride (clips
>= 125 frames). The selected config is compared with ``native | 16`` on TEST by
a paired bootstrap over studies. All other TEST cells are sensitivity only.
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
from echoverse_mae.inference.stitch import subsample_starts  # noqa: E402

MED = 2
REFERENCE = ("native", 16)


def native_stride(T: int) -> int:
    s = get_stride(T)
    return 1 if compute_span(s, 32) > T else s


def replay(cache_dir: Path, labels: pd.DataFrame, strides, steps) -> pd.DataFrame:
    rows = []
    for path in sorted((cache_dir / "windows").glob("*.npz")):
        stem = path.stem
        if stem not in labels.index:
            continue
        z = np.load(path)
        T = int(z["T"])
        edv_t, esv_t = labels.loc[stem, ["edv_ml", "esv_ml"]]
        ef_t = 100 * (1 - esv_t / edv_t)
        for sc in strides:
            s = native_stride(T) if sc == "native" else int(sc)
            starts = z[f"s{s}_starts"]
            if len(starts) == 0:
                continue
            for step in steps:
                sel = subsample_starts(starts, step)
                if s % 2 == 0:
                    sel = sorted({x - x % 2 for x in sel})
                keep = np.isin(starts, sel)
                c = z[f"s{s}_entropy"][keep]
                top = np.argsort(-c)[:3]
                edv = float(z[f"s{s}_edv_q_ml"][keep][top].mean(0)[MED])
                esv = float(z[f"s{s}_esv_q_ml"][keep][top].mean(0)[MED])
                ef = 100 * (1 - esv / edv)
                rows.append({"stem": stem, "frame_stride": str(sc), "step": step, "T": T,
                             "edv_err": edv - edv_t, "esv_err": esv - esv_t, "ef_err": ef - ef_t})
    return pd.DataFrame(rows)


def common(df: pd.DataFrame) -> pd.DataFrame:
    n = df.groupby("stem").size()
    return df[df.stem.isin(n[n == n.max()].index)]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["frame_stride", "step"])
    return pd.DataFrame({
        "n": g.size(),
        "ef_mae": g.ef_err.apply(lambda x: x.abs().mean()), "ef_bias": g.ef_err.mean(),
        "edv_mae": g.edv_err.apply(lambda x: x.abs().mean()), "edv_bias": g.edv_err.mean(),
        "esv_mae": g.esv_err.apply(lambda x: x.abs().mean()), "esv_bias": g.esv_err.mean(),
    })


def paired(df, a, b, col, n_boot, seed):
    x = df[(df.frame_stride == a[0]) & (df.step == a[1])].set_index("stem")[col].abs()
    y = df[(df.frame_stride == b[0]) & (df.step == b[1])].set_index("stem")[col].abs()
    idx = x.index.intersection(y.index)
    d = (x.loc[idx] - y.loc[idx]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(1)
    return {"n": int(d.size), "delta": float(d.mean()),
            "ci95": [float(v) for v in np.percentile(boots, [2.5, 97.5])]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_root", type=Path,
                    default=Path("outputs/paper/volume_time_consilience"))
    ap.add_argument("--manifest", type=Path, default=Path("manifests/echonet_labelled.csv"))
    ap.add_argument("--out_dir", type=Path,
                    default=Path("outputs/paper/volume_time_consilience/inference_stride"))
    ap.add_argument("--steps", default="4,8,16")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(args.manifest)
    labels["stem"] = labels.stem.astype(str)
    labels = labels.set_index("stem")
    strides = ["native", 1, 2, 3, 4]
    steps = [int(x) for x in args.steps.split(",")]
    report = {"reference": f"{REFERENCE[0]}|{REFERENCE[1]}"}
    frames = {}
    for split in ("val", "test"):
        df = replay(args.cache_root / f"cache_{split}", labels, strides, steps)
        df.to_csv(args.out_dir / f"per_study_{split}.csv.gz", index=False)
        summary(df).to_csv(args.out_dir / f"summary_{split}_all_evaluable.csv")
        summary(common(df)).to_csv(args.out_dir / f"summary_{split}_common.csv")
        frames[split] = df

    sv = summary(common(frames["val"]))
    best = sv.ef_mae.idxmin()
    report["selected_on_val"] = f"{best[0]}|{best[1]}"
    report["val_ef_mae_selected"] = float(sv.loc[best, "ef_mae"])
    report["val_ef_mae_reference"] = float(sv.loc[REFERENCE, "ef_mae"])
    st = summary(frames["test"])
    report["test_reference"] = st.loc[REFERENCE].to_dict()
    report["test_selected"] = st.loc[best].to_dict()
    for col in ("ef_err", "edv_err", "esv_err"):
        report[f"test_selected_minus_reference_{col}_abs"] = paired(
            frames["test"], best, REFERENCE, col, args.n_boot, args.seed)
    for s in ("1", "2", "3", "4"):
        report[f"test_s{s}_step16_minus_reference_ef_abs"] = paired(
            frames["test"], (s, 16), REFERENCE, "ef_err", args.n_boot, args.seed)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
