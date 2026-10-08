#!/usr/bin/env python3
"""Can a convex readout recover volumes from each arm's *frozen* features?

The pretraining ablation left one question open, and it is the question a
reviewer will ask first. Three non-echo arms collapsed to a constant volume
predictor (sd of predicted EDV 0.00-0.03 mL). Two explanations fit that
equally well:

  (a) the transferred features carry no per-study volume signal, or
  (b) the fixed schedule -- swept on a pretrained encoder -- cannot train
      those arms, and a constant is what an untrainable schedule also yields.

Nothing in the ablation separates them, because every arm went through the
same non-convex optimisation with the same warmup, LLRD and epoch budget. A
reviewer is entitled to read the collapse as an artefact of a pipeline tuned
around the echo-pretrained arm.

This settles it without training anything. The probe suite already cached each
arm's frozen chunk embeddings, so a ridge regression from those embeddings to
EDV and ESV can be fitted in closed form. Ridge has one hyperparameter, it is
selected here on a held-in validation split, and the problem is convex -- there
is no schedule, no warmup, no initialisation and no local minimum to blame. If
an arm's features support individualised volumes at all, ridge finds it. If
ridge also returns something near a constant, explanation (b) is not available:
the signal is not there to be optimised for.

Two diagnostics come with it:

``embedding spread``
    Mean pairwise cosine distance between studies' pooled embeddings, and the
    share of feature variance that is between-study rather than within. A dead
    or mis-transferred encoder emitting near-identical vectors would show here,
    which is the silent-transfer-defect hypothesis the design doc also left
    open.

``constant baseline``
    The fit-split mean, scored the same way. Every arm is compared against it,
    because "worse than predicting the mean" and "equal to predicting the mean"
    are different findings and the second is the one being tested for.

Two embedding sources, reported together because a conclusion that held for
only one of them would be a windowing artefact:

``--source probe_cache`` (default)
    The probe suite's own cache: phase-annotated studies on probe windowing,
    fit on ``fit``, penalty on ``inner_val``, reported on its ``val`` (205
    studies). Split discipline is the probe suite's, unchanged.

``--source encoded``
    ``scripts/encode_frozen_embeddings.py`` output: every study in each
    manifest split, on the evaluator's ``middle`` window. TRAIN is divided
    deterministically by a hash of the study id into fit and inner-validation,
    the penalty is selected on the latter, and results are reported on VAL
    *and* TEST. This puts the control on the same 1,277 TEST studies as the
    collapse it explains.

    python scripts/probe_frozen_volume_signal.py
    python scripts/probe_frozen_volume_signal.py --source encoded
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# The ablation's four arms, plus the three other transferred comparators for
# context. Named as the embedding cache names them.
ARMS: Dict[str, str] = {
    "echoverse_uniform_90": "EchoVerse uniform-90 (reported)",
    "echoverse_random": "Random initialisation",
    "videomae_base_k400_full": "VideoMAE-Base, Kinetics-400",
    "videomae_base_ssv2_full": "VideoMAE-Base, SSv2",
    "vivit_base_kinetics_full": "ViViT-Base, Kinetics",
    "vit_base_imagenet_full": "ViT-Base, ImageNet",
}
PROBE_SPLITS = ("fit", "inner_val", "val")
ALPHAS = np.logspace(-2, 6, 25)
INNER_VAL_FRAC = 0.15  # the probe suite's convention, reused so the two agree


def _inner_val_mask(stems: List[str], frac: float = INNER_VAL_FRAC) -> np.ndarray:
    """Deterministic fit/inner-val division of TRAIN, by hash of the study id.

    Hashing rather than sampling means every arm sees the same boundary without
    a shared random state, which is the property that makes arm-to-arm
    differences attributable to the encoder.
    """
    import hashlib

    keys = np.array([
        int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        for s in stems
    ])
    return keys < frac


def load_split(cache_dir: Path, arm: str, split: str) -> Optional[Dict]:
    """The one cached embedding file for (arm, split), or None."""
    matches = sorted(cache_dir.glob(f"{arm}__{split}__*.pt"))
    if not matches:
        return None
    if len(matches) > 1:
        raise SystemExit(
            f"{arm}/{split}: {len(matches)} cached embeddings; the hash suffix is "
            "supposed to make one file per configuration. Resolve before trusting a fit."
        )
    return torch.load(matches[0], map_location="cpu", weights_only=False)


def pool(z: torch.Tensor, how: str) -> np.ndarray:
    """Chunk embeddings [N, T, D] -> one vector per study."""
    arr = z.float().numpy()
    if how == "mean":
        return arr.mean(axis=1)
    if how == "mean_std":
        # Volume is plausibly carried by variation across the cycle as much as
        # by the average, so the richer pooling is reported beside the simple
        # one rather than chosen after the fact.
        return np.concatenate([arr.mean(axis=1), arr.std(axis=1)], axis=1)
    if how == "flat":
        return arr.reshape(arr.shape[0], -1)
    raise ValueError(how)


def embedding_spread(features: np.ndarray) -> Dict[str, float]:
    """Is the encoder emitting different vectors for different studies at all?"""
    normed = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    # Mean pairwise cosine distance, via the mean Gram entry; exact, no sampling.
    gram = normed @ normed.T
    n = gram.shape[0]
    off = (gram.sum() - np.trace(gram)) / (n * (n - 1))
    return {
        "mean_pairwise_cosine_distance": float(1.0 - off),
        "mean_feature_sd": float(features.std(axis=0).mean()),
        "feature_sd_over_mean_abs": float(
            features.std(axis=0).mean() / (np.abs(features).mean() + 1e-12)),
    }


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge on centred features with an intercept."""
    n, d = x.shape
    xtx = x.T @ x + alpha * np.eye(d)
    return np.linalg.solve(xtx, x.T @ y)


def score(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    finite = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[finite], pred[finite]
    sd = float(np.std(pred))
    out = {
        "mae_ml": float(np.mean(np.abs(pred - y))),
        "pred_sd_ml": sd,
        "bias_ml": float(np.mean(pred - y)),
    }
    # A constant predictor has no correlation to report, and numpy would emit a
    # warning and a nan rather than saying so.
    out["r"] = float(np.corrcoef(y, pred)[0, 1]) if sd > 1e-8 else float("nan")
    return out


def gather(cache_dir: Path, arm: str, source: str, labels: pd.DataFrame,
           how: str) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray],
                                       Dict[str, np.ndarray], List[str]]]:
    """Features, targets and per-study stems keyed by role, or None if absent.

    Roles are always ``fit``, ``inner_val`` and one or more evaluation splits.
    The two sources differ only in how those roles are obtained, which is why
    everything downstream is shared.
    """
    feats: Dict[str, np.ndarray] = {}
    targets: Dict[str, np.ndarray] = {}
    stems_by_role: Dict[str, List[str]] = {}

    def take(blob: Dict, role: str, mask: Optional[np.ndarray] = None) -> None:
        stems = [str(x) for x in blob["stems"]]
        rows = labels.reindex(stems)
        if rows[["edv_ml", "esv_ml"]].isna().any().any():
            raise SystemExit(f"{arm}/{role}: some stems have no volume label.")
        f = pool(blob["z"], how)
        y = rows[["edv_ml", "esv_ml"]].to_numpy(float)
        if mask is not None:
            f, y, stems = f[mask], y[mask], [s for s, m in zip(stems, mask) if m]
        feats[role], targets[role], stems_by_role[role] = f, y, stems

    if source == "probe_cache":
        blobs = {sp: load_split(cache_dir, arm, sp) for sp in PROBE_SPLITS}
        if any(b is None for b in blobs.values()):
            print(f"[skip] {arm}: no cached embeddings for "
                  f"{[sp for sp, b in blobs.items() if b is None]}")
            return None
        for sp, blob in blobs.items():
            take(blob, sp)
        evals = ["val"]
    else:
        blobs = {sp: load_split(cache_dir, arm, sp) for sp in ("train", "val", "test")}
        if blobs["train"] is None:
            print(f"[skip] {arm}: no encoded TRAIN embeddings")
            return None
        train_stems = [str(x) for x in blobs["train"]["stems"]]
        inner = _inner_val_mask(train_stems)
        take(blobs["train"], "fit", ~inner)
        take(blobs["train"], "inner_val", inner)
        evals = []
        for sp in ("val", "test"):
            if blobs[sp] is not None:
                take(blobs[sp], sp)
                evals.append(sp)
        if not evals:
            print(f"[skip] {arm}: encoded TRAIN present but no VAL or TEST")
            return None
    return feats, targets, stems_by_role, evals


def run_arm(cache_dir: Path, arm: str, labels: pd.DataFrame, how: str,
            source: str) -> Optional[Dict]:
    got = gather(cache_dir, arm, source, labels, how)
    if got is None:
        return None
    feats, targets, stems_by_role, evals = got

    mu = feats["fit"].mean(axis=0)
    sd = feats["fit"].std(axis=0) + 1e-8
    x = {role: (f - mu) / sd for role, f in feats.items()}

    result: Dict = {
        "arm": arm, "label": ARMS.get(arm, arm), "pooling": how, "source": source,
        "n_fit": len(x["fit"]), "n_inner_val": len(x["inner_val"]),
        "n_features": int(x["fit"].shape[1]),
        "eval_splits": evals,
        "embedding_spread": {sp: embedding_spread(feats[sp]) for sp in evals},
        "volumes": {},
    }

    for j, name in enumerate(("edv", "esv")):
        y_fit = targets["fit"][:, j]
        centre = float(y_fit.mean())
        chosen, best = None, np.inf
        for alpha in ALPHAS:
            w = ridge_fit(x["fit"], y_fit - centre, alpha)
            mae = float(np.mean(np.abs((x["inner_val"] @ w + centre)
                                       - targets["inner_val"][:, j])))
            if mae < best:
                best, chosen = mae, alpha
        w = ridge_fit(x["fit"], y_fit - centre, chosen)
        per_split = {}
        for sp in evals:
            entry = score(targets[sp][:, j], x[sp] @ w + centre)
            entry["n"] = int(len(x[sp]))
            entry["truth_sd_ml"] = float(np.std(targets[sp][:, j]))
            entry["constant_baseline_mae_ml"] = float(
                np.mean(np.abs(centre - targets[sp][:, j])))
            entry["mae_vs_constant_ml"] = (
                entry["mae_ml"] - entry["constant_baseline_mae_ml"])
            per_split[sp] = entry
        per_split["alpha"] = float(chosen)
        per_split["inner_val_mae_ml"] = best
        result["volumes"][name] = per_split
    return result


# Fine-tuned EchoNet TEST (EDV r, EDV s.d. in mL), held here as the comparison
# column and keyed by embedding-cache arm name. uniform_90 is the reported run
# (outputs/eval_prediction_test/uniform_90); the controls come from
# outputs/eval_pretraining_ablation.
FINETUNED_TEST = {
    "echoverse_uniform_90": (0.877, 37.19),
    "echoverse_random": (0.018, 0.00),
    "videomae_base_k400_full": (-0.061, 0.03),
    "videomae_base_ssv2_full": (0.078, 0.02),
}


def write_paper_table(frame: pd.DataFrame, path: Path, pooling: str) -> None:
    """The manuscript table: frozen ridge beside the fine-tuned result."""
    rows = frame[(frame.pooling == pooling) & (frame.split == "test")]
    if rows.empty:
        rows = frame[(frame.pooling == pooling) & (frame.split == "val")]
    if rows.empty:
        print("[paper_table] no TEST or VAL rows; nothing written")
        return
    split = rows.split.iloc[0]
    rows = rows.sort_values("edv_r", ascending=False)

    lines = [
        "<!-- tab_frozen_volume_probe -->",
        f"**Table V-A. Volume signal in the frozen representations.** Ridge "
        f"regression from each arm's frozen chunk embeddings to end-diastolic "
        f"volume, fitted on {int(rows.n_fit.iloc[0]):,} TRAIN studies with one "
        f"penalty selected on a held-in 15%, evaluated on EchoNet "
        f"{split.upper()} ({int(rows.n_eval.iloc[0]):,} studies). The objective "
        "is convex, so a failure here cannot be attributed to a schedule, an "
        "initialization or a local optimum. Cosine distance is the mean "
        "pairwise value between studies' pooled embeddings and measures how far "
        "the representation separates the cohort at all. \"Against constant\" "
        "is ridge MAE minus the MAE of predicting the fitted TRAIN mean; "
        "negative favours the features. The final column is the same arm after "
        "Phase 1 and Phase 2 on the same studies (Table V), for comparison.",
        "",
        "| Arm | Cosine distance | Frozen ridge *r* | Pred. sd (mL) | MAE (mL) | Against constant | Fine-tuned *r* / sd |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in rows.iterrows():
        ft = FINETUNED_TEST.get(r.arm)
        ft_cell = f"{ft[0]:.3f} / {ft[1]:.2f} mL" if ft and split == "test" else "—"
        lines.append(
            f"| {r.label} | {r.cos_dist:.3f} | {r.edv_r:.3f} | "
            f"{r.edv_pred_sd:.1f} | {r.edv_mae:.1f} | {r.edv_vs_const:+.1f} | {ft_cell} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path} ({len(rows)} rows, split={split}, pooling={pooling})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="probe_cache", choices=["probe_cache", "encoded"],
                    help="probe_cache: the probe suite's phase-annotated cache, "
                         "reported on its 205-study VAL. encoded: "
                         "encode_frozen_embeddings.py output, reported on full "
                         "VAL and TEST.")
    ap.add_argument("--cache_dir", type=Path, default=None,
                    help="Defaults to the directory matching --source.")
    ap.add_argument("--manifest", type=Path, default=REPO / "manifests/echonet_labelled.csv")
    ap.add_argument("--pooling", nargs="+", default=["mean", "mean_std"],
                    choices=["mean", "mean_std", "flat"],
                    help="Chunk pooling. Both defaults are reported; a result that "
                         "held for only one of them would be a pooling artefact.")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--out_dir", type=Path, default=REPO / "outputs/paper/frozen_volume_probe")
    ap.add_argument("--paper_table", type=Path, default=None,
                    help="Also write the manuscript table here, from the TEST rows "
                         "under the first --pooling. Emitting it from the script that "
                         "computes the numbers is what keeps the two in step.")
    ap.add_argument("--finetuned_json", type=Path,
                    default=REPO / "outputs/paper/pretraining_ablation/summary.json",
                    help="Ablation summary, for the fine-tuned column beside the "
                         "frozen one. Omitted from the table if absent.")
    args = ap.parse_args()

    if args.cache_dir is None:
        args.cache_dir = (REPO / "outputs/probe_results/embedding_cache"
                          if args.source == "probe_cache"
                          else REPO / "outputs/paper/frozen_volume_probe/embeddings")

    labels = pd.read_csv(args.manifest, dtype={"stem": str}).set_index("stem")
    rows: List[Dict] = []
    records: List[Dict] = []
    for how in args.pooling:
        print(f"\n=== pooling: {how} ({args.source}) ===")
        for arm in args.arms:
            res = run_arm(args.cache_dir, arm, labels, how, args.source)
            if res is None:
                continue
            records.append(res)
            for sp in res["eval_splits"]:
                edv, esv = res["volumes"]["edv"][sp], res["volumes"]["esv"][sp]
                rows.append({
                    "source": args.source, "pooling": how, "split": sp,
                    "arm": arm, "label": res["label"],
                    "n_fit": res["n_fit"], "n_eval": edv["n"],
                    "n_features": res["n_features"],
                    "cos_dist": res["embedding_spread"][sp]["mean_pairwise_cosine_distance"],
                    "edv_pred_sd": edv["pred_sd_ml"], "edv_r": edv["r"],
                    "edv_mae": edv["mae_ml"], "edv_vs_const": edv["mae_vs_constant_ml"],
                    "esv_pred_sd": esv["pred_sd_ml"], "esv_r": esv["r"],
                    "esv_mae": esv["mae_ml"], "esv_vs_const": esv["mae_vs_constant_ml"],
                })
                print(f"  {res['label']:<34} [{sp:<5}] cos-dist {rows[-1]['cos_dist']:.3f} | "
                      f"EDV r {edv['r']:.3f} sd {edv['pred_sd_ml']:5.1f} mL "
                      f"MAE {edv['mae_ml']:5.1f} ({edv['mae_vs_constant_ml']:+.1f} vs const) | "
                      f"ESV r {esv['r']:.3f} MAE {esv['mae_ml']:5.1f} "
                      f"({esv['mae_vs_constant_ml']:+.1f})")

    if not rows:
        raise SystemExit(f"no arms had usable embeddings under --source {args.source}")
    frame = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"frozen_volume_probe_{args.source}"
    frame.to_csv(args.out_dir / f"{stem}.csv", index=False)
    (args.out_dir / f"{stem}.json").write_text(
        json.dumps({"alphas": ALPHAS.tolist(), "source": args.source,
                    "inner_val_frac": INNER_VAL_FRAC,
                    "manifest": args.manifest.name, "records": records},
                   indent=2, default=str))

    print(f"\n=== summary ({args.source}; ridge on frozen embeddings) ===")
    show = ["pooling", "split", "label", "n_eval", "cos_dist", "edv_r",
            "edv_pred_sd", "edv_mae", "edv_vs_const", "esv_r", "esv_mae"]
    print(frame[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.paper_table:
        write_paper_table(frame, args.paper_table, args.pooling[0])
    print(f"\nwrote {args.out_dir}/{stem}.{{csv,json}}")
    print("\nedv_vs_const is ridge MAE minus the fit-mean-constant MAE: negative "
          "means the frozen features beat predicting the mean.")


if __name__ == "__main__":
    main()
