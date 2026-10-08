"""
Evaluate curve/MIL quantile model (latent volume-time representation vector -> soft extrema -> EDV/ESV quantiles).

Outputs:
- predictions.csv       (EDV/ESV quantiles + optional curve summaries + provenance columns)
- curves.npz            (optional full v_latent_q curve + pooling weights, denormalized)
- metrics.json          (metrics + the provenance block)
- run_provenance.json   (manifest hash, split/fold, row count, seed, config,
                         checkpoint hash, code version, split-isolation result)

Split selection
---------------
Labelled evaluation requires ``--split`` (or ``--fold``). Rows are selected from a
manifest; TRAIN membership is then re-derived from the same manifest and the run
aborts before writing if any evaluated record is in it.

``--inference_only`` performs label-free prediction, where ``--split`` is optional.

Signed bias
-----------
``metrics.json`` records ``edv_bias_ml``, ``esv_bias_ml`` and ``ef_bias_pp`` under
the convention ``prediction - reference``, each with a percentile bootstrap 95%
confidence interval. Absolute error alone cannot separate systematic
underestimation from systematic overestimation, which is the quantity of interest
under distribution shift. See docs/distribution_shift_bias.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Resolve `echoverse_mae` from this repository's src/ before anything installed
# site-wide. An editable install elsewhere on the machine would otherwise shadow
# it, and the run would quietly execute a different copy of the code than the
# one this checkout records in its provenance.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.utils.normalization import ZScoreNorm
from echoverse_mae.metrics.proper_scoring import (
    crps_from_quantiles, wis_from_quantiles,
    sharpness_from_quantiles, dispersion_from_quantiles,
)
from echoverse_mae.metrics.bias import (
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_BOOTSTRAP,
    bias_with_ci,
)
from echoverse_mae.data.eval_dataset import NPZEvalDataset, NPZWindowedEvalDataset
from echoverse_mae.inference.windows import compute_entropy_score, generate_strided_windows
from echoverse_mae.inference.curves import pack_window_curves
from echoverse_mae.models.loading import load_readout_model
from echoverse_mae.data.manifest import (
    DatasetManifest,
    assert_disjoint_from_training,
    assert_untouched_by_selection,
    load_manifest,
)
from echoverse_mae.utils.provenance import RunProvenance, provenance_columns



# --------------------------
# Utilities
# --------------------------

def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_norms(norms_path: Path) -> Tuple[Optional[ZScoreNorm], Optional[ZScoreNorm], Optional[ZScoreNorm]]:
    """
    Backwards-compatible norms loader.

    Returns:
      (edv_norm, esv_norm, vol_norm)

    For VT/MIL we expect vol_norm, but we allow legacy norms too.
    """
    norms = torch.load(norms_path, map_location="cpu")

    edv_norm = None
    esv_norm = None
    vol_norm = None

    if "vol_norm" in norms:
        vol_norm = ZScoreNorm(**norms["vol_norm"])

    if "edv_norm" in norms and "esv_norm" in norms:
        edv_norm = ZScoreNorm(**norms["edv_norm"])
        esv_norm = ZScoreNorm(**norms["esv_norm"])

    if vol_norm is None and (edv_norm is None or esv_norm is None):
        raise ValueError(
            f"norms.pt at {norms_path} missing required keys. "
            f"Found keys: {list(norms.keys())}. "
            f"Expected either ['vol_norm'] or ['edv_norm','esv_norm']."
        )

    return edv_norm, esv_norm, vol_norm


def interval_cov_width(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(y)
    y = y[ok]; lo = lo[ok]; hi = hi[ok]
    cov = float(np.mean((y >= lo) & (y <= hi)))
    width = float(np.mean(hi - lo))
    return cov, width


def add_signed_bias_metrics(
    metrics: Dict[str, Any],
    edv_pred: np.ndarray,
    edv_true: np.ndarray,
    esv_pred: np.ndarray,
    esv_true: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> None:
    """Record signed bias for EDV, ESV and EF, in place.

    MAE cannot distinguish systematic underestimation from systematic
    overestimation, which is the distinction of interest under distribution
    shift. The convention is ``mean(prediction - reference)``: negative means the
    model underestimates the reference the evaluated manifest carries.

    EDV and ESV bias are in millilitres. EF bias is in percentage points, from
    the median EDV/ESV predictions rather than a separate EF head. Confidence
    intervals are percentile bootstrap over records; ``n_bootstrap=0`` reports
    point estimates only. See docs/distribution_shift_bias.md.
    """
    ef_pred = (edv_pred - esv_pred) / (edv_pred + 1e-8)
    ef_true = (edv_true - esv_true) / (edv_true + 1e-8)

    targets = (
        ("edv_bias_ml", edv_pred, edv_true, 1.0),
        ("esv_bias_ml", esv_pred, esv_true, 1.0),
        ("ef_bias_pp", ef_pred, ef_true, 100.0),
    )
    for key, pred, ref, scale in targets:
        result = bias_with_ci(
            pred, ref, scale=scale,
            n_bootstrap=max(1, int(n_bootstrap)), seed=int(seed),
        )
        metrics[key] = result["bias"]
        if n_bootstrap > 0:
            metrics[f"{key}_ci95_lo"] = result["ci95_lo"]
            metrics[f"{key}_ci95_hi"] = result["ci95_hi"]

    metrics["bias_sign_convention"] = "prediction - reference"
    metrics["bias_bootstrap_resamples"] = int(n_bootstrap)
    metrics["bias_bootstrap_seed"] = int(seed)


def sample_correlated_edv_esv(
    edv_q: np.ndarray,
    esv_q: np.ndarray,
    taus: np.ndarray,
    n: int = 1000,
    rho: float = 0.8,
    clamp_min: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gaussian copula sampling:
    correlated normals -> uniforms -> inverse-CDF sampling from quantiles.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    N = edv_q.shape[0]
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float32)
    z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=(N, n)).astype(np.float32)

    # normal CDF -> uniform
    from scipy.stats import norm
    u_edv = norm.cdf(z[:, :, 0]).astype(np.float32)
    u_esv = norm.cdf(z[:, :, 1]).astype(np.float32)

    edv_samp = np.empty((N, n), dtype=np.float32)
    esv_samp = np.empty((N, n), dtype=np.float32)
    for i in range(N):
        edv_samp[i] = np.interp(u_edv[i], taus, edv_q[i]).astype(np.float32)
        esv_samp[i] = np.interp(u_esv[i], taus, esv_q[i]).astype(np.float32)

    # constraints
    edv_samp = np.maximum(edv_samp, clamp_min)
    esv_samp = np.maximum(esv_samp, clamp_min)
    esv_samp = np.minimum(esv_samp, edv_samp)
    return edv_samp, esv_samp


def find_tau_index(taus: np.ndarray, t: float) -> int:
    idx = np.where(np.isclose(taus, t))[0]
    if len(idx) != 1:
        raise ValueError(f"tau={t} not found in taus={taus.tolist()}")
    return int(idx[0])


# --------------------------
# Entropy windowing utilities
# --------------------------

@torch.inference_mode()
def _build_provenance(
    args: argparse.Namespace,
    seed: int,
    manifest: DatasetManifest,
    ckpt_path: Path,
    norms_path: Path,
) -> RunProvenance:
    """Assemble the evaluation provenance record."""
    return (
        RunProvenance(
            stage="eval_curve_mil",
            seed=seed,
            effective_config={
                "window": args.window,
                "taus": [float(x) for x in args.taus.split(",")],
                "alpha": float(args.alpha),
                "rho": float(args.rho),
                "ef_samples": int(args.ef_samples),
                "batch_size": int(args.batch_size),
                "inference_only": bool(args.inference_only),
                "entropy_position_stride": int(args.entropy_position_stride),
                "entropy_top_k": int(args.entropy_top_k),
                "max_files": args.max_files,
                "allow_train_split": bool(args.allow_train_split),
            },
        )
        .with_dataset(manifest.provenance())
        .with_checkpoint(ckpt_path, role="model")
        .with_checkpoint(norms_path, role="norms")
    )


def _finalise_outputs(
    provenance: RunProvenance,
    manifest: DatasetManifest,
    pred_df: pd.DataFrame,
    metrics: Dict[str, Any],
    out_dir: Path,
    inference_only: bool,
    allow_train_split: bool,
    require_patient_isolation: bool = False,
) -> Dict[str, Any]:
    """Run the split-isolation check and stamp provenance onto the outputs.

    Called after all predictions exist so the check sees the records actually
    scored. Raises before any file is written if isolation fails.
    """
    evaluated_stems = pred_df["stem"].astype(str).tolist()

    if not inference_only and not allow_train_split:
        # A TEST estimate has to be clean of both uses of a label. TRAIN is the
        # gradient set; VAL chose the epoch. Checking only the first passes a
        # run that selected its checkpoint on the very records it is scoring,
        # which is what nested cross-validation exists to prevent, so the
        # stronger check is what a TEST split gets. VAL and TRAIN selections
        # keep the narrower one -- a validation score is *meant* to be measured
        # on the selection set.
        if manifest.split == "TEST":
            isolation = assert_untouched_by_selection(
                manifest, evaluated_stems,
                require_patient_isolation=require_patient_isolation,
            )
        else:
            isolation = assert_disjoint_from_training(manifest, evaluated_stems)
    else:
        reason = "inference_only" if inference_only else "--allow_train_split"
        isolation = {
            "split_isolation_checked": False,
            "reason": f"skipped ({reason}); output is not a held-out result",
        }
    provenance.add(split_isolation=isolation, n_evaluated_rows=len(evaluated_stems))

    if len(evaluated_stems) != manifest.n_rows:
        raise RuntimeError(
            f"Scored {len(evaluated_stems)} records but the manifest selection has "
            f"{manifest.n_rows}. Resolve the discrepancy before using these metrics."
        )

    record = provenance.to_dict()
    prov_cols = provenance_columns(record)
    for col, value in prov_cols.items():
        pred_df[col] = value

    metrics["provenance"] = {
        "dataset": record["dataset"],
        "checkpoint": record["checkpoint"],
        "code": record["code"],
        "seed": record["seed"],
        "split_isolation": isolation,
    }

    provenance_path = provenance.write(out_dir)
    print(f"[provenance] {provenance_path}")
    return metrics


def run_entropy_window_eval(
    model: torch.nn.Module,
    vol_norm: ZScoreNorm,
    npz_dir: Path,
    manifest: DatasetManifest,
    out_dir: Path,
    taus: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    med_idx: int,
    provenance_base: RunProvenance,
) -> Dict[str, Any]:
    """
    Run entropy-guided sliding window evaluation.
    
    For each video:
    1. Generate strided windows using physiology-aware temporal stride
    2. Run inference on all windows (batched)
    3. Score each window by selector entropy
    4. Select top-k windows by entropy score
    5. Ensemble predictions by averaging quantiles
    
    Returns metrics dict.
    """
    use_amp = (device.type == "cuda")

    # Rows scored here are exactly the manifest selection recorded in provenance.
    rows = manifest.rows
    stems = rows["stem"].astype(str).tolist()
    if "edv_ml" in rows.columns and "esv_ml" in rows.columns:
        edv_vals = rows["edv_ml"].to_numpy()
        esv_vals = rows["esv_ml"].to_numpy()
    else:
        edv_vals = np.full(len(rows), np.nan)
        esv_vals = np.full(len(rows), np.nan)

    absent = [s for s in stems if not (npz_dir / f"{s}.npz").exists()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} of {len(stems)} manifest records have no NPZ under {npz_dir} "
            f"(e.g. {absent[:5]})."
        )

    # Accumulators
    results = []
    n_total = 0
    n_valid = 0

    print(f"[Entropy Windowing] position_stride={args.entropy_position_stride}, top_k={args.entropy_top_k}")

    for i, (stem, edv_true, esv_true) in enumerate(tqdm(zip(stems, edv_vals, esv_vals), total=len(stems), desc="Entropy eval")):
        npz_path = npz_dir / f"{stem}.npz"

        n_total += 1
        
        # Load video (support both "video" and "frames" keys)
        z = np.load(npz_path)
        if "video" in z:
            video = z["video"]  # (T, H, W, 1) or (T, H, W)
        elif "frames" in z:
            video = z["frames"]  # MIMIC format
        else:
            raise KeyError(f"npz file {npz_path} has neither 'video' nor 'frames' key. Keys: {list(z.keys())}")
        
        # Ensure 4D: (T, H, W, C)
        if video.ndim == 3:
            video = video[..., np.newaxis]
        
        T, H, W, C = video.shape
        
        # Spatial preprocessing: resize/pad to 112x112 AND normalize pixels to [0,1]
        # Always call to handle pixel normalization (uint8 → float32 [0,1])
        from echoverse_mae.data.eval_dataset import preprocess_video_spatial
        video = preprocess_video_spatial(video, target_size=112)

        # Short-clip fallback: zero-pad to 32 frames (consistent with training / NPZEvalDataset)
        if T < 32:
            pad_v = np.zeros((32 - T, 112, 112, 1), dtype=video.dtype)
            video = np.concatenate([video, pad_v], axis=0)
            T = 32

        # Generate windows
        windows = generate_strided_windows(T, L=32, position_stride=args.entropy_position_stride)
        if len(windows) == 0:
            continue
        
        temporal_stride = windows[0][1]
        
        # Process all windows in batches
        window_results = []  # List of (edv_q, esv_q, w_ed, w_es, start, entropy_score)
        batch_size = args.entropy_batch_size
        
        for batch_start in range(0, len(windows), batch_size):
            batch_windows = windows[batch_start:batch_start + batch_size]
            
            # Prepare batch tensor
            batch_clips = []
            for start, ts, indices in batch_windows:
                clip = video[indices]  # (32, 112, 112, 1)
                clip_t = torch.from_numpy(clip).permute(3, 0, 1, 2).contiguous().float()  # (1, 32, 112, 112)
                batch_clips.append(clip_t)
            
            batch_tensor = torch.stack(batch_clips, dim=0).to(device)  # (B, 1, 32, 112, 112)
            
            # inference_mode is required: without it the forward pass builds an
            # autograd graph, the .numpy() calls below raise, and activations are
            # retained for every window.
            with torch.inference_mode():
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        out = model(batch_tensor)
                else:
                    out = model(batch_tensor)

                # Cast to float32 so AMP half-precision does not propagate into
                # the accumulated statistics.
                edv_q_batch = out["edv_q"].float().cpu().numpy()  # (B, Q)
                esv_q_batch = out["esv_q"].float().cpu().numpy()  # (B, Q)
                w_ed_batch = out.get("w_ed", None)  # (B, Q, T)
                w_es_batch = out.get("w_es", None)  # (B, Q, T)
                # The latent volume-time vector itself, kept only when it is
                # going to be written out: it is (B, Q, T) per window and there
                # are tens of windows per study.
                v_q_batch = out.get("v_q", None) if args.save_curves else None

                if w_ed_batch is not None:
                    w_ed_batch = w_ed_batch.float().cpu().numpy()
                if w_es_batch is not None:
                    w_es_batch = w_es_batch.float().cpu().numpy()
                if v_q_batch is not None:
                    v_q_batch = v_q_batch.float().cpu().numpy()
            
            # Score each window
            for j, (start, ts, indices) in enumerate(batch_windows):
                edv_q = edv_q_batch[j]
                esv_q = esv_q_batch[j]
                w_ed = w_ed_batch[j] if w_ed_batch is not None else None
                w_es = w_es_batch[j] if w_es_batch is not None else None
                
                # Compute entropy score with components (no edge penalty by default)
                if w_ed is not None and w_es is not None:
                    entropy_score, h_ed_norm, h_es_norm = compute_entropy_score(
                        w_ed, w_es, med_idx, return_components=True
                    )
                    p_best_ed = float(w_ed[med_idx].max())
                    p_best_es = float(w_es[med_idx].max())
                else:
                    entropy_score, h_ed_norm, h_es_norm = 0.0, 1.0, 1.0  # max entropy = unknown
                    p_best_ed, p_best_es = float('nan'), float('nan')
                
                window_results.append({
                    "start": start,
                    "edv_q": edv_q,
                    "esv_q": esv_q,
                    "v_q": v_q_batch[j] if v_q_batch is not None else None,
                    "w_ed": w_ed,
                    "w_es": w_es,
                    "entropy_score": entropy_score,
                    "h_ed_norm": h_ed_norm,
                    "h_es_norm": h_es_norm,
                    "p_best_ed": p_best_ed,
                    "p_best_es": p_best_es,
                })
        
        # --- Temporal posterior: inter-window prediction variance (all windows) ---
        # Denormalise per-window medians to mL before computing variance
        all_edv_med_ml = np.array([vol_norm.decode(w["edv_q"])[med_idx] for w in window_results])  # (N_win,)
        all_esv_med_ml = np.array([vol_norm.decode(w["esv_q"])[med_idx] for w in window_results])  # (N_win,)
        
        edv_temporal_std = float(np.std(all_edv_med_ml, ddof=1)) if len(all_edv_med_ml) > 1 else 0.0
        esv_temporal_std = float(np.std(all_esv_med_ml, ddof=1)) if len(all_esv_med_ml) > 1 else 0.0
        edv_temporal_mean = float(np.mean(all_edv_med_ml))
        esv_temporal_mean = float(np.mean(all_esv_med_ml))
        edv_temporal_range = float(np.ptp(all_edv_med_ml))
        esv_temporal_range = float(np.ptp(all_esv_med_ml))
        
        # Select top-k by entropy score
        window_results.sort(key=lambda x: x["entropy_score"], reverse=True)
        top_k_windows = window_results[:args.entropy_top_k]
        
        # Ensemble predictions
        edv_q_stack = np.stack([w["edv_q"] for w in top_k_windows], axis=0)  # (k, Q)
        esv_q_stack = np.stack([w["esv_q"] for w in top_k_windows], axis=0)  # (k, Q)
        
        edv_q_final = np.mean(edv_q_stack, axis=0)  # (Q,)
        esv_q_final = np.mean(esv_q_stack, axis=0)  # (Q,)
        
        # Denormalize
        edv_q_ml = vol_norm.decode(edv_q_final)
        esv_q_ml = vol_norm.decode(esv_q_final)

        v_latent_q_ml_row = None
        w_ed_row = None
        w_es_row = None
        window_curves = None
        if args.save_curves and top_k_windows[0].get("v_q") is not None:
            v_latent_q_ml_row = vol_norm.decode(
                np.mean(np.stack([w["v_q"] for w in top_k_windows], axis=0), axis=0))
            if top_k_windows[0].get("w_ed") is not None:
                window_curves = pack_window_curves(
                    top_k_windows, temporal_stride, args.entropy_top_k, vol_norm.decode
                )
                w_ed_row = np.mean(
                    np.stack([w["w_ed"] for w in top_k_windows], axis=0), axis=0)
                w_es_row = np.mean(
                    np.stack([w["w_es"] for w in top_k_windows], axis=0), axis=0)
        
        # Store result
        has_gt = np.isfinite(edv_true) and np.isfinite(esv_true)
        if has_gt:
            n_valid += 1
        
        # Extract entropy from best (first) window in top-k
        best_h_ed_norm = top_k_windows[0]["h_ed_norm"]
        best_h_es_norm = top_k_windows[0]["h_es_norm"]
        best_entropy_score = top_k_windows[0]["entropy_score"]
        best_p_best_ed = top_k_windows[0]["p_best_ed"]
        best_p_best_es = top_k_windows[0]["p_best_es"]
        
        # Mean entropy across top-k (for ensemble uncertainty)
        mean_h_ed_norm = np.mean([w["h_ed_norm"] for w in top_k_windows])
        mean_h_es_norm = np.mean([w["h_es_norm"] for w in top_k_windows])
        
        results.append({
            "stem": stem,
            "edv_true_ml": float(edv_true) if has_gt else np.nan,
            "esv_true_ml": float(esv_true) if has_gt else np.nan,
            "has_gt": has_gt,
            "edv_q_ml": edv_q_ml,
            "esv_q_ml": esv_q_ml,
            "v_latent_q_ml": v_latent_q_ml_row,
            "w_ed_topk": w_ed_row,
            "w_es_topk": w_es_row,
            "window_curves": window_curves,
            "T_original": T,
            "temporal_stride": temporal_stride,
            "num_windows": len(windows),
            "top_k_starts": [w["start"] for w in top_k_windows],
            "top_k_scores": [w["entropy_score"] for w in top_k_windows],
            # Entropy metrics for calibration analysis
            "best_entropy_score": best_entropy_score,
            "best_h_ed_norm": best_h_ed_norm,
            "best_h_es_norm": best_h_es_norm,
            "mean_h_ed_norm": mean_h_ed_norm,
            "mean_h_es_norm": mean_h_es_norm,
            # Phase-selection certainty: argmax weight of best window selector
            "p_best_ed50": best_p_best_ed,
            "p_best_es50": best_p_best_es,
            # Temporal posterior: inter-window prediction variance
            "edv_temporal_std": edv_temporal_std,
            "esv_temporal_std": esv_temporal_std,
            "edv_temporal_mean": edv_temporal_mean,
            "esv_temporal_mean": esv_temporal_mean,
            "edv_temporal_range": edv_temporal_range,
            "esv_temporal_range": esv_temporal_range,
        })
    
    print(f"Valid samples: {n_valid} / {n_total}")
    
    # Stack results
    if len(results) == 0:
        raise RuntimeError("No valid results from entropy evaluation")
    
    stems_all = [r["stem"] for r in results]
    has_gt_all = np.array([r["has_gt"] for r in results], dtype=bool)
    edv_true = np.array([r["edv_true_ml"] for r in results], dtype=np.float32)
    esv_true = np.array([r["esv_true_ml"] for r in results], dtype=np.float32)
    edv_q_ml = np.stack([r["edv_q_ml"] for r in results], axis=0)  # (N, Q)
    esv_q_ml = np.stack([r["esv_q_ml"] for r in results], axis=0)  # (N, Q)
    
    # Compute GT-free sharpness/dispersion metrics (always available)
    edv_sharpness = sharpness_from_quantiles(edv_q_ml, taus)
    esv_sharpness = sharpness_from_quantiles(esv_q_ml, taus)
    edv_dispersion = dispersion_from_quantiles(edv_q_ml, taus)
    esv_dispersion = dispersion_from_quantiles(esv_q_ml, taus)
    
    # Build predictions.csv
    pred_df = pd.DataFrame({"stem": stems_all, "edv_true_ml": edv_true, "esv_true_ml": esv_true})
    pred_df["has_gt"] = has_gt_all
    
    for qi, tau in enumerate(taus):
        pred_df[f"edv_q{tau:.2f}_ml"] = edv_q_ml[:, qi]
        pred_df[f"esv_q{tau:.2f}_ml"] = esv_q_ml[:, qi]
    
    # Add per-sample sharpness/dispersion (GT-free uncertainty estimates)
    # Use .get() with fallback in case taus don't include required quantiles
    if "sharpness_90_per_sample" in edv_sharpness:
        pred_df["edv_sharpness_90"] = edv_sharpness["sharpness_90_per_sample"]
        pred_df["esv_sharpness_90"] = esv_sharpness["sharpness_90_per_sample"]
    if "sharpness_50_per_sample" in edv_sharpness:
        pred_df["edv_sharpness_50"] = edv_sharpness["sharpness_50_per_sample"]
        pred_df["esv_sharpness_50"] = esv_sharpness["sharpness_50_per_sample"]
    if "rel_dispersion_90" in edv_dispersion:
        pred_df["edv_rel_dispersion"] = edv_dispersion["rel_dispersion_90"]
        pred_df["esv_rel_dispersion"] = esv_dispersion["rel_dispersion_90"]
    
    # Add entropy-based uncertainty metrics (from selector attention)
    pred_df["entropy_score"] = [r["best_entropy_score"] for r in results]
    pred_df["H_ed50_norm"] = [r["best_h_ed_norm"] for r in results]
    pred_df["H_es50_norm"] = [r["best_h_es_norm"] for r in results]
    pred_df["H_ed50_norm_mean"] = [r["mean_h_ed_norm"] for r in results]
    pred_df["H_es50_norm_mean"] = [r["mean_h_es_norm"] for r in results]
    pred_df["p_best_ed50"] = [r["p_best_ed50"] for r in results]
    pred_df["p_best_es50"] = [r["p_best_es50"] for r in results]
    
    # Temporal posterior: inter-window prediction variance (epistemic proxy)
    pred_df["edv_temporal_std"] = [r["edv_temporal_std"] for r in results]
    pred_df["esv_temporal_std"] = [r["esv_temporal_std"] for r in results]
    pred_df["edv_temporal_mean"] = [r["edv_temporal_mean"] for r in results]
    pred_df["esv_temporal_mean"] = [r["esv_temporal_mean"] for r in results]
    pred_df["edv_temporal_range"] = [r["edv_temporal_range"] for r in results]
    pred_df["esv_temporal_range"] = [r["esv_temporal_range"] for r in results]
    
    # Add entropy windowing metadata
    pred_df["window"] = "entropy"
    pred_df["position_stride"] = args.entropy_position_stride
    pred_df["top_k"] = args.entropy_top_k
    pred_df["T_original"] = [r["T_original"] for r in results]
    pred_df["temporal_stride"] = [r["temporal_stride"] for r in results]
    pred_df["num_windows"] = [r["num_windows"] for r in results]
    
    # Compute metrics
    metrics: Dict[str, Any] = {
        "window": "entropy",
        "position_stride": args.entropy_position_stride,
        "top_k": args.entropy_top_k,
        "n_valid": n_valid,
        "n_total": n_total,
        "inference_only": getattr(args, "inference_only", False),
    }
    
    # GT-free sharpness/dispersion metrics (always computed if taus include required quantiles)
    if "sharpness_90" in edv_sharpness:
        metrics["edv_sharpness_90"] = float(edv_sharpness["sharpness_90"])
        metrics["esv_sharpness_90"] = float(esv_sharpness["sharpness_90"])
    if "sharpness_50" in edv_sharpness:
        metrics["edv_sharpness_50"] = float(edv_sharpness["sharpness_50"])
        metrics["esv_sharpness_50"] = float(esv_sharpness["sharpness_50"])
    if "rel_dispersion_90_mean" in edv_dispersion:
        metrics["edv_rel_dispersion_90"] = float(edv_dispersion["rel_dispersion_90_mean"])
        metrics["esv_rel_dispersion_90"] = float(esv_dispersion["rel_dispersion_90_mean"])
    
    # Temporal posterior: aggregate inter-window prediction variance (epistemic proxy)
    edv_tstd = np.array([r["edv_temporal_std"] for r in results], dtype=np.float32)
    esv_tstd = np.array([r["esv_temporal_std"] for r in results], dtype=np.float32)
    metrics["edv_temporal_std_mean"] = float(np.mean(edv_tstd))
    metrics["edv_temporal_std_median"] = float(np.median(edv_tstd))
    metrics["esv_temporal_std_mean"] = float(np.mean(esv_tstd))
    metrics["esv_temporal_std_median"] = float(np.median(esv_tstd))
    # Ratio of temporal std to PI width (between-window / within-window uncertainty)
    if "sharpness_90_per_sample" in edv_sharpness:
        edv_w90_arr = edv_sharpness["sharpness_90_per_sample"]
        esv_w90_arr = esv_sharpness["sharpness_90_per_sample"]
        edv_ratio = edv_tstd / (edv_w90_arr + 1e-8)
        esv_ratio = esv_tstd / (esv_w90_arr + 1e-8)
        metrics["edv_temporal_ratio_mean"] = float(np.mean(edv_ratio))
        metrics["esv_temporal_ratio_mean"] = float(np.mean(esv_ratio))
    
    # GT-requiring metrics (skip in inference_only mode or if no valid GT)
    if n_valid > 0 and not getattr(args, 'inference_only', False):
        # Filter to samples with GT for GT-requiring metrics
        gt_mask = has_gt_all
        edv_true_gt = edv_true[gt_mask]
        esv_true_gt = esv_true[gt_mask]
        edv_q_ml_gt = edv_q_ml[gt_mask]
        esv_q_ml_gt = esv_q_ml[gt_mask]
        
        metrics["crps_edv_ml"] = float(crps_from_quantiles(edv_true_gt, edv_q_ml_gt, taus))
        metrics["crps_esv_ml"] = float(crps_from_quantiles(esv_true_gt, esv_q_ml_gt, taus))
        metrics["wis_edv_ml"] = float(wis_from_quantiles(edv_true_gt, edv_q_ml_gt, taus))
        metrics["wis_esv_ml"] = float(wis_from_quantiles(esv_true_gt, esv_q_ml_gt, taus))
        
        # Normalized CRPS
        std_for_norm = float(vol_norm.std)
        metrics["crps_norm"] = float(0.5 * (metrics["crps_edv_ml"] / (std_for_norm + 1e-8) +
                                            metrics["crps_esv_ml"] / (std_for_norm + 1e-8)))
        
        # MAE on median
        edv50 = edv_q_ml_gt[:, med_idx]
        esv50 = esv_q_ml_gt[:, med_idx]
        metrics["edv_mae_ml"] = float(np.mean(np.abs(edv50 - edv_true_gt)))
        metrics["esv_mae_ml"] = float(np.mean(np.abs(esv50 - esv_true_gt)))
        
        ef_pred = (edv50 - esv50) / (edv50 + 1e-8)
        ef_true_gt = (edv_true_gt - esv_true_gt) / (edv_true_gt + 1e-8)
        metrics["ef_mae"] = float(np.mean(np.abs(ef_pred - ef_true_gt)))

        # Signed bias: direction of the error, which MAE above discards.
        add_signed_bias_metrics(
            metrics,
            edv_pred=edv50, edv_true=edv_true_gt,
            esv_pred=esv50, esv_true=esv_true_gt,
            n_bootstrap=getattr(args, "bias_bootstrap", DEFAULT_N_BOOTSTRAP),
            seed=getattr(args, "bias_seed", DEFAULT_BOOTSTRAP_SEED),
        )
        
        # Coverage
        i25, i75 = find_tau_index(taus, 0.25), find_tau_index(taus, 0.75)
        i05, i95 = find_tau_index(taus, 0.05), find_tau_index(taus, 0.95)
        
        cov, w = interval_cov_width(edv_true_gt, edv_q_ml_gt[:, i25], edv_q_ml_gt[:, i75])
        metrics["edv_cov50"], metrics["edv_w50"] = cov, w
        cov, w = interval_cov_width(edv_true_gt, edv_q_ml_gt[:, i05], edv_q_ml_gt[:, i95])
        metrics["edv_cov90"], metrics["edv_w90"] = cov, w
        
        cov, w = interval_cov_width(esv_true_gt, esv_q_ml_gt[:, i25], esv_q_ml_gt[:, i75])
        metrics["esv_cov50"], metrics["esv_w50"] = cov, w
        cov, w = interval_cov_width(esv_true_gt, esv_q_ml_gt[:, i05], esv_q_ml_gt[:, i95])
        metrics["esv_cov90"], metrics["esv_w90"] = cov, w
        
        # EF via copula sampling
        rng = np.random.default_rng(42)
        edv_s, esv_s = sample_correlated_edv_esv(edv_q_ml_gt, esv_q_ml_gt, taus, n=args.ef_samples, rho=args.rho, rng=rng)
        ef_s = (edv_s - esv_s) / (edv_s + 1e-8)
        ef_q = np.quantile(ef_s, taus, axis=1).T.astype(np.float32)
        
        metrics["ef_crps"] = float(crps_from_quantiles(ef_true_gt, ef_q, taus))
        
        # --- Temporal posterior validation: correlation with prediction error ---
        from scipy.stats import spearmanr
        edv_tstd_gt = np.array([r["edv_temporal_std"] for r in results], dtype=np.float32)[gt_mask]
        esv_tstd_gt = np.array([r["esv_temporal_std"] for r in results], dtype=np.float32)[gt_mask]
        edv_abs_err = np.abs(edv50 - edv_true_gt)
        esv_abs_err = np.abs(esv50 - esv_true_gt)
        
        # Test 1: Spearman correlation of temporal_std with absolute error
        rho_edv, p_edv = spearmanr(edv_tstd_gt, edv_abs_err)
        rho_esv, p_esv = spearmanr(esv_tstd_gt, esv_abs_err)
        metrics["edv_temporal_std_vs_error_rho"] = float(rho_edv)
        metrics["edv_temporal_std_vs_error_p"] = float(p_edv)
        metrics["esv_temporal_std_vs_error_rho"] = float(rho_esv)
        metrics["esv_temporal_std_vs_error_p"] = float(p_esv)
        
        # Test 2: Partial correlation — temporal_std vs error, controlling for w90
        if "sharpness_90_per_sample" in edv_sharpness:
            edv_w90_gt = edv_sharpness["sharpness_90_per_sample"][gt_mask]
            esv_w90_gt = esv_sharpness["sharpness_90_per_sample"][gt_mask]
            
            def _partial_spearman(x, y, z):
                """Partial Spearman correlation of x with y, controlling for z."""
                rho_xy, _ = spearmanr(x, y)
                rho_xz, _ = spearmanr(x, z)
                rho_yz, _ = spearmanr(y, z)
                num = rho_xy - rho_xz * rho_yz
                den = np.sqrt((1 - rho_xz**2) * (1 - rho_yz**2))
                return num / (den + 1e-12)
            
            metrics["edv_temporal_std_vs_error_partial_rho"] = float(
                _partial_spearman(edv_tstd_gt, edv_abs_err, edv_w90_gt)
            )
            metrics["esv_temporal_std_vs_error_partial_rho"] = float(
                _partial_spearman(esv_tstd_gt, esv_abs_err, esv_w90_gt)
            )
    else:
        print("Inference-only mode or no valid GT: skipping GT-requiring metrics (CRPS, WIS, MAE, coverage)")
    
    # Runs before any file is written, so a leaked evaluation produces no outputs.
    metrics = _finalise_outputs(
        provenance=provenance_base,
        manifest=manifest,
        pred_df=pred_df,
        metrics=metrics,
        out_dir=out_dir,
        inference_only=bool(getattr(args, "inference_only", False)),
        allow_train_split=bool(getattr(args, "allow_train_split", False)),
        require_patient_isolation=bool(getattr(args, "require_patient_isolation", False)),
    )

    pred_csv = out_dir / "predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print("Saved:", pred_csv)

    # curves.npz, under the entropy protocol. The curve, the selector weights
    # and the windows they came from, so a temporal figure can be drawn from the
    # same forward passes the reported metrics came from.
    if args.save_curves:
        curve_rows = [r for r in results if r.get("v_latent_q_ml") is not None]
        if not curve_rows:
            raise RuntimeError(
                "--save_curves was requested but the model returned no 'v_q'. "
                "Set model.return_pool_weights and check the checkpoint's head."
            )
        if len(curve_rows) != len(results):
            print(f"[WARN] curves for {len(curve_rows)}/{len(results)} studies")
        payload = {
            "stem": np.array([r["stem"] for r in curve_rows]),
            "curve_schema_version": np.array([2]),
            "aggregate_curve_semantics": np.array([
                "unaligned mean by window-relative chunk; not a single-window MIL curve"
            ]),
            "taus": taus,
            "med_idx": np.array([med_idx]),
            "v_latent_q_ml": np.stack([r["v_latent_q_ml"] for r in curve_rows]),
            # A short clip can admit fewer than top_k windows, so the starts are
            # padded to a rectangular array rather than left ragged; -1 marks a
            # slot that does not exist.
            "top_k_starts": np.array([
                r["top_k_starts"] + [-1] * (args.entropy_top_k - len(r["top_k_starts"]))
                for r in curve_rows
            ], dtype=np.int64),
            "temporal_stride": np.array([r["temporal_stride"] for r in curve_rows]),
            "T_original": np.array([r["T_original"] for r in curve_rows]),
        }
        if curve_rows[0].get("w_ed_topk") is not None:
            payload["w_ed"] = np.stack([r["w_ed_topk"] for r in curve_rows])
            payload["w_es"] = np.stack([r["w_es_topk"] for r in curve_rows])
        if all(row.get("window_curves") is not None for row in curve_rows):
            for key in curve_rows[0]["window_curves"]:
                payload[key] = np.stack([row["window_curves"][key] for row in curve_rows])
        npz_path = out_dir / "curves.npz"
        np.savez_compressed(npz_path, **payload)
        print("Saved:", npz_path)

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", metrics_path)
    print("Metrics:", {k: v for k, v in metrics.items() if k != "provenance"})

    return metrics


# --------------------------
# Model loading
# --------------------------

# --------------------------
# Main
# --------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--norms", type=str, required=True)

    ap.add_argument("--npz_dir", type=str, required=True)
    ap.add_argument("--manifest", type=str, required=True,
                    help="Explicit manifest CSV (stem/FileName, EDV, ESV, split[, fold, patient_id]). "
                         "See scripts/build_manifest.py and DATA_AND_MODEL_AVAILABILITY.md.")
    ap.add_argument("--split", type=str, default=None,
                    choices=["TRAIN", "VAL", "TEST"],
                    help="Split to evaluate. Required for labelled evaluation; optional "
                         "with --inference_only.")
    ap.add_argument("--fold", type=int, default=None,
                    help="Cross-validation fold. With --fold, the split is derived from the "
                         "manifest's 'fold' column (fold==k is VAL, the rest TRAIN).")
    ap.add_argument("--require_patient_isolation", action="store_true",
                    help="On a TEST split, refuse to write if any scored patient also "
                         "appears in TRAIN or VAL. Off by default because a manifest "
                         "with a group column need not have patient-disjoint splits; "
                         "the overlap is recorded in provenance either way. Pass it "
                         "whenever the result is reported as patient-independent.")
    ap.add_argument("--allow_train_split", action="store_true",
                    help="Permit --split TRAIN, for a training-fit diagnostic. Required "
                         "because a TRAIN result is not held-out.")

    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--max_files", type=int, default=None)
    
    # Windowing: use full-length videos with temporal sampling
    ap.add_argument("--window", type=str, default=None, choices=["start", "middle", "end", "entropy"],
                    help="Temporal window for evaluation, required for the full-length clips "
                         "scripts/preprocess_to_npz.py produces. 'entropy' is the reported "
                         "protocol (sliding windows, top-k by selector entropy); 'middle' is the "
                         "compute-matched single-window baseline. Omitting it selects a path that "
                         "requires externally pre-cropped 32-frame clips and is not the "
                         "reproduction path.")
    
    # Entropy windowing parameters (only used when --window entropy)
    ap.add_argument("--entropy_position_stride", type=int, default=16,
                    help="Position stride for entropy sliding windows (default 16 = ~6 windows/video).")
    ap.add_argument("--entropy_top_k", type=int, default=3,
                    help="Top-k windows to ensemble by entropy (default 3).")
    ap.add_argument("--entropy_batch_size", type=int, default=8,
                    help="Batch size for entropy window inference (default 8).")
    ap.add_argument("--disable_entropy_edge_penalty", action="store_true",
                    help="Disable edge penalty in entropy scoring (default: disabled, pure entropy).")

    ap.add_argument("--taus", type=str, default="0.05,0.25,0.5,0.75,0.95")
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--ef_samples", type=int, default=2000)

    # Signed bias (prediction - reference) with a percentile bootstrap CI.
    # See docs/distribution_shift_bias.md.
    ap.add_argument("--bias_bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP,
                    help="Bootstrap resamples for the signed-bias confidence intervals. "
                         "0 reports the point estimates without intervals.")
    ap.add_argument("--bias_seed", type=int, default=DEFAULT_BOOTSTRAP_SEED,
                    help="Seed for the signed-bias bootstrap, so an interval is reproducible.")
    
    # Inference mode (skip GT-requiring metrics)
    ap.add_argument("--inference_only", action="store_true",
                    help="Inference mode: skip GT-requiring metrics (CRPS, WIS, coverage). "
                         "Outputs predictions.csv with sharpness/dispersion columns only.")

    # curve saving
    ap.add_argument("--save_curves", action="store_true", help="Save curves.npz with v_latent_q_ml and optional pooling weights.")
    ap.add_argument("--save_curve_csv", action="store_true", help="Also append v_latent_q (median) as columns v50_t00.. to predictions.csv.")

    # Quantile indexing for median (for MAE/diagnostics)
    ap.add_argument("--median_q_idx", type=int, default=None, 
                    help="Quantile index to use as median for selector diagnostics (default: infer from taus or Q//2).")
    ap.add_argument("--topk", type=int, default=3, 
                    help="Top-k chunks for concentration diagnostics.")
    
    # Alpha (soft-extremum selection temperature) - defaults to 12.0 for sharp selection
    ap.add_argument("--alpha", type=float, default=12.0,
                    help="Alpha for soft-extremum pooling; higher is sharper selection. The default matches the value the Phase-2 models were trained under.")

    args = ap.parse_args()
    repo_root = resolve_repo_root()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    ckpt_path = (repo_root / args.ckpt).resolve()
    norms_path = (repo_root / args.norms).resolve()
    npz_dir = (repo_root / args.npz_dir).resolve()
    manifest_path = (repo_root / args.manifest).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Labelled evaluation requires a named split.
    labelled = not args.inference_only
    if labelled and args.split is None and args.fold is None:
        ap.error(
            "labelled evaluation requires --split {TEST|VAL|TRAIN}, optionally with --fold. "
            "Use --inference_only for label-free prediction."
        )
    if labelled and args.split == "TRAIN" and not args.allow_train_split:
        ap.error(
            "--split TRAIN scores training rows and is not a held-out result. "
            "Pass --allow_train_split for a training-fit diagnostic."
        )

    effective_split = args.split
    if effective_split is None and args.fold is not None:
        # A fold with no explicit split means that fold's held-out partition.
        effective_split = "VAL"
        print(f"[split] --fold {args.fold} given without --split; evaluating the fold's VAL partition")

    manifest = load_manifest(
        manifest_path,
        split=effective_split,
        fold=args.fold,
        require_labels=labelled,
        max_rows=args.max_files,
    )
    print(
        f"[manifest] {manifest_path.name} sha256={manifest.sha256[:12]}... "
        f"split={manifest.split} fold={manifest.fold} rows={manifest.n_rows}"
    )
    if manifest.n_groups is None:
        print(
            "[manifest] no group column: rows are studies, not patients. Results from "
            "this manifest are study-level."
        )
    else:
        print(f"[manifest] {manifest.n_groups} distinct group ids across {manifest.n_rows} rows")

    seed = 42  # used only by the EF copula sampler

    taus = np.array([float(x) for x in args.taus.split(",")], dtype=np.float32)
    if not np.all(np.diff(taus) > 0):
        raise ValueError("taus must be strictly increasing")

    # ===== Robust median_idx resolution =====
    if args.median_q_idx is not None:
        med_idx = int(args.median_q_idx)
    else:
        # Try to find tau=0.5 in the taus array
        idx_list = np.where(np.isclose(taus, 0.5))[0]
        if len(idx_list) > 0:
            med_idx = int(idx_list[0])
            print(f"[median] Found tau=0.5 at index {med_idx}")
        else:
            # Fallback: use middle index
            med_idx = len(taus) // 2
            print(f"[median] tau=0.5 not in taus. Using Q//2={med_idx} (tau≈{taus[med_idx]:.3f})")

    print(f"[median] Using median_q_idx={med_idx}, tau={taus[med_idx]:.3f}")

    # Norms
    edv_norm, esv_norm, vol_norm = load_norms(norms_path)

    # For curve/MIL we *prefer* shared volume norm:
    if vol_norm is None:
        print("[warn] vol_norm not found. Falling back to separate edv_norm/esv_norm decoding.")
        norm_mode = "separate"
    else:
        norm_mode = "shared"
        print(f"Using shared volume norm: μ={vol_norm.mean:.2f}, σ={vol_norm.std:.2f}")

    # Model.
    #
    # load_readout_model delegates to load_curve_mil_model for a checkpoint with
    # no 'head' key or head 'shared_mil', so every checkpoint this script has
    # ever been pointed at loads exactly as before. The dispatch exists so the
    # read-out ablation's other selector arm can also be run through the entropy
    # protocol, which is defined for any model emitting w_ed/w_es.
    model = load_readout_model(ckpt_path, device)
    
    # ===== Set alpha from CLI (always override checkpoint value) =====
    if hasattr(model, "set_alpha"):
        model.set_alpha(args.alpha)
        print(f"[ALPHA] Using alpha={args.alpha:.2f}")
    else:
        print("[WARN] Model has no set_alpha method, cannot set alpha")

    # ===== Entropy windowing: special path =====
    if args.window == "entropy":
        print("[Entropy Windowing] Running entropy-guided sliding window evaluation")
        run_entropy_window_eval(
            model=model,
            vol_norm=vol_norm,
            npz_dir=npz_dir,
            manifest=manifest,
            out_dir=out_dir,
            taus=taus,
            args=args,
            device=device,
            med_idx=med_idx,
            provenance_base=_build_provenance(args, seed, manifest, ckpt_path, norms_path),
        )
        return  # Early exit for entropy mode

    # Data - use windowed dataset if --window is specified
    if args.window is not None:
        print(f"[Windowed Eval] Using window='{args.window}' with full-length videos")
        ds = NPZWindowedEvalDataset(
            npz_dir=npz_dir,
            manifest=manifest,
            window=args.window,
        )
        use_windowed = True
    else:
        print("[Standard Eval] No --window given: expecting externally pre-cropped "
              "32-frame clips, with no temporal windowing. This is not the reported "
              "protocol; pass --window entropy (or --window middle) for full-length clips.")
        ds = NPZEvalDataset(
            npz_dir=npz_dir,
            manifest=manifest,
        )
        use_windowed = False

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # accumulators
    stems_all = []
    edv_true_all = []
    esv_true_all = []
    edv_q_all = []
    esv_q_all = []

    # curves (optional)
    v_latent_q_all = []     # (N,Q,T) denorm
    wed_all = []            # (N,Q,T) optional
    wes_all = []            # (N,Q,T) optional
    
    # selector stats (optional, for diagnostics)
    entropy_ed_all = []     # per-sample ED selector entropy
    entropy_es_all = []     # per-sample ES selector entropy
    entropy_ed_norm_all = []
    entropy_es_norm_all = []
    t_ed_argmax_all = []    # argmax ED chunk index
    t_es_argmax_all = []    # argmax ES chunk index
    topk_mass_ed_all = []   # top-k mass concentration
    topk_mass_es_all = []
    p_best_ed_all = []      # argmax weight value (phase-selection certainty)
    p_best_es_all = []
    
    # windowing metadata (if using windowed eval)
    T_original_all = []
    stride_all = []
    start_frame_all = []

    n_total = 0
    n_valid = 0

    # ===== Detect T_chunks from first batch for diagnostics =====
    has_selector_weights = None
    T_chunks = None # will be set on first batch if w_ed/w_es are returned

    with torch.inference_mode():
        for batch in tqdm(dl, desc="Forward"):
            # Handle both windowed (meta dict) and standard (stem str) datasets
            video, y = batch[0], batch[1]
            batch_meta = batch[2]
            
            if use_windowed:
                # batch_meta is a dict with batched values
                stem = batch_meta["stem"]  # list of stems
                T_orig = batch_meta["T_original"]  # tensor or list
                stride_batch = batch_meta["stride"]  # tensor or list
                start_frame_batch = batch_meta["start_frame"]  # tensor or list
            else:
                # batch_meta is list of stem strings
                stem = batch_meta
                T_orig = None
                stride_batch = None
                start_frame_batch = None
            video = video.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(video)
            else:
                out = model(video)

            # Extract outputs (all in normalized space)
            edv_q = out["edv_q"].detach().cpu().numpy().astype(np.float32)   # (B,Q)
            esv_q = out["esv_q"].detach().cpu().numpy().astype(np.float32)   # (B,Q)
            v_latent_q = out.get("v_q", None)
            if v_latent_q is not None:
                v_latent_q = v_latent_q.detach().cpu().numpy().astype(np.float32)         # (B,Q,T)

            # Pool weights (optional for diagnostics) -> as TORCH
            w_ed = out.get("w_ed", None)  # (B,Q,T)
            w_es = out.get("w_es", None)  # (B,Q,T)

            # ===== Detect selector weights on FIRST batch only =====
            if has_selector_weights is None:  # First iteration
                has_selector_weights = (w_ed is not None) and (w_es is not None)
                if has_selector_weights:
                    print("[Detected] Model returns selector weights (w_ed, w_es)")
                else:
                    print("[WARN] Model does NOT return selector weights. Set model.return_pool_weights=true in config.")
            
            # Storage for torch tensors for later masking
            _h_ed = None
            _h_es = None
            _h_ed_norm = None
            _h_es_norm = None
            _t_ed_argmax = None
            _t_es_argmax = None
            _topk_ed = None
            _topk_es = None

            if has_selector_weights:
                B, Q, T = w_ed.shape

                # ===== Extract T_chunks on FIRST batch only =====
                if T_chunks is None:
                    T_chunks = float(T)
                    print(f"[Detected] T_chunks={int(T_chunks)} from first batch with weights")
                
                # Median selector distributions: (B, T)
                w_ed50 = w_ed[:, med_idx, :]  # (B, T)
                w_es50 = w_es[:, med_idx, :]  # (B, T)
                
                # 1) Argmax chunk indices: (B,)
                _t_ed_argmax = torch.argmax(w_ed50, dim=-1)
                _t_es_argmax = torch.argmax(w_es50, dim=-1)
                
                # 2) Entropy: H(w) = -sum(w * log(w))
                eps = 1e-12
                w_ed50_safe = torch.clamp(w_ed50, min=eps)
                w_es50_safe = torch.clamp(w_es50, min=eps)
                
                _h_ed = -(w_ed50_safe * torch.log(w_ed50_safe)).sum(dim=-1)  # (B,)
                _h_es = -(w_es50_safe * torch.log(w_es50_safe)).sum(dim=-1)  # (B,)

                # 3) Normalized entropy: H / log(T)
                _h_ed_norm = _h_ed / float(np.log(T_chunks))
                _h_es_norm = _h_es / float(np.log(T_chunks))
                
                # 4) Top-k mass concentration
                k = min(int(args.topk), T)
                _topk_ed = torch.topk(w_ed50, k=k, dim=-1).values.sum(dim=-1)  # (B,)
                _topk_es = torch.topk(w_es50, k=k, dim=-1).values.sum(dim=-1)  # (B,)

                # 5) Best-chunk probability: p_best = max_t w_t  (phase-selection certainty)
                _p_best_ed = w_ed50.max(dim=-1).values  # (B,)
                _p_best_es = w_es50.max(dim=-1).values  # (B,)
            else:
                if T_chunks is None:  # ← Only warn on FIRST batch without weights
                    print("[WARN] w_ed/w_es not returned from model. Set model.return_pool_weights=true in config.")

            # Convert w_ed/w_es to numpy for curve storage (if keeping them)
            if w_ed is not None:
                w_ed = w_ed.detach().cpu().numpy().astype(np.float32)
            if w_es is not None:
                w_es = w_es.detach().cpu().numpy().astype(np.float32)

            # Denormalize
            if norm_mode == "shared":
                edv_q_ml = vol_norm.decode(edv_q)
                esv_q_ml = vol_norm.decode(esv_q)
                v_latent_q_ml = vol_norm.decode(v_latent_q) if v_latent_q is not None else None
            else:
                edv_q_ml = edv_norm.decode(edv_q)
                esv_q_ml = esv_norm.decode(esv_q)
                v_latent_q_ml = None  # no shared norm to decode curves

            # labels
            edv_lbl = y["edv_ml"].numpy().astype(np.float32)
            esv_lbl = y["esv_ml"].numpy().astype(np.float32)
            label_ok = np.isfinite(edv_lbl) & np.isfinite(esv_lbl)

            # --inference_only is label-free by definition. A cohort that
            # publishes EF but not volumes has an all-NaN label column, and
            # dropping those rows here discards every prediction and then
            # fails on an empty result. The entropy path keeps them and
            # records the absence; this path does the same. n_valid still
            # counts only labelled rows, so the metrics below are computed on
            # labelled studies alone.
            mask = np.ones_like(label_ok) if args.inference_only else label_ok

            n_total += len(stem)
            n_valid += int(label_ok.sum())

            if mask.any():
                idx = np.where(mask)[0]

                stems_all.extend([stem[i] for i in idx])
                edv_true_all.append(edv_lbl[idx])
                esv_true_all.append(esv_lbl[idx])
                edv_q_all.append(edv_q_ml[idx])
                esv_q_all.append(esv_q_ml[idx])
                
                # Collect windowing metadata if using windowed eval
                if use_windowed and T_orig is not None:
                    for i in idx:
                        # Handle both tensor and list return types
                        T_original_all.append(int(T_orig[i].item() if hasattr(T_orig[i], 'item') else T_orig[i]))
                        stride_all.append(int(stride_batch[i].item() if hasattr(stride_batch[i], 'item') else stride_batch[i]))
                        start_frame_all.append(int(start_frame_batch[i].item() if hasattr(start_frame_batch[i], 'item') else start_frame_batch[i]))

                if args.save_curves and (v_latent_q_ml is not None):
                    v_latent_q_all.append(v_latent_q_ml[idx])
                    if w_ed is not None:
                        wed_all.append(w_ed[idx])
                    if w_es is not None:
                        wes_all.append(w_es[idx])
                
                # ===== MASK SELECTOR DIAGNOSTICS (while still in torch space) =====
                if has_selector_weights and (_h_ed is not None):

                    #Convert idx to torch for masking
                    idx_torch = torch.from_numpy(idx).to(_h_ed.device)
                    
                    entropy_ed_all.append(_h_ed[idx_torch].cpu().numpy().astype(np.float32))
                    entropy_es_all.append(_h_es[idx_torch].cpu().numpy().astype(np.float32))
                    entropy_ed_norm_all.append(_h_ed_norm[idx_torch].cpu().numpy().astype(np.float32))
                    entropy_es_norm_all.append(_h_es_norm[idx_torch].cpu().numpy().astype(np.float32))
                    t_ed_argmax_all.append(_t_ed_argmax[idx_torch].cpu().numpy().astype(np.int32))
                    t_es_argmax_all.append(_t_es_argmax[idx_torch].cpu().numpy().astype(np.int32))
                    topk_mass_ed_all.append(_topk_ed[idx_torch].cpu().numpy().astype(np.float32))
                    topk_mass_es_all.append(_topk_es[idx_torch].cpu().numpy().astype(np.float32))
                    p_best_ed_all.append(_p_best_ed[idx_torch].cpu().numpy().astype(np.float32))
                    p_best_es_all.append(_p_best_es[idx_torch].cpu().numpy().astype(np.float32))

    # stack
    if len(edv_true_all) == 0:
        raise RuntimeError("No valid labels found (edv/esv). Check CSV columns and NaNs.")

    edv_true = np.concatenate(edv_true_all, axis=0)
    esv_true = np.concatenate(esv_true_all, axis=0)
    edv_q_ml = np.concatenate(edv_q_all, axis=0)
    esv_q_ml = np.concatenate(esv_q_all, axis=0)

    # ===== Build predictions.csv with selector diagnostics =====
    pred_df = pd.DataFrame({"stem": stems_all, "edv_true_ml": edv_true, "esv_true_ml": esv_true})

    # Quantile predictions
    for qi, tau in enumerate(taus):
        pred_df[f"edv_q{tau:.2f}_ml"] = edv_q_ml[:, qi]
        pred_df[f"esv_q{tau:.2f}_ml"] = esv_q_ml[:, qi]
    
    # ===== Add sharpness/dispersion columns (GT-free uncertainty) =====
    edv_sharpness = sharpness_from_quantiles(edv_q_ml, taus)
    esv_sharpness = sharpness_from_quantiles(esv_q_ml, taus)
    edv_dispersion = dispersion_from_quantiles(edv_q_ml, taus)
    esv_dispersion = dispersion_from_quantiles(esv_q_ml, taus)
    
    if "sharpness_90_per_sample" in edv_sharpness:
        pred_df["edv_sharpness_90"] = edv_sharpness["sharpness_90_per_sample"]
        pred_df["esv_sharpness_90"] = esv_sharpness["sharpness_90_per_sample"]
    if "sharpness_50_per_sample" in edv_sharpness:
        pred_df["edv_sharpness_50"] = edv_sharpness["sharpness_50_per_sample"]
        pred_df["esv_sharpness_50"] = esv_sharpness["sharpness_50_per_sample"]
    if "rel_dispersion_90" in edv_dispersion:
        pred_df["edv_rel_dispersion"] = edv_dispersion["rel_dispersion_90"]
        pred_df["esv_rel_dispersion"] = esv_dispersion["rel_dispersion_90"]
    print("✓ Added sharpness/dispersion columns")
    
    # ===== Add windowing metadata columns =====
    if use_windowed and len(T_original_all) > 0:
        pred_df["window"] = args.window
        pred_df["T_original"] = T_original_all
        pred_df["stride"] = stride_all
        pred_df["start_frame"] = start_frame_all
        print(f"✓ Added windowing metadata (window='{args.window}')")

    # ===== Add selector diagnostics columns =====
    if has_selector_weights and len(t_ed_argmax_all) > 0:
        t_ed_argmax = np.concatenate(t_ed_argmax_all, axis=0)
        t_es_argmax = np.concatenate(t_es_argmax_all, axis=0)
        H_ed50 = np.concatenate(entropy_ed_all, axis=0)
        H_es50 = np.concatenate(entropy_es_all, axis=0)
        H_ed50_norm = np.concatenate(entropy_ed_norm_all, axis=0)
        H_es50_norm = np.concatenate(entropy_es_norm_all, axis=0)
        topk_mass_ed = np.concatenate(topk_mass_ed_all, axis=0)
        topk_mass_es = np.concatenate(topk_mass_es_all, axis=0)
        
        # Add to dataframe
        pred_df["t_ed_argmax50"] = t_ed_argmax
        pred_df["t_es_argmax50"] = t_es_argmax
        pred_df["H_ed50"] = H_ed50
        pred_df["H_es50"] = H_es50
        pred_df["H_ed50_norm"] = H_ed50_norm
        pred_df["H_es50_norm"] = H_es50_norm
        pred_df[f"top{args.topk}_mass_ed50"] = topk_mass_ed
        pred_df[f"top{args.topk}_mass_es50"] = topk_mass_es
        p_best_ed = np.concatenate(p_best_ed_all, axis=0)
        p_best_es = np.concatenate(p_best_es_all, axis=0)
        pred_df["p_best_ed50"] = p_best_ed
        pred_df["p_best_es50"] = p_best_es

        if T_chunks is not None:
            pred_df["T_chunks"] = int(T_chunks)
        
        print(f"✓ Added selector diagnostics (T={int(T_chunks) if T_chunks else 'N/A'}, topk={args.topk})")

    # optionally add median curve columns (v50_t00..)
    if args.save_curve_csv and len(v_latent_q_all) > 0:
        v_latent_q = np.concatenate(v_latent_q_all, axis=0)  # (N,Q,T)
        v50 = v_latent_q[:, med_idx, :]              # (N,T)
        T = v50.shape[1]
        for t in range(T):
            pred_df[f"v50_t{t:02d}_ml"] = v50[:, t]

    # Runs before any file is written, so a leaked evaluation produces no outputs.
    provenance = _build_provenance(args, seed, manifest, ckpt_path, norms_path)
    deferred_metrics: Dict[str, Any] = {}
    deferred_metrics = _finalise_outputs(
        provenance=provenance,
        manifest=manifest,
        pred_df=pred_df,
        metrics=deferred_metrics,
        out_dir=out_dir,
        inference_only=bool(args.inference_only),
        allow_train_split=bool(args.allow_train_split),
    )

    pred_csv = out_dir / "predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print("Saved:", pred_csv)
    print(f"Columns: {list(pred_df.columns)}")

    # curves.npz (optional, full tensors for later notebook experiments)
    if args.save_curves and len(v_latent_q_all) == 0:
        raise RuntimeError(
            "--save_curves was requested but no latent curve was collected. "
            "This needs a shared volume normaliser ('vol_norm' in norms.pt) and "
            "a model that returns 'v_q'."
        )
    if args.save_curves and len(v_latent_q_all) > 0:
        v_latent_q = np.concatenate(v_latent_q_all, axis=0)  # (N,Q,T)
        curves_payload = {
            "stem": np.array(stems_all),
            "taus": taus,
            "v_latent_q_ml": v_latent_q,
            "med_idx": np.array([med_idx]),  # For reference
        }
        if len(wed_all) > 0:
            curves_payload["w_ed"] = np.concatenate(wed_all, axis=0)
        if len(wes_all) > 0:
            curves_payload["w_es"] = np.concatenate(wes_all, axis=0)
        if len(entropy_ed_all) > 0:
            curves_payload["entropy_ed"] = np.concatenate(entropy_ed_all, axis=0)
        if len(entropy_es_all) > 0:
            curves_payload["entropy_es"] = np.concatenate(entropy_es_all, axis=0)

        npz_path = out_dir / "curves.npz"
        np.savez_compressed(npz_path, **curves_payload)
        print("Saved:", npz_path)

    # Metrics
    metrics: Dict[str, Any] = {
        "norm_mode": norm_mode,
        "med_idx": med_idx,
        "med_tau": float(taus[med_idx]),
        "n_valid": int(n_valid),
        "n_total": int(n_total),
        "provenance": deferred_metrics["provenance"],
    }
    
    # Add window information
    if use_windowed:
        metrics["window"] = args.window
        metrics["windowed_eval"] = True
    else:
        metrics["window"] = None
        metrics["windowed_eval"] = False
    
    # GT-free sharpness/dispersion metrics (always computed)
    edv_sharpness = sharpness_from_quantiles(edv_q_ml, taus)
    esv_sharpness = sharpness_from_quantiles(esv_q_ml, taus)
    edv_dispersion = dispersion_from_quantiles(edv_q_ml, taus)
    esv_dispersion = dispersion_from_quantiles(esv_q_ml, taus)
    
    if "sharpness_90" in edv_sharpness:
        metrics["edv_sharpness_90"] = float(edv_sharpness["sharpness_90"])
        metrics["esv_sharpness_90"] = float(esv_sharpness["sharpness_90"])
    if "sharpness_50" in edv_sharpness:
        metrics["edv_sharpness_50"] = float(edv_sharpness["sharpness_50"])
        metrics["esv_sharpness_50"] = float(esv_sharpness["sharpness_50"])
    if "rel_dispersion_90_mean" in edv_dispersion:
        metrics["edv_rel_dispersion_90"] = float(edv_dispersion["rel_dispersion_90_mean"])
        metrics["esv_rel_dispersion_90"] = float(esv_dispersion["rel_dispersion_90_mean"])

    # GT-requiring metrics, skipped when there are no labels to require.
    if args.inference_only or n_valid == 0:
        print("Inference-only mode or no valid GT: skipping GT-requiring metrics "
              "(CRPS, WIS, MAE, coverage)")
        metrics["inference_only"] = bool(args.inference_only)
        _write_metrics(metrics, out_dir, n_valid, n_total,
                       has_selector_weights, entropy_ed_all, entropy_es_all,
                       entropy_ed_norm_all, entropy_es_norm_all)
        return

    metrics["crps_edv_ml"] = float(crps_from_quantiles(edv_true, edv_q_ml, taus))
    metrics["crps_esv_ml"] = float(crps_from_quantiles(esv_true, esv_q_ml, taus))
    metrics["wis_edv_ml"] = float(wis_from_quantiles(edv_true, edv_q_ml, taus))
    metrics["wis_esv_ml"] = float(wis_from_quantiles(esv_true, esv_q_ml, taus))

    # normalized summary (shared -> divide by vol_norm.std; separate -> average stds)
    if norm_mode == "shared":
        std_for_norm = float(vol_norm.std)
    else:
        std_for_norm = float(0.5 * (edv_norm.std + esv_norm.std))

    metrics["crps_norm"] = float(0.5 * (metrics["crps_edv_ml"] / (std_for_norm + 1e-8) +
                                        metrics["crps_esv_ml"] / (std_for_norm + 1e-8)))
    metrics["wis_norm"] = float(0.5 * (metrics["wis_edv_ml"] / (std_for_norm + 1e-8) +
                                       metrics["wis_esv_ml"] / (std_for_norm + 1e-8)))

    # MAE on median
    edv50 = edv_q_ml[:, med_idx]
    esv50 = esv_q_ml[:, med_idx]
    metrics["edv_mae_ml"] = float(np.mean(np.abs(edv50 - edv_true)))
    metrics["esv_mae_ml"] = float(np.mean(np.abs(esv50 - esv_true)))

    ef_pred = (edv50 - esv50) / (edv50 + 1e-8)
    ef_true = (edv_true - esv_true) / (edv_true + 1e-8)
    metrics["ef_mae"] = float(np.mean(np.abs(ef_pred - ef_true)))

    # Signed bias: direction of the error, which MAE above discards.
    add_signed_bias_metrics(
        metrics,
        edv_pred=edv50, edv_true=edv_true,
        esv_pred=esv50, esv_true=esv_true,
        n_bootstrap=args.bias_bootstrap,
        seed=args.bias_seed,
    )

    # coverage + widths
    i25, i75 = find_tau_index(taus, 0.25), find_tau_index(taus, 0.75)
    i05, i95 = find_tau_index(taus, 0.05), find_tau_index(taus, 0.95)

    cov, w = interval_cov_width(edv_true, edv_q_ml[:, i25], edv_q_ml[:, i75])
    metrics["edv_cov50"], metrics["edv_w50"] = cov, w
    cov, w = interval_cov_width(edv_true, edv_q_ml[:, i05], edv_q_ml[:, i95])
    metrics["edv_cov90"], metrics["edv_w90"] = cov, w

    cov, w = interval_cov_width(esv_true, esv_q_ml[:, i25], esv_q_ml[:, i75])
    metrics["esv_cov50"], metrics["esv_w50"] = cov, w
    cov, w = interval_cov_width(esv_true, esv_q_ml[:, i05], esv_q_ml[:, i95])
    metrics["esv_cov90"], metrics["esv_w90"] = cov, w

    # EF distribution via copula sampling
    rng = np.random.default_rng(42)
    edv_s, esv_s = sample_correlated_edv_esv(edv_q_ml, esv_q_ml, taus, n=args.ef_samples, rho=args.rho, rng=rng)
    ef_s = (edv_s - esv_s) / (edv_s + 1e-8)
    ef_q = np.quantile(ef_s, taus, axis=1).T.astype(np.float32)

    metrics["ef_crps"] = float(crps_from_quantiles(ef_true, ef_q, taus))
    metrics["ef_wis"] = float(wis_from_quantiles(ef_true, ef_q, taus))
    cov, w = interval_cov_width(ef_true, ef_q[:, i25], ef_q[:, i75])
    metrics["ef_cov50"], metrics["ef_w50"] = cov, w
    cov, w = interval_cov_width(ef_true, ef_q[:, i05], ef_q[:, i95])
    metrics["ef_cov90"], metrics["ef_w90"] = cov, w
    
    _write_metrics(metrics, out_dir, n_valid, n_total,
                   has_selector_weights, entropy_ed_all, entropy_es_all,
                   entropy_ed_norm_all, entropy_es_norm_all)


def _write_metrics(metrics, out_dir, n_valid, n_total, has_selector_weights,
                   entropy_ed_all, entropy_es_all,
                   entropy_ed_norm_all, entropy_es_norm_all) -> None:
    """Attach the selector-entropy summary and write metrics.json.

    Shared by the labelled and label-free exits so a label-free run writes the
    same file, minus the metrics that need a reference.
    """
    if has_selector_weights and len(entropy_ed_all) > 0:
        H_ed50 = np.concatenate(entropy_ed_all, axis=0)
        H_es50 = np.concatenate(entropy_es_all, axis=0)
        H_ed50_norm = np.concatenate(entropy_ed_norm_all, axis=0)
        H_es50_norm = np.concatenate(entropy_es_norm_all, axis=0)

        metrics["H_ed50_mean"] = float(np.mean(H_ed50))
        metrics["H_es50_mean"] = float(np.mean(H_es50))
        metrics["H_ed50_norm_mean"] = float(np.mean(H_ed50_norm))
        metrics["H_es50_norm_mean"] = float(np.mean(H_es50_norm))
        metrics["H_ed50_std"] = float(np.std(H_ed50))
        metrics["H_es50_std"] = float(np.std(H_es50))

        print(f"✓ Entropy summary: H_ed50={metrics['H_ed50_mean']:.4f}±{metrics['H_ed50_std']:.4f}, "
              f"H_es50={metrics['H_es50_mean']:.4f}±{metrics['H_es50_std']:.4f}")

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", metrics_path)
    print("Metrics:", {k: v for k, v in metrics.items() if k != "provenance"})
    print(f"Valid stems: {n_valid} / {n_total}")


if __name__ == "__main__":
    main()