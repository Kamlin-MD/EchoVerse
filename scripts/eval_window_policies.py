"""Cache all candidate windows once, then compare fixed window-selection policies.

Inference mode requires checkpoint, norms, NPZ directory, manifest and held-out
split. --analyse_only rebuilds statistical outputs from the same completed cache
without model inference. Use separate output directories per checkpoint/cohort.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.eval_dataset import preprocess_video_spatial
from echoverse_mae.data.manifest import assert_disjoint_from_training, load_manifest, sha256_file
from echoverse_mae.inference.window_policy import (
    POLICIES, ef_and_sigma, paired_summary, quantile_index, risk_coverage, study_policies,
)
from echoverse_mae.inference.windows import compute_entropy_score, generate_strided_windows
from echoverse_mae.models.loading import load_curve_mil_model
from echoverse_mae.utils.device import resolve_device
from echoverse_mae.utils.normalization import ZScoreNorm
from echoverse_mae.utils.provenance import RunProvenance
from echoverse_mae.utils.seed import set_global_seed


@torch.inference_mode()
def infer_windows(model, norm, video, device, batch_size, position_stride, taus, amp):
    """Match the evaluator's candidate grid, short-clip padding and pooling."""
    channels, length, height, width = model.encoder_module.input_shape
    if channels != 1 or height != width or batch_size < 1 or position_stride < 1:
        raise ValueError("requires square single-channel input and positive batch/stride")
    video = preprocess_video_spatial(video, target_size=height)
    if not np.isfinite(video).all() or video.shape[-1] != 1:
        raise ValueError("input must contain finite single-channel frames")
    original_length = len(video)
    if original_length == 0:
        raise ValueError("empty video")
    if original_length < length:
        video = np.concatenate([video, np.zeros((length - original_length, height, width, 1), dtype=np.float32)])
    candidates = generate_strided_windows(len(video), L=length, position_stride=position_stride)
    median = quantile_index(taus, 0.5)
    collected = {key: [] for key in ("edv_q", "esv_q", "v_q", "w_ed", "w_es")}
    for batch_start in range(0, len(candidates), batch_size):
        batch_indices = np.array([candidate[2] for candidate in candidates[batch_start:batch_start + batch_size]])
        clips = torch.from_numpy(video[batch_indices]).permute(0, 4, 1, 2, 3).contiguous().float().to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            outputs = model(clips)
        for key in collected:
            collected[key].append(outputs[key].float().cpu().numpy())
    arrays = {key: np.concatenate(values) for key, values in collected.items()}
    scores = np.array([compute_entropy_score(ed, es, med_idx=median)
                       for ed, es in zip(arrays["w_ed"], arrays["w_es"])])
    frame_indices = np.array([candidate[2] for candidate in candidates], dtype=np.int64)
    return {
        "edv_q_ml": norm.decode(arrays["edv_q"]), "esv_q_ml": norm.decode(arrays["esv_q"]),
        "v_q_ml": norm.decode(arrays["v_q"]), "w_ed": arrays["w_ed"], "w_es": arrays["w_es"],
        "entropy_score": scores, "starts": np.array([candidate[0] for candidate in candidates]),
        "temporal_stride": np.array([candidate[1] for candidate in candidates]),
        "frame_indices": np.where(frame_indices < original_length, frame_indices, -1),
        "original_length": np.int64(original_length), "taus": np.asarray(taus),
    }


def analyse(out_dir, n_boot, seed):
    completed_path = out_dir / "cache_manifest.csv"
    if not completed_path.exists():
        raise ValueError("no completed inference cache; rerun inference into a new output directory")
    manifest = pd.read_csv(completed_path, dtype={"stem": str, "group_id": str})
    if manifest.empty or manifest.stem.duplicated().any():
        raise ValueError("cache manifest must contain unique studies")
    frames, window_frames = [], []
    for record in manifest.itertuples(index=False):
        cache_path = out_dir / "windows" / f"{record.stem}.npz"
        if sha256_file(cache_path) != record.cache_sha256:
            raise ValueError(f"cache hash mismatch for {record.stem}")
        with np.load(cache_path) as archive:
            edv, esv, taus = archive["edv_q_ml"], archive["esv_q_ml"], archive["taus"]
            starts, scores = archive["starts"], archive["entropy_score"]
            frames.append(study_policies(record.stem, record.group_id, edv, esv, starts, scores,
                                         taus, record.edv_true_ml, record.esv_true_ml))
            predicted, sigma = ef_and_sigma(edv, esv, taus)
            median = quantile_index(taus, 0.5)
            window_frames.append(pd.DataFrame({
                "stem": record.stem, "group_id": record.group_id, "candidate_index": np.arange(len(starts)),
                "start": starts, "temporal_stride": archive["temporal_stride"],
                "entropy_score": scores, "sigma_ef_pp": sigma, "ef_pred_pct": predicted,
                "ef_true_pct": 100 * (1 - record.esv_true_ml / record.edv_true_ml),
                "edv_pred_ml": edv[:, median], "esv_pred_ml": esv[:, median],
                "ed_chunk": archive["w_ed"][:, median].argmax(-1),
                "es_chunk": archive["w_es"][:, median].argmax(-1),
            }))
            for index, tau in enumerate(taus):
                window_frames[-1][f"edv_q{tau:.2f}_ml"] = edv[:, index]
                window_frames[-1][f"esv_q{tau:.2f}_ml"] = esv[:, index]
    predictions = pd.concat(frames, ignore_index=True)
    summary = paired_summary(predictions, n_boot=n_boot, seed=seed)
    risk = risk_coverage(predictions)
    predictions.to_csv(out_dir / "policy_predictions.csv", index=False)
    pd.concat(window_frames, ignore_index=True).to_csv(out_dir / "window_predictions.csv", index=False)
    summary.to_csv(out_dir / "policy_summary.csv", index=False)
    risk.to_csv(out_dir / "risk_coverage.csv", index=False)
    analysis_config = {
        "baseline": "entropy_top3", "policies": list(POLICIES), "bootstrap_resamples": n_boot,
        "seed": seed, "n_studies": len(manifest), "n_groups": manifest.group_id.nunique(),
        "cache_manifest_sha256": sha256_file(completed_path),
        "sigma": "independent delta method, IQR / (2 * 0.6745), matching derive_ef_uncertainty.py",
        "ef_intervals": "unclipped EF +/- normal critical value * sigma; uncalibrated Gaussian approximations",
        "ensemble": "arithmetic mean of volume quantiles before EF and sigma derivation; no sqrt(K) shrinkage",
        "oracle": "minimum absolute EF error among individual windows only; labels used retrospectively",
        "risk_curves": "descriptive thresholds within evaluation cohort; not locked deployment thresholds",
        "bootstrap": "paired cluster resampling of group IDs; study-weighted mean; not simultaneous intervals",
    }
    RunProvenance(stage="analyse_window_policies", seed=seed, effective_config=analysis_config).write(
        out_dir, filename="analysis_provenance.json")
    print(summary[summary.metric == "abs_ef_error_pp"][[
        "policy", "mean", "ci_low", "ci_high", "delta_vs_top3", "delta_ci_low", "delta_ci_high"
    ]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--analyse_only", action="store_true")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--norms", type=Path)
    parser.add_argument("--npz_dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", choices=["VAL", "TEST"])
    parser.add_argument("--fold", type=int)
    parser.add_argument("--group_col", help="Defaults to group_id when present, otherwise study-level clusters")
    parser.add_argument("--max_studies", type=int)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--position_stride", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=12.0, help="Match reported evaluation alpha")
    parser.add_argument("--taus", default="0.05,0.25,0.5,0.75,0.95")
    parser.add_argument("--device", default=None,
                        help="Defaults to cuda. CPU must be asked for explicitly: a "
                             "silent fallback runs in float32 at roughly twenty times "
                             "the wall clock (REPRODUCIBILITY.md).")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    if args.analyse_only:
        analyse(args.out_dir, args.bootstrap, args.seed)
        return
    if any(getattr(args, name) is None for name in ("ckpt", "norms", "npz_dir", "manifest", "split")):
        parser.error("inference requires --ckpt --norms --npz_dir --manifest --split")
    if (args.batch_size < 1 or args.position_stride < 1 or not np.isfinite(args.alpha) or args.alpha <= 0
            or (args.max_studies is not None and args.max_studies < 1)):
        parser.error("batch size, stride, alpha and max_studies must be positive")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("output directory is not empty; use a new directory or --analyse_only")
    taus = np.array([float(value) for value in args.taus.split(",")])
    if np.any(np.diff(taus) <= 0) or np.any(taus <= 0) or np.any(taus >= 1):
        parser.error("taus must be strictly increasing inside (0, 1)")
    for tau in (0.05, 0.25, 0.5, 0.75, 0.95):
        quantile_index(taus, tau)
    manifest = load_manifest(args.manifest, split=args.split, fold=args.fold,
                             require_labels=True, max_rows=args.max_studies)
    isolation = assert_disjoint_from_training(manifest, manifest.stems)
    group_col = args.group_col or ("group_id" if "group_id" in manifest.rows else None)
    if group_col is not None:
        if group_col not in manifest.rows or manifest.rows[group_col].isna().any():
            parser.error("group column is absent or has missing selected values")
        train_stems = set(manifest.stems_for_split("TRAIN"))
        train_groups = set(manifest.all_rows.loc[manifest.all_rows.stem.isin(train_stems), group_col].dropna().astype(str))
        if train_groups & set(manifest.rows[group_col].astype(str)):
            parser.error("selected groups overlap TRAIN groups in the manifest")
    set_global_seed(args.seed)
    model = load_curve_mil_model(args.ckpt, torch.device(args.device))
    if model.num_quantiles != len(taus):
        parser.error("taus count disagrees with checkpoint outputs")
    model.set_alpha(args.alpha)
    norm = ZScoreNorm(**torch.load(args.norms, map_location="cpu")["vol_norm"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "windows").mkdir()
    provenance = RunProvenance(
        stage="eval_window_policies", seed=args.seed,
        effective_config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    ).with_dataset(manifest.provenance()).with_checkpoint(args.ckpt).with_checkpoint(args.norms, role="norms")
    provenance.add(split_isolation=isolation, group_column=group_col,
                   interpretation="exploratory policy comparison; no fitted selection threshold",
                   complete=False).write(args.out_dir)
    completed, failures = [], []
    started = time.perf_counter()
    for row_index, record in enumerate(manifest.rows.to_dict("records"), start=1):
        stem = str(record["stem"])
        try:
            if Path(stem).name != stem or stem in {"", ".", ".."}:
                raise ValueError("invalid filename stem")
            source = args.npz_dir / f"{stem}.npz"
            with np.load(source) as archive:
                video = archive["video"] if "video" in archive else archive["frames"]
            arrays = infer_windows(model, norm, video, torch.device(args.device), args.batch_size,
                                   args.position_stride, taus, not args.no_amp)
            group = str(record[group_col]) if group_col else stem
            study_policies(stem, group, arrays["edv_q_ml"], arrays["esv_q_ml"], arrays["starts"],
                           arrays["entropy_score"], taus, float(record["edv_ml"]), float(record["esv_ml"]))
            cache_path = args.out_dir / "windows" / f"{stem}.npz"
            np.savez_compressed(cache_path, **arrays)
            completed.append({"stem": stem, "group_id": group, "edv_true_ml": record["edv_ml"],
                              "esv_true_ml": record["esv_ml"], "n_windows": len(arrays["starts"]),
                              "n_unique_starts": len(np.unique(arrays["starts"])),
                              "input_sha256": sha256_file(source), "cache_sha256": sha256_file(cache_path)})
        except Exception as exc:
            failures.append({"stem": stem, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[failed] {stem}: {exc}")
        if row_index % 25 == 0 or row_index == len(manifest.rows):
            print(f"{row_index}/{len(manifest.rows)}: {len(completed)} complete, {len(failures)} failed", flush=True)
    pd.DataFrame(failures, columns=["stem", "error"]).to_csv(args.out_dir / "failures.csv", index=False)
    provenance.add(complete=True, n_requested=len(manifest.rows), n_completed=len(completed),
                   n_failed=len(failures), inference_seconds=time.perf_counter() - started).write(args.out_dir)
    if not completed:
        raise SystemExit("No usable studies; see failures.csv")
    pd.DataFrame(completed).to_csv(args.out_dir / "cache_manifest.csv", index=False)
    analyse(args.out_dir, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()