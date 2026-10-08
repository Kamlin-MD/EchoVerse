#!/usr/bin/env python3
"""Evaluate one read-out arm of the architectural ablation.

Every arm — the proposed shared-volume MIL, the decoupled selector, the
independent volume heads, the direct EF heads — is scored by this one script on
one window policy, so nothing in the comparison table comes from a different
code path than anything else in it. ``scripts/eval_curve_mil.py`` remains the
evaluator for the reported model's own results, including the entropy window
protocol; this script deliberately does not reimplement that protocol.

Why a single centred window
---------------------------
The reported inference protocol scores candidate windows by selector entropy
and ensembles the most concentrated. Three of the six arms have no selector, so
that protocol is not defined for them. Using it where available and something
else elsewhere would put the inference rule inside a comparison meant to isolate
the read-out. Every arm is therefore evaluated on the same single window
(``--window middle`` by default), and the reference arm's entropy-protocol
numbers are reported separately, from the existing evaluator, as what the
proposed system actually does.

What it measures, in three groups
---------------------------------
**Structural validity.** Whether the arm emitted an admissible measurement at
all: EDV below ESV, a non-positive volume, an EF outside [0, 1). Deterministic
counts, no seed and no interval involved. The proposed head cannot violate the
ordering — see ``echoverse_mae.metrics.ordering`` — and every other arm can.

**Point and distributional accuracy.** CRPS, WIS, MAE, signed bias with a
bootstrap interval, interval coverage and width. Components where the arm
predicts them; EF for every arm.

**EF uncertainty, and what it rests on.** For a volume arm the EF distribution
is *propagated* from the two volume marginals through a Gaussian copula, so it
carries an assumed dependence; ``--rho_sweep`` reports EF coverage and width
across a range of that assumption rather than at one value. For an EF arm the
EF distribution is *fitted* directly, which needs no such assumption and is
expected to show as an advantage on EF interval scores. Reporting both, and
saying which is which, is the point.

Shared definitions are imported from ``eval_curve_mil`` rather than restated, so
the two evaluators cannot drift apart on what a metric means.

Example
-------
    python scripts/eval_readout_arms.py \\
      --ckpt outputs/finetune_readout_ablation/independent_attn/phase2/checkpoints/<id>/best_finetune.pt \\
      --norms outputs/finetune_readout_ablation/independent_attn/phase2/checkpoints/<id>/norms.pt \\
      --npz_dir data/echonet_dynamic_npz --manifest manifests/echonet_labelled.csv \\
      --split TEST --window middle --out_dir outputs/eval_readout_ablation/independent_attn/echonet_test_middle
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
# Imported by path for the same reason sweep_finetune.py does it: scripts/ is
# not a package, and the alternative is a second copy of definitions that must
# agree with the first.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from echoverse_mae.data.eval_dataset import NPZWindowedEvalDataset  # noqa: E402
from echoverse_mae.data.manifest import (  # noqa: E402
    DatasetManifest,
    assert_disjoint_from_training,
    load_manifest,
)
from echoverse_mae.metrics.bias import (  # noqa: E402
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_N_BOOTSTRAP,
    bias_with_ci,
)
from echoverse_mae.metrics.ordering import validity_report  # noqa: E402
from echoverse_mae.metrics.proper_scoring import (  # noqa: E402
    crps_from_quantiles,
    dispersion_from_quantiles,
    sharpness_from_quantiles,
    wis_from_quantiles,
)
from echoverse_mae.models.loading import load_readout_model  # noqa: E402
from echoverse_mae.models.readout_ablation import spec_for_model  # noqa: E402
from echoverse_mae.utils.normalization import TargetNorms, ef_fraction  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance, provenance_columns  # noqa: E402

from eval_curve_mil import (  # noqa: E402
    find_tau_index,
    interval_cov_width,
    sample_correlated_edv_esv,
)

# The dependence assumption the manuscript reports EF intervals under, and the
# range the sensitivity analysis spans. rho is not identified by the volume
# marginals, so an EF interval derived from them is conditional on this number;
# the sweep is what makes that visible instead of implicit.
DEFAULT_RHO = 0.8
DEFAULT_RHO_SWEEP = (0.0, 0.4, 0.8, 0.95)


def _per_study_crps(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """CRPS one study at a time, from the project's own quantile CRPS.

    ``crps_from_quantiles`` averages over its input, so single rows are how a
    per-study value is obtained without restating the definition. Written into
    predictions.csv so a paired bootstrap across arms is possible later: the
    cohort mean in metrics.json cannot support one.
    """
    out = np.full(y.shape[0], np.nan)
    ok = np.isfinite(y) & np.all(np.isfinite(q), axis=1)
    for i in np.flatnonzero(ok):
        out[i] = crps_from_quantiles(y[i:i + 1], q[i:i + 1], taus)
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _ef_interval_metrics(
    ef_true: np.ndarray,
    ef_q: np.ndarray,
    taus: np.ndarray,
    prefix: str = "ef",
) -> Dict[str, float]:
    """CRPS, coverage and width of an EF predictive distribution, in pp."""
    ok = np.isfinite(ef_true) & np.all(np.isfinite(ef_q), axis=1)
    out: Dict[str, float] = {f"{prefix}_n_scored": int(ok.sum())}
    if ok.sum() == 0:
        return out
    y, q = ef_true[ok], ef_q[ok]
    out[f"{prefix}_crps"] = float(crps_from_quantiles(y, q, taus))
    out[f"{prefix}_wis"] = float(wis_from_quantiles(y, q, taus))
    i05, i25, i75, i95 = (find_tau_index(taus, t) for t in (0.05, 0.25, 0.75, 0.95))
    cov, width = interval_cov_width(y, q[:, i25], q[:, i75])
    out[f"{prefix}_cov50"], out[f"{prefix}_w50_pp"] = cov, 100.0 * width
    cov, width = interval_cov_width(y, q[:, i05], q[:, i95])
    out[f"{prefix}_cov90"], out[f"{prefix}_w90_pp"] = cov, 100.0 * width
    return out


def _volume_metrics(
    edv_true: np.ndarray,
    esv_true: np.ndarray,
    edv_q: np.ndarray,
    esv_q: np.ndarray,
    taus: np.ndarray,
    med_idx: int,
    volume_std: float,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    m: Dict[str, Any] = {}
    m["crps_edv_ml"] = float(crps_from_quantiles(edv_true, edv_q, taus))
    m["crps_esv_ml"] = float(crps_from_quantiles(esv_true, esv_q, taus))
    m["wis_edv_ml"] = float(wis_from_quantiles(edv_true, edv_q, taus))
    m["wis_esv_ml"] = float(wis_from_quantiles(esv_true, esv_q, taus))
    # Millilitre volume CRPS: one definition for every arm that predicts
    # volumes. crps_norm is also reported, for continuity with the rest of the
    # project, but its denominator comes from the arm's own label
    # normalisation, so it is not the quantity to compare across arms whose
    # normalisation differs.
    m["crps_vol_ml"] = float(0.5 * (m["crps_edv_ml"] + m["crps_esv_ml"]))
    m["crps_norm"] = float(m["crps_vol_ml"] / (volume_std + 1e-8))
    m["volume_std_used_for_crps_norm"] = float(volume_std)

    edv50, esv50 = edv_q[:, med_idx], esv_q[:, med_idx]
    m["edv_mae_ml"] = float(np.mean(np.abs(edv50 - edv_true)))
    m["esv_mae_ml"] = float(np.mean(np.abs(esv50 - esv_true)))
    m["edv_r"] = _pearson(edv50, edv_true)
    m["esv_r"] = _pearson(esv50, esv_true)
    # Spread of the predictions themselves. The pretraining ablation's headline
    # failure was a constant predictor that still scored plausibly, so this is
    # reported for every arm rather than diagnosed after the fact.
    m["edv_pred_sd_ml"] = float(np.std(edv50, ddof=1)) if edv50.size > 1 else 0.0
    m["esv_pred_sd_ml"] = float(np.std(esv50, ddof=1)) if esv50.size > 1 else 0.0
    m["edv_true_sd_ml"] = float(np.std(edv_true, ddof=1)) if edv_true.size > 1 else 0.0
    m["esv_true_sd_ml"] = float(np.std(esv_true, ddof=1)) if esv_true.size > 1 else 0.0

    for key, pred, ref, scale in (
        ("edv_bias_ml", edv50, edv_true, 1.0),
        ("esv_bias_ml", esv50, esv_true, 1.0),
    ):
        res = bias_with_ci(pred, ref, scale=scale,
                           n_bootstrap=max(1, int(n_bootstrap)), seed=int(seed))
        m[key] = res["bias"]
        if n_bootstrap > 0:
            m[f"{key}_ci95_lo"] = res["ci95_lo"]
            m[f"{key}_ci95_hi"] = res["ci95_hi"]

    i05, i25, i75, i95 = (find_tau_index(taus, t) for t in (0.05, 0.25, 0.75, 0.95))
    for name, y, q in (("edv", edv_true, edv_q), ("esv", esv_true, esv_q)):
        cov, w = interval_cov_width(y, q[:, i25], q[:, i75])
        m[f"{name}_cov50"], m[f"{name}_w50"] = cov, w
        cov, w = interval_cov_width(y, q[:, i05], q[:, i95])
        m[f"{name}_cov90"], m[f"{name}_w90"] = cov, w

    for name, q in (("edv", edv_q), ("esv", esv_q)):
        sharp = sharpness_from_quantiles(q, taus)
        disp = dispersion_from_quantiles(q, taus)
        if "sharpness_90" in sharp:
            m[f"{name}_sharpness_90"] = float(sharp["sharpness_90"])
        if "rel_dispersion_90_mean" in disp:
            m[f"{name}_rel_dispersion_90"] = float(disp["rel_dispersion_90_mean"])
    return m


@torch.inference_mode()
def run_forward(model, dl, device, use_amp: bool, spec) -> Dict[str, Any]:
    """One pass over the cohort, collecting whatever the arm predicts."""
    acc: Dict[str, list] = {}
    stems: list = []
    edv_true, esv_true = [], []
    meta_cols: Dict[str, list] = {"T_original": [], "stride": [], "start_frame": []}

    for video, y, meta in tqdm(dl, desc="Forward"):
        video = video.to(device, non_blocking=True)
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out = model(video)
        else:
            out = model(video)
        for key in ("edv_q", "esv_q", "ef_q"):
            if key in out:
                acc.setdefault(key, []).append(out[key].float().cpu().numpy())
        stems.extend(list(meta["stem"]))
        edv_true.append(np.asarray(y["edv_ml"], dtype=np.float64))
        esv_true.append(np.asarray(y["esv_ml"], dtype=np.float64))
        for col in meta_cols:
            meta_cols[col].extend([int(v) for v in np.asarray(meta[col]).ravel()])

    collected = {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in acc.items()}
    expected = {"ef_q"} if spec.is_ef_only else {"edv_q", "esv_q"}
    if not expected.issubset(collected):
        raise RuntimeError(
            f"read-out {spec.name} was expected to emit {sorted(expected)} but produced "
            f"{sorted(collected)}"
        )
    return {
        "stems": stems,
        "edv_true": np.concatenate(edv_true, axis=0),
        "esv_true": np.concatenate(esv_true, axis=0),
        "meta": meta_cols,
        **collected,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--norms", required=True, type=str)
    ap.add_argument("--npz_dir", required=True, type=str)
    ap.add_argument("--manifest", required=True, type=str)
    ap.add_argument("--split", type=str, default=None, choices=["TRAIN", "VAL", "TEST"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--out_dir", required=True, type=str)
    ap.add_argument("--window", type=str, default="middle", choices=["start", "middle", "end"],
                    help="Single temporal window, identical for every arm. The entropy "
                         "protocol is not available to arms without selectors, so it is "
                         "not offered here; see the module docstring.")
    ap.add_argument("--taus", type=str, default="0.05,0.25,0.5,0.75,0.95")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--max_files", type=int, default=None)
    ap.add_argument("--rho", type=float, default=DEFAULT_RHO,
                    help="Gaussian-copula correlation for the reported EF interval of a "
                         "volume arm. Ignored by an EF arm, whose EF distribution is fitted.")
    ap.add_argument("--rho_sweep", type=str, default=",".join(str(r) for r in DEFAULT_RHO_SWEEP),
                    help="Correlations to report EF coverage and width at. Empty disables.")
    ap.add_argument("--ef_samples", type=int, default=2000)
    ap.add_argument("--bias_bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    ap.add_argument("--bias_seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ap.add_argument("--copula_seed", type=int, default=42)
    ap.add_argument("--allow_train_split", action="store_true",
                    help="Permit --split TRAIN as a training-fit diagnostic. A TRAIN "
                         "result is not held out.")
    args = ap.parse_args()

    ckpt_path = (REPO_ROOT / args.ckpt).resolve()
    norms_path = (REPO_ROOT / args.norms).resolve()
    npz_dir = (REPO_ROOT / args.npz_dir).resolve()
    manifest_path = (REPO_ROOT / args.manifest).resolve()
    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split is None and args.fold is None:
        ap.error("--split {TEST|VAL|TRAIN} is required (optionally with --fold)")
    if args.split == "TRAIN" and not args.allow_train_split:
        ap.error("--split TRAIN is not a held-out result; pass --allow_train_split "
                 "if a training-fit diagnostic is what you want")

    taus = np.array([float(x) for x in args.taus.split(",")], dtype=np.float64)
    if not np.all(np.diff(taus) > 0):
        raise SystemExit("taus must be strictly increasing")
    med_idx = find_tau_index(taus, 0.5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = load_readout_model(ckpt_path, device)
    spec = spec_for_model(model)
    norms = TargetNorms.load(torch.load(norms_path, map_location="cpu"))
    if spec.is_ef_only and norms.ef is None:
        raise SystemExit(
            f"{norms_path} carries no EF normaliser, but read-out {spec.name} predicts "
            "EF. The norms file does not belong to this checkpoint."
        )
    if not spec.is_ef_only and norms.mode != spec.normalisation:
        raise SystemExit(
            f"{norms_path} was fitted in '{norms.mode}' mode but read-out {spec.name} "
            f"trains in '{spec.normalisation}'. The norms file does not belong to this "
            "checkpoint, and decoding with it would silently rescale every prediction."
        )

    effective_split = args.split or "VAL"
    manifest = load_manifest(
        manifest_path, split=effective_split, fold=args.fold,
        require_labels=True, max_rows=args.max_files,
    )
    print(f"[manifest] {manifest_path.name} sha256={manifest.sha256[:12]}... "
          f"split={manifest.split} fold={manifest.fold} rows={manifest.n_rows}")
    print(f"[read-out] {spec.name} — {spec.description}")
    print(f"[window] {args.window} (single window; identical for every arm)")

    ds = NPZWindowedEvalDataset(npz_dir=npz_dir, manifest=manifest, window=args.window)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )

    fwd = run_forward(model, dl, device, use_amp, spec)
    stems = fwd["stems"]
    edv_true, esv_true = fwd["edv_true"], fwd["esv_true"]
    ef_true = ef_fraction(edv_true, esv_true)
    has_gt = np.isfinite(edv_true) & np.isfinite(esv_true) & np.isfinite(ef_true)

    metrics: Dict[str, Any] = {
        "readout": spec.name,
        "targets": spec.targets,
        "token_readout": spec.token_readout,
        "normalisation": spec.normalisation,
        "ordering_guaranteed_by_construction": spec.ordering_guaranteed,
        "reports_components": spec.reports_components,
        "window": args.window,
        "n_total": int(len(stems)),
        "n_valid": int(has_gt.sum()),
        "taus": taus.tolist(),
    }

    pred_df = pd.DataFrame({
        "stem": [str(s) for s in stems],
        "edv_true_ml": edv_true,
        "esv_true_ml": esv_true,
        "ef_true": ef_true,
        "has_gt": has_gt,
    })
    for col, values in fwd["meta"].items():
        pred_df[col] = values
    pred_df["window"] = args.window
    pred_df["readout"] = spec.name

    if spec.is_ef_only:
        # A fitted EF distribution: no copula, no components, nothing to
        # decompose. The absence of the volume block below is the result.
        ef_q = norms.ef.decode(fwd["ef_q"])  # type: ignore[union-attr]
        for qi, tau in enumerate(taus):
            pred_df[f"ef_q{tau:.2f}"] = ef_q[:, qi]
        ef_pred = ef_q[:, med_idx]
        pred_df["ef_pred"] = ef_pred
        pred_df["ef_quantiles_are"] = "fitted"
        metrics["ef_distribution_source"] = "fitted directly on EF (no dependence assumption)"
        metrics.update(_ef_interval_metrics(ef_true[has_gt], ef_q[has_gt], taus))
        metrics.update(validity_report(None, None, ef_pred=ef_pred))
        pred_df["ef_crps_study"] = _per_study_crps(ef_true, ef_q, taus)
    else:
        edv_q = norms.edv.decode(fwd["edv_q"])
        esv_q = norms.esv.decode(fwd["esv_q"])
        for qi, tau in enumerate(taus):
            pred_df[f"edv_q{tau:.2f}_ml"] = edv_q[:, qi]
            pred_df[f"esv_q{tau:.2f}_ml"] = esv_q[:, qi]
        ef_pred = ef_fraction(edv_q[:, med_idx], esv_q[:, med_idx])
        pred_df["ef_pred"] = ef_pred

        metrics.update(validity_report(edv_q, esv_q, ef_pred=ef_pred, taus=taus, median_idx=med_idx))
        metrics.update(_volume_metrics(
            edv_true[has_gt], esv_true[has_gt], edv_q[has_gt], esv_q[has_gt],
            taus, med_idx, norms.volume_std, args.bias_bootstrap, args.bias_seed,
        ))

        # EF interval, propagated. Reported at --rho, and swept, because the
        # marginals do not identify the dependence.
        metrics["ef_distribution_source"] = (
            f"propagated from volume marginals through a Gaussian copula at rho={args.rho}"
        )
        rng = np.random.default_rng(args.copula_seed)
        edv_s, esv_s = sample_correlated_edv_esv(
            edv_q[has_gt].astype(np.float32), esv_q[has_gt].astype(np.float32),
            taus.astype(np.float32), n=args.ef_samples, rho=args.rho, rng=rng,
        )
        ef_s = np.where(edv_s > 0, (edv_s - esv_s) / edv_s, np.nan)
        ef_q_prop = np.nanquantile(ef_s, taus, axis=1).T
        metrics.update(_ef_interval_metrics(ef_true[has_gt], ef_q_prop, taus))
        # Propagated EF quantiles, per study, so a figure can draw this arm's EF
        # interval and a later comparison can pair its EF CRPS against another
        # arm's. Only the scored rows have them; the rest stay NaN.
        full_prop = np.full((len(pred_df), len(taus)), np.nan)
        full_prop[np.flatnonzero(has_gt)] = ef_q_prop
        for qi, tau in enumerate(taus):
            pred_df[f"ef_q{tau:.2f}"] = full_prop[:, qi]
        pred_df["ef_crps_study"] = _per_study_crps(ef_true, full_prop, taus)
        pred_df["ef_quantiles_are"] = f"propagated_copula_rho{args.rho}"

        sweep = [float(r) for r in args.rho_sweep.split(",") if r.strip()]
        rho_rows = []
        for rho in sweep:
            rng_r = np.random.default_rng(args.copula_seed)
            e_s, s_s = sample_correlated_edv_esv(
                edv_q[has_gt].astype(np.float32), esv_q[has_gt].astype(np.float32),
                taus.astype(np.float32), n=args.ef_samples, rho=rho, rng=rng_r,
            )
            f_s = np.where(e_s > 0, (e_s - s_s) / e_s, np.nan)
            f_q = np.nanquantile(f_s, taus, axis=1).T
            row = {"rho": rho}
            row.update(_ef_interval_metrics(ef_true[has_gt], f_q, taus, prefix="ef"))
            rho_rows.append(row)
        metrics["ef_rho_sweep"] = rho_rows

    # EF point accuracy and bias, for every arm, from whatever it calls its EF.
    ok = has_gt & np.isfinite(ef_pred)
    metrics["ef_mae"] = float(np.mean(np.abs(ef_pred[ok] - ef_true[ok])))
    metrics["ef_r"] = _pearson(ef_pred, ef_true)
    metrics["ef_pred_sd_pp"] = float(100.0 * np.std(ef_pred[ok], ddof=1)) if ok.sum() > 1 else 0.0
    metrics["ef_true_sd_pp"] = float(100.0 * np.std(ef_true[ok], ddof=1)) if ok.sum() > 1 else 0.0
    res = bias_with_ci(ef_pred[ok], ef_true[ok], scale=100.0,
                       n_bootstrap=max(1, int(args.bias_bootstrap)), seed=int(args.bias_seed))
    metrics["ef_bias_pp"] = res["bias"]
    if args.bias_bootstrap > 0:
        metrics["ef_bias_pp_ci95_lo"] = res["ci95_lo"]
        metrics["ef_bias_pp_ci95_hi"] = res["ci95_hi"]
    metrics["bias_sign_convention"] = "prediction - reference"
    metrics["n_ef_unscorable"] = int((has_gt & ~np.isfinite(ef_pred)).sum())

    # ── provenance, before anything is written ──
    provenance = (
        RunProvenance(
            stage="eval_readout_arms",
            seed=args.bias_seed,
            effective_config={
                "readout": spec.name,
                "window": args.window,
                "taus": taus.tolist(),
                "rho": args.rho,
                "rho_sweep": args.rho_sweep,
                "ef_samples": args.ef_samples,
                "batch_size": args.batch_size,
                "max_files": args.max_files,
                "allow_train_split": bool(args.allow_train_split),
                "copula_seed": args.copula_seed,
            },
        )
        .with_dataset(manifest.provenance())
        .with_checkpoint(ckpt_path, role="model")
        .with_checkpoint(norms_path, role="norms")
    )
    if args.allow_train_split:
        isolation = {"split_isolation_checked": False,
                     "reason": "skipped (--allow_train_split); not a held-out result"}
    else:
        isolation = assert_disjoint_from_training(manifest, pred_df["stem"].tolist())
    provenance.add(split_isolation=isolation, n_evaluated_rows=int(len(pred_df)),
                   target_norms=norms.describe())

    if len(pred_df) != manifest.n_rows:
        raise RuntimeError(
            f"Scored {len(pred_df)} records but the manifest selection has "
            f"{manifest.n_rows}. Resolve the discrepancy before using these metrics."
        )

    record = provenance.to_dict()
    for col, value in provenance_columns(record).items():
        pred_df[col] = value
    metrics["provenance"] = {
        "dataset": record["dataset"],
        "checkpoint": record["checkpoint"],
        "code": record["code"],
        "environment": record["environment"],
        "split_isolation": isolation,
    }

    provenance.write(out_dir)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")

    print(f"\n{spec.name} / {manifest.split} / {args.window}:")
    keys = ["ef_mae", "ef_bias_pp", "ef_crps", "ef_cov90",
            "edv_mae_ml", "esv_mae_ml", "crps_vol_ml",
            "ordering_violation_rate_studies", "ef_out_of_domain_rate"]
    for key in keys:
        if key in metrics and isinstance(metrics[key], float):
            print(f"  {key:34s} {metrics[key]:.5f}")
    print(f"\nWrote predictions.csv, metrics.json, run_provenance.json to {out_dir}")


if __name__ == "__main__":
    main()
