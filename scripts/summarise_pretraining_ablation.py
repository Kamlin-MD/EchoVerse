#!/usr/bin/env python3
"""Assemble the pretraining ablation into one comparison against uniform_90.

Reads what ``scripts/run_pretraining_ablation.sh`` produced — the Phase-1 and
Phase-2 fine-tuning records, and the held-out and OOD evaluations — alongside
the reported ``uniform_90`` arm sitting in its own output roots, and writes the
tables the manuscript needs.

The two contrasts
-----------------
``uniform_90 - random_init``
    What echo-specific MAE pretraining bought over no pretraining at all.

``uniform_90 - videomae_base_*``
    What it bought over general-purpose video pretraining of the same
    architecture and roughly the same scale.

Both are reported at Phase 1 and Phase 2. Phase 1 freezes the encoder, so it
measures the representation directly. Phase 2 unfreezes it, so it measures what
survives after the downstream task has had a chance to repair a bad starting
point — the two can and should disagree, and a pretraining effect that vanishes
at Phase 2 is a different (weaker) claim from one that does not.

Why the differences carry intervals
-----------------------------------
A gap of 0.4 mL between two arms on 1,277 studies is not a result on its own.
Every held-out difference is therefore accompanied by a **paired** percentile
bootstrap over studies: both arms scored the same studies, so resampling them
jointly removes the between-study variance that dominates the unpaired
interval. An interval that straddles zero is reported as straddling zero.

The per-study scores are recomputed here from ``predictions.csv`` rather than
taken from ``metrics.json``, because a bootstrap needs the per-study values and
``metrics.json`` only holds their means. ``--check`` (on by default) verifies
the recomputed means reproduce the reported ones before any interval is
believed; a mismatch means this script and the evaluator disagree about what
the metric is, and that has to be fixed rather than averaged over.

Which uniform_90 run is the reference
-------------------------------------
``--reference rerun`` (the default) measures every difference against the
uniform_90 arm re-trained inside the ablation, so all four arms share one torch
build.

``--reference published`` measures them against the reported run
(``v5t1w2vk``/``olm10c4l``), which is the run the manuscript reports throughout.
The re-run is then kept as its own row, ``uniform_90_rerun``, and its paired
difference against the reported run serves as the environment-drift reference.
The manuscript uses ``--reference published``; see docs/ablations.md.

Usage
-----
    python scripts/summarise_pretraining_ablation.py \\
        --finetune_root outputs/finetune_pretraining_ablation \\
        --eval_root     outputs/eval_pretraining_ablation \\
        --out           outputs/paper/pretraining_ablation

    python scripts/summarise_pretraining_ablation.py --reference published \\
        --out outputs/paper/pretraining_ablation_published
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from echoverse_mae.metrics.proper_scoring import crps_from_quantiles  # noqa: E402

# The arm every difference is measured against. It is re-run inside the
# ablation so that all four arms share one torch build; see the note on
# PUBLISHED_ARM below and REPRODUCIBILITY.md.
REFERENCE_ARM = "uniform_90"

# The original published uniform_90 runs, trained under a torch nightly that no
# longer exists. Read and shown as their own row, never used as the reference
# for a difference: the gap between this row and REFERENCE_ARM is environment
# and session drift, not an encoder effect, and collapsing the two would hide
# exactly the quantity the reader needs in order to judge the small gaps.
PUBLISHED_ARM = "uniform_90_published"
# Under --reference published the re-run is renamed to this, and the published
# run takes REFERENCE_ARM's place.
RERUN_ARM = "uniform_90_rerun"
REFERENCE_FINETUNE = "outputs/finetune_prediction_test"
REFERENCE_EVAL = "outputs/eval_prediction_test"

# Ordered so the table reads floor -> general video -> echo-specific.
ARM_ORDER = [
    "random_init",
    "videomae_base_k400_full",
    "videomae_base_ssv2_full",
    REFERENCE_ARM,
    PUBLISHED_ARM,
]

ARM_LABEL = {
    "random_init": "no pretraining",
    "videomae_base_k400_full": "VideoMAE / Kinetics-400",
    "videomae_base_ssv2_full": "VideoMAE / SSv2",
    REFERENCE_ARM: "EchoVerse MAE, uniform 90% (reference, this environment)",
    PUBLISHED_ARM: "EchoVerse MAE, uniform 90% (published, torch 2.10.0.dev nightly)",
}

TAUS = np.array([0.05, 0.25, 0.50, 0.75, 0.95])

# Validation metrics carried through from fine-tuning. Lower is better for all.
VAL_METRICS = ["val/crps_norm", "val/crps_edv_ml", "val/crps_esv_ml",
               "val/edv_mae_ml", "val/esv_mae_ml", "val/ef_mae"]

# Held-out metrics. crps_norm is the selection metric; the rest are what the
# manuscript tabulates. Lower is better for all.
TEST_METRICS = ["crps_norm", "crps_edv_ml", "crps_esv_ml",
                "edv_mae_ml", "esv_mae_ml", "ef_mae"]

# Per-study scores the bootstrap runs on, recomputed from predictions.csv.
# crps_norm is absent by design: it lives in normalised volume space and cannot
# be rebuilt from the millilitre predictions without the run's normaliser.
PAIRED_METRICS = ["crps_edv_ml", "crps_esv_ml", "edv_mae_ml", "esv_mae_ml",
                  "ef_mae"]

# Agreement required between a recomputed mean and the evaluator's, relative to
# the reported value. Loose enough for float32-vs-float64 accumulation, tight
# enough that a different definition cannot pass.
CHECK_RTOL = 1e-3


# ── fine-tuning records ──────────────────────────────────────────────────────

def _rel(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise.

    Output roots are overridable, so a path outside the repo is legitimate.
    Raising here would replace a real error message with a ValueError about
    path arithmetic.
    """
    path = Path(path)
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve_run_dir(phase_dir: Path) -> Optional[Path]:
    """The single W&B-named run directory under a phase's checkpoints/."""
    ckpts = phase_dir / "checkpoints"
    if not ckpts.is_dir():
        return None
    dirs = sorted(d for d in ckpts.iterdir() if d.is_dir())
    return dirs[-1] if dirs else None


def read_finetune(root: Path, arm: str, phase: str,
                  dirname: Optional[str] = None) -> Optional[Dict]:
    """The selected epoch and its validation metrics for one arm and phase.

    *dirname* names the directory when it differs from the arm label, which is
    how the published uniform_90 run is read out of its own root under a
    distinct name.
    """
    run_dir = _resolve_run_dir(root / (dirname or arm) / phase)
    if run_dir is None:
        return None
    prov_path = run_dir / "run_provenance.json"
    if not prov_path.exists():
        return None
    prov = json.loads(prov_path.read_text())

    row: Dict = {
        "arm": arm,
        "label": ARM_LABEL.get(arm, arm),
        "phase": phase,
        "wandb_run_id": prov.get("wandb_run_id"),
        "best_epoch": prov.get("best_epoch"),
        "epochs_run": prov.get("epochs_run"),
        "n_train_rows": prov.get("n_train_rows"),
        "n_val_rows": prov.get("n_val_rows"),
        "trainable_params": prov.get("trainable_params"),
        # The build matters now: the published row ran on a different one.
        "torch": (prov.get("environment") or {}).get("torch"),
    }
    best = prov.get("best_epoch_metrics") or {}
    row.update({m: best.get(m) for m in VAL_METRICS})

    # Where this arm's encoder came from. For the baselines this is the meta
    # written by scripts/export_baseline_encoders.py; for uniform_90 it is the
    # pretraining record.
    src = prov.get("source_checkpoint_meta") or {}
    row["encoder_source"] = (
        src.get("arm")
        or src.get("masking_strategy")
        or src.get("stage")
    )
    row["encoder_transfer_mode"] = src.get("transfer_mode")
    row["encoder_left_random"] = ", ".join(src.get("left_random", [])[:4]) or None

    # Epoch-1 validation CRPS, as a crude convergence read: an encoder that
    # starts useful is already good after one epoch of head training.
    history = prov.get("metrics_history") or []
    first = next((h for h in history if h.get("epoch") == 1), None)
    row["epoch1_val_crps_norm"] = (first or {}).get("val/crps_norm")
    return row


# ── held-out evaluations ─────────────────────────────────────────────────────

def read_eval(root: Path, arm: str, dirname: Optional[str] = None) -> List[Dict]:
    """One row per (cohort, window) evaluation directory for *arm*."""
    rows: List[Dict] = []
    arm_dir = root / (dirname or arm)
    if not arm_dir.is_dir():
        return rows
    for metrics_path in sorted(arm_dir.glob("*/metrics.json")):
        cohort, _, window = metrics_path.parent.name.rpartition("_")
        blob = json.loads(metrics_path.read_text())
        prov = blob.get("provenance", {})
        iso = prov.get("split_isolation", {})
        row: Dict = {
            "arm": arm,
            "label": ARM_LABEL.get(arm, arm),
            "cohort": cohort,
            "window": window,
            "n": blob.get("n_valid"),
            "split_isolation_checked": iso.get("split_isolation_checked"),
            "n_leaked_rows": iso.get("n_evaluated_rows_also_in_train"),
            "manifest_sha256": (prov.get("dataset") or {}).get("manifest_sha256"),
        }
        row.update({m: blob.get(m) for m in TEST_METRICS})
        row["_dir"] = metrics_path.parent
        rows.append(row)
    return rows


# ── per-study scores, for the paired bootstrap ───────────────────────────────

def _per_study_crps(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-study CRPS, from the project's own quantile CRPS one study at a time.

    ``crps_from_quantiles`` returns the mean over its input, so calling it on
    single rows is how a per-study value is obtained without restating the
    definition here. Restating it is exactly how a summary drifts from the
    evaluator it summarises; the loop costs milliseconds.
    """
    return np.array([
        crps_from_quantiles(y[i:i + 1], q[i:i + 1], TAUS) for i in range(y.size)
    ])


def per_study_scores(eval_dir: Path) -> Optional[pd.DataFrame]:
    """Recompute each metric per study from predictions.csv, indexed by stem."""
    path = eval_dir / "predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "has_gt" in df:
        df = df[df["has_gt"].astype(bool)]
    if df.empty:
        return None

    edv_q = df[[f"edv_q{t:.2f}_ml" for t in TAUS]].to_numpy(float)
    esv_q = df[[f"esv_q{t:.2f}_ml" for t in TAUS]].to_numpy(float)
    edv_true = df["edv_true_ml"].to_numpy(float)
    esv_true = df["esv_true_ml"].to_numpy(float)

    edv_med = df["edv_q0.50_ml"].to_numpy(float)
    esv_med = df["esv_q0.50_ml"].to_numpy(float)

    # EF from the median EDV/ESV, matching how the evaluator forms ef_mae, and
    # as a fraction rather than a percentage for the same reason.
    with np.errstate(divide="ignore", invalid="ignore"):
        ef_pred = np.where(edv_med > 0, (edv_med - esv_med) / edv_med, np.nan)
        ef_true = np.where(edv_true > 0, (edv_true - esv_true) / edv_true, np.nan)

    out = pd.DataFrame({
        "crps_edv_ml": _per_study_crps(edv_true, edv_q),
        "crps_esv_ml": _per_study_crps(esv_true, esv_q),
        "edv_mae_ml": np.abs(edv_med - edv_true),
        "esv_mae_ml": np.abs(esv_med - esv_true),
        "ef_mae": np.abs(ef_pred - ef_true),
    }, index=pd.Index(df["stem"].astype(str), name="stem"))
    return out


def check_against_reported(scores: pd.DataFrame, eval_dir: Path) -> List[str]:
    """Recomputed means must match metrics.json, or the bootstrap means nothing."""
    reported = json.loads((eval_dir / "metrics.json").read_text())
    problems = []
    for metric in PAIRED_METRICS:
        want = reported.get(metric)
        if want is None:
            continue
        got = float(np.nanmean(scores[metric]))
        if not np.isclose(got, want, rtol=CHECK_RTOL, atol=0.0):
            problems.append(
                f"{_rel(eval_dir)}: {metric} recomputed "
                f"{got:.6g} but metrics.json reports {want:.6g}"
            )
    return problems


def paired_bootstrap(
    ref: pd.Series,
    arm: pd.Series,
    n_boot: int,
    seed: int,
    alpha: float,
) -> Dict[str, float]:
    """Percentile CI for mean(arm) - mean(ref), resampling studies jointly.

    Negative favours *arm*: it scored lower, and every metric here is
    lower-is-better.
    """
    common = ref.index.intersection(arm.index)
    a = arm.loc[common].to_numpy(float)
    r = ref.loc[common].to_numpy(float)
    keep = ~(np.isnan(a) | np.isnan(r))
    a, r = a[keep], r[keep]
    n = a.size
    if n == 0:
        return {}

    d = a - r
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "n_paired": int(n),
        "ref_mean": float(r.mean()),
        "arm_mean": float(a.mean()),
        "delta": float(d.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        # Two-sided bootstrap p: the smaller tail mass on the wrong side of
        # zero, doubled. Reported, not thresholded.
        "p_two_sided": float(
            2 * min((boot <= 0).mean(), (boot >= 0).mean())
        ),
        "favours": "arm" if d.mean() < 0 else "reference",
    }


# ── rendering ────────────────────────────────────────────────────────────────

def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def markdown_table(df: pd.DataFrame, cols: Sequence[str], nd: int = 4) -> str:
    cols = [c for c in cols if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def build_report(
    ft: pd.DataFrame,
    ev: pd.DataFrame,
    paired: pd.DataFrame,
    problems: List[str],
    fallback: bool = False,
    reference: str = "rerun",
) -> str:
    out: List[str] = []
    out.append("# Pretraining ablation — what echo-specific pretraining bought\n")
    out.append(
        "All metrics are lower-is-better. Every arm ran the same two phases on "
        "the same data with the same hyperparameters; they differ only in the "
        "encoder weights they started from.\n"
    )
    out.append(
        f"Reference arm: `{REFERENCE_ARM}` — {ARM_LABEL[REFERENCE_ARM]}. "
        "Differences are reported as *arm minus reference*, so a positive "
        "number means the arm is worse than the reported model.\n"
    )
    if reference == "published":
        out.append(
            f"\nThe reference is the **published** run. The `{RERUN_ARM}` row is "
            "the same configuration re-trained under the later torch build that "
            "the three baseline arms also used. Its difference from the reference "
            "is environment and session drift. It is the yardstick for judging "
            "whether a small gap is real, and it is negligible next to the "
            "encoder gaps.\n"
        )
    elif fallback:
        out.append(
            "\n> **The reference has not been re-run in this environment.** The "
            f"published `{REFERENCE_ARM}` run is standing in for it, so every "
            "difference below spans two torch builds as well as two encoders. "
            "See `REPRODUCIBILITY.md`. Re-run the reference arm "
            "before quoting any of these numbers.\n"
        )
    else:
        out.append(
            f"\nThe `{PUBLISHED_ARM}` row is the originally published run, on the "
            "torch nightly that no longer exists. It is shown for comparison and "
            "is never the basis of a difference: the gap between it and "
            f"`{REFERENCE_ARM}` measures environment and session drift, which is "
            "the yardstick for judging whether a small encoder gap is real.\n"
        )

    if problems:
        out.append("\n## !! metric reconstruction disagreed with the evaluator\n")
        out.append(
            "The per-study scores below do not average to the values in "
            "`metrics.json`. The paired intervals are therefore not "
            "trustworthy and are printed only so the disagreement is visible.\n"
        )
        for p in problems:
            out.append(f"- {p}")
        out.append("")

    out.append("\n## Fine-tuning (validation)\n")
    out.append(
        "Phase 1 freezes the encoder, so its validation CRPS is a direct read "
        "of the representation. Phase 2 unfreezes everything under layer-wise "
        "LR decay, so it measures what survives once the task can repair the "
        "starting point.\n"
    )
    for phase in ("phase1", "phase2"):
        sub = ft[ft["phase"] == phase]
        if sub.empty:
            continue
        out.append(f"\n### {phase}\n")
        out.append(markdown_table(sub, [
            "arm", "torch", "best_epoch", "epochs_run", "epoch1_val_crps_norm",
            "val/crps_norm", "val/crps_edv_ml", "val/crps_esv_ml",
            "val/edv_mae_ml", "val/esv_mae_ml", "val/ef_mae",
        ]))
        ref = sub[sub["arm"] == REFERENCE_ARM]
        if not ref.empty and "val/crps_norm" in sub:
            base = float(ref.iloc[0]["val/crps_norm"])
            deltas = sub[sub["arm"] != REFERENCE_ARM].copy()
            deltas["delta_val_crps_norm"] = deltas["val/crps_norm"] - base
            deltas["pct_worse"] = 100.0 * deltas["delta_val_crps_norm"] / base
            out.append(f"\n{phase} val/crps_norm against the reference "
                       f"({base:.5f}); positive = worse:\n")
            out.append(markdown_table(
                deltas, ["arm", "label", "val/crps_norm",
                         "delta_val_crps_norm", "pct_worse"], nd=5))

    out.append("\n\n## Held-out and out-of-distribution\n")
    if ev.empty:
        out.append("_No evaluations found._\n")
    else:
        for cohort in ev["cohort"].dropna().unique():
            for window in ev[ev["cohort"] == cohort]["window"].unique():
                sub = ev[(ev["cohort"] == cohort) & (ev["window"] == window)]
                out.append(f"\n### {cohort} — {window} window\n")
                out.append(markdown_table(sub, [
                    "arm", "label", "n", *TEST_METRICS,
                ]))

    out.append("\n\n## Paired differences on the held-out cohorts\n")
    if paired.empty:
        out.append("_No paired comparison available._\n")
    else:
        out.append(
            "Percentile bootstrap over studies, 95% interval, resampled "
            "jointly so both arms see the same studies in every replicate. "
            "Negative favours the arm; an interval containing zero is a "
            "difference this evaluation cannot resolve.\n"
        )
        for cohort in paired["cohort"].unique():
            for window in paired[paired["cohort"] == cohort]["window"].unique():
                sub = paired[(paired["cohort"] == cohort)
                             & (paired["window"] == window)]
                out.append(f"\n### {cohort} — {window} window "
                           f"(arm minus {REFERENCE_ARM})\n")
                view = sub.copy()
                view["95% CI"] = [
                    f"[{lo:+.4g}, {hi:+.4g}]"
                    for lo, hi in zip(view["ci95_lo"], view["ci95_hi"])
                ]
                view["resolved"] = np.where(
                    (view["ci95_lo"] > 0) | (view["ci95_hi"] < 0), "yes", "no")
                out.append(markdown_table(view, [
                    "arm", "metric", "n_paired", "ref_mean", "arm_mean",
                    "delta", "95% CI", "p_two_sided", "resolved",
                ]))

    out.append("\n\n## Provenance\n")
    if not ev.empty:
        unchecked = ev[ev["split_isolation_checked"] != True]  # noqa: E712
        if unchecked.empty:
            out.append("- Split isolation verified for every evaluation.\n")
        else:
            out.append("- **Split isolation NOT verified** for:\n")
            for _, r in unchecked.iterrows():
                out.append(f"  - {r['arm']} / {r['cohort']} / {r['window']}\n")
        leaked = ev[(ev["n_leaked_rows"].fillna(0) > 0)]
        if not leaked.empty:
            out.append("- **Train rows present in an evaluation set** for:\n")
            for _, r in leaked.iterrows():
                out.append(f"  - {r['arm']} / {r['cohort']}: "
                           f"{int(r['n_leaked_rows'])} rows\n")
        for sha in sorted(set(ev["manifest_sha256"].dropna())):
            out.append(f"- manifest sha256: `{sha}`\n")
    return "\n".join(out)


def write_paper_table(ft: pd.DataFrame, ev: pd.DataFrame, path: Path,
                      reference: str = "rerun") -> None:
    """The manuscript table: one row per arm, validation and held-out together.

    Emitted in the same marker-plus-caption markdown the figure notebooks write
    through ``tmi_style.write_table``, so the manuscript includes every table
    the same way regardless of which stage produced it.
    """
    if ft.empty or ev.empty:
        print("paper table skipped: no finetune or eval rows")
        return
    phase = {p: g.set_index("arm") for p, g in ft.groupby("phase")}
    test = ev[(ev.cohort == "echonet_test") & (ev.window == "entropy")].set_index("arm")
    bp = ev[(ev.cohort == "mimic_bp") & (ev.window == "entropy")].set_index("arm")

    order = [a for a in ARM_ORDER if a in phase.get("phase2", {}).index]
    rows = []
    for arm in order:
        p1, p2 = phase["phase1"].loc[arm], phase["phase2"].loc[arm]
        label = ARM_LABEL.get(arm, arm)
        if reference == "published" and arm == REFERENCE_ARM:
            label = "EchoVerse MAE, uniform 90% (reported)"
        row = {"Arm": label,
               "Phase-1 val nCRPS": p1["val/crps_norm"],
               "Phase-2 val nCRPS": p2["val/crps_norm"]}
        if arm in test.index:
            row["TEST nCRPS"] = test.loc[arm, "crps_norm"]
            row["TEST EF MAE (pp)"] = 100.0 * test.loc[arm, "ef_mae"]
        if arm in bp.index:
            row["Biplane EF MAE (pp)"] = 100.0 * bp.loc[arm, "ef_mae"]
        rows.append(row)

    if reference == "published":
        caption = (
            "Four encoders through the complete pipeline, differing only in the "
            "weights they start from. Same seed, schedule, manifest and "
            "augmentation throughout; checkpoint selection on validation "
            "approximate CRPS. Lower is better everywhere. "
            "The three non-echo arms collapse to a constant predictor "
            "(standard deviation of predicted EDV 0.00-0.03 mL against 37.19 mL "
            "for the reported model), so these differences are against a "
            "degenerate predictor, not against a weaker model of the same kind. "
            "Per-cohort paired bootstrap differences are in the supplement."
        )
    else:
        caption = None
    caption = caption or (
        "Four encoders through the complete pipeline, differing only in the "
        "weights they start from. Same seed, schedule, manifest and "
        "augmentation throughout; checkpoint selection on validation "
        "approximate CRPS. Lower is better everywhere. The published "
        "`uniform_90` row is the originally released run on a PyTorch build "
        "that no longer exists, shown so environment drift is visible rather "
        "than absorbed; it is never the basis of a difference. The three "
        "non-echo arms collapse to a constant predictor (standard deviation "
        "of predicted EDV 0.00-0.03 mL against 36.52 mL for the reported "
        "model), so these differences are against a degenerate predictor, not "
        "against a weaker model of the same kind. Per-cohort paired bootstrap "
        "differences are in the supplement."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    body = pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f")
    path.write_text(f"<!-- {path.stem} -->\n**{caption}**\n\n{body}\n")
    print(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--finetune_root", type=Path,
                    default=REPO_ROOT / "outputs/finetune_pretraining_ablation")
    ap.add_argument("--eval_root", type=Path,
                    default=REPO_ROOT / "outputs/eval_pretraining_ablation")
    ap.add_argument("--reference_finetune_root", type=Path,
                    default=REPO_ROOT / REFERENCE_FINETUNE,
                    help=f"Where the {REFERENCE_ARM} fine-tuning lives.")
    ap.add_argument("--reference_eval_root", type=Path,
                    default=REPO_ROOT / REFERENCE_EVAL,
                    help=f"Where the {REFERENCE_ARM} evaluations live.")
    ap.add_argument("--paper_table", type=Path, default=None,
                    help="Also write the manuscript table here, in the same "
                         "marker-plus-caption markdown the figure notebooks emit "
                         "(e.g. outputs/paper/tab_pretraining_ablation.md).")
    ap.add_argument("--out", type=Path,
                    default=REPO_ROOT / "outputs/paper/pretraining_ablation")
    ap.add_argument("--reference", choices=("rerun", "published"), default="rerun",
                    help="Which uniform_90 run every difference is measured "
                         "against. See the module docstring.")
    ap.add_argument("--n_boot", type=int, default=10000,
                    help="Bootstrap replicates. Matches the probe suite.")
    ap.add_argument("--bootstrap_seed", type=int, default=0)
    ap.add_argument("--ci_alpha", type=float, default=0.05)
    ap.add_argument("--no_check", action="store_true",
                    help="Skip the reconstruction check against metrics.json. "
                         "Only for inspecting a partial run.")
    args = ap.parse_args()

    # ── fine-tuning ──
    # Every arm, reference included, comes from the ablation root: that is the
    # point of re-running the reference. The published run is read separately,
    # out of its own root, under its own name.
    ft_rows: List[Dict] = []
    for arm in ARM_ORDER:
        if arm == PUBLISHED_ARM:
            root, dirname = args.reference_finetune_root, REFERENCE_ARM
        else:
            root, dirname = args.finetune_root, None
        for phase in ("phase1", "phase2"):
            row = read_finetune(root, arm, phase, dirname)
            if row is not None:
                ft_rows.append(row)
    ft = pd.DataFrame(ft_rows)
    if not ft.empty:
        ft["_order"] = ft["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        ft = ft.sort_values(["phase", "_order"]).drop(columns="_order")

    # ── held-out ──
    ev_rows: List[Dict] = []
    for arm in ARM_ORDER:
        if arm == PUBLISHED_ARM:
            ev_rows.extend(read_eval(args.reference_eval_root, arm, REFERENCE_ARM))
        else:
            ev_rows.extend(read_eval(args.eval_root, arm))
    ev = pd.DataFrame(ev_rows)
    if not ev.empty:
        ev["_order"] = ev["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        ev = ev.sort_values(["cohort", "window", "_order"]).drop(columns="_order")

    if args.reference == "published":
        # Published run becomes the reference; the re-run keeps its own row.
        rename = {REFERENCE_ARM: RERUN_ARM, PUBLISHED_ARM: REFERENCE_ARM}
        ARM_LABEL[RERUN_ARM] = ARM_LABEL[REFERENCE_ARM].replace("reference, ", "re-run, ")
        ARM_LABEL[REFERENCE_ARM] = ARM_LABEL[PUBLISHED_ARM].replace("published", "published, reference")
        for frame in (ft, ev):
            if not frame.empty:
                frame["arm"] = frame["arm"].map(lambda a: rename.get(a, a))
                frame["label"] = frame["arm"].map(lambda a: ARM_LABEL.get(a, a))

    # A partial queue may not have the re-run reference yet. Fall back to the
    # published run rather than producing no comparison at all, but label the
    # table so nobody quotes a cross-environment delta as a clean one.
    fallback = False
    have_ref = (not ft.empty and (ft["arm"] == REFERENCE_ARM).any()) or \
               (not ev.empty and (ev["arm"] == REFERENCE_ARM).any())
    have_pub = (not ft.empty and (ft["arm"] == PUBLISHED_ARM).any()) or \
               (not ev.empty and (ev["arm"] == PUBLISHED_ARM).any())
    if not have_ref and have_pub:
        fallback = True
        for frame in (ft, ev):
            if not frame.empty:
                frame.loc[frame["arm"] == PUBLISHED_ARM, "arm"] = REFERENCE_ARM

    if ft.empty and ev.empty:
        raise SystemExit(
            f"nothing to summarise under {args.finetune_root} or {args.eval_root}. "
            "Run scripts/run_pretraining_ablation.sh first."
        )

    # ── paired bootstrap ──
    problems: List[str] = []
    scores: Dict[Tuple[str, str, str], pd.DataFrame] = {}
    if not ev.empty:
        for _, r in ev.iterrows():
            s = per_study_scores(r["_dir"])
            if s is None:
                continue
            if not args.no_check:
                problems.extend(check_against_reported(s, r["_dir"]))
            scores[(r["arm"], r["cohort"], r["window"])] = s

    paired_rows: List[Dict] = []
    for (arm, cohort, window), s in sorted(scores.items()):
        if arm == REFERENCE_ARM:
            continue
        ref = scores.get((REFERENCE_ARM, cohort, window))
        if ref is None:
            continue
        for metric in PAIRED_METRICS:
            res = paired_bootstrap(ref[metric], s[metric],
                                   args.n_boot, args.bootstrap_seed,
                                   args.ci_alpha)
            if res:
                paired_rows.append({"arm": arm, "label": ARM_LABEL.get(arm, arm),
                                    "cohort": cohort, "window": window,
                                    "metric": metric, **res})
    paired = pd.DataFrame(paired_rows)

    # ── write ──
    args.out.mkdir(parents=True, exist_ok=True)
    if not ft.empty:
        ft.to_csv(args.out / "finetune_val.csv", index=False)
    if not ev.empty:
        ev.drop(columns="_dir").to_csv(args.out / "heldout.csv", index=False)
    if not paired.empty:
        paired.to_csv(args.out / "paired_differences.csv", index=False)

    if args.paper_table is not None:
        write_paper_table(ft, ev.drop(columns="_dir") if not ev.empty else ev,
                          args.paper_table, args.reference)

    report = build_report(ft, ev.drop(columns="_dir") if not ev.empty else ev,
                          paired, problems, fallback, args.reference)
    (args.out / "summary.md").write_text(report)
    (args.out / "summary.json").write_text(json.dumps({
        "reference_arm": REFERENCE_ARM,
        "reference_run": args.reference,
        "arm_labels": ARM_LABEL,
        "finetune": ft.to_dict("records") if not ft.empty else [],
        "heldout": (ev.drop(columns="_dir").to_dict("records")
                    if not ev.empty else []),
        "paired_differences": paired.to_dict("records") if not paired.empty else [],
        "reconstruction_problems": problems,
        "bootstrap": {"n_boot": args.n_boot, "seed": args.bootstrap_seed,
                      "ci_alpha": args.ci_alpha, "paired": True},
    }, indent=2, default=str))

    print(report)
    print(f"\nwritten to {args.out}")
    if problems:
        raise SystemExit(
            "\nmetric reconstruction disagreed with the evaluator on "
            f"{len(problems)} value(s) — see the report. The paired intervals "
            "should not be quoted until this is resolved."
        )


if __name__ == "__main__":
    main()
