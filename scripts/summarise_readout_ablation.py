#!/usr/bin/env python3
"""Assemble the read-out ablation into one comparison against the proposed head.

Reads what ``scripts/run_readout_ablation.sh`` produced — each arm's two
Bayesian sweeps, the trial each was selected on, and the four cohort
evaluations — and writes the tables the manuscript needs.

The comparison is reported in three groups, in this order, because they support
claims of different strengths and conflating them is how an ablation gets
oversold.

**1. Structural validity.** Whether an arm can emit an inadmissible
measurement: EDV below ESV, a non-positive volume, an EF outside [0, 1). These
are deterministic counts. The proposed head's ordering property is a
consequence of pooling one value sequence with opposing weights and holds for
every input, so a zero here is not a lucky run and a non-zero elsewhere is not
noise. This group needs no interval and does not depend on the seed.

**2. Accuracy.** Component and EF error, with a paired percentile bootstrap
against the proposed head. One seed per arm, so a gap smaller than the
fine-tuning pipeline's seed-to-seed spread is not resolved here — and that
spread has never been measured for this pipeline. Intervals that contain zero
are reported as containing zero, and a difference this design cannot resolve is
described as unresolved rather than as a tie in the proposed head's favour.

**3. Uncertainty, and what it rests on.** Coverage and width for whatever each
arm predicts, plus the correlation sweep. A volume arm's EF interval is
propagated from two marginals through an assumed Gaussian copula; an EF arm's
is fitted. The second needs no dependence assumption and is expected to score
better on EF interval metrics for that reason. The table says which is which
next to every number, because a reader comparing them without that context
would draw the wrong conclusion.

Why the search budgets are in the first table
---------------------------------------------
The comparison only means anything if each read-out was given the same chance.
The trial count, the epoch budget, the search space and the winning
hyperparameters are therefore reported per arm before any result, so a reader
can check that the baselines were not run on the proposed head's settings —
which is the objection this experiment exists to remove.

Usage
-----
    python scripts/summarise_readout_ablation.py \\
        --finetune_root outputs/finetune_readout_ablation \\
        --eval_root     outputs/eval_readout_ablation \\
        --out           outputs/paper/readout_ablation \\
        --paper_table   outputs/paper/tab_readout_ablation.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from echoverse_mae.metrics.proper_scoring import crps_from_quantiles  # noqa: E402
from echoverse_mae.models.readout_ablation import (  # noqa: E402
    ARM_ORDER,
    HEAD_SPECS,
    SHARED_MIL,
    head_spec,
)

# Imported rather than restated: the interval construction and the table
# rendering are the same ones the pretraining ablation reports through, and two
# summaries that build their intervals differently cannot be read side by side.
from summarise_pretraining_ablation import (  # noqa: E402
    markdown_table,
    paired_bootstrap,
)

REFERENCE_ARM = SHARED_MIL
TAUS = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
CHECK_RTOL = 1e-3

ARM_LABEL = {name: spec.description for name, spec in HEAD_SPECS.items()}

# Group 1. Rates are fractions of studies unless the name says otherwise.
VALIDITY_COLS = [
    "ordering_guaranteed_by_construction",
    "ordering_violation_rate_studies",
    "ordering_violation_rate_levels",
    "ordering_violation_max_magnitude_ml",
    "edv_nonpositive_rate_studies",
    "esv_nonpositive_rate_studies",
    "ef_out_of_domain_rate",
]

# Group 2.
ACCURACY_COLS = [
    "edv_mae_ml", "esv_mae_ml", "ef_mae",
    # The per-volume CRPS is carried as well as the averaged one: it is what the
    # entropy-protocol evaluator writes, and without it the protocol contrast in
    # section 4 has nothing on the centred-window side to difference against.
    "crps_edv_ml", "crps_esv_ml", "crps_vol_ml", "ef_crps",
    "edv_r", "esv_r", "ef_r",
    "edv_bias_ml", "esv_bias_ml", "ef_bias_pp",
    "edv_pred_sd_ml", "ef_pred_sd_pp",
]

# Group 3.
UNCERTAINTY_COLS = [
    "edv_cov90", "edv_w90", "esv_cov90", "esv_w90",
    "ef_cov50", "ef_w50_pp", "ef_cov90", "ef_w90_pp",
    "ef_distribution_source",
]

# Per-study scores the paired bootstrap runs on. Which of them exist depends on
# the arm: an EF arm has no component scores, and that absence is the result
# rather than a missing value to impute.
PAIRED_METRICS = ["ef_mae", "ef_crps", "crps_edv_ml", "crps_esv_ml",
                  "edv_mae_ml", "esv_mae_ml"]


# The entropy protocol is scored by scripts/eval_curve_mil.py, whose metrics.json
# carries a different and smaller key set than the ablation evaluator's. Only
# keys both write are compared, so a protocol contrast is never assembled from
# two different definitions of a metric.
ENTROPY_COLS = ["edv_mae_ml", "esv_mae_ml", "ef_mae", "ef_bias_pp",
                "crps_edv_ml", "crps_esv_ml", "ef_crps"]


def _rel(path: Path) -> str:
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ── the searches ─────────────────────────────────────────────────────────────

def read_search(root: Path, arm: str, phase: str) -> Optional[Dict]:
    """Budget, winner and winning hyperparameters for one arm and phase."""
    phase_dir = root / arm / phase
    selected_path = phase_dir / "selected_trial.json"
    if not selected_path.exists():
        return None
    selected = json.loads(selected_path.read_text())

    row: Dict = {
        "arm": arm,
        "phase": phase,
        "n_trials": selected.get("n_trials"),
        "n_finished": selected.get("n_finished"),
        "selection_metric": selected.get("selection_metric"),
        "selected_value": selected.get("selected_value"),
        "selected_run_id": selected.get("selected_run_id"),
        "selected_best_epoch": selected.get("selected_best_epoch"),
    }

    sweep_path = phase_dir / "sweep_complete.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text())
        row["sweep_mode"] = sweep.get("mode")
        row["sweep_id"] = sweep.get("sweep_id")
        row["trial_epochs"] = sweep.get("epochs")
        row["sweep_config"] = sweep.get("config")

    # The winning trial's own record: the hyperparameters it ran, the build it
    # ran on, and how much of the model its head accounts for.
    winner = Path(selected.get("checkpoint", "")).parent
    prov_path = winner / "run_provenance.json"
    if prov_path.exists():
        prov = json.loads(prov_path.read_text())
        cfg = prov.get("effective_config") or {}
        optim = cfg.get("optim") or {}
        model = cfg.get("model") or {}
        train = cfg.get("train") or {}
        mil = ((cfg.get("mil") or {}).get("alpha") or {})
        row.update({
            "torch": (prov.get("environment") or {}).get("torch"),
            "lr": optim.get("lr"),
            "weight_decay": optim.get("weight_decay"),
            "llrd_decay": optim.get("llrd_decay"),
            "head_hidden": model.get("head_hidden"),
            "head_dropout": model.get("head_dropout"),
            "augmentation": train.get("augmentation"),
            "epochs": train.get("epochs"),
            "alpha_end": mil.get("end"),
            "head_params": prov.get("head_params"),
            "total_params": prov.get("total_params"),
            "trainable_params": prov.get("trainable_params"),
            "n_train_rows": prov.get("n_train_rows"),
            "n_val_rows": prov.get("n_val_rows"),
        })
        best = prov.get("best_epoch_metrics") or {}
        for key in ("val/ef_mae", "val/crps_vol_ml", "val/crps_ef",
                    "val/edv_mae_ml", "val/esv_mae_ml"):
            row[key] = best.get(key)
    return row


# ── the evaluations ──────────────────────────────────────────────────────────

def read_eval(root: Path, arm: str) -> List[Dict]:
    rows: List[Dict] = []
    arm_dir = root / arm
    if not arm_dir.is_dir():
        return rows
    for metrics_path in sorted(arm_dir.glob("*/metrics.json")):
        cohort, _, window = metrics_path.parent.name.rpartition("_")
        blob = json.loads(metrics_path.read_text())
        prov = blob.get("provenance", {})
        iso = prov.get("split_isolation", {})
        row: Dict = {
            "arm": arm,
            "cohort": cohort,
            "window": window,
            "n": blob.get("n_valid"),
            "split_isolation_checked": iso.get("split_isolation_checked"),
            "n_leaked_rows": iso.get("n_evaluated_rows_also_in_train"),
            "manifest_sha256": (prov.get("dataset") or {}).get("manifest_sha256"),
            "reports_components": blob.get("reports_components"),
            "_dir": metrics_path.parent,
            "_rho_sweep": blob.get("ef_rho_sweep"),
        }
        for key in VALIDITY_COLS + ACCURACY_COLS + UNCERTAINTY_COLS:
            row[key] = blob.get(key)
        if row.get("reports_components") is False:
            # "False" here would read as "this arm violates the ordering". It
            # does not: it never states the pair whose order is in question, so
            # the property is not applicable rather than absent.
            row["ordering_guaranteed_by_construction"] = None
        rows.append(row)
    return rows


def read_entropy_eval(root: Optional[Path], arm: str) -> List[Dict]:
    """The deployed entropy protocol, for the arms that can run it."""
    rows: List[Dict] = []
    if root is None or not (root / arm).is_dir():
        return rows
    for metrics_path in sorted((root / arm).glob("*/metrics.json")):
        cohort, _, window = metrics_path.parent.name.rpartition("_")
        blob = json.loads(metrics_path.read_text())
        row: Dict = {"arm": arm, "cohort": cohort, "window": window,
                     "n": blob.get("n_valid")}
        row.update({k: blob.get(k) for k in ENTROPY_COLS})
        rows.append(row)
    return rows


# ── per-study scores ─────────────────────────────────────────────────────────

def _per_study_crps(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.array([
        crps_from_quantiles(y[i:i + 1], q[i:i + 1], TAUS) if np.isfinite(y[i])
        and np.all(np.isfinite(q[i])) else np.nan
        for i in range(y.size)
    ])


def per_study_scores(eval_dir: Path) -> Optional[pd.DataFrame]:
    """Rebuild each available metric per study, indexed by stem."""
    path = eval_dir / "predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "has_gt" in df:
        df = df[df["has_gt"].astype(bool)]
    if df.empty:
        return None

    out = pd.DataFrame(index=pd.Index(df["stem"].astype(str), name="stem"))
    ef_true = df["ef_true"].to_numpy(float)
    ef_pred = df["ef_pred"].to_numpy(float)
    out["ef_mae"] = np.abs(ef_pred - ef_true)
    if "ef_crps_study" in df:
        out["ef_crps"] = df["ef_crps_study"].to_numpy(float)

    vol_cols = [f"edv_q{t:.2f}_ml" for t in TAUS]
    if all(c in df.columns for c in vol_cols):
        edv_q = df[vol_cols].to_numpy(float)
        esv_q = df[[f"esv_q{t:.2f}_ml" for t in TAUS]].to_numpy(float)
        edv_true = df["edv_true_ml"].to_numpy(float)
        esv_true = df["esv_true_ml"].to_numpy(float)
        out["crps_edv_ml"] = _per_study_crps(edv_true, edv_q)
        out["crps_esv_ml"] = _per_study_crps(esv_true, esv_q)
        out["edv_mae_ml"] = np.abs(df["edv_q0.50_ml"].to_numpy(float) - edv_true)
        out["esv_mae_ml"] = np.abs(df["esv_q0.50_ml"].to_numpy(float) - esv_true)
    return out


def check_against_reported(scores: pd.DataFrame, eval_dir: Path) -> List[str]:
    """Recomputed means must match metrics.json, or the intervals mean nothing."""
    reported = json.loads((eval_dir / "metrics.json").read_text())
    problems = []
    for metric in scores.columns:
        want = reported.get(metric)
        if want is None or not isinstance(want, (int, float)):
            continue
        got = float(np.nanmean(scores[metric]))
        if not np.isclose(got, want, rtol=CHECK_RTOL, atol=0.0):
            problems.append(
                f"{_rel(eval_dir)}: {metric} recomputed {got:.6g} but metrics.json "
                f"reports {want:.6g}"
            )
    return problems


# ── rendering ────────────────────────────────────────────────────────────────

def build_report(
    search: pd.DataFrame,
    ev: pd.DataFrame,
    paired: pd.DataFrame,
    rho: pd.DataFrame,
    problems: List[str],
    entropy: pd.DataFrame,
) -> str:
    out: List[str] = []
    out.append("# Read-out ablation — does the shared-volume quantile MIL earn its place?\n")
    out.append(
        "One encoder (`uniform_90`), one dataset, one split, one window policy, "
        "six read-outs. Each arm of the ladder adds one structural commitment to "
        "the one before it, so a difference between neighbours attributes to that "
        "commitment.\n"
    )
    out.append(f"Reference arm: `{REFERENCE_ARM}` — {ARM_LABEL[REFERENCE_ARM]}. "
               "Paired differences are *arm minus reference*, so a positive number "
               "means the arm scored worse on a lower-is-better metric.\n")
    out.append(
        "\nAll arms are evaluated on a single centred window. The reported "
        "entropy-window protocol needs a selector and three of the six arms have "
        "none, so using it where available would put the inference rule inside a "
        "comparison meant to isolate the read-out. The proposed system's "
        "entropy-protocol numbers are reported separately in the main results.\n"
    )

    if problems:
        out.append("\n## !! metric reconstruction disagreed with the evaluator\n")
        out.append(
            "The per-study scores do not average to the values in `metrics.json`, "
            "so the paired intervals below are not trustworthy. They are printed "
            "only so the disagreement is visible.\n"
        )
        out.extend(f"- {p}" for p in problems)
        out.append("")

    out.append("\n## 0. What each arm was given\n")
    out.append(
        "Every arm ran its own Bayesian search over the same space with the same "
        "trial budget at both phases, the reference included: its published "
        "hyperparameters are deliberately not reused here. If the trial counts "
        "below are not equal across arms, the comparison is not matched and the "
        "rest of this report should not be quoted.\n"
    )
    for phase in ("phase1", "phase2"):
        sub = search[search["phase"] == phase]
        if sub.empty:
            continue
        out.append(f"\n### {phase}\n")
        out.append(markdown_table(sub, [
            "arm", "sweep_mode", "n_trials", "n_finished", "trial_epochs",
            "selection_metric", "selected_value", "selected_best_epoch",
            "lr", "weight_decay", "llrd_decay", "head_hidden", "head_dropout",
            "augmentation", "alpha_end", "head_params", "torch",
        ], nd=5))

    out.append("\n\n## 1. Structural validity\n")
    out.append(
        "Deterministic counts, no interval and no seed dependence. "
        "`ordering_guaranteed_by_construction` is a property of the head, not a "
        "measurement: pooling one value sequence with opposing softmax weights "
        "gives EDV >= ESV at every quantile index for every input, and nothing in "
        "the loss asks for it. An arm with no component volumes cannot be checked "
        "for ordering at all, which is itself the finding for those arms.\n"
    )
    if ev.empty:
        out.append("_No evaluations found._\n")
    else:
        for cohort in ev["cohort"].dropna().unique():
            sub = ev[ev["cohort"] == cohort]
            out.append(f"\n### {cohort}\n")
            out.append(markdown_table(sub, ["arm", "n", "reports_components", *VALIDITY_COLS], nd=4))

    out.append("\n\n## 2. Accuracy\n")
    if not ev.empty:
        for cohort in ev["cohort"].dropna().unique():
            sub = ev[ev["cohort"] == cohort]
            out.append(f"\n### {cohort}\n")
            out.append(markdown_table(sub, ["arm", "n", *ACCURACY_COLS], nd=4))

    out.append("\n\n### Paired differences against the proposed head\n")
    if paired.empty:
        out.append("_No paired comparison available._\n")
    else:
        out.append(
            "Percentile bootstrap over studies, 95% interval, resampled jointly so "
            "both arms see the same studies in every replicate. One seed per arm: "
            "an interval containing zero is a difference this design cannot "
            "resolve, not a demonstrated equivalence.\n"
        )
        for cohort in paired["cohort"].unique():
            sub = paired[paired["cohort"] == cohort].copy()
            out.append(f"\n#### {cohort} (arm minus {REFERENCE_ARM})\n")
            sub["95% CI"] = [f"[{lo:+.4g}, {hi:+.4g}]"
                             for lo, hi in zip(sub["ci95_lo"], sub["ci95_hi"])]
            sub["resolved"] = np.where(
                (sub["ci95_lo"] > 0) | (sub["ci95_hi"] < 0), "yes", "no")
            out.append(markdown_table(sub, [
                "arm", "metric", "n_paired", "ref_mean", "arm_mean", "delta",
                "95% CI", "p_two_sided", "resolved",
            ]))

    out.append("\n\n## 3. Uncertainty, and what it rests on\n")
    out.append(
        "`ef_distribution_source` is the column to read first. A volume arm's EF "
        "interval is propagated from two volume marginals through a Gaussian "
        "copula at an assumed correlation, which the marginals do not identify; an "
        "EF arm's is fitted on EF directly and carries no such assumption. A "
        "better EF interval score for a fitted distribution is expected and is "
        "not evidence about the read-out structure.\n"
    )
    if not ev.empty:
        for cohort in ev["cohort"].dropna().unique():
            sub = ev[ev["cohort"] == cohort]
            out.append(f"\n### {cohort}\n")
            out.append(markdown_table(sub, ["arm", "n", *UNCERTAINTY_COLS], nd=4))

    out.append("\n\n### EF interval against the assumed EDV-ESV correlation\n")
    if rho.empty:
        out.append("_No correlation sweep available (no arm predicts components)._\n")
    else:
        out.append(
            "Coverage and width of the propagated EF interval as the copula "
            "correlation varies. The spread across rows is the part of the "
            "reported EF calibration that comes from the dependence assumption "
            "rather than from the model.\n"
        )
        for cohort in rho["cohort"].unique():
            sub = rho[rho["cohort"] == cohort]
            out.append(f"\n#### {cohort}\n")
            out.append(markdown_table(sub, [
                "arm", "rho", "ef_crps", "ef_cov50", "ef_w50_pp",
                "ef_cov90", "ef_w90_pp",
            ]))

    out.append("\n\n## 4. What the deployed inference protocol adds\n")
    if entropy.empty:
        out.append("_Not run. `--stages eval_entropy` scores the selector arms "
                   "under the entropy window protocol._\n")
    else:
        out.append(
            "Entropy windowing scores candidate windows by selector "
            "concentration and ensembles the most concentrated three. Only the "
            "arms with a selector can run it, so **these rows are not part of "
            "the matched comparison** and must not be read against the "
            "single-window arms above. What they isolate is the other half of "
            "the question the matched table cannot answer: how much of an arm's "
            "error is its read-out and how much is the single centred window "
            "the matched protocol imposes on it. Deltas are within arm, "
            "entropy minus centred; negative means the protocol helped.\n"
        )
        view = entropy.copy()
        out.append(markdown_table(view, ["arm", "cohort", "n", *ENTROPY_COLS], nd=4))
        deltas = []
        for _, r in entropy.iterrows():
            base = ev[(ev.arm == r["arm"]) & (ev.cohort == r["cohort"])]
            if base.empty:
                continue
            row = {"arm": r["arm"], "cohort": r["cohort"]}
            for col in ENTROPY_COLS:
                a, b = r.get(col), base.iloc[0].get(col)
                row[col] = (None if a is None or b is None
                            or (isinstance(a, float) and np.isnan(a))
                            or (isinstance(b, float) and np.isnan(b))
                            else float(a) - float(b))
            deltas.append(row)
        if deltas:
            out.append("\n### Entropy minus centred window, within arm\n")
            out.append(markdown_table(pd.DataFrame(deltas),
                                      ["arm", "cohort", *ENTROPY_COLS], nd=4))

    out.append("\n\n## Provenance\n")
    if not ev.empty:
        unchecked = ev[ev["split_isolation_checked"] != True]  # noqa: E712
        if unchecked.empty:
            out.append("- Split isolation verified for every evaluation.\n")
        else:
            out.append("- **Split isolation NOT verified** for:\n")
            for _, r in unchecked.iterrows():
                out.append(f"  - {r['arm']} / {r['cohort']}\n")
        leaked = ev[ev["n_leaked_rows"].fillna(0) > 0]
        if not leaked.empty:
            out.append("- **Train rows present in an evaluation set** for:\n")
            for _, r in leaked.iterrows():
                out.append(f"  - {r['arm']} / {r['cohort']}: {int(r['n_leaked_rows'])} rows\n")
        for sha in sorted(set(ev["manifest_sha256"].dropna())):
            out.append(f"- manifest sha256: `{sha}`\n")
    if not search.empty:
        # Arms that predict volumes must have been selected on the same
        # quantity, or their winning checkpoints were chosen by different
        # criteria and the comparison is between two selection procedures as
        # well as two read-outs.
        for phase in sorted(set(search["phase"])):
            sub = search[search["phase"] == phase]
            volume_metrics = sorted(set(
                sub[sub["selection_metric"] != "val/crps_ef"]["selection_metric"].dropna()
            ))
            if len(volume_metrics) > 1:
                out.append(
                    f"- **{phase}: volume arms were selected on different metrics** "
                    f"({volume_metrics}). Re-run them on one criterion before "
                    "quoting the comparison.\n"
                )
        trial_counts = sorted(set(search["n_trials"].dropna()))
        if len(trial_counts) > 1:
            out.append(
                f"- **Unequal search budgets across arms** (trials: {trial_counts}). "
                "The premise of the comparison is that each read-out got the same "
                "chance; it did not.\n"
            )
        builds = sorted(set(search["torch"].dropna()))
        if len(builds) > 1:
            out.append(
                f"- **More than one torch build across arms** ({builds}). The "
                "comparison spans environments as well as read-outs.\n"
            )
        elif builds:
            out.append(f"- every arm trained on torch {builds[0]}\n")
    return "\n".join(out)


def write_paper_table(search: pd.DataFrame, ev: pd.DataFrame, path: Path) -> None:
    """The manuscript table: the ladder, its guarantees, and what it costs."""
    if ev.empty:
        print("paper table skipped: no eval rows")
        return
    test = ev[ev.cohort == "echonet_test"].set_index("arm")
    bp = ev[ev.cohort == "mimic_bp"].set_index("arm")
    p2 = (search[search.phase == "phase2"].set_index("arm")
          if not search.empty else pd.DataFrame())

    def num(value, digits: int = 2, scale: float = 1.0, absent: str = "—") -> str:
        """A number, or a mark saying the arm does not produce one.

        An arm that never predicts EDV has no EDV error. Printing a blank or a
        NaN invites it to be read as a missing measurement rather than as a
        quantity the read-out cannot state.
        """
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return absent
        return f"{scale * float(value):.{digits}f}"

    rows = []
    for arm in ARM_ORDER:
        if arm not in test.index:
            continue
        spec = head_spec(arm)
        t = test.loc[arm]
        row = {
            # Both the identifier and the description. The supplement's tables
            # and the Methods ladder key on the identifier, so a table carrying
            # only prose cannot be joined to them by a reader.
            "Read-out": f"`{arm}`",
            "Construction": ARM_LABEL[arm],
            "Components": "yes" if spec.reports_components else "no",
            "EDV>=ESV guaranteed": "yes" if spec.ordering_guaranteed else (
                "n/a" if not spec.reports_components else "no"),
        }
        if spec.reports_components:
            rate = t.get("ordering_violation_rate_studies")
            row["Inadmissible pairs (TEST)"] = num(rate, 2, 100.0) + (
                "" if rate is None or (isinstance(rate, float) and np.isnan(rate)) else "%")
            row["EDV MAE (mL)"] = num(t.get("edv_mae_ml"))
            row["ESV MAE (mL)"] = num(t.get("esv_mae_ml"))
        else:
            row["Inadmissible pairs (TEST)"] = "not checkable"
            row["EDV MAE (mL)"] = "not predicted"
            row["ESV MAE (mL)"] = "not predicted"
        row["EF MAE (pp)"] = num(t.get("ef_mae"), 2, 100.0)
        if arm in bp.index:
            b = bp.loc[arm]
            row["Biplane EF MAE (pp)"] = num(b.get("ef_mae"), 2, 100.0)
            row["Biplane EDV bias (mL)"] = (
                num(b.get("edv_bias_ml")) if spec.reports_components else "not predicted")
        rows.append(row)

    trials = ""
    if not search.empty:
        parts = []
        for phase in sorted(set(search["phase"])):
            counts = sorted({int(v) for v in search[search["phase"] == phase]["n_trials"].dropna()})
            if counts:
                parts.append(f"{phase.replace('phase', 'Phase ')}: "
                             + "/".join(str(c) for c in counts) + " trials")
        if parts:
            trials = ("Each read-out received its own Bayesian hyperparameter search "
                      "over the same space with the same budget at both phases, the "
                      f"proposed one included ({'; '.join(parts)}). ")

    caption = (
        "Six read-outs on one frozen-then-fine-tuned encoder (`uniform_90`), "
        "differing only in how EDV, ESV and EF are produced. " + trials +
        "All arms are scored on a single centred window, the one inference "
        "protocol available to every arm. Lower is better for every error "
        "column. The EDV>=ESV column is a property of each construction rather "
        "than a measurement: the proposed head pools one value sequence with "
        "opposing softmax weights, which orders the two outputs for every input "
        "with no constraint in the loss, while an arm that predicts no "
        "components cannot be checked at all. Paired bootstrap differences, the "
        "correlation sensitivity of the propagated EF intervals, and the per-arm "
        "search records are in the supplement."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    body = pd.DataFrame(rows).to_markdown(index=False)
    path.write_text(f"<!-- {path.stem} -->\n**{caption}**\n\n{body}\n")
    print(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--finetune_root", type=Path,
                    default=REPO_ROOT / "outputs/finetune_readout_ablation")
    ap.add_argument("--eval_root", type=Path,
                    default=REPO_ROOT / "outputs/eval_readout_ablation")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/paper/readout_ablation")
    ap.add_argument("--paper_table", type=Path, default=None)
    ap.add_argument("--entropy_eval_root", type=Path,
                    default=REPO_ROOT / "outputs/eval_readout_ablation_entropy",
                    help="Entropy-protocol evaluations of the selector arms. "
                         "Reported apart from the matched comparison.")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--bootstrap_seed", type=int, default=0)
    ap.add_argument("--ci_alpha", type=float, default=0.05)
    ap.add_argument("--no_check", action="store_true",
                    help="Skip the reconstruction check. Only for inspecting a partial run.")
    args = ap.parse_args()

    search_rows = [r for arm in ARM_ORDER for phase in ("phase1", "phase2")
                   if (r := read_search(args.finetune_root, arm, phase)) is not None]
    search = pd.DataFrame(search_rows)
    if not search.empty:
        search["_order"] = search["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        search = search.sort_values(["phase", "_order"]).drop(columns="_order")

    entropy_rows = [r for arm in ARM_ORDER
                    for r in read_entropy_eval(args.entropy_eval_root, arm)]
    entropy = pd.DataFrame(entropy_rows)
    if not entropy.empty:
        entropy["_order"] = entropy["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        entropy = entropy.sort_values(["cohort", "_order"]).drop(columns="_order")

    ev_rows = [r for arm in ARM_ORDER for r in read_eval(args.eval_root, arm)]
    ev = pd.DataFrame(ev_rows)
    if ev.empty and search.empty:
        raise SystemExit(
            f"nothing to summarise under {args.finetune_root} or {args.eval_root}. "
            "Run scripts/run_readout_ablation.sh first."
        )
    if not ev.empty:
        ev["_order"] = ev["arm"].map({a: i for i, a in enumerate(ARM_ORDER)})
        ev = ev.sort_values(["cohort", "_order"]).drop(columns="_order")

    # ── correlation sweep, flattened ──
    rho_rows: List[Dict] = []
    if not ev.empty:
        for _, r in ev.iterrows():
            for entry in (r["_rho_sweep"] or []):
                rho_rows.append({"arm": r["arm"], "cohort": r["cohort"], **entry})
    rho = pd.DataFrame(rho_rows)

    # ── paired bootstrap ──
    problems: List[str] = []
    scores: Dict[Tuple[str, str], pd.DataFrame] = {}
    if not ev.empty:
        for _, r in ev.iterrows():
            s = per_study_scores(r["_dir"])
            if s is None:
                continue
            if not args.no_check:
                problems.extend(check_against_reported(s, r["_dir"]))
            scores[(r["arm"], r["cohort"])] = s

    paired_rows: List[Dict] = []
    for (arm, cohort), s in sorted(scores.items()):
        if arm == REFERENCE_ARM:
            continue
        ref = scores.get((REFERENCE_ARM, cohort))
        if ref is None:
            continue
        for metric in PAIRED_METRICS:
            if metric not in s.columns or metric not in ref.columns:
                continue
            res = paired_bootstrap(ref[metric], s[metric], args.n_boot,
                                   args.bootstrap_seed, args.ci_alpha)
            if res:
                paired_rows.append({"arm": arm, "cohort": cohort,
                                    "metric": metric, **res})
    paired = pd.DataFrame(paired_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    if not search.empty:
        search.to_csv(args.out / "searches.csv", index=False)
    if not ev.empty:
        ev.drop(columns=["_dir", "_rho_sweep"]).to_csv(args.out / "heldout.csv", index=False)
    if not paired.empty:
        paired.to_csv(args.out / "paired_differences.csv", index=False)
    if not rho.empty:
        rho.to_csv(args.out / "ef_rho_sweep.csv", index=False)

    ev_view = ev.drop(columns=["_dir", "_rho_sweep"]) if not ev.empty else ev
    if args.paper_table is not None:
        write_paper_table(search, ev_view, args.paper_table)

    if not entropy.empty:
        entropy.to_csv(args.out / "entropy_protocol.csv", index=False)
    report = build_report(search, ev_view, paired, rho, problems, entropy)
    (args.out / "summary.md").write_text(report)
    (args.out / "summary.json").write_text(json.dumps({
        "reference_arm": REFERENCE_ARM,
        "arm_order": ARM_ORDER,
        "arm_labels": ARM_LABEL,
        "searches": search.to_dict("records") if not search.empty else [],
        "heldout": ev_view.to_dict("records") if not ev.empty else [],
        "paired_differences": paired.to_dict("records") if not paired.empty else [],
        "ef_rho_sweep": rho.to_dict("records") if not rho.empty else [],
        "entropy_protocol": entropy.to_dict("records") if not entropy.empty else [],
        "reconstruction_problems": problems,
        "bootstrap": {"n_boot": args.n_boot, "seed": args.bootstrap_seed,
                      "ci_alpha": args.ci_alpha, "paired": True},
    }, indent=2, default=str))

    print(report)
    print(f"\nwritten to {args.out}")
    if problems:
        raise SystemExit(
            f"\nmetric reconstruction disagreed with the evaluator on {len(problems)} "
            "value(s) — see the report. The paired intervals should not be quoted "
            "until this is resolved."
        )


if __name__ == "__main__":
    main()
