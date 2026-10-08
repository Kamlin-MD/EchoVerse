#!/usr/bin/env python3
"""Summarise a probe sweep as three properties, each with a control and a pass criterion.

The probe profile is a design aid: it describes what each frozen encoder makes
accessible, and is read alongside downstream fine-tuning rather than in place of
it (docs/probe_suite_design.md). This script organises the sweep into three
properties, in the order the downstream argument needs them, each with its own
control and a pass criterion fixed in this file. It also reports which arms
satisfy every criterion (``cascade_selection.json``). In the reported analysis no
arm satisfied all of them, and the encoder was chosen from the full profile
together with downstream fine-tuning results.

Gate 1 — temporal context specificity  (Suite A)
    Does the representation of a chunk depend on the temporal context it sits
    in, and is that dependence concentrated at the chunks where cardiac phase
    turns over? Three criteria: the shift must be measurably larger than a
    randomly initialised encoder's (otherwise the contrasts below are ratios of
    noise), it must fall as more of the neighbourhood is preserved, and it must
    be larger at phase chunks than at position-matched control chunks.

Gate 2 — end-diastole and end-systole are separable  (Suite B2)
    Can one shared scalar read-out order the chunks so that its maximum lands
    on ED and its minimum on ES? The sign is fixed by construction — ``w_ed`` is
    ``softmax(+alpha*s)`` and ``w_es`` is ``softmax(-alpha*s)`` — so this cannot
    be solved by choosing which end is which. That makes it a stronger claim
    than two independent classifiers, which is why it precedes Gate 3.

Gate 3 — a lightweight discriminator is learnable  (Suite B1, linear head)
    Can a *linear* read-out over chunk embeddings recover which chunk holds ED
    and which holds ES? Linear, not MLP, because MIL attention pooling is itself
    a linear scorer over chunk embeddings: if the information is linearly
    decodable here, the downstream attention mechanism can in principle find it,
    and that is what makes this a precursor to full fine-tuning rather than an
    analogy to it. The MLP head is reported alongside as a capacity control.

Only Gates 1 and 2 decide eligibility. Gate 3 orders the eligible arms, and the
selected encoder is the top-ranked one; arms that Gate 3 cannot distinguish from
it are reported as a tie rather than silently broken.

Gates decide, they do not filter
--------------------------------
Every arm is measured on every suite. A gate determines which arms are
*eligible to be selected*, never which are measured, so an arm that fails Gate 1
still carries its Gate 2 and Gate 3 numbers into the output. That is deliberate:
an encoder that is context-blind and yet learns the discriminator anyway is
evidence against the chain this cascade is built to support, and a design that
discarded it could not find it.

Reading the result
------------------
The output is a chain of separate measurements with a control at every link, not
a proof. Each gate rules out one alternative explanation — instability rather
than context (Gate 1a), position rather than phase (Gate 1c), appearance rather
than dynamics (the shuffled-chunk arm of Sweep C), capacity rather than
representation (Gate 3's linear-versus-MLP pair). What survives is a consilience
argument: several independent measurements point the same way and the obvious
competing readings have each been tested. Say that, and not more.

Multiplicity
------------
Each gate tests several arms on several criteria, so the count is reported and a
Bonferroni-adjusted verdict is computed alongside the nominal one. The adjusted
verdict is the decision; the nominal one is shown so the cost of the adjustment
is visible.

Usage
-----
    python scripts/evaluate_probe_cascade.py \\
        --sweep   outputs/probe_results/sweep_a_selection \\
        --val_csv data/echonet_dynamic/probe_candidates_split_honest_val.csv

    # the relaxed-window sensitivity replicate
    python scripts/evaluate_probe_cascade.py \\
        --sweep   outputs/probe_results/sweep_a_relaxed \\
        --val_csv data/echonet_dynamic/probe_candidates_relaxed_val.csv \\
        --out_dir outputs/probe_results/sweep_a_relaxed/cascade
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite.stats import (  # noqa: E402
    align_by_stem,
    bootstrap_ci,
    paired_bootstrap_diff,
    rank_encoders,
)


def _tracker(sweep_dirs: Sequence[Path], out_dir: Path, use_wandb: bool):
    """A RunTracker for the cascade, in the same W&B project as its sweeps.

    The project and group are read from the first sweep's ``run_manifest.json``
    rather than passed in, so the decision cannot be filed away from the runs it
    was derived from. ``job_type`` is ``cascade`` so the gate decisions are
    distinguishable from the sweeps within the group.

    Falls back to a local-only stub when the tracker or the manifest is
    unavailable: the authoritative outputs are the CSV and JSON on disk, and a
    tracking outage must not lose a decision that has already been computed.
    """
    class _Stub:
        def log(self, *a, **k): pass
        def set_summary(self, *a, **k): pass
        def finish(self): pass

    try:
        from echoverse_mae.utils.tracking import RunTracker
    except Exception as exc:  # noqa: BLE001
        print(f"[cascade] tracking unavailable ({type(exc).__name__}: {exc})")
        return _Stub()

    wcfg: Dict[str, object] = {}
    manifest = sweep_dirs[0] / "run_manifest.json"
    if manifest.exists():
        try:
            wcfg = json.loads(manifest.read_text()).get("config", {}).get("wandb", {}) or {}
        except (OSError, ValueError) as exc:
            print(f"[cascade] could not read {manifest.name}: {exc}")

    return RunTracker(
        out_dir,
        use_wandb=bool(use_wandb and wcfg.get("enable", False)),
        project=wcfg.get("project", "echoverse-probe-grid"),
        group=wcfg.get("group"),
        job_type="cascade",
        name=f"{wcfg.get('name', sweep_dirs[0].name)}_cascade",
        tags=list(wcfg.get("tags", [])) + ["cascade"],
        config={"sweeps": [str(d) for d in sweep_dirs]},
    )

# The randomly initialised arm every gate compares against. It shares the
# architecture, the read-out and the data with every other arm, so a difference
# from it is attributable to pretraining and to nothing else.
RANDOM_BASELINE = "echoverse_random"

# Arms eligible to be selected. An external encoder can win a comparison — that
# is the point of including it — but it is not a candidate to carry forward.
CANDIDATE_PREFIX = "echoverse_"

N_CHUNKS = 16


@dataclass(frozen=True)
class Criterion:
    """One pass condition, fixed before the sweep is read.

    ``kind`` selects the test:
        ``vs_reference``  paired bootstrap of (arm - reference) over shared
                          studies; passes when the interval excludes zero on the
                          required side. Paired, so between-study variance that
                          both arms share cancels.
        ``vs_zero``       marginal bootstrap interval of the arm's own mean;
                          passes when it excludes zero on the required side.
        ``vs_threshold``  marginal interval against a fixed value — a chance
                          level or a best-constant-predictor floor.
    """

    label: str
    suite: str
    metric: str
    kind: str
    higher_is_better: bool
    head: str = ""
    reference: Optional[str] = None
    threshold: Optional[float] = None
    threshold_name: str = ""
    rationale: str = ""


@dataclass
class Gate:
    name: str
    question: str
    criteria: List[Criterion] = field(default_factory=list)


def build_gates(mae_floor: float, random_baseline: str = RANDOM_BASELINE) -> List[Gate]:
    """The cascade, with the Gate 2 floor computed from the scored labels."""
    return [
        Gate(
            name="gate1_context_specificity",
            question="Does the representation depend on temporal context, "
                     "specifically at the chunks carrying cardiac phase?",
            criteria=[
                Criterion(
                    label="context sensitivity exceeds random init",
                    suite="A", metric="csp_auc", kind="vs_reference",
                    higher_is_better=True, reference=random_baseline,
                    rationale="A precondition, not a virtue. The two contrasts "
                              "below are ratios whose denominator is this shift; "
                              "if the shift is at noise level the ratios are "
                              "meaningless in either direction.",
                ),
                Criterion(
                    label="context influence is concentrated near the target",
                    suite="A", metric="csp_local_frac", kind="vs_zero",
                    higher_is_better=True,
                    rationale="Per-chunk influence must fall as the preserved "
                              "window widens. Normalised by how many chunks the "
                              "corruption actually shuffled, so an encoder that "
                              "weights every position equally scores zero here "
                              "rather than looking local by arithmetic.",
                ),
                Criterion(
                    label="sensitivity is higher at phase chunks than at "
                          "position-matched controls",
                    suite="A", metric="csp_spec_frac", kind="vs_zero",
                    higher_is_better=True,
                    rationale="The specificity claim itself. The control is the "
                              "mirror chunk, which has an identical "
                              "preserved-chunk count, so position cannot explain "
                              "a positive result.",
                ),
            ],
        ),
        Gate(
            name="gate2_ed_es_separation",
            question="Does one shared scalar read-out place its maximum at ED "
                     "and its minimum at ES?",
            criteria=[
                Criterion(
                    label="beats the best constant predictor",
                    suite="B2", metric="combined_mae", kind="vs_threshold",
                    higher_is_better=False, threshold=mae_floor,
                    threshold_name="best-constant-predictor MAE",
                    rationale="An absolute floor from the label distribution "
                              "alone: the median chunk index, predicted for every "
                              "study. Passing it means the read-out uses the clip, "
                              "not the marginal distribution of the labels.",
                ),
                Criterion(
                    label="beats random init",
                    suite="B2", metric="combined_mae", kind="vs_reference",
                    higher_is_better=False, reference=random_baseline,
                    rationale="Attributes the margin to pretraining rather than to "
                              "the architecture or the head.",
                ),
            ],
        ),
        Gate(
            name="gate3_discriminator_learnable",
            question="Can a linear read-out recover the ED and ES chunks?",
            criteria=[
                Criterion(
                    label="beats chance",
                    suite="B1", metric="combined_top1", kind="vs_threshold",
                    higher_is_better=True, head="linear",
                    threshold=1.0 / N_CHUNKS, threshold_name="chance (1/16)",
                    rationale="A 16-way choice per phase.",
                ),
                Criterion(
                    label="beats random init",
                    suite="B1", metric="combined_top1", kind="vs_reference",
                    higher_is_better=True, head="linear",
                    reference=random_baseline,
                    rationale="A linear head on random features is a strong "
                              "baseline in its own right; the margin over it is "
                              "what pretraining contributed.",
                ),
            ],
        ),
    ]


@dataclass(frozen=True)
class Diagnostic:
    """A quantity reported per arm with no verdict attached.

    Some measurements order encoders badly but read a result well. Soft-extrema
    entropy is the case in point: ranking on it would prefer a confidently wrong
    read-out to a hedged correct one, so it is not gated and not ranked — but
    paired with accuracy it separates a read-out that has collapsed from one
    that is simply certain, which neither number does alone.
    """

    label: str
    suite: str
    metric: str
    head: str = ""
    note: str = ""


DIAGNOSTICS: List[Diagnostic] = [
    Diagnostic(
        label="soft-extrema weight entropy", suite="B2", metric="ed_entropy_bits",
        note="ED read-out, bits. 4.00 = uniform over 16 chunks, 0 = one chunk.",
    ),
    Diagnostic(
        label="soft-extrema weight entropy", suite="B2", metric="es_entropy_bits",
        note="ES read-out, bits.",
    ),
    Diagnostic(
        label="soft-extrema hard accuracy", suite="B2", metric="ed_argmax_acc",
        note="Read beside the entropy: low entropy with high accuracy is "
             "confidence, low entropy with low accuracy is collapse.",
    ),
    Diagnostic(
        label="soft-extrema hard accuracy", suite="B2", metric="es_argmax_acc",
    ),
]


def diagnostic_table(df: pd.DataFrame, encoders: Sequence[str]) -> pd.DataFrame:
    """Per-arm means for every diagnostic, plus the ES-minus-ED entropy gap.

    The gap is here because it turned out to separate domain pretraining from
    generic video pretraining: the EchoVerse arms localise ED and ES about
    equally, while VideoMAE finds ED and misses ES almost entirely. See
    docs/probe_suite_design.md.
    """
    rows = []
    for enc in encoders:
        row: Dict[str, object] = {"encoder_id": enc}
        for d in DIAGNOSTICS:
            crit = Criterion(label="", suite=d.suite, metric=d.metric,
                             kind="vs_zero", higher_is_better=True, head=d.head)
            series = _series(df, crit, enc)
            row[d.metric] = float(np.mean(list(series.values()))) if series else None
        ed, es = row.get("ed_entropy_bits"), row.get("es_entropy_bits")
        row["es_minus_ed_entropy"] = (es - ed) if (ed is not None and es is not None) else None
        rows.append(row)
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
# Inputs
# ──────────────────────────────────────────────────────────────────────

def load_per_sample(sweep_dirs: Sequence[Path]) -> pd.DataFrame:
    """Per-study values from one or more sweep output directories.

    Concatenated rather than merged, so an arm measured in a follow-up sweep
    (a blocks-only or ablation arm) can be gated with the same machinery. A
    duplicated (suite, head, metric, encoder, stem) across directories is an
    error: it would mean the same arm was measured twice under one name, and
    silently averaging them would hide the disagreement.
    """
    frames = []
    for d in sweep_dirs:
        path = d / "per_sample.csv.gz"
        if not path.exists():
            raise SystemExit(
                f"{path} not found. Run the sweep first:\n"
                "  PYTHONPATH=probes python -m echoverse_probe_suite.run_probes "
                f"--config probes/configs/registry.yaml --outdir {d}"
            )
        df = pd.read_csv(path)
        df["sweep"] = d.name
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["head"] = out["head"].fillna("")
    key = ["suite", "head", "metric", "encoder_id", "stem"]
    dupes = out.duplicated(subset=key, keep=False)
    if dupes.any():
        offenders = out.loc[dupes, ["sweep"] + key].drop_duplicates()
        raise SystemExit(
            f"{int(dupes.sum())} duplicated per-study rows across sweeps, e.g.\n"
            f"{offenders.head(5).to_string(index=False)}\n"
            "Rename the arm in one of the sweeps so the two measurements stay "
            "distinguishable."
        )
    return out


def constant_predictor_mae(val_csv: Path) -> float:
    """Combined MAE of the best constant predictor of the ED and ES chunks.

    For absolute error the optimal constant is the median, so this is the score
    a read-out achieves by ignoring the clip entirely and always answering with
    the median chunk. Computed on the scored partition's labels, which is the
    distribution the reported MAE is measured against.
    """
    df = pd.read_csv(val_csv)
    missing = [c for c in ("ED_chunk", "ES_chunk") if c not in df.columns]
    if missing:
        raise SystemExit(f"{val_csv} lacks {missing}; cannot compute the MAE floor.")

    floors = []
    for col in ("ED_chunk", "ES_chunk"):
        y = df[col].to_numpy(float)
        floors.append(float(np.abs(y - np.median(y)).mean()))
    return float(np.mean(floors))


# ──────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────

def _series(df: pd.DataFrame, crit: Criterion, encoder: str) -> Dict[str, float]:
    sel = df[(df["suite"] == crit.suite) & (df["head"] == crit.head)
             & (df["metric"] == crit.metric) & (df["encoder_id"] == encoder)]
    return dict(zip(sel["stem"], sel["value"]))


def evaluate_criterion(
    df: pd.DataFrame, crit: Criterion, encoder: str, alpha: float,
    n_boot: int, seed: int,
) -> Dict[str, object]:
    """One arm against one criterion, at one significance level."""
    arm = _series(df, crit, encoder)
    row: Dict[str, object] = {
        "criterion": crit.label,
        "suite": crit.suite,
        "head": crit.head,
        "metric": crit.metric,
        "kind": crit.kind,
        "encoder_id": encoder,
        "higher_is_better": crit.higher_is_better,
    }

    if not arm:
        # An unevaluable criterion is a failure with a stated reason, never a
        # pass by omission.
        row.update({"passed": False, "reason": "metric absent for this arm"})
        return row

    if crit.kind == "vs_reference":
        ref = _series(df, crit, crit.reference or "")
        if not ref:
            row.update({"passed": False,
                        "reason": f"reference {crit.reference!r} absent"})
            return row
        a, b, shared = align_by_stem(arm, ref)
        diff = paired_bootstrap_diff(a, b, n_boot=n_boot, alpha=alpha, seed=seed)
        favourable = diff["diff"] > 0 if crit.higher_is_better else diff["diff"] < 0
        excludes_zero = diff["ci_lo"] > 0 or diff["ci_hi"] < 0
        row.update({
            "reference": crit.reference,
            "value": float(np.mean(a)),
            "reference_value": float(np.mean(b)),
            "statistic": diff["diff"],
            "ci_lo": diff["ci_lo"],
            "ci_hi": diff["ci_hi"],
            "p_two_sided": diff["p_two_sided"],
            "n": diff["n"],
            "n_shared": len(shared),
            "passed": bool(favourable and excludes_zero),
            "reason": "" if favourable and excludes_zero else
                      ("wrong direction" if not favourable else "interval spans zero"),
        })
        return row

    ci = bootstrap_ci(list(arm.values()), n_boot=n_boot, alpha=alpha, seed=seed)
    threshold = 0.0 if crit.kind == "vs_zero" else float(crit.threshold or 0.0)
    clears = ci["ci_lo"] > threshold if crit.higher_is_better else ci["ci_hi"] < threshold
    row.update({
        "threshold": threshold,
        "threshold_name": crit.threshold_name or "zero",
        "value": ci["mean"],
        "statistic": ci["mean"] - threshold,
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
        "n": ci["n"],
        "passed": bool(clears),
        "reason": "" if clears else "interval does not clear the threshold",
    })
    return row


def evaluate_gates(
    df: pd.DataFrame, gates: Sequence[Gate], encoders: Sequence[str],
    alpha: float, n_boot: int, seed: int, adjust: str,
) -> pd.DataFrame:
    """Every arm against every criterion, at nominal and adjusted alpha."""
    rows: List[Dict[str, object]] = []
    for gate in gates:
        n_tests = len(gate.criteria) * len(encoders)
        adjusted_alpha = alpha / n_tests if adjust == "bonferroni" else alpha
        for crit in gate.criteria:
            for enc in encoders:
                nominal = evaluate_criterion(df, crit, enc, alpha, n_boot, seed)
                strict = evaluate_criterion(df, crit, enc, adjusted_alpha,
                                            n_boot, seed)
                rows.append({
                    "gate": gate.name,
                    **nominal,
                    "passed_nominal": nominal["passed"],
                    "passed_adjusted": strict["passed"],
                    "ci_lo_adjusted": strict.get("ci_lo"),
                    "ci_hi_adjusted": strict.get("ci_hi"),
                    "reason_adjusted": strict.get("reason", ""),
                    "alpha_nominal": alpha,
                    "alpha_adjusted": adjusted_alpha,
                    "n_tests_in_gate": n_tests,
                    "rationale": crit.rationale,
                })
    out = pd.DataFrame(rows)
    # The decision column. Bonferroni by default: a gate is a hurdle, and a
    # hurdle that several arms clear by chance is not a hurdle.
    out["passed"] = out["passed_adjusted"] if adjust == "bonferroni" else out["passed_nominal"]
    # ...and the reason has to explain that decision. `reason` arrives from the
    # nominal test, so it is blank for an arm that clears at 95% and fails only
    # after adjustment — the near-miss arms, which are the rows a reader looks
    # at hardest. Left as it comes they render as "FAIL —" with nothing after
    # the dash, against a CI that appears to clear.
    out["reason"] = [
        "" if passed
        else f"{radj} at the adjusted level (clears at nominal 95%)" if nominal
        else radj
        for passed, nominal, radj in zip(
            out["passed"], out["passed_nominal"],
            out["reason_adjusted"].fillna("").astype(str))
    ]
    return out


def gate_survivors(results: pd.DataFrame, gate_name: str,
                   entering: Sequence[str]) -> List[str]:
    """Arms from *entering* that pass every criterion of *gate_name*."""
    sel = results[(results["gate"] == gate_name)
                  & (results["encoder_id"].isin(entering))]
    if sel.empty:
        return []
    per_arm = sel.groupby("encoder_id")["passed"].all()
    return [e for e in entering if bool(per_arm.get(e, False))]


def select_winner(
    df: pd.DataFrame, eligible: Sequence[str], alpha: float, n_boot: int, seed: int,
) -> Dict[str, object]:
    """Rank the eligible arms on the Gate 3 metric and report the tie set."""
    metric, suite, head = "combined_top1", "B1", "linear"
    pooled = {
        enc: _series(df, Criterion(label="", suite=suite, metric=metric,
                                   kind="vs_zero", higher_is_better=True, head=head),
                     enc)
        for enc in eligible
    }
    pooled = {k: v for k, v in pooled.items() if v}
    if not pooled:
        return {"winner": None, "reason": f"no eligible arm has {suite}/{head}/{metric}"}

    ranking = rank_encoders(pooled, metric, higher_is_better=True,
                            n_boot=n_boot, alpha=alpha, seed=seed)
    winner = ranking[0]["encoder_id"]
    # Arms the metric cannot separate from the winner. Reported rather than
    # broken: the suite did not measure a difference, so claiming one would be
    # asserting something it does not support.
    ties = [r["encoder_id"] for r in ranking[1:] if not r.get("distinguishable")]
    return {"winner": winner, "ties": ties, "ranking": ranking,
            "selection_metric": f"{suite}/{head}/{metric}"}


# ──────────────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────────────

def _fmt(v: object, nd: int = 4) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return "nan" if pd.isna(v) else f"{v:.{nd}f}"
    return str(v)


def write_report(
    path: Path, results: pd.DataFrame, gates: Sequence[Gate],
    stages: List[Dict[str, object]], selection: Dict[str, object],
    mae_floor: float, alpha: float, adjust: str, sweeps: Sequence[Path],
    random_baseline: str, diagnostics: Optional[pd.DataFrame] = None,
) -> None:
    lines: List[str] = [
        "# Probe cascade",
        "",
        f"Sweeps: {', '.join(str(s) for s in sweeps)}  ",
        f"Random-init reference: `{random_baseline}`  ",
        f"Nominal alpha {alpha}, multiplicity adjustment: {adjust}  ",
        f"Gate 2 best-constant-predictor MAE floor: {mae_floor:.4f} chunks",
        "",
        "Gates decide eligibility, not measurement: every arm below was measured",
        "on every suite, and an arm that fails an early gate still carries its",
        "later numbers. Only Gates 1 and 2 gate eligibility; Gate 3 orders the",
        "eligible arms.",
        "",
    ]

    for gate in gates:
        stage = next(s for s in stages if s["gate"] == gate.name)
        lines += [
            f"## {gate.name}",
            "",
            f"*{gate.question}*",
            "",
            f"Entered {len(stage['entering'])}, passed {len(stage['survivors'])}"
            f" ({stage['n_tests']} tests, adjusted alpha "
            f"{stage['alpha_adjusted']:.2e}).",
            "",
        ]
        for crit in gate.criteria:
            sel = results[(results["gate"] == gate.name)
                          & (results["criterion"] == crit.label)]
            sel = sel[sel["encoder_id"].isin(stage["entering"])]
            lines += [f"### {crit.label}", "", f"{crit.rationale}", ""]
            if crit.kind == "vs_reference":
                lines += ["| arm | value | reference | difference | 95% CI "
                          "| adjusted CI | verdict |",
                          "|---|---|---|---|---|---|---|"]
                for _, r in sel.iterrows():
                    lines.append(
                        f"| `{r['encoder_id']}` | {_fmt(r.get('value'))} | "
                        f"{_fmt(r.get('reference_value'))} | {_fmt(r.get('statistic'))} | "
                        f"[{_fmt(r.get('ci_lo'))}, {_fmt(r.get('ci_hi'))}] | "
                        f"[{_fmt(r.get('ci_lo_adjusted'))}, "
                        f"{_fmt(r.get('ci_hi_adjusted'))}] | "
                        f"{'pass' if r['passed'] else 'FAIL — ' + str(r['reason'])} |"
                    )
            else:
                thr = sel["threshold"].iloc[0] if not sel.empty else 0.0
                name = sel["threshold_name"].iloc[0] if not sel.empty else "zero"
                lines += [f"Threshold: {_fmt(thr)} ({name}).", "",
                          "| arm | value | 95% CI | adjusted CI | verdict |",
                          "|---|---|---|---|---|"]
                for _, r in sel.iterrows():
                    lines.append(
                        f"| `{r['encoder_id']}` | {_fmt(r.get('value'))} | "
                        f"[{_fmt(r.get('ci_lo'))}, {_fmt(r.get('ci_hi'))}] | "
                        f"[{_fmt(r.get('ci_lo_adjusted'))}, "
                        f"{_fmt(r.get('ci_hi_adjusted'))}] | "
                        f"{'pass' if r['passed'] else 'FAIL — ' + str(r['reason'])} |"
                    )
            lines.append("")

        if stage["eliminated"]:
            lines += ["Eliminated here: "
                      + ", ".join(f"`{e}`" for e in stage["eliminated"]), ""]

    if diagnostics is not None and not diagnostics.empty:
        lines += [
            "## Diagnostics", "",
            "Reported, never gated and never ranked. Ranking on entropy would",
            "prefer a confidently wrong read-out to a hedged correct one; paired",
            "with accuracy it separates a collapsed read-out from a certain one,",
            "which neither number does alone. Entropy is in bits: 4.00 is uniform",
            "over 16 chunks, 0 is all the weight on one.",
            "",
            "| arm | ED entropy | ES entropy | ES − ED | ED argmax | ES argmax |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in diagnostics.iterrows():
            lines.append(
                f"| `{r['encoder_id']}` | {_fmt(r.get('ed_entropy_bits'), 3)} | "
                f"{_fmt(r.get('es_entropy_bits'), 3)} | "
                f"{_fmt(r.get('es_minus_ed_entropy'), 3)} | "
                f"{_fmt(r.get('ed_argmax_acc'), 3)} | "
                f"{_fmt(r.get('es_argmax_acc'), 3)} |"
            )
        lines += ["", "A large **ES − ED** gap means the read-out finds ED and "
                  "misses ES — end-diastole is the maximum-volume frame and "
                  "largely an appearance cue, while end-systole needs the "
                  "contraction tracked to its minimum.", ""]

    lines += ["## Selection", ""]
    if selection.get("winner") is None:
        lines += [f"No encoder was selected: {selection.get('reason')}", ""]
    else:
        lines += [
            f"Selected: **`{selection['winner']}`** on "
            f"`{selection['selection_metric']}`, among the "
            f"{len(selection['ranking'])} arm(s) eligible after Gates 1 and 2.",
            "",
            "| rank | arm | value | 95% CI | vs selected | separable |",
            "|---|---|---|---|---|---|",
        ]
        for r in selection["ranking"]:
            diff = (f"{_fmt(r.get('diff_vs_reference'))} "
                    f"[{_fmt(r.get('diff_ci_lo'))}, {_fmt(r.get('diff_ci_hi'))}]"
                    if r.get("diff_vs_reference") is not None else "—")
            sep = ("—" if r["rank"] == 1 else
                   ("yes" if r.get("distinguishable") else "no"))
            lines.append(
                f"| {r['rank']} | `{r['encoder_id']}` | {_fmt(r['mean'])} | "
                f"[{_fmt(r['ci_lo'])}, {_fmt(r['ci_hi'])}] | {diff} | {sep} |"
            )
        lines.append("")
        if selection.get("ties"):
            lines += [
                "The selection metric does not separate "
                + ", ".join(f"`{t}`" for t in selection["ties"])
                + " from the selected encoder. The choice between them rests on "
                "the cascade order, not on this metric; state that rather than "
                "presenting the ranking as a measured difference.",
                "",
            ]

    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=Path, action="append", required=True,
                    help="Sweep output directory holding per_sample.csv.gz. "
                         "Repeatable, to gate follow-up sweep arms too.")
    ap.add_argument("--val_csv", type=Path, required=True,
                    help="The scored partition's CSV, for the Gate 2 MAE floor.")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Where to write the cascade outputs "
                         "(default: <first sweep>/cascade).")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--adjust", choices=["bonferroni", "none"], default="bonferroni",
                    help="Multiplicity adjustment within each gate, over "
                         "arms x criteria (default: bonferroni).")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidate_prefix", default=CANDIDATE_PREFIX,
                    help="Only arms whose id starts with this may be selected.")
    ap.add_argument("--random_baseline", default=RANDOM_BASELINE,
                    help="Id of the randomly initialised arm every gate compares "
                         "against (default: %(default)s).")
    ap.add_argument("--no_selection", action="store_true",
                    help="Report the gate verdicts without naming a winner. For "
                         "a sweep whose arms are ablations or blocks-only "
                         "variants of one encoder: they are not candidates to "
                         "carry forward, so ranking them as though one could be "
                         "selected would misdescribe the sweep.")
    ap.add_argument("--no_wandb", action="store_true",
                    help="Local record only, whatever the sweep's config said. "
                         "ECHOVERSE_DISABLE_WANDB=1 has the same effect.")
    args = ap.parse_args()

    df = load_per_sample(args.sweep)
    out_dir = args.out_dir or (args.sweep[0] / "cascade")
    out_dir.mkdir(parents=True, exist_ok=True)

    mae_floor = constant_predictor_mae(args.val_csv)
    gates = build_gates(mae_floor, args.random_baseline)

    encoders = sorted(df["encoder_id"].unique())
    if args.random_baseline not in encoders:
        raise SystemExit(
            f"The sweep has no {args.random_baseline!r} arm. Every gate compares "
            "against a randomly initialised encoder of the same architecture; "
            "without it the cascade cannot attribute anything to pretraining."
        )
    # The reference arm is not gated. Comparing it against itself yields a zero
    # difference, so it would "fail" every gate and appear in the elimination
    # table as though it had been a candidate. Its values are the reference the
    # other arms are read against, and are reported as such.
    gated = [e for e in encoders if e != args.random_baseline]
    print(f"Arms: {len(encoders)} ({len(gated)} gated, "
          f"{args.random_baseline} is the reference)   "
          f"Gate 2 MAE floor: {mae_floor:.4f} chunks")

    results = evaluate_gates(df, gates, gated, args.alpha, args.n_boot,
                             args.seed, args.adjust)

    # Eligibility narrows through Gates 1 and 2; Gate 3 orders what is left.
    stages: List[Dict[str, object]] = []
    entering = list(gated)
    for gate in gates:
        survivors = gate_survivors(results, gate.name, entering)
        n_tests = int(results[results["gate"] == gate.name]["n_tests_in_gate"].iloc[0])
        stages.append({
            "gate": gate.name,
            "question": gate.question,
            "entering": list(entering),
            "survivors": survivors,
            "eliminated": [e for e in entering if e not in survivors],
            "n_tests": n_tests,
            "alpha_adjusted": float(
                results[results["gate"] == gate.name]["alpha_adjusted"].iloc[0]),
        })
        print(f"  {gate.name}: {len(entering)} entered, {len(survivors)} passed")
        # Gate 3 is the ordering step, so it does not narrow eligibility further.
        if gate is not gates[-1]:
            entering = survivors

    eligible = [e for e in entering if e.startswith(args.candidate_prefix)]
    if args.no_selection:
        selection = {"winner": None,
                     "reason": "selection disabled (--no_selection): this sweep's "
                               "arms are variants of one encoder, not candidates"}
        eligible = []
        print("  selection disabled; reporting gate verdicts only")
    else:
        selection = select_winner(df, eligible, args.alpha, args.n_boot, args.seed)
    if selection.get("winner"):
        print(f"  selected: {selection['winner']}"
              + (f"  (tied with {', '.join(selection['ties'])})"
                 if selection.get("ties") else ""))
    else:
        print(f"  no encoder selected: {selection.get('reason')}")

    tracker = _tracker(args.sweep, out_dir, use_wandb=not args.no_wandb)
    # One scalar per (gate, arm, criterion), so a gate decision is inspectable in
    # W&B next to the sweep that produced it, plus the headline as summaries.
    for row in results.to_dict("records"):
        stem = (f"{row['gate']}/{row['encoder_id']}/"
                f"{row['metric']}{('_' + row['head']) if row['head'] else ''}")
        tracker.log({
            f"{stem}/value": row.get("value"),
            f"{stem}/statistic": row.get("statistic"),
            f"{stem}/ci_lo": row.get("ci_lo"),
            f"{stem}/ci_hi": row.get("ci_hi"),
            f"{stem}/passed": float(bool(row["passed"])),
        })
    for stage in stages:
        tracker.set_summary(f"{stage['gate']}/n_survivors", len(stage["survivors"]))
        tracker.set_summary(f"{stage['gate']}/eliminated",
                            ", ".join(stage["eliminated"]) or "none")
    tracker.set_summary("selected_encoder", selection.get("winner") or "none")
    tracker.set_summary("selection_ties", ", ".join(selection.get("ties") or []) or "none")
    tracker.set_summary("mae_floor_chunks", mae_floor)
    tracker.finish()

    results.to_csv(out_dir / "cascade_criteria.csv", index=False)

    diagnostics = diagnostic_table(df, encoders)
    diagnostics.to_csv(out_dir / "cascade_diagnostics.csv", index=False)
    (out_dir / "cascade_selection.json").write_text(json.dumps({
        "sweeps": [str(s) for s in args.sweep],
        "random_baseline": args.random_baseline,
        "alpha": args.alpha,
        "adjust": args.adjust,
        "mae_floor_chunks": mae_floor,
        "stages": stages,
        "eligible_for_selection": eligible,
        **selection,
    }, indent=2, default=str) + "\n")
    write_report(out_dir / "cascade.md", results, gates, stages, selection,
                 mae_floor, args.alpha, args.adjust, args.sweep,
                 args.random_baseline, diagnostics=diagnostics)

    print(f"\nWrote cascade_criteria.csv, cascade_diagnostics.csv, "
          f"cascade_selection.json, cascade.md to {out_dir}")


if __name__ == "__main__":
    main()
