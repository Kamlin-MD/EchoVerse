"""The cascade must eliminate on the stated criteria and nothing else.

The encoder-selection rule is implemented in code and tested on synthetic
sweeps whose correct outcome is known.
Each test fixes one property of the rule:

* an arm passes a gate only by satisfying every criterion of that gate;
* eligibility narrows through Gates 1 and 2, while Gate 3 only orders;
* every arm keeps its measurements whatever gate it failed;
* an arm the selection metric cannot separate from the winner is reported as a
  tie rather than silently ranked below it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra in (REPO_ROOT / "probes", REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import evaluate_probe_cascade as cascade  # noqa: E402

N_STUDIES = 120
STEMS = [f"0X{i:06X}" for i in range(N_STUDIES)]

# Per-arm behaviour, as (context level, locality, phase specificity,
# B2 combined MAE, B1 linear combined top-1).
#
#   strong    passes every gate, and best on the ordering metric
#   decent    passes every gate, a little behind
#   blind     no context dependence: fails Gate 1
#   unspec    context-dependent but not phase-specific: fails Gate 1 only
#   coarse    passes Gate 1, cannot separate ED from ES: fails Gate 2
#   baseline  the randomly initialised reference
ARMS = {
    "echoverse_strong":   dict(auc=0.40, local=0.55, spec=0.30, mae=1.10, top1=0.46),
    "echoverse_decent":   dict(auc=0.34, local=0.45, spec=0.22, mae=1.35, top1=0.38),
    "echoverse_blind":    dict(auc=0.02, local=0.00, spec=0.00, mae=2.40, top1=0.10),
    "echoverse_unspec":   dict(auc=0.38, local=0.50, spec=0.00, mae=1.20, top1=0.42),
    "echoverse_coarse":   dict(auc=0.36, local=0.48, spec=0.25, mae=2.55, top1=0.12),
    "echoverse_random":   dict(auc=0.02, local=0.00, spec=0.00, mae=2.50, top1=0.09),
}


def _rows(rng: np.random.Generator) -> list[dict]:
    """A per_sample table with tight per-study noise, so the gates are decisive."""
    rows: list[dict] = []

    def emit(suite, head, metric, arm, values):
        for stem, value in zip(STEMS, values):
            rows.append({"suite": suite, "head": head, "metric": metric,
                         "encoder_id": arm, "stem": stem,
                         "value": float(value), "n_seeds": 5})

    for arm, spec in ARMS.items():
        emit("A", "", "csp_auc", arm, rng.normal(spec["auc"], 0.02, N_STUDIES))
        emit("A", "", "csp_local_frac", arm, rng.normal(spec["local"], 0.05, N_STUDIES))
        emit("A", "", "csp_spec_frac", arm, rng.normal(spec["spec"], 0.04, N_STUDIES))
        emit("B2", "", "combined_mae", arm, rng.normal(spec["mae"], 0.10, N_STUDIES))
        for head in ("linear", "mlp"):
            p = spec["top1"] + (0.03 if head == "mlp" else 0.0)
            emit("B1", head, "combined_top1", arm,
                 rng.binomial(1, min(p, 0.99), N_STUDIES).astype(float))
    return rows


@pytest.fixture(scope="module")
def sweep(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("sweep")
    pd.DataFrame(_rows(np.random.default_rng(0))).to_csv(
        d / "per_sample.csv.gz", index=False, compression="gzip")
    return d


@pytest.fixture(scope="module")
def val_csv(tmp_path_factory) -> Path:
    """Labels whose best-constant-predictor MAE sits between 'coarse' and the rest."""
    rng = np.random.default_rng(1)
    path = tmp_path_factory.mktemp("labels") / "val.csv"
    pd.DataFrame({
        "stem": STEMS,
        "start_idx": 0, "stride": 2,
        "ED_chunk": rng.integers(0, 16, N_STUDIES),
        "ES_chunk": rng.integers(0, 16, N_STUDIES),
    }).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def outcome(sweep: Path, val_csv: Path, tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("cascade")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "evaluate_probe_cascade.py"),
         "--sweep", str(sweep), "--val_csv", str(val_csv),
         "--out_dir", str(out), "--n_boot", "2000"],
        capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return {
        "selection": json.loads((out / "cascade_selection.json").read_text()),
        "criteria": pd.read_csv(out / "cascade_criteria.csv"),
        "report": (out / "cascade.md").read_text(),
        "dir": out,
    }


# --------------------------------------------------------------------------
# The Gate 2 floor
# --------------------------------------------------------------------------

def test_constant_predictor_floor_is_the_median_absolute_deviation(val_csv: Path):
    """The floor is what a read-out scores by ignoring the clip entirely."""
    df = pd.read_csv(val_csv)
    expected = np.mean([
        np.abs(df[c].to_numpy(float) - np.median(df[c].to_numpy(float))).mean()
        for c in ("ED_chunk", "ES_chunk")
    ])
    assert cascade.constant_predictor_mae(val_csv) == pytest.approx(expected)


def test_a_sweep_without_the_random_reference_is_refused(sweep: Path, val_csv: Path,
                                                         tmp_path: Path):
    """Without the random-init reference, no gate can attribute an effect to pretraining."""
    df = pd.read_csv(sweep / "per_sample.csv.gz")
    trimmed = tmp_path / "trimmed"
    trimmed.mkdir()
    df[df.encoder_id != "echoverse_random"].to_csv(
        trimmed / "per_sample.csv.gz", index=False, compression="gzip")

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "evaluate_probe_cascade.py"),
         "--sweep", str(trimmed), "--val_csv", str(val_csv),
         "--out_dir", str(tmp_path / "out"), "--n_boot", "200"],
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode != 0
    assert "echoverse_random" in result.stdout + result.stderr


# --------------------------------------------------------------------------
# Elimination
# --------------------------------------------------------------------------

def test_gate_one_eliminates_the_context_blind_arm(outcome):
    stage = outcome["selection"]["stages"][0]
    assert "echoverse_blind" in stage["eliminated"]
    assert "echoverse_strong" in stage["survivors"]


def test_gate_one_eliminates_a_context_dependent_but_unspecific_arm(outcome):
    """The specificity criterion must do work of its own.

    ``unspec`` reads temporal context as strongly as the winner and is local;
    it differs only in that its context dependence is not concentrated at the
    phase chunks. A cascade that let it through would not be measuring
    specificity.
    """
    stage = outcome["selection"]["stages"][0]
    assert "echoverse_unspec" in stage["eliminated"]


def test_gate_two_eliminates_an_arm_that_cannot_separate_ed_from_es(outcome):
    stages = {s["gate"]: s for s in outcome["selection"]["stages"]}
    gate1 = stages["gate1_context_specificity"]
    gate2 = stages["gate2_ed_es_separation"]

    assert "echoverse_coarse" in gate1["survivors"], "must reach Gate 2 to be tested"
    assert "echoverse_coarse" in gate2["eliminated"]


def test_an_arm_eliminated_early_does_not_re_enter(outcome):
    stages = outcome["selection"]["stages"]
    for earlier, later in zip(stages, stages[1:]):
        assert set(later["entering"]) <= set(earlier["survivors"])


def test_the_reference_arm_is_not_itself_gated(outcome):
    """Compared against itself it would fail every gate and read as a candidate."""
    assert "echoverse_random" not in outcome["criteria"]["encoder_id"].unique()
    for stage in outcome["selection"]["stages"]:
        assert "echoverse_random" not in stage["entering"]


# --------------------------------------------------------------------------
# Gates select, they do not filter
# --------------------------------------------------------------------------

def test_every_arm_is_measured_on_every_gate_it_entered(outcome):
    """Failing Gate 1 must not stop an arm's Gate 1 numbers being reported."""
    gate1 = outcome["criteria"][
        outcome["criteria"]["gate"] == "gate1_context_specificity"]
    for arm in ARMS:
        if arm == "echoverse_random":
            continue
        assert (gate1["encoder_id"] == arm).any()
        assert gate1[gate1["encoder_id"] == arm]["value"].notna().all()


def test_the_report_states_why_each_failure_failed(outcome):
    failures = outcome["criteria"][~outcome["criteria"]["passed"]]
    assert not failures.empty
    assert failures["reason"].astype(str).str.len().gt(0).all()
    assert "FAIL" in outcome["report"]


def test_gate_three_orders_but_does_not_narrow(outcome):
    """It is the ordering step, so its entrants are its survivors' superset only."""
    stages = {s["gate"]: s for s in outcome["selection"]["stages"]}
    gate3 = stages["gate3_discriminator_learnable"]
    assert set(gate3["entering"]) == set(
        stages["gate2_ed_es_separation"]["survivors"])


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def test_the_best_eligible_arm_is_selected(outcome):
    assert outcome["selection"]["winner"] == "echoverse_strong"


def test_selection_reads_the_linear_head(outcome):
    """MIL attention pooling is a linear scorer, so linear is the claim."""
    assert outcome["selection"]["selection_metric"] == "B1/linear/combined_top1"


def test_selection_is_restricted_to_candidate_arms(outcome):
    assert all(e.startswith("echoverse_")
               for e in outcome["selection"]["eligible_for_selection"])


def test_an_indistinguishable_runner_up_is_reported_as_a_tie(sweep, val_csv, tmp_path):
    """Two arms the metric cannot separate must not be presented as ordered."""
    df = pd.read_csv(sweep / "per_sample.csv.gz")
    tied = df.copy()
    mask = ((tied.encoder_id == "echoverse_decent") & (tied.suite == "B1")
            & (tied.metric == "combined_top1"))
    source = df[(df.encoder_id == "echoverse_strong") & (df.suite == "B1")
                & (df.metric == "combined_top1")]
    tied.loc[mask, "value"] = source["value"].to_numpy()

    d = tmp_path / "tied"
    d.mkdir()
    tied.to_csv(d / "per_sample.csv.gz", index=False, compression="gzip")
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "evaluate_probe_cascade.py"),
         "--sweep", str(d), "--val_csv", str(val_csv),
         "--out_dir", str(tmp_path / "out"), "--n_boot", "2000"],
        capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    payload = json.loads((tmp_path / "out" / "cascade_selection.json").read_text())
    # Which of the two is nominally first is an arbitrary tie-break on equal
    # means; what matters is that the pair is declared inseparable rather than
    # presented as an ordering the metric supports.
    pair = {payload["winner"], *payload["ties"]}
    assert {"echoverse_strong", "echoverse_decent"} <= pair
    assert "does not separate" in (tmp_path / "out" / "cascade.md").read_text()


def test_multiplicity_is_reported_and_adjusted(outcome):
    """A gate several arms clear by chance is not a gate."""
    criteria = outcome["criteria"]
    assert (criteria["alpha_adjusted"] < criteria["alpha_nominal"]).all()
    assert (criteria["n_tests_in_gate"] > 1).all()
    assert outcome["selection"]["adjust"] == "bonferroni"
    assert "bonferroni" in outcome["report"]


# --------------------------------------------------------------------------
# Sweep C's arm list
# --------------------------------------------------------------------------

def test_matched_control_holds_the_mask_ratio_fixed():
    """Swapping the strategy at the same ratio is what makes the pair a control.

    Pairing a winner against a different ratio would confound the masking
    strategy with the masking amount, which is the one thing the comparison
    exists to separate.
    """
    import make_probe_followup_configs as gen

    assert gen.matched_control("echoverse_flow_75") == "echoverse_uniform_75"
    assert gen.matched_control("echoverse_uniform_50") == "echoverse_flow_50"
    assert gen.matched_control("echoverse_flow_90") == "echoverse_uniform_90"
    # No strategy in the id: an external arm has no matched control.
    assert gen.matched_control("videomae_base_ssv2_full") is None


def test_the_ablation_arms_are_identical_for_both_encoders():
    """Only then is the difference between their drops interpretable.

    An ablation on one encoder shows that a component matters for that encoder.
    It is the difference between the two encoders' drops that speaks to the
    masking strategy, and that difference means nothing unless the two were
    ablated the same way.
    """
    import make_probe_followup_configs as gen

    winner_arms = gen.ablation_arms("echoverse_flow_75", "w.pt")
    control_arms = gen.ablation_arms("echoverse_uniform_75", "c.pt")

    def shape(arms, prefix):
        return [
            (a["id"].removeprefix(prefix), a.get("transfer_mode"),
             tuple(sorted((a.get("ablation") or {}).items())))
            for a in arms
        ]

    assert shape(winner_arms, "echoverse_flow_75") == \
           shape(control_arms, "echoverse_uniform_75")
    assert all(a["checkpoint"] == "w.pt" for a in winner_arms)
    assert all(a["checkpoint"] == "c.pt" for a in control_arms)


def test_the_ablation_arms_cover_every_component_the_checkpoint_supplied():
    import make_probe_followup_configs as gen

    suffixes = {a["id"].removeprefix("e_") for a in gen.ablation_arms("e", "c.pt")}
    assert suffixes == {
        "intact",            # the reference
        "pe_grid",           # positional code re-parameterised
        "pe_grid_no_time",   # temporal position suppressed, spatial kept
        "no_pe",             # position suppressed entirely
        "random_cls",        # the inertness control
        "random_tubelet",    # tokeniser vs blocks
        "shuffled_chunks",   # dynamics vs per-frame appearance
    }


def test_the_random_tubelet_arm_transfers_blocks_only():
    """It is the tokeniser question, so the tubelet must not be loaded."""
    import make_probe_followup_configs as gen

    arm = next(a for a in gen.ablation_arms("e", "c.pt")
               if a["id"].endswith("_random_tubelet"))
    assert arm["transfer_mode"] == "blocks_only"
    assert not arm.get("ablation")


def test_the_positional_arms_share_one_parameterisation_pair():
    """`pe_grid` vs `pe_grid_no_time` must differ only in whether time is present.

    That is the informative contrast; either against the intact arm also changes
    the parameterisation, so the pair has to be exactly matched otherwise.
    """
    import make_probe_followup_configs as gen

    arms = {a["id"].removeprefix("e_"): a for a in gen.ablation_arms("e", "c.pt")}
    grid = arms["pe_grid"]["ablation"]
    no_time = arms["pe_grid_no_time"]["ablation"]

    assert set(grid) == set(no_time) == {"positional_embedding"}
    assert grid["positional_embedding"] == "grid"
    assert no_time["positional_embedding"] == "grid_no_time"
    assert arms["pe_grid"]["transfer_mode"] == arms["pe_grid_no_time"]["transfer_mode"]


# Arms enough to pull the Bonferroni level well away from the nominal one, so
# the straddling arm sits in a wide window rather than on a knife edge.
NARROW_FILLERS = [f"filler_{i}" for i in range(8)]


def _exact(rng, mean: float, sd: float, n: int) -> np.ndarray:
    """A sample with exactly the requested mean and sd, so the margin is deterministic."""
    x = rng.normal(0.0, 1.0, n)
    return mean + sd * (x - x.mean()) / x.std()


def _narrow_margin_frame() -> pd.DataFrame:
    """One arm whose effect clears zero at 95% but not after adjustment.

    Sweep A contained such an arm: a nominal interval that clears the
    threshold next to a FAIL verdict. The verdict uses the adjusted interval,
    so the report must show that interval and state that it decides. The narrow
    arm is placed at about 2.3 standard errors, above the nominal 1.96 and
    below the adjusted 2.8.
    """
    rng = np.random.default_rng(11)
    sd, se = 0.08, 0.08 / np.sqrt(N_STUDIES)
    means = {"arm_wide": 0.40, "arm_narrow": 2.3 * se}
    means.update({f: 0.0 for f in NARROW_FILLERS})
    rows = []
    for arm, mean in means.items():
        for stem, value in zip(STEMS, _exact(rng, mean, sd, N_STUDIES)):
            rows.append({"suite": "A", "head": "", "metric": "csp_local_frac",
                         "encoder_id": arm, "stem": stem, "value": float(value),
                         "n_seeds": 5})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def narrow_margin():
    gate = cascade.Gate(
        name="gate_narrow", question="q",
        criteria=[cascade.Criterion(
            label="clears zero", suite="A", metric="csp_local_frac",
            kind="vs_zero", higher_is_better=True, rationale="r")],
    )
    arms = ["arm_wide", "arm_narrow", *NARROW_FILLERS]
    results = cascade.evaluate_gates(
        _narrow_margin_frame(), [gate], arms,
        alpha=0.05, n_boot=4000, seed=0, adjust="bonferroni")
    return gate, arms, results


def test_the_adjusted_interval_is_the_one_that_decides(narrow_margin):
    _, _, results = narrow_margin
    narrow = results[results["encoder_id"] == "arm_narrow"].iloc[0]
    # The fixture is only meaningful if it straddles the two levels.
    assert bool(narrow["passed_nominal"]) and not bool(narrow["passed_adjusted"])
    assert not bool(narrow["passed"])
    assert bool(results[results["encoder_id"] == "arm_wide"].iloc[0]["passed"])


def test_a_failure_that_clears_at_95_still_states_its_reason(narrow_margin):
    """A FAIL verdict must state its reason rather than leave "FAIL —" blank."""
    _, _, results = narrow_margin
    narrow = results[results["encoder_id"] == "arm_narrow"].iloc[0]
    assert str(narrow["reason"]).strip()
    assert "adjusted level" in str(narrow["reason"])


def test_the_report_shows_the_interval_the_verdict_used(narrow_margin, tmp_path):
    gate, arms, results = narrow_margin
    stages = [{"gate": gate.name, "entering": arms, "survivors": ["arm_wide"],
               "eliminated": [a for a in arms if a != "arm_wide"],
               "n_tests": len(arms), "alpha_adjusted": 0.05 / len(arms)}]
    out = tmp_path / "cascade.md"
    cascade.write_report(out, results, [gate], stages,
                         {"winner": None, "reason": "none eligible"},
                         mae_floor=2.86, alpha=0.05, adjust="bonferroni",
                         sweeps=[tmp_path], random_baseline="echoverse_random")
    report = out.read_text()
    assert "adjusted CI" in report
    assert "FAIL — |" not in report
    # The adjusted interval for the straddling arm must be on the page, not
    # just the nominal one that appears to clear.
    narrow = results[results["encoder_id"] == "arm_narrow"].iloc[0]
    assert f"{narrow['ci_lo_adjusted']:.4f}" in report


# ── Diagnostics ───────────────────────────────────────────────────────────
#
# Entropy is reported but never gated and never ranked: ordering encoders on it
# would prefer a confidently wrong read-out to a hedged correct one. These pin
# that it reaches the report without reaching a verdict.


def test_diagnostics_are_reported_but_never_gated(outcome):
    criteria = outcome["criteria"]
    assert not criteria["metric"].str.contains("entropy").any()
    assert not criteria["metric"].str.contains("argmax").any()


def test_the_diagnostic_table_carries_the_entropy_gap(narrow_margin=None):
    frame = pd.DataFrame([
        {"suite": "B2", "head": "", "metric": m, "encoder_id": e, "stem": s,
         "value": v, "n_seeds": 1}
        for e, ed, es in (("a", 0.4, 0.5), ("b", 1.0, 2.9))
        for m, v in (("ed_entropy_bits", ed), ("es_entropy_bits", es),
                     ("ed_argmax_acc", 0.5), ("es_argmax_acc", 0.5))
        for s in ("s1", "s2")
    ])
    table = cascade.diagnostic_table(frame, ["a", "b"]).set_index("encoder_id")
    assert table.loc["a", "es_minus_ed_entropy"] == pytest.approx(0.1)
    # The VideoMAE signature: ED localised, ES near the uniform ceiling.
    assert table.loc["b", "es_minus_ed_entropy"] == pytest.approx(1.9)


def test_a_missing_diagnostic_is_none_not_a_crash():
    frame = pd.DataFrame([{"suite": "B2", "head": "", "metric": "ed_entropy_bits",
                           "encoder_id": "a", "stem": "s1", "value": 0.4,
                           "n_seeds": 1}])
    row = cascade.diagnostic_table(frame, ["a"]).iloc[0]
    assert row["ed_entropy_bits"] == pytest.approx(0.4)
    assert row["es_entropy_bits"] is None
    assert row["es_minus_ed_entropy"] is None


def test_the_report_prints_the_diagnostics_section(narrow_margin, tmp_path):
    gate, arms, results = narrow_margin
    stages = [{"gate": gate.name, "entering": arms, "survivors": [],
               "eliminated": arms, "n_tests": len(arms),
               "alpha_adjusted": 0.05 / len(arms)}]
    diagnostics = pd.DataFrame([{"encoder_id": "arm_wide", "ed_entropy_bits": 0.4,
                                 "es_entropy_bits": 0.5, "es_minus_ed_entropy": 0.1,
                                 "ed_argmax_acc": 0.5, "es_argmax_acc": 0.5}])
    out = tmp_path / "cascade.md"
    cascade.write_report(out, results, [gate], stages,
                         {"winner": None, "reason": "none"}, mae_floor=2.86,
                         alpha=0.05, adjust="bonferroni", sweeps=[tmp_path],
                         random_baseline="echoverse_random", diagnostics=diagnostics)
    report = out.read_text()
    assert "## Diagnostics" in report and "never gated" in report
    assert "arm_wide" in report.split("## Diagnostics")[1]
