"""Exact permutation p-value of the probe-to-downstream rank association.

The manuscript reports exact permutation p-values for small numbers of
encoders, where the asymptotic Spearman p is unreliable. These tests fix the
null distribution on cases whose p-value can be counted by hand.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def assoc():
    name = "_probe_downstream_association"
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts/analyse_probe_downstream_association.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_perfect_monotone_n4_gives_two_of_24(assoc):
    # Only the identity and the full reversal reach |rho| = 1.
    res = assoc.exact_spearman([1, 2, 3, 4], [10, 20, 30, 40])
    assert res["rho"] == pytest.approx(1.0)
    assert res["n_permutations"] == 24
    assert res["exact_p"] == pytest.approx(2 / 24)


def test_decreasing_n4_is_symmetric(assoc):
    res = assoc.exact_spearman([1, 2, 3, 4], [0.4, 0.3, 0.2, 0.1])
    assert res["rho"] == pytest.approx(-1.0)
    assert res["exact_p"] == pytest.approx(2 / 24)


def test_one_swap_n4(assoc):
    # rho = 0.8; |rho| >= 0.8 needs a sum of squared rank differences of at
    # most 2, i.e. the identity or one of the three adjacent swaps, together
    # with their reversals: 8 of the 24 orderings. This is the manuscript's
    # within-echo p = 0.333.
    res = assoc.exact_spearman([1, 2, 3, 4], [1, 2, 4, 3])
    assert res["rho"] == pytest.approx(0.8)
    assert res["exact_p"] == pytest.approx(8 / 24)


def test_one_swap_n7(assoc):
    # One adjacent swap at n = 7 gives rho = 1 - 6*2/(7*48) = 0.964...; the
    # count of orderings at least as extreme is checked against brute force.
    from itertools import permutations
    x = np.arange(7)
    y = np.array([0, 1, 2, 3, 4, 6, 5])
    res = assoc.exact_spearman(x, y)
    rhos = [np.corrcoef(x, np.array(p))[0, 1] for p in permutations(range(7))]
    expected = np.mean(np.abs(rhos) >= abs(res["rho"]) - 1e-12)
    assert res["exact_p"] == pytest.approx(expected)
    assert res["n_permutations"] == 5040


def test_rejects_too_few_pairs(assoc):
    with pytest.raises(ValueError):
        assoc.exact_spearman([1, 2], [2, 1])


def test_cli_end_to_end_on_synthetic_inputs(assoc, tmp_path):
    summary = pd.DataFrame({
        "suite": ["B2"] * 4 + ["B1"],
        "head": [np.nan] * 4 + ["linear"],
        "metric": ["ed_top3_acc"] * 4 + ["ed_top3_acc"],
        "encoder_id": ["e1", "e2", "e3", "e4", "e1"],
        "seed_mean": [0.9, 0.7, 0.5, 0.3, 0.1],
    })
    summary.to_csv(tmp_path / "summary.csv", index=False)
    run = tmp_path / "e1" / "phase1" / "checkpoints" / "run0"
    run.mkdir(parents=True)
    (run / "run_provenance.json").write_text(json.dumps({"best_val_crps_norm": 0.1}))
    pd.DataFrame({"arm": ["random_init", "other"], "phase": ["phase1", "phase1"],
                  "val/crps_norm": [0.4, 0.9]}).to_csv(tmp_path / "finetune_val.csv",
                                                     index=False)
    pd.DataFrame({
        "arm": ["a1", "a2", "a3", "a4", "a5"],
        "encoder_id": ["e1", "e2", "e3", "e4", "missing"],
        "group": ["echo", "echo", "echo", "control", "echo"],
        "phase1_run": ["e1/phase1", "", "", "", ""],
        "ablation_arm": ["", "", "", "random_init", ""],
        "phase1_val_crps_norm": ["", 0.2, 0.3, "", 0.5],
    }).to_csv(tmp_path / "arms.csv", index=False)

    out = tmp_path / "out"
    assert assoc.main(["--probe_summary", str(tmp_path / "summary.csv"),
                       "--arms", str(tmp_path / "arms.csv"),
                       "--ablation_val", str(tmp_path / "finetune_val.csv"),
                       "--out", str(out)]) == 0
    result = json.loads((out / "association.json").read_text())
    assert result["dropped_without_probe_score"] == ["a5"]
    assert result["results"]["all"]["rho"] == pytest.approx(-1.0)
    assert result["results"]["all"]["exact_p"] == pytest.approx(2 / 24)
    assert result["results"]["group:echo"]["n"] == 3
