"""EF interval coupling analysis, checked on synthetic quantiles with known answers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_ef_coupling import (  # noqa: E402
    coupled_levels,
    couplings,
    ef_interval,
    interval_coverage,
    limb_quantiles,
    load_labels,
)
from tests.conftest import run_script  # noqa: E402

TAUS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def _marginals():
    edv = np.array([[100.0, 110.0, 120.0, 130.0, 140.0]])
    esv = np.array([[40.0, 45.0, 50.0, 55.0, 60.0]])
    return edv, esv


def test_comonotone_levels_are_identical_and_independent_are_not():
    u1, u2 = coupled_levels(1.0, 2000, seed=0)
    assert np.array_equal(u1, u2)
    v1, v2 = coupled_levels(0.0, 2000, seed=0)
    assert np.array_equal(u1, v1)  # common random numbers across couplings
    assert abs(np.corrcoef(v1, v2)[0, 1]) < 0.1


def test_comonotone_interval_is_narrower_than_independent():
    edv, esv = _marginals()
    widths = {}
    for name, rho in couplings([0.8]):
        iv = ef_interval(edv, esv, TAUS, *coupled_levels(rho, 4000, seed=1))
        widths[name] = float(iv[0, 1] - iv[0, 0])
    assert widths["comonotone"] < widths["gaussian_rho0.8"] < widths["independent"]


def test_comonotone_interval_matches_the_paired_extremes():
    # EF along the shared level is monotone here, so the 90% interval of a
    # comonotone sample spans the EF of the paired 0.05 and 0.95 quantiles.
    edv, esv = _marginals()
    iv = ef_interval(edv, esv, TAUS, *coupled_levels(1.0, 200000, seed=2))
    ef_paired = 100 * (1 - esv[0] / edv[0])
    assert iv[0, 0] == pytest.approx(min(ef_paired[0], ef_paired[-1]), abs=0.05)
    assert iv[0, 1] == pytest.approx(max(ef_paired[0], ef_paired[-1]), abs=0.05)


def test_interval_coverage_on_a_toy_case():
    interval = np.array([[50.0, 60.0], [40.0, 45.0], [np.nan, np.nan], [30.0, 40.0]])
    truth = np.array([55.0, 46.0, 50.0, 40.0])  # inside, outside, unscored, on the edge
    m = interval_coverage(truth, interval)
    assert m["n"] == 3
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["width_pp"] == pytest.approx((10 + 5 + 10) / 3)


def test_limb_read_picks_the_deepest_limb_and_global_does_not():
    median = np.array([60, 100, 50, 70, 120, 90, 80, 75], dtype=float)
    curve_q = np.stack([median + d for d in (-10, -5, 0, 5, 10)])
    edv, esv = limb_quantiles(curve_q, TAUS, "limb")
    assert edv[2] == 100 and esv[2] == 50
    edv_g, esv_g = limb_quantiles(curve_q, TAUS, "global")
    assert edv_g[2] == 120 and esv_g[2] == 50
    flat = np.tile(np.linspace(50, 60, 8), (5, 1))
    assert limb_quantiles(flat, TAUS, "limb") is None


def test_label_table_formats(tmp_path):
    filelist = tmp_path / "FileList.csv"
    pd.DataFrame({"FileName": ["A.avi", "B"], "EDV": [100.0, 80.0],
                  "ESV": [40.0, 30.0]}).to_csv(filelist, index=False)
    labels = load_labels(filelist)
    assert list(labels.index) == ["A", "B"]
    assert labels.loc["A", "edv_true_ml"] == 100.0


def test_script_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    arrays, rows = {}, []
    for i in range(12):
        t = np.arange(16)
        median = 80 + 25 * np.cos(2 * np.pi * t / 8 + i)
        arrays[f"S{i}/curve_q_ml"] = np.stack([median + d for d in (-12, -5, 0, 5, 12)])
        edv, esv = median.max() + rng.normal(0, 3), median.min() + rng.normal(0, 3)
        rows.append({"stem": f"S{i}", "edv_ml": edv, "esv_ml": esv})
    curves = tmp_path / "cycle_curves.npz"
    np.savez(curves, **arrays)
    labels = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(labels, index=False)
    out = tmp_path / "out"
    proc = run_script("analyse_ef_coupling.py", "--curves", str(curves), "--labels", str(labels),
                      "--out_dir", str(out), "--n_mc", "500", "--rho", "0.5,0.8")
    assert proc.returncode == 0, proc.stderr
    summary = pd.read_csv(out / "coupling_summary.csv")
    assert list(summary.coupling) == ["comonotone", "independent",
                                      "gaussian_rho0.5", "gaussian_rho0.8"]
    assert (summary.n == 12).all()
    width = summary.set_index("coupling").width_pp
    assert width["comonotone"] < width["independent"]
    assert (out / "study_intervals.csv").exists()
    assert (out / "run_provenance.json").exists()
