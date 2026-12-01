"""analyse_copula_rho: the CRPS estimator is exact, and selection recovers a known rho."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyse_copula_rho.py"
spec = importlib.util.spec_from_file_location("analyse_copula_rho", SCRIPT)
acr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acr)
TAUS = acr.TAUS


def test_crps_sample_matches_brute_force():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(3, 50)), rng.normal(size=3)
    brute = (np.abs(x - y[:, None]).mean(1)
             - 0.5 * np.abs(x[:, :, None] - x[:, None, :]).mean((1, 2)))
    np.testing.assert_allclose(acr.crps_sample(x, y), brute, atol=1e-12)


def test_interval_score():
    assert acr.interval_score(1.0, 3.0, 2.0, 0.1) == 2.0
    assert acr.interval_score(1.0, 3.0, 4.0, 0.1) == 2.0 + 20.0


def _synthetic(path, rho, n, seed):
    """Studies whose reference pair is drawn from the predicted marginals at a known rho."""
    rng = np.random.default_rng(seed)
    edv_c, esv_frac = rng.uniform(80, 160, n), rng.uniform(0.3, 0.5, n)
    z = norm.ppf(TAUS)
    edv_q = edv_c[:, None] + 15 * z[None, :]
    esv_q = (edv_c * esv_frac)[:, None] + 8 * z[None, :]
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    # Keep the references inside q05-q95, where the interpolated marginal is exact.
    z1, z2 = np.clip(z1, -1.6, 1.6), np.clip(z2, -1.6, 1.6)
    frame = {"edv_true_ml": edv_c + 15 * z1, "esv_true_ml": edv_c * esv_frac + 8 * z2}
    for i, t in enumerate(TAUS):
        frame[f"edv_q{t:.2f}_ml"], frame[f"esv_q{t:.2f}_ml"] = edv_q[:, i], esv_q[:, i]
    pd.DataFrame(frame).to_csv(path, index=False)


def test_selection_recovers_known_rho(tmp_path):
    _synthetic(tmp_path / "val.csv", rho=0.6, n=1500, seed=1)
    _synthetic(tmp_path / "other.csv", rho=0.9, n=300, seed=2)
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(SCRIPT), "--cohort", f"val={tmp_path / 'val.csv'}",
                    "--cohort", f"other={tmp_path / 'other.csv'}", "--select", "val",
                    "--out", str(out), "--n_draws", "400", "--n_boot", "50", "--step", "0.05"],
                   check=True, capture_output=True)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["selected_on"] == "val"
    assert abs(summary["rho_selected"] - 0.6) <= 0.15
    assert abs(summary["cohorts"]["val"]["pit_kendall_rho"] - 0.6) <= 0.1
    assert (out / "rho_grid.csv").exists() and (out / "rho_key_rows.csv").exists()
