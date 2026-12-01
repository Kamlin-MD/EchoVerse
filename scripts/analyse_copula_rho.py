#!/usr/bin/env python
"""Select the EF copula correlation on VAL by a proper scoring rule.

EF is derived from two volume marginals, which do not determine their joint
distribution. EchoVerse joins them with a Gaussian copula whose latent
correlation rho is selected here, on VAL, with the marginals fixed. The script
touches no checkpoint: it reads the per-study volume quantiles written by
``scripts/eval_curve_mil.py`` (``predictions.csv``), forms EF draws at each rho
on a grid, and scores them. The reported model (uniform-90, entropy_top3
inference) selects rho = 0.82 (study bootstrap 0.81-0.84); see
``docs/inference_and_uncertainty.md``.

What rho means. It is the dependence between where the reference EDV and ESV
fall within the model's own predicted marginals, given the video: an effective
dependence of the model-reference pairing. It is not the between-patient
EDV-ESV correlation (the marginals already condition on the video) and not the
repeat-reader correlation (one reference pair per study cannot identify that).
Assuming one copula is shared across studies, it is identified by one pair per
study across many studies, which is what this script uses.

Scores, all per study and then averaged (lower is better unless noted):
  * CRPS of the sampled EF distribution, in its energy form
    E|X - y| - 0.5 E|X - X'|, computed exactly for the empirical draws. Unlike
    the five-quantile trapezoid used for checkpoint selection, this includes
    the tails, which is where rho acts.
  * Interval score (Gneiting & Raftery 2007, eq. 43) of the central 50% and
    90% intervals: width plus 2/alpha times the miss distance.
  * Coverage and mean width of both intervals (descriptive, not scores).

rho is selected as the argmin of mean VAL CRPS. A study-level bootstrap of
the argmin gives its sampling interval. TEST and the external cohort are then
scored at the VAL-selected rho and at the manuscript's 0.8, and their own
argmins are printed for diagnosis only; they select nothing.

Draws use common random numbers across rho (z_esv = rho z1 + sqrt(1-rho^2) z2),
the same inverse-CDF interpolation with flat tails beyond q05/q95, and the
same clipping 0 <= ESV <= EDV as scripts/eval_curve_mil.py.

With the evaluator's own sampler (seeds 42, 0, 1) VAL CRPS at 0.82 and 0.83
differs by under 1e-4 pp: the optimum is flat, and 0.82 is the CRN argmin.

A second, independent estimate of the copula is reported as a cross-check:
the Gaussian-copula correlation of the probability integral transforms of the
reference volumes under their own predicted marginals, via Kendall's tau
(rho = sin(pi tau / 2)). PITs outside [0.05, 0.95] are censored by the flat
tails, so this uses only studies whose two PITs are interior and is biased
towards the centre of the distribution; it is a cross-check, not the estimator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm

TAUS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
PRED = Path("outputs/eval_prediction_test/uniform_90")
DEFAULT_COHORTS = (
    f"val={PRED / 'echonet_val_entropy/predictions.csv'}",
    f"test={PRED / 'echonet_test_entropy/predictions.csv'}",
    f"mimic_bp_zs={PRED / 'mimic_bp_entropy/predictions.csv'}",
    f"mimic_a4c_zs={PRED / 'mimic_a4c_entropy/predictions.csv'}",
)


def load(path: Path):
    df = pd.read_csv(path)
    if "has_gt" in df:
        df = df[df["has_gt"].astype(bool)]
    edv_q = df[[f"edv_q{t:.2f}_ml" for t in TAUS]].to_numpy(np.float64)
    esv_q = df[[f"esv_q{t:.2f}_ml" for t in TAUS]].to_numpy(np.float64)
    edv_q = np.maximum.accumulate(edv_q, axis=1)  # no-op unless quantiles cross
    esv_q = np.maximum.accumulate(esv_q, axis=1)
    edv = df["edv_true_ml"].to_numpy(np.float64)
    esv = df["esv_true_ml"].to_numpy(np.float64)
    ef = 100.0 * (edv - esv) / (edv + 1e-8)
    return edv_q, esv_q, edv, esv, ef


def interp_rows(u: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise np.interp(u[i], TAUS, q[i]) with flat tails, vectorised."""
    u = np.clip(u, TAUS[0], TAUS[-1])
    k = np.clip(np.searchsorted(TAUS, u, side="right") - 1, 0, len(TAUS) - 2)
    t0, t1 = TAUS[k], TAUS[k + 1]
    rows = np.arange(q.shape[0])[:, None]
    q0, q1 = q[rows, k], q[rows, k + 1]
    return q0 + (u - t0) / (t1 - t0) * (q1 - q0)


def ef_draws(edv_q, esv_q, rho, z1, z2):
    u_edv = norm.cdf(z1)
    u_esv = norm.cdf(rho * z1 + np.sqrt(max(1.0 - rho**2, 0.0)) * z2)
    edv = np.maximum(interp_rows(u_edv, edv_q), 0.0)
    esv = np.minimum(np.maximum(interp_rows(u_esv, esv_q), 0.0), edv)
    return 100.0 * (edv - esv) / (edv + 1e-8)


def crps_sample(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact CRPS of each row's empirical distribution at y (energy form)."""
    n = x.shape[1]
    xs = np.sort(x, axis=1)
    term1 = np.mean(np.abs(xs - y[:, None]), axis=1)
    w = (2.0 * np.arange(1, n + 1) - n - 1) / (n * n)
    term2 = xs @ w  # = 0.5 E|X - X'|
    return term1 - term2


def interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def score_grid(edv_q, esv_q, ef, grid, n_draws, seed):
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((len(ef), n_draws))
    z2 = rng.standard_normal((len(ef), n_draws))
    per_study = {k: np.empty((len(grid), len(ef))) for k in ("crps", "is50", "is90")}
    summ = []
    for g, rho in enumerate(grid):
        x = ef_draws(edv_q, esv_q, rho, z1, z2)
        q05, q25, q75, q95 = np.quantile(x, [0.05, 0.25, 0.75, 0.95], axis=1)
        per_study["crps"][g] = crps_sample(x, ef)
        per_study["is50"][g] = interval_score(q25, q75, ef, 0.5)
        per_study["is90"][g] = interval_score(q05, q95, ef, 0.1)
        summ.append(dict(
            rho=round(float(rho), 4),
            crps_pp=per_study["crps"][g].mean(),
            is50_pp=per_study["is50"][g].mean(),
            is90_pp=per_study["is90"][g].mean(),
            cov50=np.mean((ef >= q25) & (ef <= q75)),
            w50_pp=np.mean(q75 - q25),
            cov90=np.mean((ef >= q05) & (ef <= q95)),
            w90_pp=np.mean(q95 - q05),
        ))
    return pd.DataFrame(summ), per_study


def bootstrap_argmin(per_study_crps, grid, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = per_study_crps.shape[1]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = grid[np.argmin(per_study_crps[:, idx].mean(axis=1))]
    return out


def pit_kendall_rho(edv_q, esv_q, edv, esv):
    def pit(y, q):
        return np.array([np.interp(y[i], q[i], TAUS, left=0.0, right=1.0) for i in range(len(y))])
    u, v = pit(edv, edv_q), pit(esv, esv_q)
    inner = (u > TAUS[0]) & (u < TAUS[-1]) & (v > TAUS[0]) & (v < TAUS[-1])
    tau, _ = kendalltau(u[inner], v[inner])
    return float(np.sin(np.pi * tau / 2)), int(inner.sum()), int(len(u))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohort", action="append", metavar="NAME=PREDICTIONS_CSV",
                    help="cohort to score; repeatable. The one named --select chooses rho, "
                         "the rest are only scored. Default: the four reported-model cohorts.")
    ap.add_argument("--select", default="val", help="cohort whose CRPS argmin selects rho")
    ap.add_argument("--out", type=Path, default=Path("outputs/paper/copula_rho"))
    ap.add_argument("--n_draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--step", type=float, default=0.01)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cohorts = dict(c.split("=", 1) for c in (args.cohort or DEFAULT_COHORTS))
    if args.select not in cohorts:
        ap.error(f"--select {args.select!r} is not among the cohorts {sorted(cohorts)}")
    grid = np.round(np.arange(0.0, 0.99 + 1e-9, args.step), 4)
    summary = {"grid": [float(grid[0]), float(grid[-1]), args.step], "n_draws": args.n_draws,
               "seed": args.seed, "selected_on": args.select,
               "sources": cohorts, "cohorts": {}}
    tables = {}
    for name, path in cohorts.items():
        edv_q, esv_q, edv, esv, ef = load(Path(path))
        tab, per = score_grid(edv_q, esv_q, ef, grid, args.n_draws, args.seed)
        tab.insert(0, "cohort", name)
        tables[name] = (tab, per)
        r_pit, n_in, n = pit_kendall_rho(edv_q, esv_q, edv, esv)
        c = {"n": int(len(ef)),
             "argmin_rho": {k: float(grid[np.argmin(per[k].mean(axis=1))]) for k in per},
             "pit_kendall_rho": r_pit, "pit_interior_n": n_in}
        if name == args.select:
            boot = bootstrap_argmin(per["crps"], grid, args.n_boot, args.seed)
            c["crps_argmin_boot95"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
            # How flat is the optimum? CRPS increase at 0.8 over the argmin, with a
            # paired bootstrap interval.
            g_hat, g08 = int(np.argmin(per["crps"].mean(axis=1))), int(np.argmin(np.abs(grid - 0.8)))
            d = per["crps"][g08] - per["crps"][g_hat]
            rng = np.random.default_rng(args.seed)
            bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(args.n_boot)]
            c["crps_at_0.8_minus_min"] = [float(d.mean()), float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))]
        summary["cohorts"][name] = c
        print(f"{name:13s} n={len(ef):5d}  argmin rho  CRPS {c['argmin_rho']['crps']:.2f}  "
              f"IS50 {c['argmin_rho']['is50']:.2f}  IS90 {c['argmin_rho']['is90']:.2f}  "
              f"PIT-Kendall {r_pit:.2f} (n={n_in})")

    rho_val = summary["cohorts"][args.select]["argmin_rho"]["crps"]
    summary["rho_selected"] = rho_val
    rows = []
    for name, (tab, _) in tables.items():
        for r in sorted({0.0, 0.4, 0.8, 0.95, rho_val}):  # 0.8: the earlier assumed value
            rows.append(tab.iloc[int(np.argmin(np.abs(tab["rho"] - r)))])
    key = pd.DataFrame(rows).drop_duplicates()
    pd.concat([t for t, _ in tables.values()]).to_csv(args.out / "rho_grid.csv", index=False)
    key.to_csv(args.out / "rho_key_rows.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 160)
    print(f"\nrho selected on {args.select} = {rho_val}\n")
    print(key.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(summary["cohorts"][args.select], indent=1))


if __name__ == "__main__":
    main()
