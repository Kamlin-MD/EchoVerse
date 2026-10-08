#!/usr/bin/env python
"""Coverage of the propagated EF interval under different EDV/ESV couplings.

The model predicts EDV and ESV as two sets of marginal quantiles. An EF interval
needs their joint distribution, and the marginals do not identify it. Reading
both volumes from one beat of one latent volume curve suggests a specific
dependence: both volumes are drawn at the same quantile level ``u`` (the
comonotone coupling). This script tests whether that coupling yields calibrated
EF intervals, against two reference couplings:

  comonotone    EDV and ESV are sampled at a shared quantile level ``u``
                (a Gaussian copula with rho = 1).
  independent   the two quantile levels are drawn independently (rho = 0).
  gaussian      a Gaussian copula at each correlation in ``--rho``.

For every study the descending limb with the largest amplitude is found on the
median volume curve (``cycles.decompose``), and the EDV and ESV quantile vectors
are read at that limb's ED and ES chunks. Studies whose median curve has no
descending limb above the prominence gate are excluded and counted. Each
coupling generates ``--n_mc`` joint samples of the two quantile levels, maps them
through the piecewise-linear quantile functions, and reports the central
``--level`` interval of the resulting EF samples. Coverage is the fraction of
studies whose reference EF lies inside that interval; width is its mean length
in percentage points.

The comonotone interval is determined by the extreme quantiles alone, so its
coverage is sensitive to Monte Carlo noise only through the few studies whose
reference EF lies near an interval endpoint. ``--mc_repeats`` reruns every
coupling at consecutive seeds and reports the range, which bounds that effect.

Inputs are the ``cycle_curves.npz`` archive written by
``scripts/eval_cycle_pairs.py`` (keys ``<stem>/curve_q_ml``, shape
``(n_taus, n_chunks)``) and a label table holding the reference EDV and ESV per
study. Either the EchoNet-Dynamic ``FileList.csv`` (``FileName``, ``EDV``,
``ESV``) or a manifest with ``stem``, ``edv_ml``, ``esv_ml`` columns is accepted.
No offsets are applied: the volumes are scored as predicted.

Usage
-----
    python scripts/analyse_ef_coupling.py \\
        --curves outputs/paper/cycle_pairs/test/cycle_curves.npz \\
        --labels data/echonet_dynamic/FileList.csv \\
        --name test --out_dir outputs/paper/ef_coupling/test

The manuscript values (comonotone 0.438, independent 0.996 on TEST) are those
of ``--seed 0``. Add ``--mc_repeats 20`` to report the range across seeds.

Outputs in ``--out_dir``: ``coupling_summary.csv`` and ``coupling_summary.json``
(coverage and width per coupling, with study counts), ``study_intervals.csv``
(per-study intervals) and ``run_provenance.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.inference.cycles import decompose  # noqa: E402
from echoverse_mae.inference.window_policy import quantile_index  # noqa: E402
from echoverse_mae.utils.provenance import RunProvenance  # noqa: E402

DEFAULT_TAUS = "0.05,0.25,0.5,0.75,0.95"
STEM_COLUMNS = ("stem", "FileName")
EDV_COLUMNS = ("edv_ml", "edv_true_ml", "EDV")
ESV_COLUMNS = ("esv_ml", "esv_true_ml", "ESV")


# ---------------------------------------------------------------------------
# Read-out
# ---------------------------------------------------------------------------

def limb_quantiles(curve_q: np.ndarray, taus: Sequence[float], read: str = "limb",
                   min_prominence_ml: float = 2.0, min_prominence_frac: float = 0.10,
                   ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """EDV and ESV quantile vectors read from one curve, or None if no limb exists.

    The chunks are chosen on the median curve and every quantile is read at
    those chunks, so the quantile vectors stay monotone whenever the curve
    quantiles are. ``read='limb'`` takes the largest-amplitude descending limb;
    ``read='global'`` takes the global maximum and minimum of the median curve,
    which need not belong to one beat.
    """
    curve_q = np.asarray(curve_q, dtype=float)
    if curve_q.ndim != 2 or curve_q.shape[0] != len(taus):
        raise ValueError("curve_q must be (n_taus, n_chunks) matching taus")
    median = curve_q[quantile_index(np.asarray(taus, float), 0.5)]
    if read == "global":
        return curve_q[:, int(np.argmax(median))].copy(), curve_q[:, int(np.argmin(median))].copy()
    if read != "limb":
        raise ValueError(f"unknown read {read!r}")
    pairs = decompose(median, min_prominence_ml, min_prominence_frac).pairs
    if not pairs:
        return None
    return curve_q[:, pairs[0].ed_chunk].copy(), curve_q[:, pairs[0].es_chunk].copy()


# ---------------------------------------------------------------------------
# Coupling and intervals
# ---------------------------------------------------------------------------

def coupled_levels(rho: float, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Joint quantile levels ``(u_edv, u_esv)`` from a Gaussian copula.

    ``rho = 1`` gives identical levels (comonotone) and ``rho = 0`` independent
    ones. The same seed gives the same ``u_edv`` at every rho, so couplings are
    compared on common random numbers.
    """
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    u_edv = norm.cdf(z1)
    u_esv = norm.cdf(rho * z1 + np.sqrt(max(0.0, 1.0 - rho ** 2)) * z2)
    return u_edv, u_esv


def ef_interval(edv_q: np.ndarray, esv_q: np.ndarray, taus: Sequence[float],
                u_edv: np.ndarray, u_esv: np.ndarray, level: float = 0.90,
                min_valid: int = 100) -> np.ndarray:
    """Central EF interval per study, shape ``(n_studies, 2)``, in percent.

    Quantile functions are linear between the predicted levels and constant
    beyond the outermost ones. Samples with non-positive EDV are discarded; a
    study with fewer than ``min_valid`` valid samples gets NaN.
    """
    taus = np.asarray(taus, dtype=float)
    edv_q, esv_q = np.atleast_2d(edv_q), np.atleast_2d(esv_q)
    pct = (50.0 * (1.0 - level), 50.0 * (1.0 + level))
    out = np.full((len(edv_q), 2), np.nan)
    for i, (qe, qs) in enumerate(zip(edv_q, esv_q)):
        if not (np.all(np.isfinite(qe)) and np.all(np.isfinite(qs))):
            continue
        edv = np.interp(u_edv, taus, qe)
        esv = np.interp(u_esv, taus, qs)
        ok = edv > 0
        if ok.sum() < min_valid:
            continue
        out[i] = np.percentile(100.0 * (1.0 - esv[ok] / edv[ok]), pct)
    return out


def interval_coverage(ef_true: np.ndarray, interval: np.ndarray) -> Dict[str, float]:
    """Empirical coverage and mean width over studies with a finite interval."""
    ef_true = np.asarray(ef_true, dtype=float)
    good = np.isfinite(interval).all(axis=1) & np.isfinite(ef_true)
    if not good.any():
        return {"coverage": float("nan"), "width_pp": float("nan"), "n": 0}
    inside = (ef_true[good] >= interval[good, 0]) & (ef_true[good] <= interval[good, 1])
    return {"coverage": float(inside.mean()),
            "width_pp": float(np.mean(interval[good, 1] - interval[good, 0])),
            "n": int(good.sum())}


def couplings(rhos: Sequence[float]) -> List[Tuple[str, float]]:
    """Named couplings in reporting order."""
    named = [("comonotone", 1.0), ("independent", 0.0)]
    return named + [(f"gaussian_rho{r:g}", float(r)) for r in rhos]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _pick(columns: Sequence[str], options: Sequence[str], what: str) -> str:
    for name in options:
        if name in columns:
            return name
    raise SystemExit(f"label table has no {what} column (looked for {list(options)})")


def load_labels(path: Path) -> pd.DataFrame:
    """Reference EDV and ESV indexed by study stem."""
    table = pd.read_csv(path)
    stem = _pick(table.columns, STEM_COLUMNS, "stem")
    edv = _pick(table.columns, EDV_COLUMNS, "EDV")
    esv = _pick(table.columns, ESV_COLUMNS, "ESV")
    out = pd.DataFrame({
        "stem": table[stem].astype(str).str.replace(r"\.avi$", "", regex=True),
        "edv_true_ml": pd.to_numeric(table[edv], errors="coerce"),
        "esv_true_ml": pd.to_numeric(table[esv], errors="coerce"),
    })
    return out.drop_duplicates("stem").set_index("stem")


def load_curves(path: Path) -> Dict[str, np.ndarray]:
    """``stem -> curve_q_ml`` from a cycle_curves.npz archive."""
    with np.load(path) as archive:
        return {key.split("/")[0]: archive[key].astype(float)
                for key in archive.files if key.endswith("/curve_q_ml")}


def read_studies(curves: Dict[str, np.ndarray], labels: pd.DataFrame, taus: Sequence[float],
                 read: str, min_prominence_ml: float, min_prominence_frac: float,
                 ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, int]]:
    """Per-study quantile vectors and labels, with the exclusion counts."""
    rows, edv_rows, esv_rows = [], [], []
    counts = {"n_curves": len(curves), "n_unlabelled": 0, "n_invalid_label": 0, "n_no_limb": 0}
    for stem in sorted(curves):
        if stem not in labels.index:
            counts["n_unlabelled"] += 1
            continue
        edv_t, esv_t = labels.loc[stem, ["edv_true_ml", "esv_true_ml"]].astype(float)
        if not (np.isfinite(edv_t) and np.isfinite(esv_t) and edv_t > 0 and 0 <= esv_t <= edv_t):
            counts["n_invalid_label"] += 1
            continue
        read_out = limb_quantiles(curves[stem], taus, read, min_prominence_ml, min_prominence_frac)
        if read_out is None:
            counts["n_no_limb"] += 1
            continue
        edv_rows.append(read_out[0])
        esv_rows.append(read_out[1])
        rows.append({"stem": stem, "edv_true_ml": edv_t, "esv_true_ml": esv_t,
                     "ef_true_pct": 100.0 * (1.0 - esv_t / edv_t)})
    frame = pd.DataFrame(rows)
    edv_q, esv_q = np.asarray(edv_rows), np.asarray(esv_rows)
    if len(frame):
        counts["n_quantile_crossing"] = int(np.sum((np.diff(edv_q, axis=1) < 0).any(axis=1)
                                                   | (np.diff(esv_q, axis=1) < 0).any(axis=1)))
    counts["n_scored"] = int(len(frame))
    return frame, edv_q, esv_q, counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curves", type=Path, required=True,
                    help="cycle_curves.npz written by scripts/eval_cycle_pairs.py")
    ap.add_argument("--labels", type=Path, required=True,
                    help="CSV with reference EDV/ESV (FileList.csv or a stem/edv_ml/esv_ml manifest)")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--name", default="", help="cohort tag recorded in the outputs")
    ap.add_argument("--read", choices=("limb", "global"), default="limb")
    ap.add_argument("--taus", default=DEFAULT_TAUS,
                    help="quantile levels of the curve rows, used when the archive stores none")
    ap.add_argument("--rho", default="0.8", help="comma-separated Gaussian copula correlations")
    ap.add_argument("--level", type=float, default=0.90, help="nominal central interval level")
    ap.add_argument("--n_mc", type=int, default=4000, help="joint samples per study")
    ap.add_argument("--mc_repeats", type=int, default=1,
                    help="repeat at consecutive seeds and report the coverage range")
    ap.add_argument("--min_prominence_ml", type=float, default=2.0)
    ap.add_argument("--min_prominence_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    taus = np.array([float(t) for t in args.taus.split(",") if t.strip()])
    rhos = [float(r) for r in args.rho.split(",") if r.strip()]
    curves = load_curves(args.curves)
    if not curves:
        raise SystemExit(f"no '<stem>/curve_q_ml' arrays in {args.curves}")
    labels = load_labels(args.labels)
    frame, edv_q, esv_q, counts = read_studies(
        curves, labels, taus, args.read, args.min_prominence_ml, args.min_prominence_frac)
    if frame.empty:
        raise SystemExit("no study could be scored; check that curve stems match the label table")

    ef_true = frame.ef_true_pct.to_numpy()
    rows = []
    for name, rho in couplings(rhos):
        repeats = []
        for r in range(args.mc_repeats):
            u_edv, u_esv = coupled_levels(rho, args.n_mc, args.seed + r)
            interval = ef_interval(edv_q, esv_q, taus, u_edv, u_esv, args.level)
            repeats.append(interval_coverage(ef_true, interval))
            if r == 0:
                frame[f"{name}_lo"] = interval[:, 0]
                frame[f"{name}_hi"] = interval[:, 1]
                frame[f"{name}_covered"] = (ef_true >= interval[:, 0]) & (ef_true <= interval[:, 1])
        cov = [m["coverage"] for m in repeats]
        width = [m["width_pp"] for m in repeats]
        rows.append({"cohort": args.name, "coupling": name, "rho": rho,
                     "nominal": args.level, "n": repeats[0]["n"],
                     "coverage": repeats[0]["coverage"], "width_pp": repeats[0]["width_pp"],
                     "coverage_min": float(np.min(cov)), "coverage_max": float(np.max(cov)),
                     "width_pp_min": float(np.min(width)), "width_pp_max": float(np.max(width)),
                     "mc_repeats": args.mc_repeats})
    summary = pd.DataFrame(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "coupling_summary.csv", index=False)
    frame.to_csv(args.out_dir / "study_intervals.csv", index=False)
    (args.out_dir / "coupling_summary.json").write_text(json.dumps(
        {"cohort": args.name, "read": args.read, "counts": counts,
         "couplings": summary.to_dict("records")}, indent=2) + "\n")
    RunProvenance(stage="analyse_ef_coupling", seed=args.seed,
                  effective_config={k: str(v) for k, v in vars(args).items()}).add(
        counts=counts,
        interpretation="EF interval coverage under assumed EDV/ESV couplings of the "
                       "predicted marginals; no offsets applied and nothing fitted.",
    ).write(args.out_dir)

    print(f"{args.name or args.curves}: {counts['n_scored']} scored of {counts['n_curves']} "
          f"({counts['n_no_limb']} without a limb, {counts['n_unlabelled']} unlabelled)")
    print(f"{'coupling':<22}{'coverage':>10}{'width pp':>10}")
    for row in rows:
        spread = (f"  [{row['coverage_min']:.3f}, {row['coverage_max']:.3f}]"
                  if args.mc_repeats > 1 else "")
        print(f"{row['coupling']:<22}{row['coverage']:>10.3f}{row['width_pp']:>10.1f}{spread}")


if __name__ == "__main__":
    main()
