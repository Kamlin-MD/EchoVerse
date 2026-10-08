"""A4C-vs-biplane reference-convention audit on the paired MIMIC cohort.

The external cohort carries two reference conventions for the *same* study:
single-plane A4C and biplane (BP) Simpson volumes. This script measures how much
of the model's external error is attributable to the reference convention,
without changing any model output.

Cohort. The 1,018 studies / 781 patients that carry a biplane reference, every
one of which also carries an A4C reference. Both references, both prediction
sets and the patient key are joined on one study-level table, so every
comparison is paired on identical records. The 1,059-study A4C summary is *not*
used: its composition differs.

Predictions (nothing is re-run):
- zero-shot: ``outputs/eval_prediction_test/uniform_90/mimic_bp_entropy``,
  the reported principal model (Phase 2, ``olm10c4l``), entropy top-3 window.
  Checked equal to the A4C-cohort file on the shared studies, since the model
  input (the A4C clip) is the same and only the label differs.
- BP-adapted: the nested Phase-3 out-of-fold predictions,
  ``outputs/mimic_adapt_nested/uniform_90/fold{0..4}_test``, each study scored
  by the one outer fold that held it out.

Predicted EF is ``100 (1 - ESV/EDV)`` from the median volumes, as in the
manuscript. Reference EF: the dataset's stored ``LVEF_A4C`` / ``LVEF_BP`` are
primary; EF derived from the reference volumes (what the manuscript's MIMIC
tables use) is QC. On the released labels the two agree to ~1e-14 pp, because
the stored EF is computed from the stored volumes, so the choice does not
change any number; ``--ef_reference derived`` is provided for revised labels.

Uncertainty: 2,000 patient-clustered bootstrap resamples, patients drawn with
replacement keeping all their studies, percentile 95% CIs. The resampling
matches the manuscript's bootstrap draw-for-draw (same seed, same RNG calls)
and is computed once and shared, so every paired quantity uses identical
resamples.

Exact identity checked for every target and prediction set:
``bias_BP = bias_A4C - mean(BP - A4C)``.

    python scripts/audit_reference_convention.py \
        --out outputs/paper/reference_convention
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from echoverse_mae.data.manifest import sha256_file  # noqa: E402

LABELS = REPO / "data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/FileList.csv"
BP_MANIFEST = REPO / "manifests/mimic_bp_folds.csv"
A4C_MANIFEST = REPO / "manifests/mimic_a4c_folds.csv"
ZS_DIR = REPO / "outputs/eval_prediction_test/uniform_90"
NESTED = REPO / "outputs/mimic_adapt_nested/uniform_90"
NESTED_MANIFESTS = REPO / "manifests/mimic_bp_nested"
ZS_CHECKPOINT_SHA = "1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc"

TARGETS = ("edv", "esv", "ef")
UNITS = {"edv": "mL", "esv": "mL", "ef": "pp"}
PREDICTORS = ("zs", "adapt")
REFERENCES = ("a4c", "bp")


# ---------------------------------------------------------------------------
# The paired study-level table
# ---------------------------------------------------------------------------

def ef_from(edv, esv):
    edv, esv = np.asarray(edv, float), np.asarray(esv, float)
    out = np.full(edv.shape, np.nan)
    ok = edv > 0
    out[ok] = 100.0 * (1.0 - esv[ok] / edv[ok])
    return out


def load_predictions(path):
    frame = pd.read_csv(path, dtype={"stem": str})
    if frame.stem.duplicated().any():
        raise ValueError(f"duplicate studies in {path}")
    return frame.set_index("stem")


def build_table():
    qc = {}
    bp = pd.read_csv(BP_MANIFEST, dtype={"stem": str}).set_index("stem")
    a4c = pd.read_csv(A4C_MANIFEST, dtype={"stem": str}).set_index("stem")
    labels = pd.read_csv(LABELS, sep=";", dtype={"study_id": str})
    qc["filelist_rows"] = len(labels)
    if labels.study_id.duplicated().any() or bp.index.duplicated().any() or a4c.index.duplicated().any():
        raise ValueError("duplicate study identifiers in the label sources")
    labels = labels.set_index("study_id")

    stems = bp.index
    missing_a4c = stems.difference(a4c.index)
    if len(missing_a4c):
        raise ValueError(f"{len(missing_a4c)} biplane studies lack an A4C reference")
    if not (bp.group_id == a4c.group_id.reindex(stems)).all():
        raise ValueError("patient keys disagree between the A4C and BP manifests")

    t = pd.DataFrame(index=stems)
    t.index.name = "study_id"
    t["patient_id"] = bp.group_id
    t["outer_fold"] = np.nan
    lab = labels.reindex(stems)
    for ref, col in (("a4c", "A4C"), ("bp", "BP")):
        t[f"edv_{ref}"] = lab[f"LVEDV_{col}"].astype(float)
        t[f"esv_{ref}"] = lab[f"LVESV_{col}"].astype(float)
        t[f"ef_{ref}"] = lab[f"LVEF_{col}"].astype(float)            # stored, primary
        t[f"ef_{ref}_derived"] = ef_from(t[f"edv_{ref}"], t[f"esv_{ref}"])  # QC / sensitivity
    # Every evaluation was scored against these manifests, so they must match.
    for ref, manifest in (("bp", bp), ("a4c", a4c.reindex(stems))):
        for v in ("edv", "esv"):
            gap = float(np.max(np.abs(t[f"{v}_{ref}"] - manifest[f"{v}_ml"])))
            qc[f"max_abs_manifest_vs_filelist_{v}_{ref}"] = gap
            if gap > 1e-6:
                raise ValueError(f"{v}_{ref}: manifest and FileList disagree by {gap}")

    # Zero-shot: one prediction per study, identical under either label file.
    zs = load_predictions(ZS_DIR / "mimic_bp_entropy/predictions.csv")
    zs_a4c = load_predictions(ZS_DIR / "mimic_a4c_entropy/predictions.csv")
    if set(zs.index) != set(stems) or not zs.prov_checkpoint_sha256.eq(ZS_CHECKPOINT_SHA).all():
        raise ValueError("zero-shot file is not the reported checkpoint on the 1,018 BP studies")
    for v in ("edv", "esv"):
        gap = float(np.max(np.abs(zs.loc[stems, f"{v}_q0.50_ml"] - zs_a4c.loc[stems, f"{v}_q0.50_ml"])))
        qc[f"zs_max_abs_diff_bp_vs_a4c_file_{v}"] = gap
        if gap > 1e-3:
            raise ValueError(f"zero-shot {v} differs between the BP and A4C evaluation files by {gap} mL")
        if float(np.max(np.abs(zs.loc[stems, f"{v}_true_ml"] - t[f"{v}_bp"]))) > 1e-4:
            raise ValueError("zero-shot file labels are not the BP reference")
    t["edv_zs"] = zs.loc[stems, "edv_q0.50_ml"].to_numpy(float)
    t["esv_zs"] = zs.loc[stems, "esv_q0.50_ml"].to_numpy(float)

    # Nested out-of-fold: each study from the one outer fold that held it out.
    parts = []
    for k in range(5):
        pred = load_predictions(NESTED / f"fold{k}_test/predictions.csv")
        split = pd.read_csv(NESTED_MANIFESTS / f"outer{k}.csv", dtype={"stem": str}).set_index("stem")
        if set(pred.index) != set(split.index[split.split == "TEST"]):
            raise ValueError(f"fold {k} predictions are not exactly its outer TEST split")
        parts.append(pred.assign(outer_fold=k))
    oof = pd.concat(parts)
    if oof.index.duplicated().any() or set(oof.index) != set(stems):
        raise ValueError("nested OOF predictions do not cover each study exactly once")
    t["outer_fold"] = oof.loc[stems, "outer_fold"].astype(int)
    t["edv_adapt"] = oof.loc[stems, "edv_q0.50_ml"].to_numpy(float)
    t["esv_adapt"] = oof.loc[stems, "esv_q0.50_ml"].to_numpy(float)
    for p in PREDICTORS:
        t[f"ef_{p}"] = ef_from(t[f"edv_{p}"], t[f"esv_{p}"])

    required = [c for c in t.columns if c != "outer_fold"]
    qc["n_missing_values"] = int(t[required].isna().sum().sum())
    if qc["n_missing_values"]:
        raise ValueError(f"missing values: {t[required].isna().sum()[lambda s: s > 0].to_dict()}")
    qc["n_studies"] = len(t)
    qc["n_patients"] = int(t.patient_id.nunique())
    qc["studies_per_patient_max"] = int(t.patient_id.value_counts().max())

    # EF QC: stored reference EF against EF derived from the stored volumes.
    for ref in REFERENCES:
        gap = np.abs(t[f"ef_{ref}"] - t[f"ef_{ref}_derived"])
        qc[f"ef_{ref}_stored_vs_derived"] = {
            "median_abs_pp": float(gap.median()), "max_abs_pp": float(gap.max()),
            "n_over_0.1pp": int((gap > 0.1).sum()), "n_over_1pp": int((gap > 1).sum())}
    return t, qc


def add_study_columns(t, ef_suffix=""):
    """delta_ref, per-prediction signed errors and delta_model, for each target."""
    out = t.copy()
    for v in TARGETS:
        a4c = out[f"{v}_a4c{ef_suffix if v == 'ef' else ''}"]
        bp = out[f"{v}_bp{ef_suffix if v == 'ef' else ''}"]
        out[f"{v}_delta_ref"] = bp - a4c
        for p in PREDICTORS:
            out[f"{v}_{p}_error_a4c"] = out[f"{v}_{p}"] - a4c
            out[f"{v}_{p}_error_bp"] = out[f"{v}_{p}"] - bp
        out[f"{v}_delta_model"] = out[f"{v}_adapt"] - out[f"{v}_zs"]
    return out


# ---------------------------------------------------------------------------
# Patient-clustered bootstrap, shared resamples
# ---------------------------------------------------------------------------

def cluster_resamples(groups, n_boot=2000, seed=42):
    """Draw the manuscript's patient-clustered bootstrap resamples once."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    return [np.concatenate([index_of[g] for g in rng.choice(unique, size=unique.size, replace=True)])
            for _ in range(n_boot)]


def with_ci(statistic, arrays, resamples):
    point = float(statistic(*arrays))
    draws = np.array([statistic(*[a[idx] for a in arrays]) for idx in resamples])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def ols(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


mae = lambda e: np.mean(np.abs(e))          # noqa: E731
mean = lambda e: np.mean(e)                 # noqa: E731
pearson = lambda x, y: np.corrcoef(x, y)[0, 1]  # noqa: E731


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

def convention(t, resamples):
    """Step 2: the BP - A4C difference itself, independent of any model."""
    rows = []
    for v in TARGETS:
        a4c, bp = t[f"{v}_a4c_ref"].to_numpy(), t[f"{v}_bp_ref"].to_numpy()
        d, m = bp - a4c, (bp + a4c) / 2
        sd = np.std(d, ddof=1)
        row = {"target": v, "unit": UNITS[v], "n": len(d)}
        for name, fn, arrs in (
            ("mean_diff", mean, (d,)),
            ("mean_abs_diff", mae, (d,)),
            ("ref_pearson_r", pearson, (a4c, bp)),
            ("bp_on_a4c_slope", lambda x, y: ols(x, y)[0], (a4c, bp)),
            ("bp_on_a4c_intercept", lambda x, y: ols(x, y)[1], (a4c, bp)),
            ("ba_loa_lower", lambda e: np.mean(e) - 1.96 * np.std(e, ddof=1), (d,)),
            ("ba_loa_upper", lambda e: np.mean(e) + 1.96 * np.std(e, ddof=1), (d,)),
            ("ba_diff_on_mean_slope", lambda x, y: ols(x, y)[0], (m, d)),
            ("ba_diff_on_mean_r", pearson, (m, d)),
        ):
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = with_ci(fn, arrs, resamples)
        row["median_diff"] = float(np.median(d))
        row["iqr_lo"], row["iqr_hi"] = (float(q) for q in np.percentile(d, [25, 75]))
        row["sd_diff"] = float(sd)
        row["ba_diff_on_mean_spearman"] = float(stats.spearmanr(m, d).statistic)
        rows.append(row)
    return pd.DataFrame(rows)


def scoring(t, resamples):
    """Steps 3-4: each prediction set against each reference."""
    rows = []
    for v in TARGETS:
        for p in PREDICTORS:
            pred = t[f"{v}_{p}"].to_numpy()
            for r in REFERENCES:
                ref = t[f"{v}_{r}_ref"].to_numpy()
                err = pred - ref
                row = {"target": v, "unit": UNITS[v], "prediction": p, "reference": r}
                for name, fn, arrs in (("mae", mae, (err,)), ("bias", mean, (err,)),
                                       ("r", pearson, (ref, pred)),
                                       ("slope_pred_on_ref", lambda x, y: ols(x, y)[0], (ref, pred))):
                    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = with_ci(fn, arrs, resamples)
                rows.append(row)
    return pd.DataFrame(rows)


def paired(t, resamples):
    """Paired changes on identical studies, each with a clustered CI."""
    rows = []

    def add(v, quantity, fn, arrs, note):
        point, lo, hi = with_ci(fn, arrs, resamples)
        rows.append({"target": v, "unit": UNITS[v], "quantity": quantity,
                     "estimate": point, "lo": lo, "hi": hi, "meaning": note})

    for v in TARGETS:
        ref = {r: t[f"{v}_{r}_ref"].to_numpy() for r in REFERENCES}
        err = {(p, r): t[f"{v}_{p}"].to_numpy() - ref[r] for p in PREDICTORS for r in REFERENCES}
        for p in PREDICTORS:
            add(v, f"{p}_delta_abs_error_bp_minus_a4c",
                lambda a, b: np.mean(np.abs(a) - np.abs(b)), (err[p, "bp"], err[p, "a4c"]),
                "mean |pred-BP| - |pred-A4C|, same predictions; >0 = BP reference is harder")
            add(v, f"{p}_bias_bp_minus_a4c", lambda a, b: np.mean(a - b), (err[p, "bp"], err[p, "a4c"]),
                "bias vs BP - bias vs A4C; equals -mean(BP-A4C) exactly")
        for r in REFERENCES:
            add(v, f"adaptation_mae_change_vs_{r}",
                lambda a, z: np.mean(np.abs(a) - np.abs(z)), (err["adapt", r], err["zs", r]),
                f"MAE(adapted) - MAE(zero-shot) against {r.upper()}; <0 = adaptation helps")
            add(v, f"adaptation_bias_change_vs_{r}", lambda a, z: np.mean(a - z),
                (err["adapt", r], err["zs", r]),
                f"bias(adapted) - bias(zero-shot) against {r.upper()}; the mean adaptation shift")
        add(v, "adaptation_mae_change_bp_minus_a4c",
            lambda ab, zb, aa, za: np.mean(np.abs(ab) - np.abs(zb)) - np.mean(np.abs(aa) - np.abs(za)),
            (err["adapt", "bp"], err["zs", "bp"], err["adapt", "a4c"], err["zs", "a4c"]),
            "difference-in-differences: <0 = adaptation helps more against BP than against A4C")
    return pd.DataFrame(rows)


def identity_check(t):
    rows = []
    for v in TARGETS:
        delta = float(np.mean(t[f"{v}_bp_ref"] - t[f"{v}_a4c_ref"]))
        for p in PREDICTORS:
            b_bp = float(np.mean(t[f"{v}_{p}"] - t[f"{v}_bp_ref"]))
            b_a4c = float(np.mean(t[f"{v}_{p}"] - t[f"{v}_a4c_ref"]))
            residual = b_bp - (b_a4c - delta)
            rows.append({"target": v, "prediction": p, "bias_bp": b_bp, "bias_a4c": b_a4c,
                         "mean_bp_minus_a4c": delta, "residual": residual,
                         "closes": abs(residual) < 1e-9})
    frame = pd.DataFrame(rows)
    if not frame.closes.all():
        raise AssertionError(f"bias identity does not close:\n{frame}")
    return frame


def model_vs_convention(t, resamples):
    """Step 5 (diagnostic): whether the adaptation shift tracks the convention gap."""
    rows = []
    for v in TARGETS:
        dm, dr = t[f"{v}_delta_model"].to_numpy(), t[f"{v}_delta_ref"].to_numpy()
        row = {"target": v, "unit": UNITS[v],
               "mean_delta_model": float(dm.mean()), "mean_delta_ref": float(dr.mean()),
               "spearman": float(stats.spearmanr(dr, dm).statistic)}
        for name, fn in (("pearson", pearson), ("slope_model_on_ref", lambda x, y: ols(x, y)[0])):
            row[name], row[f"{name}_lo"], row[f"{name}_hi"] = with_ci(fn, (dr, dm), resamples)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary table and driver
# ---------------------------------------------------------------------------

def fmt(x, lo=None, hi=None, d=2):
    return f"{x:.{d}f}" if lo is None else f"{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def summary_table(conv, score):
    rows = []
    for v in TARGETS:
        c = conv.set_index("target").loc[v]
        s = score.set_index(["target", "prediction", "reference"])
        get = lambda p, r, m: fmt(s.loc[(v, p, r), m], s.loc[(v, p, r), f"{m}_lo"], s.loc[(v, p, r), f"{m}_hi"])  # noqa: E731
        rows.append({
            "Target": f"{v.upper()} ({UNITS[v]})",
            "BP−A4C mean [CI]": fmt(c.mean_diff, c.mean_diff_lo, c.mean_diff_hi),
            "median [IQR]": f"{c.median_diff:.2f} [{c.iqr_lo:.2f}, {c.iqr_hi:.2f}]",
            "|BP−A4C|": fmt(c.mean_abs_diff, c.mean_abs_diff_lo, c.mean_abs_diff_hi),
            "ref r": fmt(c.ref_pearson_r, c.ref_pearson_r_lo, c.ref_pearson_r_hi, 3),
            "ZS bias vs A4C": get("zs", "a4c", "bias"), "ZS bias vs BP": get("zs", "bp", "bias"),
            "ZS MAE A4C": get("zs", "a4c", "mae"), "ZS MAE BP": get("zs", "bp", "mae"),
            "Adapt bias A4C": get("adapt", "a4c", "bias"), "Adapt bias BP": get("adapt", "bp", "bias"),
            "Adapt MAE A4C": get("adapt", "a4c", "mae"), "Adapt MAE BP": get("adapt", "bp", "mae"),
        })
    return pd.DataFrame(rows)


def run(table, resamples, out, ef_suffix, qc, extra):
    t = add_study_columns(table, ef_suffix)
    for v in TARGETS:
        for r in REFERENCES:
            t[f"{v}_{r}_ref"] = t[f"{v}_{r}{ef_suffix if v == 'ef' else ''}"]
    out.mkdir(parents=True, exist_ok=True)
    conv, score = convention(t, resamples), scoring(t, resamples)
    pair, ident, diag = paired(t, resamples), identity_check(t), model_vs_convention(t, resamples)
    summary = summary_table(conv, score)
    for name, frame in (("convention", conv), ("scoring", score), ("paired_changes", pair),
                        ("identity_check", ident), ("model_vs_convention", diag), ("summary", summary)):
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.md").write_text(summary.to_markdown(index=False) + "\n")
    keep = ["patient_id", "outer_fold"] + [c for c in t.columns if any(
        c.startswith(f"{v}_") for v in TARGETS) and not c.endswith(("_a4c_ref", "_bp_ref"))]
    t[keep].to_csv(out / "study_level.csv")
    (out / "qc.json").write_text(json.dumps({**qc, **extra}, indent=2))
    return summary, pair, ident, diag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/paper/reference_convention")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ef_reference", choices=["stored", "derived"], default="stored",
                    help="Reference EF: the dataset's LVEF_* (default) or 100(1-ESV/EDV) from its volumes. "
                         "On the released labels the two agree to ~1e-14 pp (qc.json), so this only "
                         "matters if the labels are ever revised.")
    args = ap.parse_args()

    table, qc = build_table()
    resamples = cluster_resamples(table.patient_id.to_numpy(), args.n_boot, args.seed)
    extra = {"n_boot": args.n_boot, "seed": args.seed, "ef_reference": args.ef_reference,
             "inputs_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in (
                 LABELS, BP_MANIFEST, A4C_MANIFEST, ZS_DIR / "mimic_bp_entropy/predictions.csv",
                 *[NESTED / f"fold{k}_test/predictions.csv" for k in range(5)])}}
    suffix = "" if args.ef_reference == "stored" else "_derived"
    summary, pair, ident, diag = run(table, resamples, args.out, suffix, qc, extra)
    print(summary.to_string(index=False))
    print(pair[["target", "quantity", "estimate", "lo", "hi"]].round(3).to_string(index=False))
    print(ident.round(12).to_string(index=False))
    print(diag.round(3).to_string(index=False))
    print("\nQC:", json.dumps(qc, indent=1))


if __name__ == "__main__":
    main()
