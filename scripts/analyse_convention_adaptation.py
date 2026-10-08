"""A4C-adapted vs BP-adapted: does the training target's convention reach the prediction?

Two Phase-3 arms see the same A4C clips, the same 1,018 paired studies, the same
TRAIN/VAL/TEST patients per outer fold, the same starting checkpoint, budget and
selection rule. Only the target differs:

    A4C-adapted   X_A4C -> (EDV_A4C, ESV_A4C)    outputs/mimic_adapt_nested_a4c
    BP-adapted    X_A4C -> (EDV_BP,  ESV_BP)     outputs/mimic_adapt_nested

Every study is scored once, by the outer fold that held it out, so the arms are
paired on identical held-out records. Design: ``docs/phase3_adaptation.md``.

Sections (one CSV each in ``--out``):

``matrix``        zero-shot, A4C-adapted and BP-adapted, each scored against both
                  references, for EDV, ESV and derived EF: MAE, bias, r, slope,
                  Lin's CCC. Also ``a4c_mapped``: the A4C-adapted prediction
                  pushed through a BP~A4C line fitted on the fold's TRAIN labels,
                  the cheapest way to get a BP-convention number without BP labels.
``paired``        paired contrasts on identical studies: each arm against the
                  other per reference, the home-reference advantage of each arm,
                  their crossover sum, and the remaining distance to the other
                  reference set against the references' own disagreement.
``cancellation``  why EF moves less than the volumes: correlation of signed EDV
                  and ESV errors, and EF MAE observed vs with the coupling broken.
``directional``   per study, D_model = BP-adapted - A4C-adapted against
                  D_label = BP - A4C: mean, r, Spearman, slope (the fraction of
                  the per-study gap reproduced), sign agreement, and the partial
                  correlation given the A4C-adapted prediction, which removes
                  what a size-dependent global conversion would explain.
``controls``      what the directional statistics are compared with. The noise
                  floor, BP-adapted(seed 43) - BP-adapted(seed 42), where the
                  target does not change at all; the reliability of D_model
                  across two independent replicate pairs; the seed-averaged
                  D_model; and the affine baselines (the TRAIN-fitted map applied
                  to the A4C-adapted prediction and to the true A4C value).
                  Replicate rows appear only once those runs exist.
``pairings``      the between-arm contrasts recomputed for every BP-seed x
                  A4C-seed pairing, plus the BP-vs-BP null: the bootstrap omits
                  training variance, and this is where it shows.
``intervals``     90% interval width and coverage per arm against both
                  references: where a change of target shows when the median
                  does not move.

Checked before anything is computed: each arm's TEST predictions are exactly its
outer fold's TEST split, its ``*_true_ml`` columns are the reference it was
trained on, the scored checkpoint is the one its training run selected, and the
training runs' effective configs agree across arms except for name, output
root, manifest, seed and W&B labels -- the claim that only the target differs is
verified per fold, not asserted.

Predicted EF is ``100 (1 - ESV/EDV)`` from the median volumes; reference EF is the
stored ``LVEF_*`` (identical to the derived value, see the convention audit).
Uncertainty: the convention audit's 2,000 patient-clustered resamples, shared
by every statistic so paired quantities use identical draws.

    python scripts/analyse_convention_adaptation.py \
        --out outputs/paper/convention_adaptation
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
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import audit_reference_convention as arc  # noqa: E402
from audit_reference_convention import (  # noqa: E402
    REFERENCES, TARGETS, UNITS, cluster_resamples, ef_from, load_predictions,
    mae, mean, ols, pearson, with_ci,
)
from echoverse_mae.data.manifest import sha256_file  # noqa: E402

ARM = "uniform_90"
FOLDS = range(5)
# name -> (output root, nested manifest dir, training reference, seed)
ARMS = {
    "bp_adapted": ("outputs/mimic_adapt_nested", "manifests/mimic_bp_nested", "bp", 42),
    "a4c_adapted": ("outputs/mimic_adapt_nested_a4c", "manifests/mimic_a4c_nested", "a4c", 42),
    "bp_adapted_s43": ("outputs/mimic_adapt_nested_seed43", "manifests/mimic_bp_nested", "bp", 43),
    "a4c_adapted_s43": ("outputs/mimic_adapt_nested_a4c_seed43", "manifests/mimic_a4c_nested", "a4c", 43),
}
REQUIRED = ("bp_adapted", "a4c_adapted")
PRIMARY = ("zs", "a4c_adapted", "bp_adapted")
# Config keys allowed to differ between arms of the same fold. Everything else in
# the effective training config must match, or the comparison is refused.
ALLOWED_CONFIG_DIFFS = ("run.name", "run.out_dir", "run.seed", "data.manifest", "wandb.")
# |D_label| thresholds for sign agreement: below these the two references
# barely disagree and the sign of their difference is mostly tracing noise.
SIGN_THRESHOLDS = {"edv": 10.0, "esv": 5.0, "ef": 5.0}


# ---------------------------------------------------------------------------
# Loading, with the control verified
# ---------------------------------------------------------------------------

def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(flatten(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


def training_provenance(fold_dir):
    runs = sorted(p for p in (fold_dir / "checkpoints").iterdir() if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"no training run under {fold_dir}/checkpoints")
    prov = json.loads((runs[-1] / "run_provenance.json").read_text())
    if "final_checkpoint" not in prov.get("checkpoint", {}):
        raise RuntimeError(f"{runs[-1]} did not finish training")
    return prov


def load_arm(name, t):
    root, manifests, ref, _ = ARMS[name]
    parts, provs = [], {}
    for k in FOLDS:
        fold_dir = REPO / root / ARM / f"fold{k}"
        pred = load_predictions(REPO / root / ARM / f"fold{k}_test/predictions.csv")
        split = pd.read_csv(REPO / manifests / f"outer{k}.csv", dtype={"stem": str}).set_index("stem")
        if set(pred.index) != set(split.index[split.split == "TEST"]):
            raise ValueError(f"{name} fold {k}: predictions are not exactly the outer TEST split")
        for v in ("edv", "esv"):
            gap = float(np.max(np.abs(pred[f"{v}_true_ml"] - t.loc[pred.index, f"{v}_{ref}"])))
            if gap > 1e-4:
                raise ValueError(f"{name} fold {k}: {v}_true_ml is not the {ref.upper()} reference ({gap})")
        prov = training_provenance(fold_dir)
        selected = prov["checkpoint"]["selected_checkpoint"]["checkpoint_sha256"]
        if not pred.prov_checkpoint_sha256.eq(selected).all():
            raise ValueError(f"{name} fold {k}: scored checkpoint is not the one training selected")
        provs[k] = prov
        parts.append(pred.assign(outer_fold=k))
    oof = pd.concat(parts)
    if oof.index.duplicated().any() or set(oof.index) != set(t.index):
        raise ValueError(f"{name}: out-of-fold predictions do not cover each study exactly once")
    if not (oof.loc[t.index, "outer_fold"].to_numpy() == t.outer_fold.to_numpy()).all():
        raise ValueError(f"{name}: a study is scored by a different outer fold than in the BP arm")
    return oof, provs


def compare_configs(provs):
    """Per fold, every arm's training config must equal the BP arm's off the allowed keys."""
    report = {}
    ref = provs["bp_adapted"]
    for name, by_fold in provs.items():
        if name == "bp_adapted":
            continue
        for k in FOLDS:
            a, b = flatten(ref[k]["effective_config"]), flatten(by_fold[k]["effective_config"])
            bad = sorted(key for key in set(a) | set(b)
                         if a.get(key) != b.get(key) and not key.startswith(ALLOWED_CONFIG_DIFFS))
            if bad:
                raise RuntimeError(f"{name} fold {k} differs from bp_adapted in {bad}")
            for field in ("n_train_rows", "n_val_rows", "epochs_run", "selection_metric"):
                if ref[k].get(field) != by_fold[k].get(field):
                    raise RuntimeError(f"{name} fold {k}: {field} differs from bp_adapted")
            src = lambda p: p["checkpoint"]["source_checkpoint"]["checkpoint_sha256"]  # noqa: E731
            if src(ref[k]) != src(by_fold[k]):
                raise RuntimeError(f"{name} fold {k}: different starting checkpoint")
        report[name] = "matches bp_adapted off " + ", ".join(ALLOWED_CONFIG_DIFFS)
    return report


def build(available):
    t, qc = arc.build_table()          # zero-shot, BP-adapted, both references, all QC
    t = t.rename(columns={"edv_adapt": "edv_bp_adapted", "esv_adapt": "esv_bp_adapted",
                          "ef_adapt": "ef_bp_adapted"})
    provs, epochs = {}, {}
    for name in available:
        oof, provs[name] = load_arm(name, t)
        if name == "bp_adapted":        # already joined by the audit; confirm it is the same file set
            if float(np.max(np.abs(oof.loc[t.index, "edv_q0.50_ml"] - t.edv_bp_adapted))) > 1e-6:
                raise ValueError("bp_adapted predictions disagree with the convention audit's join")
        t[f"edv_{name}"] = oof.loc[t.index, "edv_q0.50_ml"].to_numpy(float)
        t[f"esv_{name}"] = oof.loc[t.index, "esv_q0.50_ml"].to_numpy(float)
        t[f"ef_{name}"] = ef_from(t[f"edv_{name}"], t[f"esv_{name}"])
        epochs[name] = [provs[name][k].get("best_epoch") for k in FOLDS]
    qc["config_control"] = compare_configs(provs)
    qc["selected_epochs"] = epochs
    qc["vol_norm"] = {name: [round(provs[name][k]["vol_norm"]["mean"], 2) for k in FOLDS]
                      for name in available}
    add_affine_map(t)
    return t, qc


def add_affine_map(t):
    """BP ~ A4C fitted per fold on that fold's TRAIN labels, applied out of fold.

    Applied to the A4C-adapted prediction it gives ``a4c_mapped``, a BP-convention
    estimate needing no BP labels at deployment. Applied to the true A4C value it
    gives the part of D_label a global size-dependent conversion can reach.
    """
    for v in ("edv", "esv"):
        t[f"{v}_a4c_mapped"] = np.nan
        t[f"{v}_label_mapped"] = np.nan
    for k in FOLDS:
        split = pd.read_csv(REPO / "manifests/mimic_bp_nested" / f"outer{k}.csv",
                            dtype={"stem": str}).set_index("stem")
        train = split.index[split.split == "TRAIN"]
        test = t.index[t.outer_fold == k]
        for v in ("edv", "esv"):
            slope, icept = ols(t.loc[train, f"{v}_a4c"], t.loc[train, f"{v}_bp"])
            t.loc[test, f"{v}_a4c_mapped"] = icept + slope * t.loc[test, f"{v}_a4c_adapted"]
            t.loc[test, f"{v}_label_mapped"] = icept + slope * t.loc[test, f"{v}_a4c"]
    for p in ("a4c_mapped", "label_mapped"):
        t[f"ef_{p}"] = ef_from(t[f"edv_{p}"], t[f"esv_{p}"])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def ccc(x, y):
    mx, my = np.mean(x), np.mean(y)
    return 2 * np.mean((x - mx) * (y - my)) / (np.var(x) + np.var(y) + (mx - my) ** 2)


def partial_r(x, y, z):
    """Pearson r of x and y after removing a linear fit on z from each."""
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return pearson(rx, ry)


def sign_agreement(dm, dl, threshold):
    keep = np.abs(dl) >= threshold
    return np.mean(np.sign(dm[keep]) == np.sign(dl[keep])) if keep.any() else np.nan


def row_with(row, name, fn, arrays, resamples):
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = with_ci(fn, arrays, resamples)


def matrix(t, predictors, resamples):
    rows = []
    for v in TARGETS:
        for p in predictors:
            pred = t[f"{v}_{p}"].to_numpy()
            for r in REFERENCES:
                ref = t[f"{v}_{r}"].to_numpy()
                row = {"target": v, "unit": UNITS[v], "prediction": p, "reference": r}
                for name, fn, arrs in (("mae", mae, (pred - ref,)), ("bias", mean, (pred - ref,)),
                                       ("r", pearson, (ref, pred)), ("ccc", ccc, (ref, pred)),
                                       ("slope_pred_on_ref", lambda x, y: ols(x, y)[0], (ref, pred))):
                    row_with(row, name, fn, arrs, resamples)
                rows.append(row)
    return pd.DataFrame(rows)


def paired(t, resamples):
    rows = []

    def add(v, quantity, fn, arrs, meaning):
        point, lo, hi = with_ci(fn, arrs, resamples)
        rows.append({"target": v, "unit": UNITS[v], "quantity": quantity,
                     "estimate": point, "lo": lo, "hi": hi, "meaning": meaning})

    d_mae = lambda a, b: np.mean(np.abs(a) - np.abs(b))  # noqa: E731
    for v in TARGETS:
        ref = {r: t[f"{v}_{r}"].to_numpy() for r in REFERENCES}
        err = {(p, r): t[f"{v}_{p}"].to_numpy() - ref[r]
               for p in ("zs", "a4c_adapted", "bp_adapted", "a4c_mapped") for r in REFERENCES}
        for r in REFERENCES:
            R = r.upper()
            add(v, f"a4c_minus_bp_adapted_mae_vs_{r}", d_mae, (err["a4c_adapted", r], err["bp_adapted", r]),
                f"MAE(A4C-adapted) - MAE(BP-adapted) against {R}; <0 = A4C-adapted closer to {R}")
            for p in ("a4c_adapted", "bp_adapted"):
                add(v, f"{p}_minus_zs_mae_vs_{r}", d_mae, (err[p, r], err["zs", r]),
                    f"MAE({p}) - MAE(zero-shot) against {R}; <0 = adaptation helps")
        add(v, "a4c_adapted_home_advantage", d_mae, (err["a4c_adapted", "bp"], err["a4c_adapted", "a4c"]),
            "MAE vs BP - MAE vs A4C for the A4C-adapted model; >0 = closer to its own reference")
        add(v, "bp_adapted_home_advantage", d_mae, (err["bp_adapted", "a4c"], err["bp_adapted", "bp"]),
            "MAE vs A4C - MAE vs BP for the BP-adapted model; >0 = closer to its own reference")
        add(v, "zs_bp_minus_a4c_mae", d_mae, (err["zs", "bp"], err["zs", "a4c"]),
            "the same quantity for zero-shot, which saw neither label: the references' own difficulty gap")
        add(v, "crossover",
            lambda aa, ba, ab, bb: (np.mean(np.abs(ba)) - np.mean(np.abs(aa)))
            + (np.mean(np.abs(ab)) - np.mean(np.abs(bb))),
            (err["a4c_adapted", "a4c"], err["bp_adapted", "a4c"], err["a4c_adapted", "bp"], err["bp_adapted", "bp"]),
            "[MAE(BP-ad,A4C)-MAE(A4C-ad,A4C)] + [MAE(A4C-ad,BP)-MAE(BP-ad,BP)]; >0 = each wins on its own "
            "reference, net of which reference is harder")
        add(v, "bias_shift_bp_minus_a4c_adapted",
            lambda a, b: np.mean(a - b), (t[f"{v}_bp_adapted"].to_numpy(), t[f"{v}_a4c_adapted"].to_numpy()),
            "mean(BP-adapted - A4C-adapted): the systematic shift the target change produced")
        add(v, "mean_bp_minus_a4c_reference", mean, (ref["bp"] - ref["a4c"],),
            "mean(BP - A4C): the shift a perfect convention learner would produce")
        add(v, "reference_disagreement_mae", mae, (ref["bp"] - ref["a4c"],),
            "mean |BP - A4C|: the references' own disagreement, the scale for the next two rows")
        add(v, "a4c_mapped_minus_bp_adapted_mae_vs_bp", d_mae, (err["a4c_mapped", "bp"], err["bp_adapted", "bp"]),
            "A4C-adapted + TRAIN-fitted BP~A4C line, against BP-adapted, both scored vs BP; "
            ">0 = BP labels bought more than a linear conversion")
    return pd.DataFrame(rows)


def cancellation(t, predictors, n_perm=200, seed=0):
    """EF error against what it would be if EDV and ESV errors were unrelated."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in predictors:
        for r in REFERENCES:
            e_edv = t[f"edv_{p}"].to_numpy() - t[f"edv_{r}"].to_numpy()
            e_esv = t[f"esv_{p}"].to_numpy() - t[f"esv_{r}"].to_numpy()
            ef_ref = t[f"ef_{r}"].to_numpy()
            decoupled = []
            for _ in range(n_perm):
                edv = t[f"edv_{r}"].to_numpy() + e_edv
                esv = np.clip(t[f"esv_{r}"].to_numpy() + rng.permutation(e_esv), 1.0, edv)
                decoupled.append(np.mean(np.abs(ef_from(edv, esv) - ef_ref)))
            rows.append({"prediction": p, "reference": r,
                         "r_edv_esv_error": pearson(e_edv, e_esv),
                         "edv_mae_ml": float(np.mean(np.abs(e_edv))),
                         "esv_mae_ml": float(np.mean(np.abs(e_esv))),
                         "ef_mae_pp": float(np.mean(np.abs(t[f"ef_{p}"].to_numpy() - ef_ref))),
                         "ef_mae_pp_decoupled": float(np.mean(decoupled))})
    d_edv = t.edv_bp.to_numpy() - t.edv_a4c.to_numpy()
    d_esv = t.esv_bp.to_numpy() - t.esv_a4c.to_numpy()
    rows.append({"prediction": "a4c_reference", "reference": "bp", "r_edv_esv_error": pearson(d_edv, d_esv),
                 "edv_mae_ml": float(np.mean(np.abs(d_edv))), "esv_mae_ml": float(np.mean(np.abs(d_esv))),
                 "ef_mae_pp": float(np.mean(np.abs(t.ef_a4c.to_numpy() - t.ef_bp.to_numpy()))),
                 "ef_mae_pp_decoupled": np.nan})
    return pd.DataFrame(rows)


def directional_row(label, v, dm, dl, ctrl, resamples):
    row = {"target": v, "unit": UNITS[v], "contrast": label, "n": len(dm),
           "sd_d_model": float(np.std(dm, ddof=1)), "sd_d_label": float(np.std(dl, ddof=1)),
           "spearman": float(stats.spearmanr(dl, dm).statistic)}
    row_with(row, "mean_d_model", mean, (dm,), resamples)
    row_with(row, "pearson", pearson, (dl, dm), resamples)
    row_with(row, "slope_model_on_label", lambda x, y: ols(x, y)[0], (dl, dm), resamples)
    row_with(row, "partial_r_given_a4c_adapted", partial_r, (dl, dm, ctrl), resamples)
    thr = SIGN_THRESHOLDS[v]
    row_with(row, "sign_agreement_all", lambda a, b: sign_agreement(a, b, 0.0), (dm, dl), resamples)
    row_with(row, f"sign_agreement_ge{thr:g}", lambda a, b: sign_agreement(a, b, thr), (dm, dl), resamples)
    row["n_ge_threshold"] = int((np.abs(dl) >= thr).sum())
    row["r_squared"] = row["pearson"] ** 2
    return row


def directional(t, available, resamples):
    contrasts = {"primary: bp_adapted - a4c_adapted": ("bp_adapted", "a4c_adapted"),
                 "affine map on a4c_adapted": ("a4c_mapped", "a4c_adapted"),
                 "affine map on true A4C (label ceiling)": ("label_mapped", None)}
    if "bp_adapted_s43" in available:
        contrasts["noise floor: bp_adapted_s43 - bp_adapted"] = ("bp_adapted_s43", "bp_adapted")
    if {"bp_adapted_s43", "a4c_adapted_s43"} <= set(available):
        contrasts["replicate: bp_adapted_s43 - a4c_adapted_s43"] = ("bp_adapted_s43", "a4c_adapted_s43")
        contrasts["seed-averaged"] = ("avg_bp", "avg_a4c")
        for v in TARGETS:
            for side in ("bp", "a4c"):
                t[f"{v}_avg_{side}"] = (t[f"{v}_{side}_adapted"] + t[f"{v}_{side}_adapted_s43"]) / 2
    rows = []
    for v in TARGETS:
        dl = (t[f"{v}_bp"] - t[f"{v}_a4c"]).to_numpy()
        ctrl = t[f"{v}_a4c_adapted"].to_numpy()
        for label, (hi, lo) in contrasts.items():
            base = t[f"{v}_a4c"] if lo is None else t[f"{v}_{lo}"]
            dm = (t[f"{v}_{hi}"] - base).to_numpy()
            rows.append(directional_row(label, v, dm, dl, ctrl, resamples))
    return pd.DataFrame(rows)


def reliability(t, available, resamples):
    """How repeatable D_model is across independent replicate pairs, and what that implies."""
    if not {"bp_adapted_s43", "a4c_adapted_s43"} <= set(available):
        return pd.DataFrame()
    rows = []
    for v in TARGETS:
        d42 = (t[f"{v}_bp_adapted"] - t[f"{v}_a4c_adapted"]).to_numpy()
        d43 = (t[f"{v}_bp_adapted_s43"] - t[f"{v}_a4c_adapted_s43"]).to_numpy()
        dl = (t[f"{v}_bp"] - t[f"{v}_a4c"]).to_numpy()
        noise = (t[f"{v}_bp_adapted_s43"] - t[f"{v}_bp_adapted"]).to_numpy()
        row = {"target": v, "unit": UNITS[v],
               "var_noise_floor_over_var_d_model": float(np.var(noise, ddof=1) / np.var(d42, ddof=1))}
        row_with(row, "replicate_reliability_r", pearson, (d42, d43), resamples)
        # Disattenuated for D_model's unreliability only; D_label's own tracing
        # noise is not estimable without repeat tracings, so this stays a lower bound.
        row_with(row, "r_disattenuated",
                 lambda a, b, c: (pearson(c, a) + pearson(c, b)) / 2 / np.sqrt(max(pearson(a, b), 1e-6)),
                 (d42, d43, dl), resamples)
        rows.append(row)
    return pd.DataFrame(rows)


def pairings(t, available):
    """The between-arm contrasts over every BP-seed x A4C-seed pairing.

    The bootstrap resamples patients, not training runs, so its intervals omit
    run-to-run variance. Between the two BP seeds alone, EDV bias moves by more
    than a millilitre, which is the size of several between-arm effects. A
    contrast is attributable to the target only if it holds in all pairings,
    and its spread across them is the training-variance scale it must exceed.
    """
    bps = [n for n in ("bp_adapted", "bp_adapted_s43") if n in available]
    a4cs = [n for n in ("a4c_adapted", "a4c_adapted_s43") if n in available]
    rows = []
    for v in TARGETS:
        ref = {r: t[f"{v}_{r}"].to_numpy() for r in REFERENCES}
        dl = ref["bp"] - ref["a4c"]
        m = lambda n, r: float(np.mean(np.abs(t[f"{v}_{n}"].to_numpy() - ref[r])))  # noqa: E731
        for b in bps:
            for a in a4cs:
                dm = (t[f"{v}_{b}"] - t[f"{v}_{a}"]).to_numpy()
                rows.append({"target": v, "bp_arm": b, "a4c_arm": a,
                             "a4c_minus_bp_mae_vs_a4c": m(a, "a4c") - m(b, "a4c"),
                             "a4c_minus_bp_mae_vs_bp": m(a, "bp") - m(b, "bp"),
                             "crossover": (m(b, "a4c") - m(a, "a4c")) + (m(a, "bp") - m(b, "bp")),
                             "mean_d_model": float(dm.mean()), "mean_d_label": float(dl.mean()),
                             "pearson": pearson(dl, dm), "slope_model_on_label": ols(dl, dm)[0]})
        if len(bps) == 2:   # the same quantities with no target change, as the scale
            dm = (t[f"{v}_{bps[1]}"] - t[f"{v}_{bps[0]}"]).to_numpy()
            rows.append({"target": v, "bp_arm": bps[1], "a4c_arm": f"(null) {bps[0]}",
                         "a4c_minus_bp_mae_vs_a4c": m(bps[0], "a4c") - m(bps[1], "a4c"),
                         "a4c_minus_bp_mae_vs_bp": m(bps[0], "bp") - m(bps[1], "bp"),
                         "crossover": (m(bps[1], "a4c") - m(bps[0], "a4c")) + (m(bps[0], "bp") - m(bps[1], "bp")),
                         "mean_d_model": float(dm.mean()), "mean_d_label": float(dl.mean()),
                         "pearson": pearson(dl, dm), "slope_model_on_label": ols(dl, dm)[0]})
    return pd.DataFrame(rows)


def intervals(available):
    """Mean 90% interval width and 90% coverage of each adapted arm, against both references.

    The median can be insensitive to which label is used while the interval is
    not: a distributional head can absorb a noisier target as width. Widths are
    read from the q0.05/q0.95 columns of the same out-of-fold predictions.
    """
    labels = pd.read_csv(arc.LABELS, sep=";", dtype={"study_id": str}).set_index("study_id")
    rows = []
    for name in available:
        root = REPO / ARMS[name][0] / ARM
        p = pd.concat([load_predictions(root / f"fold{k}_test/predictions.csv") for k in FOLDS])
        for v, col in (("edv", "LVEDV"), ("esv", "LVESV")):
            lo, hi = p[f"{v}_q0.05_ml"], p[f"{v}_q0.95_ml"]
            row = {"arm": name, "trained_on": ARMS[name][2], "target": v,
                   "mean_width90_ml": float((hi - lo).mean())}
            for ref in ("A4C", "BP"):
                y = labels.loc[p.index, f"{col}_{ref}"]
                row[f"coverage90_vs_{ref.lower()}"] = float(((y >= lo) & (y <= hi)).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def per_fold(t):
    rows = []
    for k in FOLDS:
        s = t[t.outer_fold == k]
        for v in TARGETS:
            dm = (s[f"{v}_bp_adapted"] - s[f"{v}_a4c_adapted"]).to_numpy()
            dl = (s[f"{v}_bp"] - s[f"{v}_a4c"]).to_numpy()
            rows.append({"outer_fold": k, "target": v, "n": len(s), "pearson": pearson(dl, dm),
                         "slope_model_on_label": ols(dl, dm)[0], "mean_d_model": float(dm.mean()),
                         "mean_d_label": float(dl.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tables and driver
# ---------------------------------------------------------------------------

def fmt(row, m, d=2):
    return f"{row[m]:.{d}f} [{row[m + '_lo']:.{d}f}, {row[m + '_hi']:.{d}f}]"


def matrix_markdown(mx):
    lines = []
    for v in TARGETS:
        sub = mx[mx.target == v]
        lines.append(f"\n### {v.upper()} ({UNITS[v]})\n")
        lines.append("| model | MAE vs A4C | MAE vs BP | bias vs A4C | bias vs BP | CCC vs A4C | CCC vs BP |")
        lines.append("|---|---|---|---|---|---|---|")
        for p in sub.prediction.unique():
            a = sub[(sub.prediction == p) & (sub.reference == "a4c")].iloc[0]
            b = sub[(sub.prediction == p) & (sub.reference == "bp")].iloc[0]
            lines.append(f"| {p} | {fmt(a, 'mae')} | {fmt(b, 'mae')} | {fmt(a, 'bias')} | "
                         f"{fmt(b, 'bias')} | {fmt(a, 'ccc', 3)} | {fmt(b, 'ccc', 3)} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/paper/convention_adaptation")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    present = lambda n: (REPO / ARMS[n][0] / ARM / "fold4_test/predictions.csv").exists()  # noqa: E731
    available = [n for n in ARMS if present(n)]
    missing = [n for n in REQUIRED if n not in available]
    if missing:
        raise SystemExit(f"missing required arms {missing}; run scripts/run_convention_pair.sh 1")
    print(f"arms: {available}")

    t, qc = build(available)
    resamples = cluster_resamples(t.patient_id.to_numpy(), args.n_boot, args.seed)
    predictors = list(PRIMARY) + ["a4c_mapped"] + [n for n in available if n.endswith("_s43")]

    mx = matrix(t, predictors, resamples)
    pr = paired(t, resamples)
    cn = cancellation(t, [p for p in predictors if p != "a4c_mapped"])
    dr = directional(t, available, resamples)
    rl = reliability(t, available, resamples)
    pf = per_fold(t)
    pg = pairings(t, available)
    iv = intervals(available)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("matrix", mx), ("paired", pr), ("cancellation", cn), ("directional", dr),
                        ("reliability", rl), ("directional_per_fold", pf), ("pairings", pg), ("intervals", iv)):
        frame.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "matrix.md").write_text(matrix_markdown(mx))
    keep = ["patient_id", "outer_fold"] + [c for c in t.columns if c.split("_")[0] in TARGETS]
    t[keep].to_csv(args.out / "study_level.csv")
    inputs = [arc.LABELS, arc.BP_MANIFEST, arc.A4C_MANIFEST]
    for n in available:
        inputs += [REPO / ARMS[n][0] / ARM / f"fold{k}_test/predictions.csv" for k in FOLDS]
    qc.update({"arms": available, "n_boot": args.n_boot, "seed": args.seed,
               "inputs_sha256": {(str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)): sha256_file(p)
                                 for p in inputs}})
    (args.out / "qc.json").write_text(json.dumps(qc, indent=2, default=str))

    pd.set_option("display.width", 200)
    print(matrix_markdown(mx))
    print(pr[["target", "quantity", "estimate", "lo", "hi"]].round(3).to_string(index=False))
    print(cn.round(3).to_string(index=False))
    cols = ["target", "contrast", "mean_d_model", "pearson", "pearson_lo", "pearson_hi",
            "slope_model_on_label", "partial_r_given_a4c_adapted", "sign_agreement_all", "sd_d_model"]
    print(dr[cols].round(3).to_string(index=False))
    if len(rl):
        print(rl.round(3).to_string(index=False))
    print(pf.round(3).to_string(index=False))
    print(pg.round(3).to_string(index=False))
    print(iv.round(3).to_string(index=False))
    print("\nselected epochs:", qc["selected_epochs"])
    print("config control:", qc["config_control"])


if __name__ == "__main__":
    main()
