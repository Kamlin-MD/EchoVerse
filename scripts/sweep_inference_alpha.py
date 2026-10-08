"""Inference-time alpha sweep, recomputed exactly from cached per-window curves.

The MIL head reads a volume curve ``v`` (16 tokens, 5 quantiles) and pools it
with ``w_ED = softmax(alpha v)`` and ``w_ES = softmax(-alpha v)``, in the
normalised units the head was trained in. ``v`` does not depend on alpha:
alpha enters only the pooling and, through the selector weights, the entropy
score that ranks windows. The window-policy caches
(``scripts/eval_window_policies.py``) store ``v`` for every candidate window of
every study, so the deployed pipeline at any alpha is a deterministic function
of the cache. No model is run.

For each alpha the script recomputes, per window, the weights, the pooled
EDV/ESV quantiles and the entropy score, then pools with the reported
``entropy_top3`` rule via ``window_policy.select_windows`` (top three scores,
stable ties, volume quantiles averaged). Two modes:

- ``fixed``: windows chosen at the trained alpha (12), read-out at alpha.
  Isolates the soft-extremum effect on the volumes.
- ``reselect``: windows chosen and read out at alpha, as deployment at that
  alpha would do. alpha = inf (hard max/min) is fixed-only: one-hot weights
  give every window the same entropy score, so re-selection is undefined.

Validation before any sweep: at alpha = 12 the recomputed per-window weights,
volumes and scores, and the pooled entropy_top3 prediction, must reproduce the
cache and its ``policy_predictions.csv`` (the cache was written under fp16
autocast, so agreement is to fp16 rounding, not bit-exact).

Argmax localisation is alpha-invariant on a fixed window (softmax is
monotone); it can move only through window re-selection, which is reported as
the fraction of studies whose selected windows change.

The head was trained at alpha = 12, and other values depart from the
calibration obtained in training, so a bias shift away from 12 is expected. The
sweep measures sensitivity to alpha; it does not select a better alpha.

    python scripts/sweep_inference_alpha.py --out outputs/paper/alpha_sweep
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from echoverse_mae.data.manifest import sha256_file  # noqa: E402
from echoverse_mae.inference.window_policy import ef_and_sigma, quantile_index, select_windows  # noqa: E402
from echoverse_mae.inference.windows import compute_entropy_score  # noqa: E402

WP = REPO / "outputs/paper/window_policies"
WPX = REPO / "outputs/paper/window_policies_external"
COHORTS = {
    "echonet_val": [WP / "echonet_val"],
    "echonet_test": [WP / "echonet_test"],
    "mimic_bp_zs": [WPX / "zs/mimic_bp"],
    "mimic_a4c_zs": [WPX / "zs/mimic_a4c"],
    "mimic_bp_adapted": [WPX / f"bp_llrd/fold{k}" for k in range(5)],  # nested Phase 3, OOF
}
ALPHAS = (4.0, 8.0, 12.0, 16.0, 24.0, 32.0, np.inf)
TRAINED_ALPHA = 12.0


def pool(v_norm, alpha):
    """Weights, pooled values and entropy scores for (W, Q, T) normalised curves."""
    if np.isinf(alpha):
        w_ed = (v_norm == v_norm.max(-1, keepdims=True)).astype(float)
        w_es = (v_norm == v_norm.min(-1, keepdims=True)).astype(float)
        w_ed /= w_ed.sum(-1, keepdims=True)
        w_es /= w_es.sum(-1, keepdims=True)
    else:
        z = alpha * v_norm
        w_ed = np.exp(z - z.max(-1, keepdims=True)); w_ed /= w_ed.sum(-1, keepdims=True)
        w_es = np.exp(-z + z.min(-1, keepdims=True)); w_es /= w_es.sum(-1, keepdims=True)
    return w_ed, w_es, (w_ed * v_norm).sum(-1), (w_es * v_norm).sum(-1)


def load_cohort(dirs, trained_alpha=TRAINED_ALPHA):
    """Per study: normalised curves for every window, labels, patient key, norms."""
    studies, validation = [], []
    for d in dirs:
        prov = json.loads((d / "run_provenance.json").read_text())
        if prov["effective_config"]["alpha"] != trained_alpha:
            raise ValueError(f"{d} was cached at alpha {prov['effective_config']['alpha']}, not {trained_alpha}")
        vol_norm = torch.load(REPO / prov["effective_config"]["norms"], map_location="cpu")["vol_norm"]
        mean, std = float(vol_norm["mean"]), float(vol_norm["std"])
        manifest = pd.read_csv(d / "cache_manifest.csv", dtype={"stem": str, "group_id": str})
        cached = (pd.read_csv(d / "policy_predictions.csv", dtype={"stem": str})
                  .query("policy == 'entropy_top3'").set_index("stem"))
        for rec in manifest.itertuples(index=False):
            path = d / "windows" / f"{rec.stem}.npz"
            if sha256_file(path) != rec.cache_sha256:
                raise ValueError(f"cache hash mismatch: {path}")
            with np.load(path) as a:
                arrays = {k: a[k] for k in a.files}
            taus = arrays["taus"]
            med = quantile_index(taus, 0.5)
            v_norm = (arrays["v_q_ml"].astype(np.float64) - mean) / std
            # Validation at the trained alpha against what the model wrote.
            w_ed, w_es, edv_n, esv_n = pool(v_norm, trained_alpha)
            scores = np.array([compute_entropy_score(e, s, med_idx=med) for e, s in zip(w_ed, w_es)])
            validation.append({
                "stem": rec.stem,
                "max_abs_w_ed": float(np.abs(w_ed - arrays["w_ed"]).max()),
                "max_abs_w_es": float(np.abs(w_es - arrays["w_es"]).max()),
                "max_abs_edv_ml": float(np.abs(edv_n * std + mean - arrays["edv_q_ml"]).max()),
                "max_abs_esv_ml": float(np.abs(esv_n * std + mean - arrays["esv_q_ml"]).max()),
                "max_abs_score": float(np.abs(scores - arrays["entropy_score"]).max()),
                "same_top3_as_cache": bool(np.array_equal(
                    select_windows("entropy_top3", arrays["starts"], scores, scores, None, None),
                    select_windows("entropy_top3", arrays["starts"], arrays["entropy_score"],
                                   arrays["entropy_score"], None, None))),
                "cached_top3_edv_ml": float(cached.loc[rec.stem, "edv_pred_ml"]),
                "cached_top3_esv_ml": float(cached.loc[rec.stem, "esv_pred_ml"]),
            })
            studies.append(dict(stem=rec.stem, group=rec.group_id, edv_true=rec.edv_true_ml,
                                esv_true=rec.esv_true_ml, v_norm=v_norm, starts=arrays["starts"],
                                taus=taus, med=med, mean=mean, std=std))
    return studies, pd.DataFrame(validation)


def predict(study, alpha, select_alpha):
    """entropy_top3 prediction reading out at ``alpha``, windows ranked at ``select_alpha``."""
    med, mean, std = study["med"], study["mean"], study["std"]
    w_ed, w_es, _, _ = pool(study["v_norm"], select_alpha)
    scores = np.array([compute_entropy_score(e, s, med_idx=med) for e, s in zip(w_ed, w_es)])
    selected = select_windows("entropy_top3", study["starts"], scores, scores, None, None)
    rw_ed, rw_es, edv_n, esv_n = pool(study["v_norm"], alpha)
    edv_q = (edv_n * std + mean)[selected].mean(0)
    esv_q = (esv_n * std + mean)[selected].mean(0)
    ef, _ = ef_and_sigma(edv_q, esv_q, study["taus"])
    hard_edv = (study["v_norm"].max(-1) * std + mean)[selected].mean(0)[med]
    hard_esv = (study["v_norm"].min(-1) * std + mean)[selected].mean(0)[med]
    ent = lambda w: float(np.mean(-(w * np.log(w + 1e-12)).sum(-1) / np.log(w.shape[-1])))  # noqa: E731
    return {
        "edv_pred": float(edv_q[med]), "esv_pred": float(esv_q[med]), "ef_pred": float(ef),
        "selected": ",".join(map(str, selected)), "top1": int(selected[0]),
        "selector_entropy_ed": ent(rw_ed[selected, med]), "selector_entropy_es": ent(rw_es[selected, med]),
        "shortfall_edv_vs_hard": float(hard_edv - edv_q[med]),
        "excess_esv_vs_hard": float(esv_q[med] - hard_esv),
    }


def sweep(studies):
    rows = []
    for s in studies:
        base = {"stem": s["stem"], "group": s["group"], "edv_true": s["edv_true"], "esv_true": s["esv_true"],
                "ef_true": 100 * (1 - s["esv_true"] / s["edv_true"])}
        for alpha in ALPHAS:
            rows.append({**base, "alpha": alpha, "mode": "fixed", **predict(s, alpha, TRAINED_ALPHA)})
            if np.isfinite(alpha):
                rows.append({**base, "alpha": alpha, "mode": "reselect", **predict(s, alpha, alpha)})
    t = pd.DataFrame(rows)
    for v in ("edv", "esv", "ef"):
        t[f"{v}_err"] = t[f"{v}_pred"] - t[f"{v}_true"]
    t["sv_err"] = (t.edv_pred - t.esv_pred) - (t.edv_true - t.esv_true)
    return t


def resamples(groups, n_boot, seed):
    """Patient-clustered resampling: whole patients are drawn with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    return [np.concatenate([index_of[g] for g in rng.choice(unique, size=unique.size, replace=True)])
            for _ in range(n_boot)]


def summarise(t, n_boot, seed):
    ref = t[(t.alpha == TRAINED_ALPHA) & (t["mode"] == "fixed")].set_index("stem")
    stems = ref.index.to_numpy()
    draws = resamples(ref.group.to_numpy(), n_boot, seed)
    rows = []
    for (alpha, mode), g in t.groupby(["alpha", "mode"], sort=True):
        g = g.set_index("stem").loc[stems]
        row = {"alpha": alpha, "mode": mode, "n": len(g)}
        for v in ("edv", "esv", "ef", "sv"):
            e, e0 = g[f"{v}_err"].to_numpy(), ref[f"{v}_err"].to_numpy()
            if v != "sv":
                row[f"{v}_mae"] = float(np.abs(e).mean())
                d = np.abs(e) - np.abs(e0)
                boot = np.array([d[i].mean() for i in draws])
                row[f"{v}_mae_change"] = float(d.mean())
                row[f"{v}_mae_change_lo"], row[f"{v}_mae_change_hi"] = np.percentile(boot, [2.5, 97.5])
            row[f"{v}_bias"] = float(e.mean())
            d = e - e0
            boot = np.array([d[i].mean() for i in draws])
            row[f"{v}_bias_change"] = float(d.mean())
            row[f"{v}_bias_change_lo"], row[f"{v}_bias_change_hi"] = np.percentile(boot, [2.5, 97.5])
        row["selector_entropy_ed"] = float(g.selector_entropy_ed.mean())
        row["selector_entropy_es"] = float(g.selector_entropy_es.mean())
        row["shortfall_edv_vs_hard_ml"] = float(g.shortfall_edv_vs_hard.mean())
        row["excess_esv_vs_hard_ml"] = float(g.excess_esv_vs_hard.mean())
        row["frac_top1_window_changed"] = float((g.top1 != ref.top1).mean())
        row["frac_top3_set_changed"] = float((g.selected.map(lambda s: frozenset(s.split(",")))
                                              != ref.selected.map(lambda s: frozenset(s.split(",")))).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/paper/alpha_sweep")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, checks = [], {}
    for cohort, dirs in COHORTS.items():
        studies, validation = load_cohort(dirs)
        t = sweep(studies)
        at12 = t[(t.alpha == TRAINED_ALPHA) & (t["mode"] == "fixed")].set_index("stem")
        validation = validation.set_index("stem")
        validation["top3_edv_diff_ml"] = (at12.edv_pred - validation.cached_top3_edv_ml).abs()
        validation["top3_esv_diff_ml"] = (at12.esv_pred - validation.cached_top3_esv_ml).abs()
        checks[cohort] = {"n_studies": len(studies), "n_windows": int(sum(len(s["starts"]) for s in studies)),
                          **{c: float(validation[c].max()) for c in validation.columns
                             if c.startswith(("max_abs", "top3_"))},
                          "frac_same_top3_as_cache": float(validation.same_top3_as_cache.mean())}
        t.insert(0, "cohort", cohort)
        t.to_csv(args.out / f"study_level_{cohort}.csv", index=False)
        s = summarise(t, args.n_boot, args.seed)
        s.insert(0, "cohort", cohort)
        summaries.append(s)
        print(f"{cohort}: {checks[cohort]}", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "validation.json").write_text(json.dumps({
        "trained_alpha": TRAINED_ALPHA, "alphas": [str(a) for a in ALPHAS], "n_boot": args.n_boot,
        "seed": args.seed, "checks_at_trained_alpha": checks}, indent=2))
    cols = ["cohort", "alpha", "mode", "edv_mae", "esv_mae", "ef_mae", "edv_bias", "esv_bias", "ef_bias",
            "sv_bias", "ef_mae_change", "ef_mae_change_lo", "ef_mae_change_hi", "selector_entropy_ed",
            "shortfall_edv_vs_hard_ml", "excess_esv_vs_hard_ml", "frac_top3_set_changed"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
