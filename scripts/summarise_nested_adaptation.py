#!/usr/bin/env python3
"""Pool the nested Phase-3 folds into one held-out estimate per arm.

The nested runner scores one TEST partition per outer fold. Pooling the five
prediction files gives one held-out estimate over the whole external cohort,
with patient-clustered intervals because a MIMIC patient contributes several
studies.

``--compare`` optionally points at a second adaptation run whose ``fold*_oof``
directories scored the same records under a non-nested protocol (epoch chosen
on the scored fold). Because the record sets are identical the difference is
paired, and it estimates the optimism of selecting the checkpoint on the scored
fold.

Statistics come from ``echoverse_mae.metrics.stats``, shared with the other
summary scripts, so pooled numbers are computed one way throughout.

    python scripts/summarise_nested_adaptation.py --root outputs/mimic_adapt_nested \
        --out_json outputs/mimic_adapt_nested/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from echoverse_mae.metrics import stats as T  # noqa: E402

EF_THRESHOLD = T.HF_EF_THRESHOLD


def load_arm(arm_dir: Path, eval_suffix: str) -> Optional[pd.DataFrame]:
    """Concatenate an arm's per-fold predictions, or None if none are present.

    Fails loudly on a partial arm: four folds pooled and called five is the
    kind of thing that survives review and should not.
    """
    paths = sorted(arm_dir.glob(f"fold*_{eval_suffix}/predictions.csv"))
    if not paths:
        return None
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"stem": str}).set_index("stem")
        frame["fold"] = int(path.parent.name.split("_")[0].removeprefix("fold"))
        prov = json.loads((path.parent / "run_provenance.json").read_text())
        frame["eval_split"] = prov["dataset"]["split"]
        frames.append(frame)
    if len(paths) != 5:
        raise SystemExit(
            f"{arm_dir.name}: found {len(paths)} fold evaluations, expected 5. "
            "A pooled estimate over part of the cohort is not the reported quantity."
        )
    pooled = pd.concat(frames)
    if pooled.index.duplicated().any():
        raise SystemExit(f"{arm_dir.name}: a study is scored in more than one fold.")
    pooled["ef_pred"] = T.ef_from_volumes(pooled["edv_q0.50_ml"], pooled["esv_q0.50_ml"])
    pooled["ef_true"] = T.ef_from_volumes(pooled["edv_true_ml"], pooled["esv_true_ml"])
    return pooled


def attach_patients(pooled: pd.DataFrame, manifest: Path) -> pd.DataFrame:
    frame = pd.read_csv(manifest, dtype={"stem": str, "group_id": str}).set_index("stem")
    missing = set(pooled.index) - set(frame.index)
    if missing:
        raise SystemExit(f"{len(missing)} scored studies are absent from {manifest.name}.")
    pooled = pooled.copy()
    pooled["group_id"] = frame.group_id.reindex(pooled.index)
    return pooled


def summarise(pooled: pd.DataFrame, n_boot: int, seed: int) -> Dict[str, object]:
    groups = pooled.group_id.to_numpy()
    ef_true = pooled.ef_true.to_numpy(float)
    ef_pred = pooled.ef_pred.to_numpy(float)

    def mae(a, b):
        return float(np.mean(np.abs(a - b)))

    def bias(a, b):
        return float(np.mean(b - a))

    def auc(a, b):
        return T.roc_auc_hf(a, b, threshold=EF_THRESHOLD)

    out: Dict[str, object] = {
        "n_studies": int(len(pooled)),
        "n_patients": int(pd.Series(groups).nunique()),
    }
    for name, fn in (("ef_mae", mae), ("ef_bias", bias), ("ef_auc", auc)):
        point, lo, hi = T.bootstrap_ci(fn, ef_true, ef_pred, n_boot=n_boot,
                                       seed=seed, groups=groups)
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = point, lo, hi
    for volume in ("edv", "esv"):
        truth = pooled[f"{volume}_true_ml"].to_numpy(float)
        pred = pooled[f"{volume}_q0.50_ml"].to_numpy(float)
        point, lo, hi = T.bootstrap_ci(mae, truth, pred, n_boot=n_boot,
                                       seed=seed, groups=groups)
        out[f"{volume}_mae_ml"] = point
        out[f"{volume}_mae_lo"] = lo
        out[f"{volume}_mae_hi"] = hi
        out[f"{volume}_bias_ml"] = bias(truth, pred)
    return out


def paired_difference(new: pd.DataFrame, old: pd.DataFrame,
                      n_boot: int, seed: int) -> Dict[str, object]:
    """New minus old on the records both scored, resampling whole patients."""
    shared = new.index.intersection(old.index)
    if len(shared) != len(new) or len(shared) != len(old):
        raise SystemExit(
            f"The two roots scored different record sets ({len(new)} vs {len(old)}, "
            f"{len(shared)} shared). A paired difference needs the same studies."
        )
    a, b = new.loc[shared], old.loc[shared]
    groups = a.group_id.to_numpy()
    truth = a.ef_true.to_numpy(float)
    np.testing.assert_allclose(truth, b.ef_true.to_numpy(float), rtol=1e-6, atol=1e-6)
    pred_new, pred_old = a.ef_pred.to_numpy(float), b.ef_pred.to_numpy(float)

    def d_mae(t, pn, po):
        return float(np.mean(np.abs(t - pn)) - np.mean(np.abs(t - po)))

    def d_auc(t, pn, po):
        return T.roc_auc_hf(t, pn, EF_THRESHOLD) - T.roc_auc_hf(t, po, EF_THRESHOLD)

    result: Dict[str, object] = {"n_studies": int(len(shared))}
    for name, fn in (("d_ef_mae", d_mae), ("d_ef_auc", d_auc)):
        point, lo, hi = T.bootstrap_ci(fn, truth, pred_new, pred_old,
                                       n_boot=n_boot, seed=seed, groups=groups)
        result[name], result[f"{name}_lo"], result[f"{name}_hi"] = point, lo, hi
    return result


def selected_epochs(arm_dir: Path) -> List[Optional[int]]:
    epochs: List[Optional[int]] = []
    for fold in range(5):
        found = sorted(arm_dir.glob(f"fold{fold}/checkpoints/*/run_provenance.json"))
        epochs.append(json.loads(found[-1].read_text()).get("best_epoch") if found else None)
    return epochs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True,
                    help="Nested run root, holding <arm>/fold<k>_test/.")
    ap.add_argument("--compare", type=Path, default=None,
                    help="Superseded fold-selected root, holding <arm>/fold<k>_oof/.")
    ap.add_argument("--manifest", type=Path,
                    default=REPO / "manifests/mimic_bp_folds.csv",
                    help="Source of the patient grouping used to cluster the bootstrap.")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", type=Path, default=None)
    args = ap.parse_args()

    arms = sorted(d.name for d in args.root.iterdir() if d.is_dir())
    if not arms:
        raise SystemExit(f"no arm directories under {args.root}")

    rows, record = [], {"root": str(args.root), "arms": {}}
    for arm in arms:
        pooled = load_arm(args.root / arm, "test")
        if pooled is None:
            print(f"[skip] {arm}: no fold*_test/predictions.csv yet")
            continue
        splits = set(pooled.eval_split.unique())
        if splits != {"TEST"}:
            raise SystemExit(f"{arm}: pooled predictions carry splits {splits}, expected TEST.")
        pooled = attach_patients(pooled, args.manifest)
        stats = summarise(pooled, args.n_boot, args.seed)
        stats["arm"] = arm
        stats["selected_epochs"] = selected_epochs(args.root / arm)
        record["arms"][arm] = stats

        if args.compare is not None:
            old = load_arm(args.compare / arm, "oof")
            if old is not None:
                old = attach_patients(old, args.manifest)
                old_stats = summarise(old, args.n_boot, args.seed)
                stats["fold_selected"] = old_stats
                stats["fold_selected"]["selected_epochs"] = selected_epochs(args.compare / arm)
                stats["paired_vs_fold_selected"] = paired_difference(
                    pooled, old, args.n_boot, args.seed)
        rows.append(stats)

    if not rows:
        raise SystemExit("nothing to summarise yet")

    print("\n=== nested Phase 3: pooled held-out TEST, patient-clustered 95% intervals ===")
    for stats in rows:
        print(f"\n{stats['arm']}  ({stats['n_studies']} studies / {stats['n_patients']} patients)")
        print(f"  EF MAE   {stats['ef_mae']:6.2f} pp [{stats['ef_mae_lo']:.2f}, {stats['ef_mae_hi']:.2f}]")
        print(f"  EF bias  {stats['ef_bias']:+6.2f} pp")
        print(f"  EF AUC   {stats['ef_auc']:6.3f}    [{stats['ef_auc_lo']:.3f}, {stats['ef_auc_hi']:.3f}]")
        print(f"  EDV MAE  {stats['edv_mae_ml']:6.2f} mL  bias {stats['edv_bias_ml']:+.2f}")
        print(f"  ESV MAE  {stats['esv_mae_ml']:6.2f} mL  bias {stats['esv_bias_ml']:+.2f}")
        print(f"  epochs selected on the inner VAL: {stats['selected_epochs']}")

        old = stats.get("fold_selected")
        if old:
            d = stats["paired_vs_fold_selected"]
            print(f"  -- superseded fold-selected protocol, same {d['n_studies']} records --")
            print(f"  EF MAE   {old['ef_mae']:6.2f} pp [{old['ef_mae_lo']:.2f}, {old['ef_mae_hi']:.2f}]"
                  f"   epochs {old['selected_epochs']}")
            print(f"  EF AUC   {old['ef_auc']:6.3f}")
            print(f"  paired change, nested minus fold-selected:")
            print(f"    EF MAE {d['d_ef_mae']:+.3f} pp [{d['d_ef_mae_lo']:+.3f}, {d['d_ef_mae_hi']:+.3f}]")
            print(f"    EF AUC {d['d_ef_auc']:+.4f}   [{d['d_ef_auc_lo']:+.4f}, {d['d_ef_auc_hi']:+.4f}]")
            print("    A positive MAE change is the optimism the old protocol carried.")

    frame = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                          for r in rows])
    print("\n=== compact ===")
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(record, indent=2, default=str))
        print(f"\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
