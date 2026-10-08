#!/usr/bin/env python3
"""Rank association between a frozen-encoder probe score and Phase-1 CRPS.

Tests whether encoders that score higher on a temporal probe also reach a lower
Phase-1 validation CRPS when a prediction head is trained on top of them. The
probe score is read from the ``summary.csv`` written by
``probes/echoverse_probe_suite/run_probes.py`` (across-seed mean, ``seed_mean``),
and the Phase-1 outcome is the normalised validation CRPS of the selected epoch
of each encoder's Phase-1 fine-tuning run.

The manuscript's association uses the shared-scalar probe's ED top-three
accuracy (suite ``B2``, metric ``ed_top3_acc``, no head), which is the default
here. It is computed over every arm that has both a probe score and a Phase-1
run, and again within each arm group that has at least ``--min_group_n`` arms
(the echo-pretrained arms in the manuscript).

Statistic and p-value
---------------------
Spearman's rho is the Pearson correlation of average ranks, so ties are
handled. With seven or fewer arms the asymptotic p-value is unreliable, so the
p-value is an exact two-sided permutation p: the fraction of all n!
reorderings of the outcome ranks whose |rho| is at least the observed |rho|.
The identity ordering is one of them, so the smallest attainable p is 2/n! for
a perfectly monotone association (1/12 for n = 4).

Arms file
---------
A CSV with one row per encoder and the columns

``arm``
    Name used in the output.
``encoder_id``
    The ``encoder_id`` of this encoder in the probe ``summary.csv``.
``group``
    Arm group, e.g. ``echo``, ``transfer``, ``control``; the within-group
    association is reported for each group.

and one of the following outcome columns per row (the first non-empty one is
used):

``phase1_run``
    A Phase-1 fine-tuning output: the phase directory containing
    ``checkpoints/<run>/run_provenance.json``, the run directory itself, or the
    ``run_provenance.json`` file. ``best_val_crps_norm`` is read from it.
``ablation_arm``
    An ``arm`` in the ``finetune_val.csv`` written by
    ``scripts/summarise_pretraining_ablation.py`` (passed as
    ``--ablation_val``); its ``phase1`` ``val/crps_norm`` is used.
``phase1_val_crps_norm``
    The value itself.

Arms without a probe score for the chosen metric are dropped and listed in the
output.

Usage
-----
    python scripts/analyse_probe_downstream_association.py \\
        --probe_summary outputs/probe_results/sweep_a_selection/summary.csv \\
        --arms          arms.csv \\
        --ablation_val  outputs/paper/pretraining_ablation/finetune_val.csv \\
        --out           outputs/paper/probe_downstream_association
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

OUTCOME_COLUMNS = ("phase1_run", "ablation_arm", "phase1_val_crps_norm")

# 10! = 3.6 million orderings is the largest full enumeration kept here.
MAX_EXACT_N = 10


# ── statistic ────────────────────────────────────────────────────────────────

def _ranks(values: Sequence[float]) -> np.ndarray:
    return pd.Series(np.asarray(values, dtype=float)).rank(method="average").to_numpy()


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def exact_spearman(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Spearman's rho and its exact two-sided permutation p-value.

    The null distribution is every reordering of the ranks of *y* against the
    fixed ranks of *x*. A tolerance of 1e-12 keeps orderings whose |rho| equals
    the observed value up to rounding inside the tail.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    n = len(x)
    if n < 3:
        raise ValueError(f"need at least 3 pairs, got {n}")
    if n > MAX_EXACT_N:
        raise ValueError(f"exact enumeration is limited to n <= {MAX_EXACT_N}, got {n}")
    rx, ry = _ranks(x), _ranks(y)
    rho = _pearson(rx, ry)
    perms = np.array(list(permutations(range(n))))
    ry_perm = ry[perms]
    rxc = rx - rx.mean()
    ryc = ry_perm - ry_perm.mean(axis=1, keepdims=True)
    null = (ryc @ rxc) / np.sqrt((ryc ** 2).sum(axis=1) * (rxc ** 2).sum())
    p = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    return {"rho": rho, "exact_p": p, "n": n, "n_permutations": int(len(perms))}


# ── inputs ───────────────────────────────────────────────────────────────────

def read_probe_scores(path: Path, suite: str, metric: str, head: Optional[str],
                      stat: str = "seed_mean") -> pd.Series:
    """Probe score per encoder_id from a run_probes summary.csv."""
    df = pd.read_csv(path)
    rows = df[(df["suite"] == suite) & (df["metric"] == metric)]
    rows = rows[rows["head"] == head] if head else rows[rows["head"].isna()]
    if rows.empty:
        raise SystemExit(f"no rows for suite={suite} metric={metric} head={head!r} in {path}")
    if rows["encoder_id"].duplicated().any():
        raise SystemExit(f"duplicate encoder_id rows for {suite}/{metric} in {path}")
    return rows.set_index("encoder_id")[stat].astype(float)


def resolve_provenance(path: Path) -> Path:
    """The run_provenance.json for a Phase-1 phase directory, run directory or file."""
    if path.is_file():
        return path
    if (path / "run_provenance.json").is_file():
        return path / "run_provenance.json"
    found = sorted((path / "checkpoints").glob("*/run_provenance.json"))
    if len(found) != 1:
        raise SystemExit(f"expected exactly one checkpoints/*/run_provenance.json under "
                         f"{path}, found {len(found)}")
    return found[0]


def read_run_crps(path: Path) -> float:
    prov = json.loads(resolve_provenance(path).read_text())
    value = prov.get("best_val_crps_norm")
    if value is None:
        value = (prov.get("best_epoch_metrics") or {}).get("val/crps_norm")
    if value is None:
        raise SystemExit(f"no best_val_crps_norm in the provenance under {path}")
    return float(value)


def read_ablation_crps(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    return df[df["phase"] == "phase1"].set_index("arm")["val/crps_norm"].astype(float)


def _filled(value) -> bool:
    return not (value is None or (isinstance(value, float) and math.isnan(value))
                or str(value).strip() == "")


def read_outcomes(arms: pd.DataFrame, base: Path,
                  ablation_val: Optional[Path]) -> List[Dict]:
    """Phase-1 validation CRPS for each arm, with the source it came from."""
    ablation = read_ablation_crps(ablation_val) if ablation_val else None
    out = []
    for row in arms.to_dict("records"):
        col = next((c for c in OUTCOME_COLUMNS if c in row and _filled(row[c])), None)
        if col is None:
            raise SystemExit(f"arm {row['arm']}: none of {OUTCOME_COLUMNS} is given")
        if col == "phase1_run":
            run = Path(str(row[col])).expanduser()
            run = run if run.is_absolute() else base / run
            value, source = read_run_crps(run), str(resolve_provenance(run))
        elif col == "ablation_arm":
            if ablation is None:
                raise SystemExit(f"arm {row['arm']} uses ablation_arm; pass --ablation_val")
            key = str(row[col])
            if key not in ablation.index:
                raise SystemExit(f"arm {row['arm']}: {key} has no phase1 row in {ablation_val}")
            value, source = float(ablation[key]), f"{ablation_val}:{key}"
        else:
            value, source = float(row[col]), "arms file"
        out.append({"arm": row["arm"], "encoder_id": row["encoder_id"],
                    "group": row["group"], "phase1_val_crps_norm": value,
                    "crps_source": source})
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe_summary", type=Path, required=True,
                    help="summary.csv written by probes/echoverse_probe_suite/run_probes.py")
    ap.add_argument("--arms", type=Path, required=True,
                    help="CSV of arm, encoder_id, group and one outcome column (see docstring)")
    ap.add_argument("--ablation_val", type=Path, default=None,
                    help="finetune_val.csv from scripts/summarise_pretraining_ablation.py")
    ap.add_argument("--suite", default="B2", help="probe suite (default: B2, shared scalar)")
    ap.add_argument("--metric", default="ed_top3_acc", help="probe metric (default: ed_top3_acc)")
    ap.add_argument("--head", default=None,
                    help="probe head; omit for suites without one (B2)")
    ap.add_argument("--min_group_n", type=int, default=3,
                    help="smallest group for which a within-group association is reported")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    arms = pd.read_csv(args.arms, dtype={"encoder_id": str})
    missing = {"arm", "encoder_id", "group"} - set(arms.columns)
    if missing:
        raise SystemExit(f"{args.arms} is missing columns {sorted(missing)}")

    probe = read_probe_scores(args.probe_summary, args.suite, args.metric, args.head)
    # Relative run paths in the arms file are taken relative to the file itself.
    rows = read_outcomes(arms, args.arms.resolve().parent, args.ablation_val)
    for r in rows:
        r["probe_score"] = float(probe.get(r["encoder_id"], np.nan))
    table = pd.DataFrame(rows)
    dropped = table.loc[table["probe_score"].isna(), "arm"].tolist()
    used = table[table["probe_score"].notna()].reset_index(drop=True)

    def associate(sub: pd.DataFrame) -> Dict:
        res = exact_spearman(sub["probe_score"].to_numpy(),
                             sub["phase1_val_crps_norm"].to_numpy())
        return {**res, "arms": sub["arm"].tolist()}

    results = {"all": associate(used)}
    for group, sub in used.groupby("group", sort=False):
        if len(sub) >= args.min_group_n and len(sub) < len(used):
            results[f"group:{group}"] = associate(sub)

    args.out.mkdir(parents=True, exist_ok=True)
    used.to_csv(args.out / "association_values.csv", index=False)
    pd.DataFrame([{"subset": k, "rho": v["rho"], "exact_p": v["exact_p"], "n": v["n"],
                   "arms": ";".join(v["arms"])} for k, v in results.items()]
                 ).to_csv(args.out / "association.csv", index=False)
    (args.out / "association.json").write_text(json.dumps({
        "probe": {"summary": str(args.probe_summary), "suite": args.suite,
                  "metric": args.metric, "head": args.head, "statistic": "seed_mean"},
        "outcome": "Phase-1 validation crps_norm at the selected epoch",
        "p_value": "exact two-sided permutation over all n! orderings",
        "dropped_without_probe_score": dropped,
        "results": results,
        "values": used.to_dict("records"),
    }, indent=2))

    if dropped:
        print(f"no probe score, dropped: {', '.join(dropped)}")
    for key, v in results.items():
        print(f"{key:<16} n={v['n']}  rho={v['rho']:+.3f}  exact p={v['exact_p']:.4f}  "
              f"({', '.join(v['arms'])})")
    print(f"wrote association.json, association.csv, association_values.csv to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
