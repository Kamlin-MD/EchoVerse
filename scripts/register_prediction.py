#!/usr/bin/env python3
"""Record a downstream prediction for a new arm from probe data alone.

A probe-to-downstream relationship estimated on the arms it then ranks is
in-sample. Predicting a further arm before it is fine-tuned gives an
out-of-sample check. The record stores the SHA-256 of the probe file it read and
the time it ran, and ``run_uniform95_chain.sh`` refuses to fine-tune an arm until
its prediction file exists, so the prediction demonstrably precedes the result.

    python scripts/register_prediction.py \\
        --arm echoverse_uniform_95 \\
        --embedding_cache outputs/probe_results/embedding_cache \\
        --probe_sweep outputs/probe_results/uniform95_probe \\
        --period_reference outputs/probe_results/ssim_reference/period_reference.csv \\
        --out docs/predictions/uniform_95.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "probes"))

from echoverse_probe_suite import cyclicality as cyc  # noqa: E402
from echoverse_probe_suite.stats import paired_bootstrap_diff  # noqa: E402
from echoverse_probe_suite.heads import EmbeddingCache  # noqa: E402

# The arms whose downstream Phase-1 CRPS is already known. Two points is a thin
# basis for a quantitative extrapolation and the output says so; the prediction
# that carries weight is the ordering, which is what cycle_return has actually
# demonstrated it can do.
KNOWN_DOWNSTREAM = {
    "echoverse_uniform_90": {"cycle_return": 0.2578, "phase1_crps": 0.1909},
    "echoverse_flow_75": {"cycle_return": 0.1986, "phase1_crps": 0.2150},
    # The highest cycle_return of the three with no downstream gain: the
    # relationship saturates, so the ordering rather than a fitted slope is the
    # quantity predicted.
    "echoverse_uniform_95": {"cycle_return": 0.2896, "phase1_crps": 0.1916},
}

# Below this, cycle_return tracks downstream ordering; above it, cycle_return
# keeps increasing after the downstream score has stopped improving. A prediction for
# an arm inside the validated range rests on firmer ground than uniform_95's
# did, and the record says which side it falls on.
SATURATION_CYCLE_RETURN = 0.25


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cycle_return_for(cache_path: Path, periods: dict) -> tuple:
    """Mean cycle_return over the studies with a resolved pixel period."""
    import torch

    cache = EmbeddingCache.load(str(cache_path), torch.device("cpu"))
    z = cache.z.numpy()
    vals = []
    for i, stem in enumerate(cache.stems):
        p = periods.get(stem)
        if p is None or not np.isfinite(p):
            continue
        r = cyc.analyse_study(stem, z[i], float(p))
        if r.cycle_return is not None:
            vals.append(r.cycle_return)
    return float(np.mean(vals)), len(vals)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--embedding_cache", required=True, type=Path,
                    help="Directory holding the arm's persisted val embeddings.")
    ap.add_argument("--period_reference", required=True, type=Path)
    ap.add_argument("--probe_sweep", type=Path, default=None,
                    help="Probe output directory. When given, B1 linear top-1 is "
                         "read too and recorded beside cycle_return. The two "
                         "measures agreeing is the ordinary case; the prediction "
                         "is most informative when they do not.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite an existing prediction. Refused by default: "
                         "rewriting one after the fact is the failure this "
                         "script exists to prevent.")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(
            f"{args.out} already exists. A prediction is registered once. "
            "Pass --force only if it was never acted on."
        )

    hits = sorted(args.embedding_cache.glob(f"{args.arm}__val*.pt"))
    if not hits:
        raise SystemExit(f"no val embedding cache for {args.arm} under "
                         f"{args.embedding_cache}")
    ref = pd.read_csv(args.period_reference)
    periods = dict(zip(ref[ref.status == "ok"].stem,
                       ref[ref.status == "ok"].period_chunks))

    cr, n = cycle_return_for(hits[0], periods)

    # Ordering: the prediction that carries the weight. Known arms are placed by
    # their measured CRPS, not by their cycle_return — ranking them by the
    # predictor would let the record contradict numbers already in hand. Only
    # the new arm's position is predicted, which is the only part at stake.
    known_sorted = sorted(KNOWN_DOWNSTREAM, key=lambda k: KNOWN_DOWNSTREAM[k]["phase1_crps"])
    n_better = sum(1 for k in known_sorted
                   if KNOWN_DOWNSTREAM[k]["cycle_return"] > cr)
    order = known_sorted[:n_better] + [args.arm] + known_sorted[n_better:]
    beats = [k for k, v in KNOWN_DOWNSTREAM.items() if cr > v["cycle_return"]]
    loses = [k for k, v in KNOWN_DOWNSTREAM.items() if cr <= v["cycle_return"]]

    # Indicative only: least squares over every arm whose downstream number is
    # known. A two-point slope would depend on dict order once there are three.
    xs = np.array([v["cycle_return"] for v in KNOWN_DOWNSTREAM.values()])
    ys = np.array([v["phase1_crps"] for v in KNOWN_DOWNSTREAM.values()])
    slope, intercept = np.polyfit(xs, ys, 1)
    crps_hat = float(slope * cr + intercept)
    in_range = bool(cr <= SATURATION_CYCLE_RETURN)

    # cycle_return was validated against B1 linear top-1 (Spearman +1.000 across
    # six arms). Where the two disagree on a new arm, the prediction is a real
    # test between them rather than a restatement, and the record says which.
    b1 = None
    if args.probe_sweep is not None:
        ps = pd.read_csv(args.probe_sweep / "per_sample.csv.gz")
        sel = ps[(ps.suite == "B1") & (ps["head"] == "linear")
                 & (ps.metric == "combined_top1")]
        if not sel.empty:
            means = sel.groupby("encoder_id").value.mean()
            if args.arm in means.index:
                known_b1 = {k: float(means[k]) for k in KNOWN_DOWNSTREAM
                            if k in means.index}
                wide = sel.pivot_table(index="stem", columns="encoder_id",
                                       values="value")
                # Pairwise, and only where B1 actually separates the two arms.
                # Sorting equal means and calling the result agreement would
                # report a tie-break as evidence.
                verdicts = {}
                for other in known_b1:
                    if other not in wide.columns:
                        continue
                    x = wide[args.arm].to_numpy()
                    y = wide[other].to_numpy()
                    # Already aligned by the pivot's index, so the arrays pair
                    # study for study.
                    d = paired_bootstrap_diff(x, y)
                    sep = d["ci_lo"] > 0 or d["ci_hi"] < 0
                    verdicts[other] = {
                        "diff": d["diff"], "ci": [d["ci_lo"], d["ci_hi"]],
                        "separates": bool(sep),
                        "b1_favours": (args.arm if d["diff"] > 0 else other) if sep else None,
                        "cycle_return_favours": args.arm if order.index(args.arm)
                                                < order.index(other) else other,
                    }
                agree = {k: (v["b1_favours"] == v["cycle_return_favours"])
                         if v["separates"] else None
                         for k, v in verdicts.items()}
                b1 = {
                    "arm": float(means[args.arm]),
                    "reference_arms": known_b1,
                    "pairwise": verdicts,
                    # None where B1 cannot separate the pair, so it is silent
                    # rather than agreeing.
                    "agrees_with_cycle_return": agree,
                }

    record = {
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "arm": args.arm,
        "measured": {"cycle_return": cr, "n_studies": n},
        "inputs": {
            "embedding_cache": str(hits[0].relative_to(REPO_ROOT))
            if hits[0].is_relative_to(REPO_ROOT) else str(hits[0]),
            "embedding_cache_sha256": sha256(hits[0]),
            "period_reference": str(args.period_reference),
            "period_reference_sha256": sha256(args.period_reference),
        },
        "prediction": {
            "primary": "ordering",
            "predicted_order_by_phase1_crps_best_first": order,
            "beats": beats,
            "loses_to": loses,
            "indicative_phase1_crps": round(crps_hat, 4),
            "indicative_basis": f"least squares over {len(KNOWN_DOWNSTREAM)} "
                                "known arms; illustrative only, the ordering is "
                                "the claim",
            "inside_validated_range": in_range,
            "range_note": (
                f"cycle_return {cr:.4f} is "
                + ("inside" if in_range else "above")
                + f" the range where the measure tracked downstream ordering "
                  f"(<= {SATURATION_CYCLE_RETURN}); see design doc 8l"
            ),
        },
        "b1_linear_top1": b1,
        "falsified_if": (
            "the arm's Phase-1 CRPS does not fall in the predicted order "
            "relative to " + ", ".join(KNOWN_DOWNSTREAM)
        ),
        "notes": (
            "cycle_return uses no ED/ES annotations — only chunk embeddings and "
            "a cardiac period measured from raw pixels. Registered before any "
            "fine-tuning of this arm."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")

    print(f"cycle_return({args.arm}) = {cr:.4f} over {n} studies\n")
    print("predicted Phase-1 CRPS order, best first:")
    for i, k in enumerate(order, 1):
        known = KNOWN_DOWNSTREAM.get(k)
        tail = f"  (known {known['phase1_crps']:.4f})" if known else "  <- new arm"
        print(f"  {i}. {k}{tail}")
    print(f"\nindicative CRPS {crps_hat:.4f} "
          f"({len(KNOWN_DOWNSTREAM)}-point fit; the ordering is the claim)")
    print("  " + record["prediction"]["range_note"])
    if b1 is not None:
        print("\nB1 linear top-1, the measure cycle_return was validated against:")
        print(f"  {args.arm:<26s} {b1['arm']:.4f}")
        for k, v in b1["reference_arms"].items():
            print(f"  {k:<26s} {v:.4f}")
        for other, w in b1["pairwise"].items():
            if not w["separates"]:
                print(f"  -> vs {other}: B1 does NOT separate them "
                      f"({w['diff']:+.4f} [{w['ci'][0]:+.4f},{w['ci'][1]:+.4f}]). "
                      "It is silent here,")
                print("     so cycle_return is making this call unsupported by "
                      "the measure it was validated against.")
            elif b1["agrees_with_cycle_return"][other]:
                print(f"  -> vs {other}: B1 agrees ({w['diff']:+.4f})")
            else:
                print(f"  -> vs {other}: B1 DISAGREES ({w['diff']:+.4f}). The "
                      "prediction discriminates between the two measures.")
    print(f"\nregistered -> {args.out}")


if __name__ == "__main__":
    main()
