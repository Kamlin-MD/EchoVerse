"""Cross beat read-out arms with window policies, paired against entropy top-3.

``eval_beat_readout.py`` scores the beat read-out arms under one window policy.
This crosses every arm with three policies (entropy top-3, minimum delta-method
EF sigma, all windows) and reports each cell as a paired difference from the
reported configuration, ``entropy_top3::selector``. It produces the paired
EF-MAE change for the deepest-single-limb read-out quoted in the manuscript's
beat read-out stress test.

It reads the per-study window caches written by ``eval_window_policies.py``,
so it runs on CPU and needs no checkpoint:

    python scripts/eval_beat_readout_cross_policy.py \
        --windows_root outputs/paper/window_policies \
        --out_root outputs/paper/beat_readout

Intervals are 2,000-resample paired percentile bootstraps (seed 42).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.inference.beat_readout import ARMS, study_arms  # noqa: E402
from echoverse_mae.inference.window_policy import paired_summary  # noqa: E402

POLICIES = ["entropy_top3", "min_sigma", "all_windows"]
BASELINE = "entropy_top3::selector"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows_root", type=Path, default=Path("outputs/paper/window_policies"),
                    help="directory holding one window cache per split")
    ap.add_argument("--out_root", type=Path, default=Path("outputs/paper/beat_readout"))
    ap.add_argument("--splits", nargs="+", default=["echonet_val", "echonet_test"])
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for split in args.splits:
        base = args.windows_root / split
        man = pd.read_csv(base / "cache_manifest.csv")
        frames = []
        for rec in man.itertuples(index=False):
            with np.load(base / "windows" / f"{rec.stem}.npz") as c:
                for pol in POLICIES:
                    f = study_arms(rec.stem, rec.group_id, c["v_q_ml"], c["edv_q_ml"],
                                   c["esv_q_ml"], c["starts"], c["entropy_score"],
                                   c["taus"], rec.edv_true_ml, rec.esv_true_ml,
                                   policy=pol, arms=ARMS)
                    f["policy"] = pol + "::" + f["policy"]
                    frames.append(f)
        allf = pd.concat(frames, ignore_index=True)
        out = args.out_root / f"cross_{split}"
        out.mkdir(parents=True, exist_ok=True)
        summ = paired_summary(allf, args.n_boot, args.seed, baseline=BASELINE)
        summ.to_csv(out / "cross_summary.csv", index=False)

        ef = summ[summ.metric == "abs_ef_error_pp"].set_index("policy")
        bias = summ[summ.metric == "ef_error_pp"].set_index("policy")
        print(f"===== {split.upper()}  vs {BASELINE} =====")
        print(f"{'cell':<26}{'EF MAE':>8}{'delta':>9}{'  95% CI':>18}{'   sig':>6}{'bias':>8}")
        for cell in ef.index:
            r, b = ef.loc[cell], bias.loc[cell]
            sig = "yes" if (r.delta_ci_low > 0 or r.delta_ci_high < 0) else "-"
            print(f"{cell:<26}{r['mean']:>8.3f}{r['delta_vs_top3']:>+9.3f}"
                  f"  [{r['delta_ci_low']:+.3f},{r['delta_ci_high']:+.3f}]{sig:>6}{b['mean']:>8.3f}")
        print()


if __name__ == "__main__":
    main()
