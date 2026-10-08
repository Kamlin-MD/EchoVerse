#!/usr/bin/env python3
"""Pick the best trial of a sweep from the runs' own provenance records.

A Weights & Biases sweep writes one trial per checkpoint directory under a
phase's ``checkpoints/``. The next stage needs exactly one of them, and which
one has to be decided by a rule that is written down rather than read off a
dashboard. This script applies the rule: the trial with the lowest value of the
metric its own run selected on, among trials that finished.

It reads ``run_provenance.json`` and never the W&B API, so it works offline, it
works after the sweep has been deleted, and the choice is reproducible from the
files in the output tree alone.

Refusals
--------
Trials that disagree about the selection metric are not comparable, and a
mixture usually means two different arms wrote into one directory. That is an
error rather than something to resolve by preferring one metric.

Unfinished trials — no ``best_selection_value`` in the record — are skipped and
counted. A sweep whose trials all crashed produces no winner and a non-zero
exit, rather than a silent fallback to whatever happens to be on disk.

Usage
-----
    python scripts/select_best_trial.py --phase_dir outputs/.../independent_attn/phase1
    python scripts/select_best_trial.py --phase_dir ... --print checkpoint
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]

# Records written before the read-out ablation name the metric differently.
LEGACY_VALUE_KEYS = ("best_val_crps_norm",)


def read_trial(run_dir: Path) -> Optional[Dict]:
    prov_path = run_dir / "run_provenance.json"
    if not prov_path.exists():
        return None
    try:
        prov = json.loads(prov_path.read_text())
    except json.JSONDecodeError:
        return None

    value = prov.get("best_selection_value")
    metric = prov.get("best_selection_metric")
    if value is None:
        for key in LEGACY_VALUE_KEYS:
            if prov.get(key) is not None:
                value, metric = prov[key], metric or "val/crps_norm"
                break
    readout = (prov.get("readout") or {}).get("head")
    return {
        "run_dir": run_dir,
        "run_id": run_dir.name,
        "value": None if value is None else float(value),
        "metric": metric or prov.get("selection_metric"),
        "best_epoch": prov.get("best_epoch"),
        "epochs_run": prov.get("epochs_run"),
        "readout": readout,
        "checkpoint": run_dir / "best_finetune.pt",
        "norms": run_dir / "norms.pt",
        "finished": value is not None and (run_dir / "best_finetune.pt").exists(),
    }


def collect(phase_dir: Path) -> List[Dict]:
    ckpt_root = phase_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    trials = []
    for run_dir in sorted(d for d in ckpt_root.iterdir() if d.is_dir()):
        trial = read_trial(run_dir)
        if trial is not None:
            trials.append(trial)
    return trials


def select(trials: List[Dict]) -> Dict:
    finished = [t for t in trials if t["finished"]]
    if not finished:
        raise SystemExit(
            f"no finished trial among {len(trials)} candidate directories. A trial "
            "counts as finished when its provenance records a selection value and "
            "best_finetune.pt exists."
        )
    metrics = {t["metric"] for t in finished}
    if len(metrics) > 1:
        raise SystemExit(
            f"trials disagree about the selection metric ({sorted(metrics)}). They are "
            "not comparable; this usually means two arms wrote into one output root."
        )
    readouts = {t["readout"] for t in finished if t["readout"]}
    if len(readouts) > 1:
        raise SystemExit(
            f"trials come from more than one read-out arm ({sorted(readouts)}); "
            "give each arm its own output root."
        )
    return min(finished, key=lambda t: t["value"])


# Phase 2 loads the Phase-1 model whole, so the head's shape is not free to be
# re-swept: a different head_hidden makes the state dict unloadable, and a
# different alpha would change the meaning of the selector the Phase-1 weights
# were fitted under. These are the values a later phase must inherit from the
# trial it starts from, rather than take from its own base config.
INHERITED_KEYS = (
    "model.head",
    "model.head_hidden",
    "model.head_dropout",
    "model.num_quantiles",
)
# Phase 2 holds the selector sharpness at the value Phase 1 annealed to, so one
# Phase-1 key sets three Phase-2 keys.
ALPHA_SOURCE_KEY = "mil.alpha.end"
ALPHA_TARGET_KEYS = ("model.alpha_init", "mil.alpha.start", "mil.alpha.end")


def _dig(cfg: Dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def inherit_sets(trial: Dict) -> List[str]:
    """``--set k=v`` fragments a later phase must carry from *trial*."""
    prov_path = Path(trial["run_dir"]) / "run_provenance.json"
    cfg = (json.loads(prov_path.read_text()).get("effective_config") or {})
    fragments: List[str] = []
    for key in INHERITED_KEYS:
        value = _dig(cfg, key)
        if value is not None:
            fragments.append(f"--set {key}={value}")
    alpha_end = _dig(cfg, ALPHA_SOURCE_KEY)
    if alpha_end is not None:
        for key in ALPHA_TARGET_KEYS:
            fragments.append(f"--set {key}={alpha_end}")
    return fragments


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--phase_dir", required=True, type=Path,
                    help="A phase output directory containing checkpoints/<run-id>/.")
    ap.add_argument("--print", dest="what", default="run_dir",
                    choices=["run_dir", "checkpoint", "norms", "json", "inherit"],
                    help="What to write to stdout, for use in a shell pipeline. "
                         "'inherit' emits the --set fragments a later phase must "
                         "carry over from this trial.")
    ap.add_argument("--write_summary", action="store_true", default=True,
                    help="Write selected_trial.json into the phase directory.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    phase_dir = args.phase_dir if args.phase_dir.is_absolute() else REPO_ROOT / args.phase_dir
    trials = collect(phase_dir)
    if not trials:
        raise SystemExit(f"no trial directories under {phase_dir}/checkpoints")
    best = select(trials)

    if not args.quiet:
        skipped = [t for t in trials if not t["finished"]]
        print(f"# {len(trials)} trial(s), {len(skipped)} unfinished, "
              f"selected on {best['metric']} (lower is better)")
        for t in sorted((t for t in trials if t["finished"]), key=lambda t: t["value"]):
            mark = "*" if t["run_id"] == best["run_id"] else " "
            print(f"# {mark} {t['run_id']:12s} {t['value']:.6f}  epoch {t['best_epoch']}")
        for t in skipped:
            print(f"#   {t['run_id']:12s} unfinished")

    if args.write_summary:
        (phase_dir / "selected_trial.json").write_text(json.dumps({
            "phase_dir": str(phase_dir.relative_to(REPO_ROOT))
            if str(phase_dir).startswith(str(REPO_ROOT)) else str(phase_dir),
            "selection_metric": best["metric"],
            "readout": best["readout"],
            "selected_run_id": best["run_id"],
            "selected_value": best["value"],
            "selected_best_epoch": best["best_epoch"],
            "checkpoint": str(best["checkpoint"]),
            "norms": str(best["norms"]),
            "n_trials": len(trials),
            "n_finished": len([t for t in trials if t["finished"]]),
            "all_trials": [
                {k: (str(v) if isinstance(v, Path) else v) for k, v in t.items()}
                for t in trials
            ],
        }, indent=2) + "\n")

    if args.what == "inherit":
        print(" ".join(inherit_sets(best)))
    elif args.what == "json":
        print(json.dumps({k: (str(v) if isinstance(v, Path) else v)
                          for k, v in best.items()}, indent=2))
    else:
        print(best[args.what])


if __name__ == "__main__":
    main()
