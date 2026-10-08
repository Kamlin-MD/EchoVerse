#!/usr/bin/env python3
"""Write the Weights & Biases sweep configuration for one read-out arm and phase.

Every arm of the read-out ablation gets its own Bayesian search over the *same*
space, with the same number of trials, at both phases. That is the point of
generating these rather than writing one config per arm by hand: the claim the
ablation has to support is not "our head beat their head" but "our head beat
their head after each was given the same chance", and a search space that
differed between arms would forfeit it.

The one place the space legitimately differs is where a parameter does not
exist. ``mil.alpha.*`` controls the sharpness of the coupled selector and
``mil.smooth.*`` regularises the latent value sequence, so neither applies to
an arm that has no selector and no sequence. Those arms get the common space
without those keys; nothing is substituted for them, and the trial count stays
the same, so they explore the space they do have more densely rather than less.

The search space is the historical one
--------------------------------------
Phase 1 and Phase 2 reuse the spaces in ``configs/sweeps/sweep_phase1_full.yaml``
and ``configs/sweeps/sweep_phase2_llrd.yaml``, which are the searches the
reported model's own hyperparameters came out of
(``docs/checkpoint_lineage.md``). Two deliberate differences:

* ``labels.noise.level`` is dropped. The historical Phase-1 sweep varied it at a
  time when the perturbation never reached the loss, so those arms were in
  effect one arm; every arm here runs with noise off.
* ``optim.lr`` spans a wider range at Phase 1 (5e-5 to 1e-3 against 1e-4 to
  5e-4). A read-out reading a different token with a differently shaped head may
  well want a learning rate outside the window that suited the proposed one, and
  a window centred on the proposed model's answer is the subtlest way to
  handicap a baseline. Widening it for every arm, including the reference, keeps
  the comparison matched.

The metric is ``val/selection_best``, which the trainer writes as whichever
metric that arm was selected on. Naming ``val/crps_norm_best`` instead would
leave the EF arms with no metric to optimise, since they have no volume CRPS.

Usage
-----
    python scripts/make_readout_sweep_configs.py \\
        --arm independent_attn --phase 1 \\
        --out_dir outputs/readout_ablation/sweeps \\
        --run_out_dir outputs/finetune_readout_ablation/independent_attn/phase1 \\
        --epochs 10 --wandb_group tmi-readout-ablation \\
        --set run.pretrained_encoder_ckpt=outputs/pretrain/tmi/uniform_90/checkpoints/final_encoder_only.pt

Prints the path of the file it wrote, so a shell can pass it straight to
``wandb sweep``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from echoverse_mae.models.readout_ablation import ARM_ORDER, head_spec  # noqa: E402

BASE_CONFIG = {
    1: "configs/finetune_curve_mil_phase1.yaml",
    2: "configs/finetune_curve_mil_phase2.yaml",
}

# Common to every arm at Phase 1: the head's own optimisation and shape.
PHASE1_COMMON: Dict[str, Dict] = {
    "optim.lr": {"min": 5.0e-5, "max": 1.0e-3, "distribution": "log_uniform_values"},
    "optim.weight_decay": {"values": [0.01, 0.05, 0.1]},
    "model.head_dropout": {"values": [0.0, 0.1, 0.2, 0.3]},
    "model.head_hidden": {"values": [256, 512]},
    "train.augmentation": {"values": ["none", "light"]},
}

# Only meaningful where a coupled selector exists.
PHASE1_SELECTOR_ONLY: Dict[str, Dict] = {
    "mil.alpha.end": {"values": [8.0, 12.0, 16.0]},
    "mil.alpha.warmup_frac": {"values": [0.2, 0.3, 0.5]},
}

# Phase 2 adapts the encoder, so the space is about the decay schedule. The
# head's shape is not here: it is inherited from the Phase-1 trial this run
# starts from, because the checkpoint is loaded whole.
PHASE2_COMMON: Dict[str, Dict] = {
    "optim.lr": {"min": 3.0e-5, "max": 2.0e-4, "distribution": "log_uniform_values"},
    "optim.llrd_decay": {"values": [0.65, 0.75, 0.85]},
    "optim.weight_decay": {"values": [0.01, 0.05, 0.1]},
    "train.epochs": {"values": [5, 10, 15]},
    "schedule.warmup_ratio": {"values": [0.05, 0.10]},
}

PHASE2_SELECTOR_ONLY: Dict[str, Dict] = {
    "mil.smooth.lambda_smooth": {"values": [0.0001, 0.0003, 0.001]},
}


def selection_metric_for(arm: str) -> str:
    """The metric this arm's checkpoints are selected on.

    Volume arms use the millilitre volume CRPS rather than the normalised one:
    it is defined identically whatever an arm's label normalisation is, and
    within a single run it differs from the normalised score by a constant, so
    it selects the same epoch the reported model always selected.
    """
    return "val/crps_ef" if head_spec(arm).is_ef_only else "val/crps_vol_ml"


def build(arm: str, phase: int, run_out_dir: str, wandb_group: str,
          epochs: int | None, extra_sets: List[str], project: str) -> Dict:
    spec = head_spec(arm)
    parameters: Dict[str, Dict] = dict(PHASE1_COMMON if phase == 1 else PHASE2_COMMON)
    if spec.has_selectors:
        parameters.update(PHASE1_SELECTOR_ONLY if phase == 1 else PHASE2_SELECTOR_ONLY)

    sets = [
        f"--set model.head={arm}",
        f"--set train.selection_metric={selection_metric_for(arm)}",
        f"--set run.out_dir={run_out_dir}",
        f"--set wandb.group={wandb_group}",
        f"--set wandb.project={project}",
        f"--set wandb.enable=true",
        f"--set wandb.name={arm}_phase{phase}_sweep",
        "--set labels.noise.enable=false",
        '--set labels.noise.level=off',
    ]
    if epochs is not None:
        # A fixed epoch budget takes the epoch count out of the search and
        # states it instead. At Phase 1 that is how the search is made
        # affordable; at Phase 2 it is how a small trial budget is spent on the
        # decay schedule rather than on run length. Either way the budget is
        # the same for every arm, which is what the comparison needs.
        parameters.pop("train.epochs", None)
        sets.append(f"--set train.epochs={epochs}")
    sets.extend(f"--set {s}" for s in extra_sets)

    command_line = " ".join([
        "PYTHONPATH=src python scripts/train_finetune_curve_mil.py",
        f"--config {BASE_CONFIG[phase]}",
        *sets,
        f"--wandb_tag readout_ablation --wandb_tag {arm} --wandb_tag phase{phase}",
    ])

    return {
        "program": "scripts/train_finetune_curve_mil.py",
        "method": "bayes",
        "metric": {"name": "val/selection_best", "goal": "minimize"},
        "parameters": parameters,
        # No ${args}: the trainer reads the trial's assignment from
        # wandb.config inside train_with_cfg, which is how every sweep in this
        # project has worked. Passing them twice would let a CLI --set silently
        # win over the sweep controller.
        "command": ["bash", "-c", command_line],
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--arm", required=True, choices=ARM_ORDER)
    ap.add_argument("--phase", required=True, type=int, choices=[1, 2])
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--run_out_dir", required=True, type=str,
                    help="Repo-relative output root for the trials of this arm and phase.")
    ap.add_argument("--wandb_group", default="tmi-readout-ablation")
    ap.add_argument("--project", default="echoverse-finetuning")
    ap.add_argument("--epochs", type=int, default=None,
                    help="Fixed epoch budget for every trial. Removes train.epochs "
                         "from the search space. Omit to use the base config's value "
                         "(Phase 1) or to sweep it (Phase 2).")
    ap.add_argument("--set", dest="extra_sets", action="append", default=[],
                    metavar="KEY=VALUE",
                    help="Extra config override baked into every trial's command, "
                         "e.g. the encoder or Phase-1 checkpoint to start from.")
    args = ap.parse_args()

    config = build(args.arm, args.phase, args.run_out_dir, args.wandb_group,
                   args.epochs, args.extra_sets, args.project)

    out_dir = args.out_dir if args.out_dir.is_absolute() else REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.arm}_phase{args.phase}.yaml"
    header = (
        f"# Generated by scripts/make_readout_sweep_configs.py for arm '{args.arm}',\n"
        f"# phase {args.phase}. Every arm searches the same space with the same trial\n"
        f"# budget; keys absent here are keys the arm has no counterpart for.\n"
        f"# Regenerate rather than edit. See docs/ablations.md.\n"
    )
    path.write_text(header + yaml.safe_dump(config, sort_keys=False))
    print(path)


if __name__ == "__main__":
    main()
