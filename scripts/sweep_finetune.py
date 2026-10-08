"""W&B sweep agent entry point for the fine-tuning phases.

The agent supplies dotted overrides (``optim.lr``, ``model.head_dropout``, ...)
through ``wandb.config``; this wrapper merges them into the base YAML and calls
the trainer. The merged result is the *effective* configuration and is what the
trainer records in its provenance file -- the base YAML alone does not describe
what was trained. See docs/checkpoint_lineage.md.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml
import wandb

# Import the trainer by path so this works from a plain checkout, with no
# requirement that scripts/ be an importable package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_finetune_curve_mil import resolve_repo_root, train_with_cfg  # noqa: E402


def load_cfg(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def deep_set(cfg: dict, dotted_key: str, value):
    """
    Set cfg["optim"]["lr"] given dotted_key="optim.lr"
    Creates intermediate dicts if needed.
    """
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=str, required=True, help="Base YAML config to override")
    parser.add_argument("--sweep_epochs", type=int, default=40, help="Epochs per sweep trial")
    args = parser.parse_args()

    repo_root = resolve_repo_root()
    base_cfg_path = (repo_root / args.base_config).resolve()
    base_cfg = load_cfg(base_cfg_path)

    # Start a W&B run (agent provides wandb.config)
    run = wandb.init(
        project=base_cfg["wandb"]["project"],
        name=None,  # let W&B name it
        config=base_cfg,  # will be overwritten/extended below
    )

    # Make a working cfg
    cfg = copy.deepcopy(base_cfg)

    # Set output dir for this run
    cfg["run"]["out_dir"] = f"outputs/sweeps/finetune/{run.id}"
    cfg["wandb"]["name"] = f"sweep_{run.id}"

    # Force sweep epochs (trial budget)
    cfg["train"]["epochs"] = int(args.sweep_epochs)

    # Apply overrides from wandb.config:
    # We expect keys like "optim.lr", "model.head_dropout", etc.
    for k, v in dict(wandb.config).items():
        if "." in k:
            deep_set(cfg, k, v)

    # Update W&B run config to reflect final cfg
    run.config.update(cfg, allow_val_change=True)

    # Also update run name to include key hyperparams
    lr = cfg["optim"]["lr"]
    wd = cfg["optim"]["weight_decay"]
    hd = cfg["model"]["head_dropout"]
    dp = cfg["model"].get("enc_droplayer", 0.0)
    run.name = f"lr{lr:.2e}_wd{wd:.2e}_hd{hd:.2f}_dp{dp:.2f}"

    # Disable W&B logging during sweep trials to save quota
    cfg["wandb"]["enable"] = False

    # Train
    best_crps = train_with_cfg(cfg)

    # Update W&B run config to reflect final cfg
    run.config.update(cfg, allow_val_change=True)

    # Log objective explicitly (W&B metric already logged during training too)
    wandb.log({"sweep/best_val_crps_norm": best_crps})

    run.finish()


if __name__ == "__main__":
    main()
