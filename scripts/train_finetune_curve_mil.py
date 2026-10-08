from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Optional: set wandb.enable=false to run without an account or network.
try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None

# Resolve `echoverse_mae` from this repository's src/ before anything installed
# site-wide. An editable install elsewhere on the machine would otherwise shadow
# it, and the run would quietly execute a different copy of the code than the
# one this checkout records in its provenance.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.finetune_dataset import EchoNetFineTuneDataset
from echoverse_mae.data.augmentation import (
    get_augmentation_light,
    get_augmentation_medium, 
    get_augmentation_strong
)
from echoverse_mae.models.readout_ablation import (
    SHARED_MIL,
    build_readout_model,
    head_parameter_names,
    head_spec,
)
from echoverse_mae.losses.quantile import multi_target_pinball, pinball_loss
from echoverse_mae.metrics.proper_scoring import crps_from_quantiles, wis_from_quantiles
from echoverse_mae.utils.seed import set_global_seed
from echoverse_mae.utils.normalization import TargetNorms, ef_fraction
from echoverse_mae.utils.lr_schedules import WarmupCosineLR
from echoverse_mae.utils.checkpointing import save_checkpoint, load_encoder_checkpoint
from echoverse_mae.utils.label_noise import resolve_noise_config
from echoverse_mae.data.manifest import load_manifest
from echoverse_mae.utils.provenance import RunProvenance

# ========== W&B sweep overrides helper ==========
def _set_nested(cfg: dict, dotted_key: str, value):
    """Set cfg['a']['b']['c'] = value given dotted_key='a.b.c'."""
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def apply_cli_overrides(cfg: dict, overrides, wandb_tags=()) -> dict:
    """Apply ``--set KEY=VALUE`` and ``--wandb_tag TAG`` to a loaded config.

    Separated from ``main`` so the plumbing can be tested. It carries the whole
    identity of a run — which encoder is loaded, where the outputs go, what the
    W&B run is called — and getting it wrong means two arms of a comparison land
    on top of each other under the same name.
    """
    for kv in overrides:
        if "=" not in kv:
            raise ValueError(f"--set expects KEY=VALUE format, got: {kv!r}")
        key, _, value = kv.partition("=")
        # Attempt type-preserving cast (int → float → bool → str)
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except (ValueError, TypeError):
                pass
        else:
            if value.lower() == "true":
                value = True
            elif value.lower() == "false":
                value = False
        _set_nested(cfg, key, value)

    # Tags are a list, so they get their own flag: --set casts to a scalar, and
    # a string handed to wandb.init(tags=...) is iterated character by character.
    if wandb_tags:
        cfg.setdefault("wandb", {})
        cfg["wandb"]["tags"] = list(cfg["wandb"].get("tags", [])) + list(wandb_tags)
    return cfg


def apply_wandb_overrides(cfg: dict, wandb_cfg: dict) -> dict:
    """
    Merge W&B sweep overrides into nested YAML cfg.
    Only applies keys that contain dots (e.g., 'mil.alpha.end').
    """
    for k, v in wandb_cfg.items():
        if "." in k:
            _set_nested(cfg, k, v)
    return cfg

# ========== Enhanced alpha scheduler ==========
def alpha_schedule(
    step: int,
    total_steps: int,
    start: float = 1.0,
    end: float = 12.0,
    warmup_frac: float = 0.3,
    mode: str = "cosine",
) -> float:
    """
    Anneal alpha (softmax temperature for MIL extrema) from start -> end.
    
    Args:
        step: current step (0-indexed)
        total_steps: total training steps
        start: initial alpha (soft selection, learn curve shape)
        end: final alpha (sharp selection, localise ED/ES)
        warmup_frac: fraction of training spent annealing (then hold at end)
        mode: "linear" or "cosine" interpolation
    
    Returns:
        alpha value for this step
    """
    total_steps = max(int(total_steps), 1)
    step = min(max(int(step), 0), total_steps)

    warmup_steps = max(int(total_steps * warmup_frac), 1)
    
    # After warmup, stay at end value
    if step >= warmup_steps:
        return float(end)

    # Interpolate from start to end
    t = step / warmup_steps  # 0 -> 1
    
    if mode == "linear":
        a = start + t * (end - start)
    elif mode == "cosine":
        # Cosine annealing: smooth start and end
        a = start + (1 - math.cos(math.pi * t)) * 0.5 * (end - start)
    else:
        raise ValueError(f"Unknown alpha mode: {mode}")

    return float(a)


# ========== Selector entropy (for monitoring) ==========
def entropy_selector(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Entropy of softmax weights (per batch).
    High = diffuse selection (bad localisation)
    Low = sharp selection (good localisation, risk of overfitting)
    
    Args:
        p: (B, ..., T) softmax weights
        
    Returns:
        scalar entropy (mean over batch and other dims)
    """
    p = p.clamp(min=eps, max=1.0)
    h = -(p * torch.log(p)).sum(dim=-1)  # sum over time -> (B, ...)
    return h.mean()


# ========== Smoothness penalty (median curve, first-difference) ==========
def smoothness_l2_d1(v50: torch.Tensor) -> torch.Tensor:
    """
    First-difference L2 penalty on median volume curve.
    Encodes physiological prior: volume is continuous (doesn't teleport).
    
    Args:
        v50: (B, T) median curve in normalized volume space
        
    Returns:
        scalar loss
    """
    if v50.size(-1) < 2:
        return v50.new_tensor(0.0)
    
    dv = v50[:, 1:] - v50[:, :-1]  # (B, T-1)
    return (dv * dv).mean()


# ========== Regularizers (kept from before) ==========
def quantile_crossing_penalty(v_q: torch.Tensor) -> torch.Tensor:
    """Penalize quantile crossings along the quantile axis.

    Accepts the latent sequence (B, Q, T), penalising per time index as before,
    or a plain quantile vector (B, Q) for a read-out arm that has no latent
    sequence to regularise.
    """
    diff = v_q[:, :-1, ...] - v_q[:, 1:, ...]
    return F.relu(diff).mean()


def entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = torch.clamp(p, min=eps, max=1.0)
    return -(p * torch.log(p)).sum(dim=-1)


# ========== Helpers ==========
def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_cfg(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device(cfg: dict) -> torch.device:
    req = cfg["run"].get("device", "cuda")
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def get_augmentation(aug_level: str | None):
    """
    Get augmentation instance by level.
    
    Args:
        aug_level: "light" | "medium" | "strong" | None
    
    Returns:
        TemporallyCoherentAugmentation instance or None
    """
    if aug_level == "light":
        return get_augmentation_light()
    elif aug_level == "medium":
        return get_augmentation_medium()
    elif aug_level == "strong":
        return get_augmentation_strong()
    else:
        return None

def wandb_log(run, metrics: dict, step: int | None = None):
    if run is None:
        return
    if step is None:
        run.log(metrics)
    else:
        run.log(metrics, step=step)

def get_param_groups_llrd(
    model,
    base_lr: float,
    decay: float = 0.75,
    weight_decay: float = 0.01,
    no_decay_bias_norm: bool = True,
) -> list:
    """
    Get parameter groups with Layer-wise Learning Rate Decay (LLRD).
    
    Following MAE fine-tuning protocol:
    - Deepest layers (tubelet, early blocks) get lowest LR
    - Shallowest layers (late blocks) get higher LR
    - Heads (chunk_head, v_head) get base_lr (no decay)
    
    LR assignment (for depth=12 encoder):
        - Tubelet embedding: base_lr * decay^13 (deepest)
        - Block 0: base_lr * decay^12
        - Block 1: base_lr * decay^11
        - ...
        - Block 11: base_lr * decay^1
        - Heads: base_lr * decay^0 = base_lr (shallowest)
    
    Args:
        model: EchoVerseViViTQuantileCurveMIL model
        base_lr: Learning rate for the heads (highest LR)
        decay: Decay factor per layer (0.75 means each deeper layer has 0.75x LR)
        weight_decay: Weight decay for all parameters
        no_decay_bias_norm: If True, no weight decay for bias and LayerNorm parameters
    
    Returns:
        List of parameter group dicts for AdamW
    """
    assigned = set()
    
    param_groups = []
    
    # Get encoder depth
    num_blocks = len(list(model.encoder_module.encoder))
    
    # Helper to check if parameter should have no weight decay
    def should_no_decay(name: str) -> bool:
        if not no_decay_bias_norm:
            return False
        # No decay for bias terms and LayerNorm parameters
        return "bias" in name or "norm" in name or "ln" in name
    
    # 1. Heads - highest LR (base_lr)
    #
    # "Head" is every parameter outside encoder_module, rather than a list of
    # the reported model's own two submodules. For that model the two
    # definitions pick out exactly the same tensors; for the read-out ablation's
    # arms they do not, and naming the submodules would silently drop an arm's
    # head into the trailing "other_embed" group at the *tubelet* learning rate.
    # See src/echoverse_mae/models/readout_ablation.py.
    layer_id = 0
    lr = base_lr * (decay ** layer_id)

    head_names = set(head_parameter_names(model))

    head_params_decay = []
    head_params_no_decay = []

    for name, param in model.named_parameters():
        if name in head_names:
            if should_no_decay(name):
                head_params_no_decay.append(param)
            else:
                head_params_decay.append(param)
            assigned.add(name)
    
    if head_params_decay:
        param_groups.append({
            "params": head_params_decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "layer_name": "heads",
        })
    if head_params_no_decay:
        param_groups.append({
            "params": head_params_no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "layer_name": "heads_no_decay",
        })
    
    # 2. Encoder blocks (from shallowest to deepest)
    # Block 11 (last) is shallowest, Block 0 is deepest
    for block_idx in range(num_blocks - 1, -1, -1):  # 11, 10, ..., 0
        layer_id += 1
        lr = base_lr * (decay ** layer_id)
        
        block_params_decay = []
        block_params_no_decay = []
        
        block_prefix = f"encoder_module.encoder.{block_idx}."
        for name, param in model.named_parameters():
            if name.startswith(block_prefix):
                if should_no_decay(name):
                    block_params_no_decay.append(param)
                else:
                    block_params_decay.append(param)
                assigned.add(name)
        
        if block_params_decay:
            param_groups.append({
                "params": block_params_decay,
                "lr": lr,
                "weight_decay": weight_decay,
                "layer_name": f"block_{block_idx}",
            })
        if block_params_no_decay:
            param_groups.append({
                "params": block_params_no_decay,
                "lr": lr,
                "weight_decay": 0.0,
                "layer_name": f"block_{block_idx}_no_decay",
            })
    
    # 3. Tubelet embedding (deepest)
    layer_id += 1
    lr = base_lr * (decay ** layer_id)
    
    tubelet_params_decay = []
    tubelet_params_no_decay = []
    
    for name, param in model.named_parameters():
        if name.startswith("encoder_module.tubelet."):
            if should_no_decay(name):
                tubelet_params_no_decay.append(param)
            else:
                tubelet_params_decay.append(param)
            assigned.add(name)
    
    if tubelet_params_decay:
        param_groups.append({
            "params": tubelet_params_decay,
            "lr": lr,
            "weight_decay": weight_decay,
            "layer_name": "tubelet",
        })
    if tubelet_params_no_decay:
        param_groups.append({
            "params": tubelet_params_no_decay,
            "lr": lr,
            "weight_decay": 0.0,
            "layer_name": "tubelet_no_decay",
        })
    
    # 4. Any remaining encoder parameters (pos_embed, cls_token, etc.) - same as tubelet
    remaining_params = []
    for name, param in model.named_parameters():
        if name not in assigned:
            remaining_params.append(param)
            assigned.add(name)
    
    if remaining_params:
        param_groups.append({
            "params": remaining_params,
            "lr": lr,  # Same as tubelet (deepest)
            "weight_decay": 0.0,  # Usually embeddings
            "layer_name": "other_embed",
        })
    
    # Print summary
    print(f"[LLRD] base_lr={base_lr:.2e}, decay={decay:.3f}")
    print("[LLRD] Layer LR summary:")
    print(f"  Heads: {base_lr:.2e}")
    for i in range(num_blocks - 1, -1, -1):
        block_lr = base_lr * (decay ** (num_blocks - i))
        print(f"  Block {i}: {block_lr:.2e}")
    print(f"  Tubelet: {base_lr * (decay ** (num_blocks + 1)):.2e}")
    
    return param_groups


def write_metrics_history(ckpt_dir: Path, history: list) -> None:
    """Write the per-epoch metric history as JSON and CSV.

    Rewritten after every epoch so an interrupted run keeps the epochs it
    completed. Contains aggregate metrics only, no record-level values.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "metrics_history.json", "w") as f:
        json.dump(history, f, indent=2)
    if history:
        columns = list(history[0])
        lines = [",".join(columns)]
        for row in history:
            lines.append(",".join(repr(row.get(c, "")) if not isinstance(row.get(c), str)
                                  else row[c] for c in columns))
        (ckpt_dir / "metrics_history.csv").write_text("\n".join(lines) + "\n")


@torch.no_grad()
def evaluate(
    model,
    dl_val,
    taus_np: np.ndarray,
    norms: TargetNorms,
    device: torch.device,
    targets: str = "volumes",
) -> dict:
    """Validation metrics for whichever quantities this arm predicts.

    ``targets="volumes"`` reproduces the reported behaviour exactly, including
    the ``val/crps_norm`` selection metric. ``targets="ef"`` is for an arm that
    predicts EF and nothing else: it has no component scores, which is part of
    what that arm demonstrates rather than a gap to be filled in.

    ``val/ef_mae`` is emitted for every arm, so the per-epoch history carries
    one quantity that is defined the same way regardless of read-out.
    """
    model.eval()
    edv_true_l, esv_true_l = [], []
    pred_l: dict[str, list] = {}

    for video, y, stem in dl_val:
        video = video.to(device, non_blocking=True)
        out = model(video)
        for key in ("edv_q", "esv_q", "ef_q"):
            if key in out:
                pred_l.setdefault(key, []).append(out[key].detach().float().cpu().numpy())
        edv_true_l.append(y["edv"].numpy())
        esv_true_l.append(y["esv"].numpy())

    edv_true = np.concatenate(edv_true_l, axis=0).astype(np.float32)
    esv_true = np.concatenate(esv_true_l, axis=0).astype(np.float32)
    preds = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in pred_l.items()}

    med_idx = int(np.where(np.isclose(taus_np, 0.5))[0][0])
    ef_true = ef_fraction(edv_true, esv_true)

    if targets == "ef":
        if "ef_q" not in preds:
            raise RuntimeError("targets='ef' but the model returned no 'ef_q'")
        ef_q_den = norms.ef.decode(preds["ef_q"])  # type: ignore[union-attr]
        ok = np.isfinite(ef_true)
        crps_ef = float(crps_from_quantiles(ef_true[ok], ef_q_den[ok], taus_np))
        wis_ef = float(wis_from_quantiles(ef_true[ok], ef_q_den[ok], taus_np))
        return {
            # The selection metric for this arm. It is not on the same scale as
            # a volume CRPS and must never be compared with one.
            "val/crps_ef": crps_ef,
            "val/wis_ef": wis_ef,
            "val/ef_mae": float(np.mean(np.abs(ef_q_den[ok, med_idx] - ef_true[ok]))),
        }

    edv_q_den = norms.edv.decode(preds["edv_q"])
    esv_q_den = norms.esv.decode(preds["esv_q"])

    crps_edv_ml = float(crps_from_quantiles(edv_true, edv_q_den, taus_np))
    crps_esv_ml = float(crps_from_quantiles(esv_true, esv_q_den, taus_np))
    wis_edv_ml  = float(wis_from_quantiles(edv_true, edv_q_den, taus_np))
    wis_esv_ml  = float(wis_from_quantiles(esv_true, esv_q_den, taus_np))

    vol_std = norms.volume_std + 1e-8
    crps_norm = 0.5 * (crps_edv_ml / vol_std + crps_esv_ml / vol_std)
    wis_norm  = 0.5 * (wis_edv_ml  / vol_std + wis_esv_ml  / vol_std)

    edv50 = edv_q_den[:, med_idx]
    esv50 = esv_q_den[:, med_idx]
    ef_pred = ef_fraction(edv50, esv50)
    ok = np.isfinite(ef_pred) & np.isfinite(ef_true)

    return {
        "val/crps_norm": float(crps_norm),
        "val/wis_norm": float(wis_norm),
        # Millilitre volume CRPS. Identical in definition for every arm that
        # predicts volumes, unlike crps_norm, whose denominator depends on the
        # arm's normalisation mode. Within one run it differs from crps_norm by
        # a constant, so selecting on either picks the same epoch.
        "val/crps_vol_ml": float(0.5 * (crps_edv_ml + crps_esv_ml)),
        "val/crps_edv_ml": crps_edv_ml,
        "val/crps_esv_ml": crps_esv_ml,
        "val/wis_edv_ml": wis_edv_ml,
        "val/wis_esv_ml": wis_esv_ml,
        "val/ef_mae": float(np.mean(np.abs(ef_pred[ok] - ef_true[ok]))),
        "val/edv_mae_ml": float(np.mean(np.abs(edv50 - edv_true))),
        "val/esv_mae_ml": float(np.mean(np.abs(esv50 - esv_true))),
    }


def train_with_cfg(cfg: dict) -> float:
    repo_root = resolve_repo_root()
    out_dir = repo_root / cfg["run"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # ========== NEW: Create run-specific subdirectory ==========
    if cfg.get("wandb", {}).get("enable", False):
        # W&B run ID will be available after init
        run_id = None
    else:
        # Fallback: use timestamp
        run_id = time.strftime("%Y%m%d_%H%M%S")

    seed = int(cfg["run"].get("seed", 42))
    deterministic = bool(cfg["run"].get("deterministic", False))
    set_global_seed(seed, deterministic=deterministic)
    if deterministic:
        print("[determinism] cuDNN autotuning off, deterministic kernels requested")
    else:
        print("[determinism] cuDNN autotuning ON; exact numbers are not reproducible "
              "across sessions. Set run.deterministic: true to change this.")

    g = torch.Generator()
    g.manual_seed(seed)

    device = get_device(cfg)
    print("Device:", device)

    wandb_enabled = bool(cfg.get("wandb", {}).get("enable", False))
    if wandb_enabled and wandb is None:
        raise RuntimeError(
            "wandb.enable=true but the 'wandb' package is not installed. "
            "Install it (pip install wandb) or set wandb.enable=false."
        )

    wandb_run = None
    if wandb_enabled:
        wandb_run = wandb.init(
            project=cfg["wandb"]["project"],
            name=cfg["wandb"].get("name", cfg["run"].get("name", "curve_mil")),
            group=cfg["wandb"].get("group"),
            job_type=cfg["wandb"].get("job_type"),
            tags=cfg["wandb"].get("tags", []),
            config=cfg,
            allow_val_change=True,
        )
        run_id = wandb_run.id

        # ========== Define metrics for proper W&B charting & sweep tracking ==========
        wandb.define_metric("epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        wandb.define_metric("train/loss_epoch", step_metric="epoch")
        wandb.define_metric("train/lr_epoch_end", step_metric="epoch")
        wandb.define_metric("train/alpha_epoch_end", step_metric="epoch")

        # A sweep agent supplies dotted keys (e.g. "optim.lr"). The merged result is
        # the effective config and is what gets recorded in provenance.
        sweep_overrides = {k: v for k, v in dict(wandb.config).items() if "." in k}
        cfg = apply_wandb_overrides(cfg, dict(wandb.config))
        if sweep_overrides:
            print("[W&B sweep overrides applied]")
            for k, v in sweep_overrides.items():
                print(f"  {k} = {v}")
        else:
            print("[W&B] no dotted sweep overrides; config is the YAML as written")
    else:
        sweep_overrides = {}
        print("[W&B] disabled; running from the config file only")

    # Create run-specific checkpoint directory
    ckpt_dir = out_dir / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    taus = np.array(cfg["train"]["taus"], dtype=np.float32)
    taus_t = torch.tensor(taus, dtype=torch.float32, device=device)

    # ========== Read-out arm ==========
    # Defaults to the reported model, so a config that says nothing about a head
    # trains exactly what it trained before. Every other value selects an arm of
    # the read-out ablation; the arm decides what is predicted, in which
    # coordinate system, and therefore which loss and which selection metric.
    # See docs/ablations.md.
    spec = head_spec(str(cfg["model"].get("head", SHARED_MIL)))
    targets = spec.targets
    selection_metric = str(
        cfg["train"].get(
            "selection_metric",
            "val/crps_ef" if spec.is_ef_only else "val/crps_norm",
        )
    )
    print(f"[read-out] {spec.name} — {spec.description}")
    print(f"[read-out] targets={targets} normalisation={spec.normalisation} "
          f"ordering_guaranteed={spec.ordering_guaranteed} selection={selection_metric}")

    # Applied by the dataset to the normalised targets that reach the loss.
    noise_cfg = resolve_noise_config(cfg.get("labels", {}))

    if noise_cfg.enable:
        level = cfg.get("labels", {}).get("noise", {}).get("level", "explicit")
        print(f"[Label noise] level={level} | "
              f"edv_sigma={noise_cfg.edv_sigma_ml:.1f} | "
              f"esv_sigma={noise_cfg.esv_sigma_ml:.1f} | "
              f"rho={noise_cfg.rho}")
    else:
        print("[Label noise] Disabled")

    # ---- Data ----
    npz_dir = repo_root / cfg["data"]["npz_dir"]
    manifest_rel = cfg["data"].get("manifest")
    if not manifest_rel:
        raise ValueError(
            "config data.manifest is required (path to an explicit manifest CSV). "
            "Build one with scripts/build_manifest.py; see DATA_AND_MODEL_AVAILABILITY.md."
        )
    manifest_path = repo_root / manifest_rel
    if not npz_dir.exists():
        raise FileNotFoundError(f"Missing npz_dir: {npz_dir}")

    fold = cfg["data"].get("fold", None)
    fold = None if fold is None else int(fold)

    max_train = cfg["data"].get("max_train_files", None)
    max_val = cfg["data"].get("max_val_files", None)

    train_manifest = load_manifest(
        manifest_path, split="TRAIN", fold=fold, require_labels=True, max_rows=max_train
    )
    val_manifest = load_manifest(
        manifest_path, split="VAL", fold=fold, require_labels=True, max_rows=max_val
    )

    # Normalisation statistics and the selection metric come from these rows, so
    # an overlap between them would bias checkpoint selection.
    overlap = set(train_manifest.stems) & set(val_manifest.stems)
    if overlap:
        raise RuntimeError(
            f"TRAIN and VAL selections from {manifest_path.name} share "
            f"{len(overlap)} record(s) (e.g. {sorted(overlap)[:5]}). "
            "Check the manifest's split/fold definition."
        )

    print(
        f"[manifest] {manifest_path.name} sha256={train_manifest.sha256[:12]}... "
        f"fold={fold} TRAIN={train_manifest.n_rows} VAL={val_manifest.n_rows}"
    )

    df_train = train_manifest.rows.rename(
        columns={"edv_ml": "EDV", "esv_ml": "ESV"}
    ).copy()

    # Optional: randomly subsample training split for learning-curve experiment
    subsample_n = cfg["data"].get("subsample_n", None)
    if subsample_n is not None:
        subsample_n = int(subsample_n)
        subsample_seed = int(cfg["data"].get("subsample_seed", 0))
        if subsample_n < len(df_train):
            df_train = df_train.sample(n=subsample_n, random_state=subsample_seed).reset_index(drop=True)
            print(f"[Subsample] Training split subsampled to {len(df_train)} studies "
                  f"(seed={subsample_seed})")
        else:
            print(f"[Subsample] subsample_n={subsample_n} >= train size {len(df_train)}, using full set")

    edv_train = df_train["EDV"].values.astype(np.float32)
    esv_train = df_train["ESV"].values.astype(np.float32)

    # The coordinate the arm predicts in. For the reported model this is the
    # single mean and standard deviation fitted to EDV and ESV together, which
    # is what puts both outputs on one scale; an independent-head arm fits one
    # per volume, and an EF arm fits one on the EF fractions. The payload keys
    # are chosen so the existing evaluator's norms loader already reads them.
    norms = TargetNorms.fit(edv_train, esv_train, mode=spec.normalisation)
    vol_norm = norms.edv  # retained for the messages and provenance below
    print(f"[norms] mode={norms.mode} "
          f"EDV mu={norms.edv.mean:.2f} sd={norms.edv.std:.2f} | "
          f"ESV mu={norms.esv.mean:.2f} sd={norms.esv.std:.2f}"
          + (f" | EF mu={norms.ef.mean:.4f} sd={norms.ef.std:.4f}" if norms.ef else ""))

    torch.save(norms.payload(), out_dir / "checkpoints" / "norms.pt")
    
    # Augmentation
    aug_level = cfg["train"].get("augmentation", None)
    augmentation = get_augmentation(aug_level)
    if augmentation is not None:
        print(f"[Augmentation] Using: {aug_level}")
    else:
        print("[Augmentation] Disabled")

    # ===== Dataset instantiation with temporal sampling & augmentation =====
    # The learning-curve subsample narrows the loaded TRAIN selection in memory, so
    # the manifest hash in provenance still refers to the file on disk;
    # subsample_n is recorded alongside it.
    train_selection = train_manifest
    if subsample_n is not None and subsample_n < train_manifest.n_rows:
        train_selection = replace(
            train_manifest,
            rows=df_train.rename(columns={"EDV": "edv_ml", "ESV": "esv_ml"}).reset_index(drop=True),
        )

    train_ds = EchoNetFineTuneDataset(
        npz_dir=npz_dir,
        manifest=train_selection,
        split="TRAIN",
        vol_norm_edv=norms.edv,
        vol_norm_esv=norms.esv,
        mode="random",  # Random temporal sampling for diversity
        label_noise_cfg=noise_cfg,
        augmentation=augmentation,
        seed=seed,
    )

    val_ds = EchoNetFineTuneDataset(
        npz_dir=npz_dir,
        manifest=val_manifest,
        split="VAL",
        vol_norm_edv=norms.edv,
        vol_norm_esv=norms.esv,
        mode="middle",  # Center temporal sampling for validation
        label_noise_cfg=None,  # VAL targets stay unperturbed
        augmentation=None,
        seed=seed,
    )

    if not train_ds.noise_active and noise_cfg.enable:
        raise RuntimeError(
            "Label noise is enabled in the config but inactive on the TRAIN dataset; "
            "training would proceed on unperturbed targets."
        )

    dl_train = torch.utils.data.DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
        drop_last=True,
        generator=g,
    )
    dl_val = torch.utils.data.DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
        drop_last=False,
    )

    # Model
    #
    # build_readout_model returns EchoVerseViViTQuantileCurveMIL itself for the
    # default head, so the reported configuration constructs the same object it
    # always did.
    mcfg = cfg["model"]
    model = build_readout_model(
        head=spec.name,
        tubelet=tuple(mcfg.get("tubelet", (2, 8, 8))),
        input_shape=tuple(mcfg.get("input_shape", (1, 32, 112, 112))),
        enc_dim=int(mcfg.get("enc_dim", 768)),
        enc_depth=int(mcfg.get("enc_depth", 12)),
        enc_heads=int(mcfg.get("enc_heads", 12)),
        enc_mlp=int(mcfg.get("enc_mlp", 3072)),
        enc_dropout=float(mcfg.get("enc_dropout", 0.1)),
        enc_attn_dropout=float(mcfg.get("enc_attn_dropout", 0.1)),
        enc_mlp_dropout=float(mcfg.get("enc_mlp_dropout", 0.1)),
        enc_resid_dropout=float(mcfg.get("enc_resid_dropout", 0.1)),
        enc_droplayer=float(mcfg.get("enc_droplayer", 0.0)),
        head_hidden=int(mcfg.get("head_hidden", 512)),
        head_dropout=float(mcfg.get("head_dropout", 0.1)),
        num_quantiles=int(mcfg.get("num_quantiles", len(taus))),
        alpha_init=float(mcfg.get("alpha_init", 2.0)),
        return_pool_weights=bool(mcfg.get("return_pool_weights", True)),
    ).to(device)

    assert model.num_quantiles == len(taus), f"Model Q={model.num_quantiles} but taus has {len(taus)}"

    # ========== Checkpoint Loading (Phase-aware) ==========
    phase = int(cfg["train"].get("phase", 1))
    
    source_ckpt_path = None
    encoder_ckpt_meta = {}

    if phase == 1:
        # Load an encoder-only checkpoint from MAE pretraining, via
        # echoverse_mae.utils.checkpointing. Full MAE checkpoints are rejected;
        # convert them with scripts/export_encoder_checkpoint.py.
        pre_ckpt = cfg["run"].get("pretrained_encoder_ckpt", None)
        if pre_ckpt:
            ckpt_path = (repo_root / pre_ckpt).resolve()
            source_ckpt_path = ckpt_path
            print(f"[Phase 1] Loading encoder checkpoint: {ckpt_path}")
            encoder_ckpt_meta = load_encoder_checkpoint(
                ckpt_path, model.encoder_module, strict=True
            )
            if encoder_ckpt_meta:
                print(f"[Phase 1] Encoder checkpoint provenance: {encoder_ckpt_meta}")
        else:
            print("[Phase 1] No pretrained encoder checkpoint - training from scratch")
        
        # Freeze encoder, train only heads. "Head" is everything outside
        # encoder_module, so an ablation arm's differently-named head is
        # trainable without this needing to know its submodule names.
        head_names = set(head_parameter_names(model))
        for name, p in model.named_parameters():
            p.requires_grad = name in head_names
        if not head_names:
            raise RuntimeError(
                f"read-out {spec.name} exposes no parameters outside encoder_module; "
                "Phase 1 would train nothing."
            )
        print(f"[Phase 1] Encoder FROZEN, {len(head_names)} head tensors trainable")
    
    else:
        # Phase 2: FULL FINETUNING with Layer-wise LR Decay (LLRD)
        # No longer use block unfreezing - train entire model with LLRD
        pre_ckpt = cfg["run"].get("pretrained_encoder_ckpt", None)
        if pre_ckpt:
            ckpt_path = (repo_root / pre_ckpt).resolve()
            source_ckpt_path = ckpt_path
            print(f"[Phase {phase}] Loading full model checkpoint: {ckpt_path}")

            blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            print(f"[Phase {phase}] Checkpoint keys: {list(blob.keys())}")

            # Phase >= 2 resumes the same downstream architecture, so an
            # encoder-only file would leave the MIL heads at initialisation.
            if "encoder" in blob and "model" not in blob:
                raise RuntimeError(
                    f"{ckpt_path.name} is an encoder-only checkpoint, but phase {phase} "
                    "resumes a full model (encoder + MIL heads). Point "
                    "run.pretrained_encoder_ckpt at the Phase-1 checkpoint, or run "
                    "phase 1 first."
                )
            state = blob["model"] if "model" in blob else blob

            msg = model.load_state_dict(state, strict=False)
            unexpected = msg.unexpected_keys
            missing = [k for k in msg.missing_keys if k != "alpha"]
            if unexpected:
                raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:10]}")
            if missing:
                raise RuntimeError(f"Missing keys in checkpoint (excluding alpha): {missing[:10]}")
            print(f"[Phase {phase}] Model loaded ({len(state)} keys, alpha_missing={'alpha' in msg.missing_keys})")
        else:
            print(f"[Phase {phase}] No checkpoint - training from scratch (not recommended)")
        
        # Phase 2: UNFREEZE EVERYTHING for LLRD training
        for p in model.parameters():
            p.requires_grad = True
        print(f"[Phase {phase}] All parameters unfrozen for LLRD fine-tuning")
    
    # ========== Trainable params summary ==========
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[Trainable params] {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.2f}%)")

    # Print which encoder blocks are unfrozen
    if hasattr(model, "encoder_module"):
        trainable_blocks = []
        for i, blk in enumerate(model.encoder_module.encoder):
            any_train = any(p.requires_grad for p in blk.parameters())
            if any_train:
                trainable_blocks.append(i)
        if trainable_blocks:
            print(f"[Unfrozen encoder blocks] {trainable_blocks}")
        else:
            print("[Unfrozen encoder blocks] None (all frozen)")

    # ========== Gradient Accumulation ==========
    grad_accum_steps = int(cfg["train"].get("gradient_accumulation_steps", 1))
    batch_size = int(cfg["train"]["batch_size"])
    effective_batch_size = batch_size * grad_accum_steps
    print(f"[Batch Size] Actual: {batch_size}, Accumulation: {grad_accum_steps}x, Effective: {effective_batch_size}")

    # ========== Optimizer Setup (Phase-dependent) ==========
    lr = float(cfg["optim"]["lr"])
    weight_decay = float(cfg["optim"].get("weight_decay", 0.01))
    eps = float(cfg["optim"].get("eps", 1e-8))
    betas = tuple(cfg["optim"].get("betas", (0.9, 0.999)))
    
    if phase == 1:
        # Phase 1: Simple split LR (encoder frozen, so only heads trainable)
        head_params = []
        enc_params  = []

        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("encoder_module."):
                enc_params.append(p)
            else:
                head_params.append(p)

        encoder_lr = float(cfg["optim"].get("encoder_lr", lr * 0.1))
        
        param_groups = [
            {"params": head_params, "lr": lr, "weight_decay": weight_decay},
            {"params": enc_params,  "lr": encoder_lr, "weight_decay": weight_decay},
        ]
        print(f"[Phase 1 Optimizer] head_lr={lr:.2e}, encoder_lr={encoder_lr:.2e}")
        
    else:
        # Phase 2: Layer-wise LR Decay (LLRD)
        llrd_decay = float(cfg["optim"].get("llrd_decay", 0.75))
        param_groups = get_param_groups_llrd(
            model=model,
            base_lr=lr,
            decay=llrd_decay,
            weight_decay=weight_decay,
            no_decay_bias_norm=True,
        )

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=betas,
        eps=eps,
    )

    epochs = int(cfg["train"]["epochs"])
    batches_per_epoch = len(dl_train)
    optimizer_steps_per_epoch = batches_per_epoch // grad_accum_steps
    total_optimizer_steps = epochs * optimizer_steps_per_epoch

    scfg = cfg.get("schedule", {})
    warmup_steps = scfg.get("warmup_steps", None)
    warmup_ratio = scfg.get("warmup_ratio", None)

    if warmup_ratio is not None:
        warmup_steps = int(float(warmup_ratio) * total_optimizer_steps)
    warmup_steps = int(warmup_steps) if warmup_steps is not None else int(0.05 * total_optimizer_steps)

    sched = WarmupCosineLR(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        max_steps=total_optimizer_steps,
        base_lr=lr,
        min_lr=float(scfg.get("min_lr", 1e-6)),
    )
    print(f"[schedule] total_optimizer_steps={total_optimizer_steps} warmup_steps={warmup_steps} warmup_frac={warmup_steps/total_optimizer_steps:.4f}")

    use_amp = bool(cfg["train"].get("amp", cfg["train"].get("use_amp", True))) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Regularizer weights
    reg = cfg.get("regularizers", {})
    w_cross = float(reg.get("quantile_crossing_weight", 0.0))

    # ========== Alpha schedule config ==========
    mil_cfg = cfg.get("mil", {})
    alpha_cfg = mil_cfg.get("alpha", {})
    alpha_start = float(alpha_cfg.get("start", 1.0))
    alpha_end = float(alpha_cfg.get("end", 12.0))
    alpha_warmup_frac = float(alpha_cfg.get("warmup_frac", 0.3))
    alpha_mode = str(alpha_cfg.get("mode", "cosine"))

    # ========== Smoothness config ==========
    smooth_cfg = mil_cfg.get("smooth", {})
    smooth_enable = bool(smooth_cfg.get("enable", False))
    lambda_smooth = float(smooth_cfg.get("lambda_smooth", 0.0))

    # ========== Selector logging flag ==========
    log_selector = bool(mil_cfg.get("log_selector", False))

    log_every = int(cfg.get("wandb", {}).get("log_every_steps", 25))
    best = float("inf")
    best_epoch = None
    global_step = 0

    # Per-epoch metric history, written to disk after every epoch. evaluate()
    # computes nine validation metrics; without this only two reach stdout, and
    # the rest would be recoverable only from W&B.
    metrics_history: list[dict] = []

    med_idx = int(np.where(np.isclose(taus, 0.5))[0][0])

    print("[MIL config]")
    print(f"  alpha: start={alpha_start}, end={alpha_end}, warmup_frac={alpha_warmup_frac}, mode={alpha_mode}")
    print(f"  smoothness: enable={smooth_enable}, lambda={lambda_smooth}")
    print(f"  log_selector: {log_selector}")

    # ========== Run provenance ==========
    # Written before the first epoch so an interrupted run is still attributable.
    # effective_config is the config after sweep overrides.
    provenance = (
        RunProvenance(stage=f"finetune_phase{phase}", seed=seed, effective_config=cfg)
        .with_dataset(train_ds.manifest_provenance)
        .with_checkpoint(source_ckpt_path, role="source_checkpoint")
        .add(
            phase=phase,
            wandb_run_id=run_id if wandb_enabled else None,
            wandb_sweep_overrides=sweep_overrides,
            n_train_rows=len(train_ds),
            n_val_rows=len(val_ds),
            val_split=val_manifest.provenance(),
            subsample_n=subsample_n,
            selection_metric=selection_metric,
            source_checkpoint_meta=encoder_ckpt_meta,
            vol_norm={"mean": float(vol_norm.mean), "std": float(vol_norm.std)},
            trainable_params=int(n_trainable),
            total_params=int(n_total),
            # Which arm of the read-out ablation this is, and what its structure
            # does and does not give it. Recorded on every run, so the reported
            # configuration says "shared_mil" rather than saying nothing.
            readout={
                "head": spec.name,
                "targets": spec.targets,
                "token_readout": spec.token_readout,
                "normalisation": spec.normalisation,
                "ordering_guaranteed": spec.ordering_guaranteed,
                "has_selectors": spec.has_selectors,
                "reports_components": spec.reports_components,
                "smoothness_applicable": spec.has_selectors,
                "description": spec.description,
            },
            target_norms=norms.describe(),
            head_params=int(sum(
                p.numel() for n_, p in model.named_parameters()
                if not n_.startswith("encoder_module.")
            )),
        )
    )
    provenance_path = provenance.write(ckpt_dir)
    print(f"[provenance] {provenance_path}")

    optimizer_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n = 0

        for batch_idx, (video, y, stem) in enumerate(dl_train, start=1):
            global_step += 1
            
            # Gradient accumulation boundaries
            is_accum_start = ((batch_idx - 1) % grad_accum_steps == 0)
            is_accum_end = (batch_idx % grad_accum_steps == 0) or (batch_idx == len(dl_train))
            
            video = video.to(device, non_blocking=True)

            # Targets are the dataset's normalised fields, which label noise
            # perturbs. Re-encoding y["edv"]/y["esv"] here would discard the
            # perturbation. Pinned by tests/test_label_noise_reaches_loss.py.
            edv_t = y["edv_norm"].to(device, non_blocking=True).float()
            esv_t = y["esv_norm"].to(device, non_blocking=True).float()

            # An EF arm's target is not one the dataset carries, so it is
            # derived from the raw millilitre labels and normalised here. Label
            # noise is not applied to it: the perturbation kernel is defined on
            # the volume pair, and pushing it through a ratio would give a
            # different noise model than the volume arms receive. Every arm of
            # the read-out ablation runs with noise off.
            if targets == "ef":
                if noise_cfg.enable:
                    raise RuntimeError(
                        "label noise is not defined for the EF read-out arm; "
                        "set labels.noise.enable=false"
                    )
                ef_np = ef_fraction(y["edv"].numpy(), y["esv"].numpy())
                if not np.all(np.isfinite(ef_np)):
                    raise RuntimeError(
                        "non-finite EF target in a training batch (EDV at or below zero)"
                    )
                ef_t = torch.from_numpy(
                    norms.ef.encode(ef_np).astype(np.float32)  # type: ignore[union-attr]
                ).to(device, non_blocking=True)

            # ========== Update alpha per step (based on optimizer steps) ==========
            # Alpha schedule based on optimizer steps, not micro-batch steps
            a = alpha_schedule(
                step=optimizer_step + 1,
                total_steps=total_optimizer_steps,
                start=alpha_start,
                end=alpha_end,
                warmup_frac=alpha_warmup_frac,
                mode=alpha_mode,
            )
            if hasattr(model, "set_alpha"):
                model.set_alpha(a)
            elif hasattr(model, "alpha"):
                model.alpha.fill_(float(a))
            else:
                raise RuntimeError(f"Model {type(model).__name__} has no alpha setting mechanism")

            if is_accum_start:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                out = model(video)

                # Base loss: the same pinball objective either way, over
                # whichever quantities the arm predicts.
                if targets == "ef":
                    loss = pinball_loss(out["ef_q"], ef_t, taus_t)
                else:
                    loss = multi_target_pinball(out["edv_q"], out["esv_q"], edv_t, esv_t, taus_t)

                # ========== Smoothness on median curve ==========
                # Only defined where a latent value sequence exists. An arm
                # without one is not silently given a different regulariser;
                # run_provenance records that it ran without this term.
                if smooth_enable and lambda_smooth > 0.0 and "v_q" in out:
                    v_q = out["v_q"]  # (B, Q, T)
                    v50 = v_q[:, med_idx, :]  # (B, T)
                    loss = loss + lambda_smooth * smoothness_l2_d1(v50)

                if w_cross > 0.0:
                    # Applied to the latent sequence where there is one, matching
                    # the reported model, and otherwise to the arm's own output
                    # quantiles so that every arm is discouraged from crossing.
                    if "v_q" in out:
                        loss = loss + w_cross * quantile_crossing_penalty(out["v_q"])
                    else:
                        for key in ("edv_q", "esv_q", "ef_q"):
                            if key in out:
                                loss = loss + w_cross * quantile_crossing_penalty(out[key])

                # Scale loss by gradient accumulation steps
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if is_accum_end:
                grad_clip = cfg["train"].get("grad_clip", None)
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))

                scaler.step(optimizer)
                scaler.update()
                optimizer_step += 1
                sched.step(optimizer_step)

            # Running loss is unscaled
            running += float(loss.detach().cpu()) * grad_accum_steps * video.size(0)
            n += video.size(0)

            if wandb_run is not None and is_accum_end and (optimizer_step % log_every == 0):
                logs = {
                    "train/loss_step": float(loss.detach().cpu()) * grad_accum_steps,  # unscaled loss
                    "train/lr": float(optimizer.param_groups[0]["lr"]),
                    "train/alpha": float(a),
                    "train/optimizer_step": optimizer_step,
                }

                # ========== Log selector entropy ==========
                if log_selector and "w_ed" in out and "w_es" in out:
                    w_ed = out["w_ed"]  # (B, Q, T)
                    w_es = out["w_es"]  # (B, Q, T)
                    
                    # Entropy of median selector
                    w_ed50 = w_ed[:, med_idx, :]  # (B, T)
                    w_es50 = w_es[:, med_idx, :]  # (B, T)
                    
                    h_ed = entropy_selector(w_ed50)
                    h_es = entropy_selector(w_es50)

                    t_ed = int(torch.argmax(w_ed50, dim=-1).float().mean().round().item())  # rough batch summary
                    t_es = int(torch.argmax(w_es50, dim=-1).float().mean().round().item())

                    logs["train/t_ed_argmax50_mean"] = t_ed
                    logs["train/t_es_argmax50_mean"] = t_es
                    
                    logs["train/entropy_w_ed50"] = float(h_ed.detach().cpu())
                    logs["train/entropy_w_es50"] = float(h_es.detach().cpu())

                wandb_log(wandb_run, logs, step=optimizer_step)

        train_loss = running / max(1, n)
        metrics = evaluate(model, dl_val, taus, norms, device, targets=targets)
        if selection_metric not in metrics:
            raise RuntimeError(
                f"selection metric {selection_metric!r} is not produced for read-out "
                f"{spec.name} (targets={targets}). Available: {sorted(metrics)}"
            )
        print(
            f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
            f"{selection_metric} {metrics[selection_metric]:.5f} | "
            f"val EF MAE {metrics['val/ef_mae']:.5f} | "
            f"α={a:.3f} | LR={optimizer.param_groups[0]['lr']:.2e}"
        )

        epoch_record = {
            "epoch": int(epoch),
            "train/loss_epoch": float(train_loss),
            "train/lr_epoch_end": float(optimizer.param_groups[0]["lr"]),
            "train/alpha_epoch_end": float(a),
            "train/optimizer_step": int(optimizer_step),
            **{k: float(v) for k, v in metrics.items()},
        }
        metrics_history.append(epoch_record)
        write_metrics_history(ckpt_dir, metrics_history)

        if wandb_run is not None:
            wandb_run.log(epoch_record)

        if metrics[selection_metric] < best:
            best = metrics[selection_metric]
            best_epoch = int(epoch)
            if targets == "ef":
                print(
                    f"  val EF MAE {metrics['val/ef_mae']:.5f} | "
                    f"CRPS EF {metrics['val/crps_ef']:.5f} | "
                    "(no component volumes: this arm does not predict them)"
                )
            else:
                print(
                    f"  val EDV MAE {metrics['val/edv_mae_ml']:.3f} mL | "
                    f"ESV MAE {metrics['val/esv_mae_ml']:.3f} mL | "
                    f"EF MAE {metrics['val/ef_mae']:.5f} | "
                    f"CRPS EDV {metrics['val/crps_edv_ml']:.3f} mL | "
                    f"CRPS ESV {metrics['val/crps_esv_ml']:.3f} mL"
                )
            # Fixed name — overwrites previous best to avoid per-epoch file accumulation
            best_path = ckpt_dir / "best_finetune.pt"
            save_checkpoint(best_path, epoch, optimizer_step, best, model, optimizer, cfg)
            torch.save(norms.payload(), ckpt_dir / "norms.pt")
            print(f"Saved BEST (epoch {epoch}, {selection_metric} {best:.5f}):", best_path)

    final_path = ckpt_dir / "final_finetune.pt"
    save_checkpoint(final_path, epochs, optimizer_step, best, model, optimizer, cfg)
    torch.save(norms.payload(), ckpt_dir / "norms.pt")
    print("Saved FINAL:", final_path)

    # Rewritten now that the selected checkpoint exists, so the record carries the
    # hash of the weights a downstream phase consumes.
    best_ckpt = ckpt_dir / "best_finetune.pt"
    best_record = next((r for r in metrics_history if r["epoch"] == best_epoch), None)
    provenance.add(
        best_epoch=best_epoch,
        # The value of whatever this arm was selected on, under a name that
        # does not assert which metric that was.
        best_selection_metric=selection_metric,
        best_selection_value=float(best),
        best_epoch_metrics=best_record,
        epochs_run=epochs,
        optimizer_steps=optimizer_step,
        metrics_history=metrics_history,
    ).with_checkpoint(best_ckpt if best_ckpt.exists() else None, role="selected_checkpoint")
    if selection_metric == "val/crps_norm":
        # Historical field name, kept so records written before the read-out
        # ablation and after it can be read by the same code.
        provenance.add(best_val_crps_norm=float(best))
    provenance.with_checkpoint(final_path, role="final_checkpoint")
    provenance.write(ckpt_dir)

    if wandb_run is not None:
        # ========== Update summary for sweep dashboard visibility ==========
        # val/selection_best is the arm-agnostic key a sweep should optimise:
        # it is whichever metric this arm was actually selected on. The two
        # crps_norm keys are what the existing sweep configs name, and are
        # written only when that is in fact the selection metric.
        wandb_run.summary["val/selection_best"] = best
        wandb_run.summary["val/selection_metric"] = selection_metric
        if selection_metric == "val/crps_norm":
            wandb_run.summary["val/crps_norm"] = best
            wandb_run.summary["val/crps_norm_best"] = best
        wandb_run.finish()

    return float(best)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--subsample_n", type=int, default=None,
        help="Randomly subsample training split to this many samples (for learning-curve experiment). "
             "Applied after CSV split filtering, before norm fitting.",
    )
    parser.add_argument(
        "--subsample_seed", type=int, default=0,
        help="RNG seed for training-split subsampling (independent of model seed).",
    )
    parser.add_argument(
        "--wandb_tag", dest="wandb_tags", action="append", default=[],
        metavar="TAG",
        help="Append a W&B tag. Repeatable. Use this rather than --set for tags: "
             "--set casts to a scalar, so a list-valued key would arrive as a "
             "string and W&B would iterate its characters.",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="KEY=VALUE",
        help="Override a nested YAML config value using dot notation (e.g. run.out_dir=outputs/foo). "
             "Can be specified multiple times.",
    )
    args = parser.parse_args()

    repo_root = resolve_repo_root()
    cfg_path = (repo_root / args.config).resolve()
    cfg = load_cfg(cfg_path)

    cfg = apply_cli_overrides(cfg, args.overrides, args.wandb_tags)

    # Inject subsample config so train_with_cfg can act on it
    if args.subsample_n is not None:
        cfg.setdefault("data", {})
        cfg["data"]["subsample_n"] = args.subsample_n
        cfg["data"]["subsample_seed"] = args.subsample_seed

    train_with_cfg(cfg)


if __name__ == "__main__":
    main()