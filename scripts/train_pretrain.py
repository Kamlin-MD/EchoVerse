import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
import yaml

# Optional: set wandb.enable=false to run without an account or network.
try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None

# --- repo imports ---
# Resolve `echoverse_mae` from this repository's src/ before anything installed
# site-wide. An editable install elsewhere on the machine would otherwise shadow
# it, and the run would quietly execute a different copy of the code than the
# one this checkout records in its provenance.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

from echoverse_mae.data.pretrain_dataset import EchoNetPretrainDataset
from echoverse_mae.data.augmentation import get_augmentation_pretrain
from echoverse_mae.models.mae import EchoVerseMAE
from echoverse_mae.utils.seed import set_global_seed
from echoverse_mae.utils.lr_schedules import WarmupCosineLR
from echoverse_mae.utils.checkpointing import (
    save_checkpoint,
    save_encoder_only_checkpoint,
)
from echoverse_mae.viz.pretrain_viz import make_recon_panel_from_debug
from echoverse_mae.data.manifest import load_manifest
from echoverse_mae.utils.provenance import RunProvenance


def resolve_repo_root() -> Path:
    # scripts/train_pretrain.py -> repo root is one level up
    return Path(__file__).resolve().parents[1]


def load_cfg(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device(cfg: dict) -> torch.device:
    req = cfg["run"].get("device", "cuda")
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def eval_fixed_and_log(model, video_fixed, flow_fixed, stem_fixed, epoch, cfg, wandb_run, device, global_step):
    """
    Evaluate model on fixed validation sample with deterministic masking.
    
    Creates comprehensive 6-row diagnostic panel showing:
        - Ground truth, Composite (GT+Pred), Raw prediction, Mask overlay
        - Motion scores (why tokens were masked)
        - Flow magnitude (raw masking signal)
    
    Args:
        model: EchoVerseMAE model
        video_fixed: (1, 1, 32, 112, 112) fixed video clip
        flow_fixed: (1, 32, 112, 112) fixed flow clip
        stem_fixed: str - video filename stem for logging
        epoch: int - current epoch
        cfg: dict - config
        wandb_run: wandb.Run or None
        device: torch device
        global_step: int - current global step for logging
    
    Returns:
        loss: float - reconstruction loss
        gt: (32, 112, 112) ground truth numpy array
        pred: (32, 112, 112) prediction numpy array
        mask: (32, 112, 112) binary mask numpy array
    """
    model.eval()
    use_amp = bool(cfg["train"].get("use_amp", True)) and device.type == "cuda"

    # Use deterministic masking for reproducible validation
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss, debug = model(
            video_fixed, 
            flow_fixed,
            score_noise_std=0.0,  # Deterministic for validation
            mask_ratio=None       # Use model's default
        )

    # Create comprehensive panel with all diagnostic rows enabled
    every = int(cfg.get("viz", {}).get("every", 4))
    panel = make_recon_panel_from_debug(
        video=video_fixed,
        debug=debug,
        flow_clip=flow_fixed,      # ← Enable flow visualization
        every=every,
        show_raw_pred=True,        # ← Enable raw prediction row
        PT=model.PT, PH=model.PH, PW=model.PW,  # ← Use model's tubelet params
        sample_idx=0
    )

    if wandb_run is not None:
        wandb_run.log({
            "val/fixed_loss": float(loss.detach().cpu()),
            "val/fixed_recon": wandb.Image(panel, caption=f"Fixed: {stem_fixed} | Epoch {epoch}"),
            "val/epoch": epoch,
        }, step=global_step)

    # Extract tensors for return (needed for NPZ export)
    gt = video_fixed[0, 0].detach().cpu().numpy()      # (32, 112, 112)
    pred = debug["pred_video"][0, 0].detach().cpu().numpy()
    mask = debug["mask_up"][0, 0].detach().cpu().numpy()

    return float(loss.detach().cpu()), gt, pred, mask  # ← Return 4-tuple


@torch.no_grad()
def eval_random_and_log(model, val_loader, epoch, cfg, wandb_run, device, global_step):
    """
    Evaluate model on random validation sample with deterministic masking.
    
    Creates comprehensive 6-row diagnostic panel to show model generalization
    across diverse cardiac cycles and anatomical views.
    
    Args:
        model: EchoVerseMAE model
        val_loader: Validation DataLoader (mode="middle")
        epoch: int - current epoch
        cfg: dict - config
        wandb_run: wandb.Run or None
        device: torch device
        global_step: int - current global step for logging
    
    Returns:
        loss: float - reconstruction loss on random sample
        gt: (32, 112, 112) ground truth numpy array
        pred: (32, 112, 112) prediction numpy array
        mask: (32, 112, 112) binary mask numpy array
    """
    model.eval()
    use_amp = bool(cfg["train"].get("use_amp", True)) and device.type == "cuda"

    # Sample one random batch
    video, flow_clip, meta = next(iter(val_loader))
    video = video.to(device, non_blocking=True)
    flow_clip = flow_clip.to(device, non_blocking=True)
    
    # Use first sample in batch
    video_sample = video[0:1]
    flow_sample = flow_clip[0:1]
    stem_sample = meta["stem"][0] if isinstance(meta["stem"], list) else str(meta["stem"][0])

    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss, debug = model(
            video_sample,
            flow_sample,
            score_noise_std=0.0,
            mask_ratio=None
        )

    # Create comprehensive panel with all diagnostic rows enabled
    every = int(cfg.get("viz", {}).get("every", 4))
    panel = make_recon_panel_from_debug(
        video=video_sample,
        debug=debug,
        flow_clip=flow_sample,    
        every=every,
        show_raw_pred=True,      
        PT=model.PT, PH=model.PH, PW=model.PW,
        sample_idx=0
    )

    if wandb_run is not None:
        wandb_run.log({
            "val/random_loss": float(loss.detach().cpu()),
            "val/random_recon": wandb.Image(panel, caption=f"Random: {stem_sample} | Epoch {epoch}"),
            "val/epoch": epoch,
        }, step=global_step)

    # Extract tensors for return
    gt = video_sample[0, 0].detach().cpu().numpy()
    pred = debug["pred_video"][0, 0].detach().cpu().numpy()
    mask = debug["mask_up"][0, 0].detach().cpu().numpy()

    return float(loss.detach().cpu()), gt, pred, mask, stem_sample 


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    repo_root = resolve_repo_root()
    cfg_path = (repo_root / args.config).resolve()
    cfg = load_cfg(cfg_path)

    # checkpoint
    ckpt_cfg = cfg.get("checkpoints", {})
    save_full_every = int(ckpt_cfg.get("save_full_every_epochs", 10))
    save_enc_every  = int(ckpt_cfg.get("save_encoder_every_epochs", 10))

    # output dir
    out_dir = repo_root / cfg["run"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "exports").mkdir(parents=True, exist_ok=True)

    # seed
    seed = int(cfg["run"].get("seed", 42))
    deterministic = bool(cfg["run"].get("deterministic", False))
    set_global_seed(seed, deterministic=deterministic)
    if deterministic:
        print("[determinism] cuDNN autotuning off, deterministic kernels requested")
    else:
        print("[determinism] cuDNN autotuning ON; exact numbers are not reproducible "
              "across sessions. Set run.deterministic: true to change this.")

    device = get_device(cfg)
    print("Repo root:", repo_root)
    print("Config:", cfg_path)
    print("Device:", device)

    # W&B (with resume support)
    wandb_run = None
    if cfg.get("wandb", {}).get("enable", False):
        if wandb is None:
            raise RuntimeError(
                "wandb.enable=true but the 'wandb' package is not installed. "
                "Install it (pip install wandb) or set wandb.enable=false."
            )
        wcfg = cfg["wandb"]
        wandb_resume_id = wcfg.get("resume_id", None)
        # Allow operator-side overrides without mutating tracked configs.
        wandb_project = os.environ.get("WANDB_PROJECT", wcfg.get("project", "echoverse-pretraining"))
        wandb_entity = os.environ.get("WANDB_ENTITY", wcfg.get("entity", None))
        wandb_run = wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            name=wcfg.get("name", cfg["run"].get("name", "pretrain")),
            group=wcfg.get("group", None),
            job_type=wcfg.get("job_type", None),
            tags=wcfg.get("tags", []),
            config=cfg,
            id=wandb_resume_id,  # Resume to same run if provided
            resume="must" if wandb_resume_id else None,  # Force resume if ID given
        )

    # data paths
    npz_dir = repo_root / cfg["data"]["npz_dir"]
    flow_dir = repo_root / cfg["data"]["flow_dir"]
    if not npz_dir.exists():
        raise FileNotFoundError(f"Missing npz_dir: {npz_dir}")
    if not flow_dir.exists():
        raise FileNotFoundError(f"Missing flow_dir: {flow_dir}")

    # ---- Pretraining manifest (required) ----
    # data.manifest names the record set; data.pretrain_split optionally narrows it
    # to one split, so a train-only run needs no separate manifest.
    manifest_rel = cfg["data"].get("manifest")
    if not manifest_rel:
        raise ValueError(
            "config data.manifest is required. Build one with:\n"
            "    python scripts/build_manifest.py --npz_dir <dir> --out <manifest.csv>\n"
            "Directory enumeration is not supported."
        )
    manifest_path = repo_root / manifest_rel
    pretrain_split = cfg["data"].get("pretrain_split")  # None => all manifest rows
    pretrain_manifest = load_manifest(
        manifest_path,
        split=pretrain_split,
        require_labels=False,
        max_rows=cfg["data"].get("max_files", None),
    )
    print(
        f"[manifest] {manifest_path.name} sha256={pretrain_manifest.sha256[:12]}... "
        f"split={pretrain_split or 'ALL'} rows={pretrain_manifest.n_rows}"
    )
    if pretrain_split is None:
        print(
            "[manifest] pretrain_split unset: pretraining consumes every record in "
            "this manifest. If it includes the downstream test split, the regime is "
            "transductive (label-free but not test-blind)."
        )

    # --- Augmentation (spatial translation only for pretraining) ---
    use_augmentation = cfg["train"].get("augmentation", False)
    augmentation = get_augmentation_pretrain() if use_augmentation else None
    if augmentation is not None:
        print("[Augmentation] Spatial translation enabled for pretraining")
    else:
        print("[Augmentation] Disabled")

    # --- Gradient Accumulation ---
    grad_accum_steps = int(cfg["train"].get("gradient_accumulation_steps", 1))
    batch_size = int(cfg["train"]["batch_size"])
    effective_batch_size = batch_size * grad_accum_steps
    print(f"[Batch Size] Actual: {batch_size}, Accumulation: {grad_accum_steps}x, Effective: {effective_batch_size}")

    # --- Training dataset (mode="random" for diversity) ---
    train_ds = EchoNetPretrainDataset(
        npz_dir=npz_dir,
        flow_dir=flow_dir,
        manifest=pretrain_manifest,
        mode="random",  # Random temporal sampling each epoch
        augmentation=augmentation,
    )

    train_dl = torch.utils.data.DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=bool(cfg["data"].get("shuffle", True)),
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
        drop_last=True,
    )

    # --- Validation dataset (mode="middle" for reproducibility) ---
    # Reconstruction monitoring set. With no data.monitor_split, the loss is
    # tracked on the training records under deterministic centre sampling, which
    # is a training diagnostic rather than a generalisation estimate.
    monitor_split = cfg["data"].get("monitor_split")
    if monitor_split:
        monitor_manifest = load_manifest(
            manifest_path,
            split=monitor_split,
            require_labels=False,
            max_rows=cfg["data"].get("max_files", None),
        )
        print(f"[manifest] monitor split={monitor_split} rows={monitor_manifest.n_rows}")
    else:
        monitor_manifest = pretrain_manifest
        print("[manifest] monitor split unset -> reconstruction tracked on the training records")

    val_ds = EchoNetPretrainDataset(
        npz_dir=npz_dir,
        flow_dir=flow_dir,
        manifest=monitor_manifest,
        mode="middle",  # Fixed center crop for validation
    )

    val_dl = torch.utils.data.DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,  # Deterministic validation
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
        drop_last=False,
    )

    # model
    mcfg = cfg["model"]
    model = EchoVerseMAE(
        tubelet=tuple(mcfg["tubelet"]),
        mask_ratio=float(mcfg["mask_ratio"]),
        enc_dim=int(mcfg["enc_dim"]),
        enc_depth=int(mcfg["enc_depth"]),
        enc_heads=int(mcfg["enc_heads"]),
        enc_mlp=int(mcfg["enc_mlp"]),
        enc_dropout=float(mcfg["enc_dropout"]),
        enc_attn_dropout=float(mcfg["enc_attn_dropout"]),
        enc_droplayer=float(mcfg["enc_droplayer"]),
        dec_dim=int(mcfg["dec_dim"]),
        dec_depth=int(mcfg["dec_depth"]),
        dec_heads=int(mcfg["dec_heads"]),
        dec_mlp=int(mcfg["dec_mlp"]),
        dec_dropout=float(mcfg["dec_dropout"]),
        dec_attn_dropout=float(mcfg["dec_attn_dropout"]),
        dec_droplayer=float(mcfg["dec_droplayer"]),
        recon_latent=int(mcfg.get("recon_latent", 128)),
        masking_strategy=str(mcfg.get("masking_strategy", "flow_guided")),
    ).to(device)

    # Verify shared encoder is present
    if not hasattr(model, "encoder_module"):
        raise RuntimeError("Missing encoder_module")

    # Written before training so an interrupted run remains attributable.
    provenance = (
        RunProvenance(stage="pretrain", seed=seed, effective_config=cfg)
        .with_dataset(train_ds.manifest_provenance)
        .add(
            pretrain_split=pretrain_split,
            monitor_split=monitor_split,
            pretraining_regime=(
                "transductive (label-free over all manifest records, including any "
                "records used downstream for validation/test)"
                if pretrain_split is None
                else f"split-restricted label-free pretraining on {pretrain_split}"
            ),
            n_train_records=len(train_ds),
            n_monitor_records=len(val_ds),
        )
    )
    provenance_path = provenance.write(out_dir)
    print(f"[provenance] {provenance_path}")
    print(f"✓ MAE initialized with shared encoder (dim={model.enc_dim})")

    # Count parameters
    enc_params = sum(p.numel() for p in model.encoder_module.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    head_params = sum(p.numel() for p in model.deconv.parameters())

    print(f"  Encoder params: {enc_params:,}")
    print(f"  Decoder params: {dec_params:,}")
    print(f"  Head params:    {head_params:,}")
    print(f"  Total:          {sum(p.numel() for p in model.parameters()):,}")

    # optimizer
    ocfg = cfg["optim"]
    lr = float(ocfg["lr"])
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(ocfg["weight_decay"]),
        betas=tuple(ocfg.get("betas", [0.9, 0.95])),
        eps=float(ocfg.get("eps", 1e-8)),
    )

    # LR schedule (step-based, accounting for gradient accumulation)
    scfg = cfg["schedule"]
    batches_per_epoch = len(train_dl)
    optimizer_steps_per_epoch = batches_per_epoch // grad_accum_steps
    total_optimizer_steps = int(cfg["train"]["epochs"]) * optimizer_steps_per_epoch
    warmup_optimizer_steps = int(scfg.get("warmup_steps", 200)) // grad_accum_steps
    
    print(f"[Schedule] Batches/epoch: {batches_per_epoch}, Optimizer steps/epoch: {optimizer_steps_per_epoch}")
    print(f"[Schedule] Total optimizer steps: {total_optimizer_steps}, Warmup steps: {warmup_optimizer_steps}")
    
    sched = WarmupCosineLR(
        optimizer=opt,
        warmup_steps=warmup_optimizer_steps,
        max_steps=total_optimizer_steps,
        base_lr=lr,
        min_lr=float(scfg.get("min_lr", 1e-6)),
    )

    # AMP
    use_amp = bool(cfg["train"].get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # resume?
    resume = cfg["run"].get("resume", None)
    global_step = 0
    start_epoch = 1
    best_loss = float("inf")
    if resume:
        ckpt = torch.load(repo_root / resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        if "scaler" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_loss = float(ckpt.get("best_loss", best_loss))
        sched.step(global_step)
        print(f"Resumed from {resume} at epoch {start_epoch}, step {global_step}, lr={opt.param_groups[0]['lr']:.2e}")

    # --- Fixed validation sample for reproducible tracking ---
    video0, flow0, meta0 = next(iter(val_dl))
    video_fixed = video0[0:1].to(device, non_blocking=True)
    flow_fixed = flow0[0:1].to(device, non_blocking=True)
    stem_fixed = meta0["stem"][0] if isinstance(meta0["stem"], list) else str(meta0["stem"][0])
    
    print("Fixed validation stem:", stem_fixed)
    if wandb_run is not None:
        wandb_run.config.update({"fixed_stem": str(stem_fixed)}, allow_val_change=True)

    # training loop
    epochs = int(cfg["train"]["epochs"])
    log_every = int(cfg["wandb"].get("log_every_steps", 20)) if cfg.get("wandb", {}).get("enable", False) else 50
    grad_clip = cfg["train"].get("grad_clip", None)
    
    # Stochastic masking noise for training
    score_noise_std = float(mcfg.get("score_noise_std", 0.02))
    
    t0 = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        n = 0
        accum_loss = 0.0  # Track accumulated loss for logging

        for batch_idx, (video, flow_clip, meta) in enumerate(train_dl):
            video = video.to(device, non_blocking=True)
            flow_clip = flow_clip.to(device, non_blocking=True)
            
            # Determine if this is start of accumulation window
            is_accum_start = (batch_idx % grad_accum_steps == 0)
            is_accum_end = ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == len(train_dl))
            
            # Zero gradients at start of accumulation window
            if is_accum_start:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                # On-the-fly flow scoring with stochastic masking
                loss, debug = model(
                    video, 
                    flow_clip,
                    score_noise_std=score_noise_std,  # Stochasticity for training
                    mask_ratio=None  # Use model's default
                )
                # Scale loss by accumulation steps for proper gradient averaging
                loss_scaled = loss / grad_accum_steps

            scaler.scale(loss_scaled).backward()
            
            # Track loss (unscaled) for logging
            accum_loss += float(loss.detach().cpu())
            running += float(loss.detach().cpu()) * video.size(0)
            n += video.size(0)

            # Optimizer step at end of accumulation window
            if is_accum_end:
                if grad_clip is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))

                scaler.step(opt)
                scaler.update()
                
                # Update LR schedule (per optimizer step, not per batch)
                global_step += 1
                sched.step(global_step)
                
                # Log to W&B
                if (wandb_run is not None) and (global_step % log_every == 0):
                    dt = time.time() - t0
                    n_accum = (batch_idx % grad_accum_steps) + 1 if (batch_idx + 1) == len(train_dl) else grad_accum_steps
                    avg_accum_loss = accum_loss / n_accum
                    wandb_run.log({
                        "train/loss": avg_accum_loss,
                        "train/lr": opt.param_groups[0]["lr"],
                        "train/step_time_sec": dt / max(global_step, 1),
                        "train/optimizer_step": global_step,
                    }, step=global_step)
                
                accum_loss = 0.0  # Reset for next accumulation window

        epoch_loss = running / max(n, 1)
        print(f"Epoch {epoch}/{epochs} | train_loss={epoch_loss:.4f} | lr={opt.param_groups[0]['lr']:.2e}")

        # --- Validation: Fixed + Random samples ---
        log_recon = cfg.get("wandb", {}).get("log_recon_each_epoch", True)
        recon_every = int(cfg.get("wandb", {}).get("recon_every_epochs", 1))

        if log_recon and (epoch % recon_every == 0):
            # 1. Fixed sample (reproducible tracking across epochs)
            fixed_loss, gt, pred, mask = eval_fixed_and_log(
                model, video_fixed, flow_fixed, stem_fixed, epoch, cfg, wandb_run, device, global_step
            )
            print(f"  └─ Val fixed loss: {fixed_loss:.4f}")

            # 2. Random sample (shows diversity in reconstruction quality)
            if cfg.get("wandb", {}).get("log_random_recon", False):
                random_loss, gt_rand, pred_rand, mask_rand, stem_rand = eval_random_and_log(  # ← 5-tuple
                    model, val_dl, epoch, cfg, wandb_run, device, global_step
                )
                print(f"  └─ Val random loss: {random_loss:.4f}")
                
                # Optional: Export random sample at final epoch
                if epoch == epochs and cfg.get("export_random_final", False):
                    export_path = out_dir / "exports" / f"random_recon_{stem_rand}_epoch{epoch}.npz"
                    np.savez_compressed(
                        export_path,
                        stem=str(stem_rand),
                        epoch=epoch,
                        gt=gt_rand.astype(np.float32),
                        pred=pred_rand.astype(np.float32),
                        mask=mask_rand.astype(np.float32),
                    )
                    print(f"Exported random: {export_path}")

            # Export fixed NPZ at last epoch
            if epoch == epochs:
                export_path = out_dir / "exports" / f"fixed_recon_{stem_fixed}_epoch{epoch}.npz"
                np.savez_compressed(
                    export_path,
                    stem=str(stem_fixed),
                    epoch=epoch,
                    gt=gt.astype(np.float32),
                    pred=pred.astype(np.float32),
                    mask=mask.astype(np.float32),
                )
                print("Exported:", export_path)

        # Always keep a rolling "last" checkpoint (overwrite each epoch)
        last_path = out_dir / "checkpoints" / "last_pretrain.pt"
        save_checkpoint(
            path=last_path,
            epoch=epoch,
            step=global_step,
            best_loss=min(best_loss, epoch_loss),
            model=model,
            optimizer=opt,
            cfg=cfg,
            scaler=scaler,
        )

        # Full checkpoint snapshots every N epochs (optional)
        if (epoch % save_full_every) == 0:
            ckpt_path = out_dir / "checkpoints" / f"pretrain_epoch{epoch}.pt"
            save_checkpoint(
                path=ckpt_path,
                epoch=epoch,
                step=global_step,
                best_loss=min(best_loss, epoch_loss),
                model=model,
                optimizer=opt,
                cfg=cfg,
            )

        # Encoder-only snapshot every N epochs (cheap)
        if (epoch % save_enc_every) == 0:
            enc_path = out_dir / "checkpoints" / f"encoder_only_epoch{epoch}.pt"
            save_encoder_only_checkpoint(
                enc_path,
                model,
                meta={
                    "stage": "pretrain",
                    "epoch": epoch,
                    "step": global_step,
                    "mask_ratio": float(cfg["model"]["mask_ratio"]),
                    "masking_strategy": str(cfg["model"].get("masking_strategy", "flow_guided")),
                    "seed": seed,
                    "manifest_sha256": pretrain_manifest.sha256,
                    "pretrain_split": pretrain_split,
                },
            )

        # Track best (by epoch loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = out_dir / "checkpoints" / "best_pretrain.pt"
            save_checkpoint(
                path=best_path,
                epoch=epoch,
                step=global_step,
                best_loss=best_loss,
                model=model,
                optimizer=opt,
                cfg=cfg,
            )
            print("  └─ Saved BEST checkpoint")

        # Save FINAL explicitly at the last epoch
        if epoch == epochs:
            final_path = out_dir / "checkpoints" / "final_pretrain.pt"
            save_checkpoint(
                path=final_path,
                epoch=epoch,
                step=global_step,
                best_loss=best_loss,
                model=model,
                optimizer=opt,
                cfg=cfg,
            )
            final_enc = out_dir / "checkpoints" / "final_encoder_only.pt"
            save_encoder_only_checkpoint(
                final_enc,
                model,
                meta={
                    "stage": "pretrain",
                    "epoch": epoch,
                    "step": global_step,
                    "final": True,
                    "mask_ratio": float(cfg["model"]["mask_ratio"]),
                    "masking_strategy": str(cfg["model"].get("masking_strategy", "flow_guided")),
                    "seed": seed,
                    "manifest_sha256": pretrain_manifest.sha256,
                    "pretrain_split": pretrain_split,
                },
            )
            print("  └─ Saved FINAL checkpoint")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()