# Checkpoint lineage

This document records the chain of checkpoints behind the reported EchoVerse
model: the uniform-90 encoder, Phase 1 (frozen encoder) and Phase 2
(layer-wise learning-rate decay, LLRD), with the data partition, configuration,
selection and SHA-256 of each stage, and how the fine-tuning hyperparameters
were chosen. Values are transcribed from each run's `run_provenance.json`.

No checkpoint is distributed with this repository; see
[DATA_AND_MODEL_AVAILABILITY.md](../DATA_AND_MODEL_AVAILABILITY.md#model-weights).
Earlier development checkpoints exist in the authors' archive and are not part
of this release.

## Summary

| Stage | Run | Selected | Validation approximate CRPS | SHA-256 (training-time file) |
|---|---|---|---|---|
| Pretrained encoder, uniform 90% masking | — | final epoch (800) | — | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` |
| Phase 1, frozen encoder | `v5t1w2vk` | epoch 10 of 20 | 0.18989 | `505ef4ade1874138db8c545af54e375b72de7b8fce4bfb1c52b0f40c62182926` |
| Phase 2, LLRD | `olm10c4l` | epoch 5 of 5 | 0.17061 | `1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc` |
| Volume normalisation (`norms.pt`) | — | — | — | `14a06a587a630df8317e56951d50014524630fd7e18ad43f28bdc1e11934ee66` |
| EchoNet-Dynamic manifest (`echonet_labelled.csv`) | — | — | — | `aa947265b33fbcd73420bc7c761a9e0dfcdeabfc61f4d8697fbf7b1929891e9e` |

Run identifiers are Weights & Biases run IDs and name the checkpoint
directories. The validation metric is the normalised approximate CRPS
(`val/crps_norm`) on EchoNet-Dynamic VAL (1,288 studies), evaluated once per
epoch; the epoch with the lowest value is kept.

All three stages share:

| Property | Value |
|---|---|
| Training data | EchoNet-Dynamic TRAIN, 7,464 studies; VAL 1,288 for selection and monitoring; TEST not read |
| Manifest | `echonet_labelled.csv`, 10,029 rows, SHA-256 `aa947265…891e9e` (rebuilt exactly by `scripts/build_manifest.py`; see [REPRODUCIBILITY.md](../REPRODUCIBILITY.md#echonet-dynamic-preparation)) |
| Seed | 42 |
| Environment | `torch 2.10.0.dev20251208+cu128`, CUDA 12.8, one NVIDIA RTX 5090, cuDNN autotuning on |
| Label perturbation | Off (`dataset.label_noise_enabled: false`) |

## Stage 1: pretrained encoder

| Property | Value |
|---|---|
| Configuration | [`configs/pretrain/uniform_90.yaml`](../configs/pretrain/uniform_90.yaml) |
| Objective | Masked autoencoder, masked MSE on [0, 1]-scaled intensities, no per-patch normalisation |
| Masking | Uniform random tube masking, ratio 0.9 (`masking_strategy: uniform_random`) |
| Architecture | ViT-B encoder (12 layers, 768 dimensions, 12 heads, MLP 3072), tubelet 2 × 8 × 8; decoder 4 layers, 384 dimensions (pretraining only) |
| Optimisation | AdamW (β = 0.9, 0.95), learning rate 6 × 10⁻⁴, weight decay 0.05, 10,000 warm-up steps, cosine decay to 10⁻⁶, batch 16, mixed precision |
| Budget | 800 epochs, 372,800 optimiser steps |
| Data | `data.pretrain_split: TRAIN` (7,464 studies); `monitor_split: VAL` for reconstruction monitoring |
| Artefact | `final_encoder_only.pt`, 340,672,364 bytes, 147 encoder tensors |
| SHA-256 | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` |

The checkpoint metadata records `mask_ratio: 0.9`, `masking_strategy:
uniform_random`, `epoch: 800`, `pretrain_split: TRAIN` and the manifest hash
above, and Phase 1 records the same encoder hash as its source checkpoint.

## Stage 2: Phase 1 (frozen encoder)

| Property | Value |
|---|---|
| Configuration | [`configs/release/phase1_selected.yaml`](../configs/release/phase1_selected.yaml) |
| Run | `v5t1w2vk` |
| Initialisation | Stage 1 encoder, frozen |
| Trainable parameters | 660,485 of 85,814,789 (shared-volume quantile MIL head) |
| Schedule | 20 epochs, all run; α annealed from 1 to 12 over the first 30% (cosine) |
| Selected | Epoch 10, `val/crps_norm` = 0.1898921730236815 |
| Artefact | `best_finetune.pt`, 348,614,771 bytes |
| SHA-256 | `505ef4ade1874138db8c545af54e375b72de7b8fce4bfb1c52b0f40c62182926` |
| Normalisation | `norms.pt`, mean 67.2925 mL, s.d. 47.6907 mL, fitted on TRAIN |

## Stage 3: Phase 2 (LLRD), the reported model

| Property | Value |
|---|---|
| Configuration | [`configs/release/phase2_selected.yaml`](../configs/release/phase2_selected.yaml) |
| Run | `olm10c4l` |
| Initialisation | Stage 2 checkpoint loaded as a full model (encoder and head); all parameters unfrozen |
| Trainable parameters | 85,814,789 of 85,814,789 |
| Schedule | 5 epochs; α fixed at 12 |
| Selected | Epoch 5, `val/crps_norm` = 0.17061330933415056 |
| Artefact | `best_finetune.pt`, 1,029,979,223 bytes |
| SHA-256 | `1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc` |
| Normalisation | `norms.pt`, refitted on TRAIN; identical to Phase 1 (same SHA-256) |

`norms.pt` (1,313 bytes, SHA-256 `14a06a587a630df8317e56951d50014524630fd7e18ad43f28bdc1e11934ee66`)
must accompany the Phase 2 checkpoint at inference: the head predicts in
normalised units and the evaluator decodes to millilitres with it.

## Supplied weights

The weights package supplies the fine-tuning checkpoints without optimiser
state, which only a resumed training run needs. Removing it changes the file
hash but no model tensor and no other stored key. Each supplied checkpoint is
accompanied by a `best_finetune.pt.slim.json` recording both hashes:

| File | Training-time SHA-256 | Supplied SHA-256 |
|---|---|---|
| `encoder/final_encoder_only.pt` | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` | unchanged |
| `phase1/best_finetune.pt` | `505ef4ade1874138db8c545af54e375b72de7b8fce4bfb1c52b0f40c62182926` | `d3ace611dc1e920099dfdb3ff52826ea00b87eba74052a9532f1713b65ea7718` |
| `phase2/best_finetune.pt` | `1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc` | `b91d319702d0c36c5cfd273f94ee5f92004264b6b678e1fcfbfe7a505e51a4904` |
| `phase*/norms.pt` | `14a06a587a630df8317e56951d50014524630fd7e18ad43f28bdc1e11934ee66` | unchanged |

## Hyperparameter selection

The fine-tuning hyperparameters were chosen with Bayesian Weights & Biases
sweeps whose objective is the best-epoch validation approximate CRPS
(`val/crps_norm_best`) on EchoNet-Dynamic VAL; no external-cohort quantity
entered the objective. The sweeps were run during development on an earlier
encoder of the same architecture, and the reported runs apply the selected
values unchanged to the uniform-90 encoder. The release configurations are the
effective configurations recorded in each run's provenance, so they, not the
sweep definitions or the canonical `configs/finetune_curve_mil_phase{1,2}.yaml`,
describe what was trained.

A sweep agent passes dotted overrides through `scripts/sweep_finetune.py`, which
merges them into the base configuration; the trainer records the merged
configuration and the overrides in `run_provenance.json`.

```bash
wandb sweep configs/sweeps/sweep_phase1_full.yaml
wandb agent <entity>/<project>/<sweep_id>
```

**Phase 1** ([`configs/sweeps/sweep_phase1_full.yaml`](../configs/sweeps/sweep_phase1_full.yaml)):

| Parameter | Search space | Reported value |
|---|---|---|
| `optim.lr` | log-uniform [1 × 10⁻⁴, 5 × 10⁻⁴] | 2.6726 × 10⁻⁴ |
| `optim.weight_decay` | {0.01, 0.05} | 0.05 |
| `model.head_hidden` | {256, 512} | 512 |
| `model.head_dropout` | {0.0, 0.1, 0.2, 0.3} | 0.2 |
| `mil.alpha.end` | {8, 12, 16} | 12 |
| `mil.alpha.warmup_frac` | {0.2, 0.3, 0.5} | 0.3 |
| `train.augmentation` | {none, light} | light |
| `labels.noise.level` | {off, mild, medium, high} | off (see below) |
| Fixed | — | 20 epochs, batch 16, warm-up ratio 0.05, smoothness weight 10⁻⁴ |

**Phase 2** ([`configs/sweeps/sweep_phase2_llrd.yaml`](../configs/sweeps/sweep_phase2_llrd.yaml)):

| Parameter | Search space | Reported value |
|---|---|---|
| `optim.lr` | log-uniform [3 × 10⁻⁵, 2 × 10⁻⁴] | 1.8956 × 10⁻⁴ |
| `optim.llrd_decay` | {0.65, 0.75, 0.85} | 0.85 |
| `optim.weight_decay` | {0.01, 0.05, 0.1} | 0.1 |
| `train.epochs` | {5, 10, 15} | 5 |
| `schedule.warmup_ratio` | {0.05, 0.10} | 0.1 |
| `mil.smooth.lambda_smooth` | {10⁻⁴, 3 × 10⁻⁴, 10⁻³} | 10⁻³ |
| Fixed | — | α = 12, augmentation light, batch 16 |

The Phase 1 search space includes `labels.noise.level`. In the training code
used for the sweeps the label perturbation did not reach the loss, so that
dimension had no effect on the objective and the noise level is not a selected
hyperparameter. The reported runs trained on unperturbed EDV and ESV, and every
released training configuration sets `labels.noise.level: off`.

Selector sharpness was examined separately (a Phase 1 sweep over α_end with
three seeds per value, and an inference-only sweep); the reported model keeps
α = 12. See [inference_and_uncertainty.md](inference_and_uncertainty.md).

## Encoders of the masking and initialisation comparisons

The masking comparison pretrains the same architecture under the same
configuration, TRAIN split, seed and budget, changing only the masking strategy
and ratio ([`configs/pretrain/`](../configs/pretrain/)). The initialisation
comparison adds a randomly initialised encoder and two converted VideoMAE-Base
checkpoints. The manuscript's *motion-r* encoders are the `flow_r` arms below, and its
*uniform-r* encoders the `uniform_r` arms. The probe suite and the encoder pointing game identify encoders by
arm name; this table maps each arm to its encoder file.

| Arm | Encoder | SHA-256 of `final_encoder_only.pt` |
|---|---|---|
| `uniform_50` | Uniform random masking, 50% | `d24340a2ddfdee25d06578c201bafe5c8fe0b8756eeaf30304264e5f823d4dbe` |
| `uniform_75` | Uniform random masking, 75% | `68e0e4b976511c079540af14403a02e5292110ceb845d09db60559a84ca8c8bd` |
| `uniform_90` | Uniform random masking, 90% (reported) | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` |
| `uniform_95` | Uniform random masking, 95% | `0968e0f70f0d2747f8af6a26ae4b99944336e6fb5f75d4607218f04a4f5859f1` |
| `flow_50` | Motion-guided (optical-flow) masking, 50% | `674be3c239a5b6ca1d9f7f9061baccc44aca907007530e186eed81e39cbbe77c` |
| `flow_75` | Motion-guided (optical-flow) masking, 75% | `62a92f44966c5ff88b6876b9efa1cd9406e6225779dab2dadc4026d351c81fd3` |
| `flow_90` | Motion-guided (optical-flow) masking, 90% | `3af0f558ed18c20a1e0ee3a8bc85d572b69f8005d29ee1e71f898bd042e198dc` |
| `random_init` | Untrained EchoVerse encoder | `1c949ff9a9792726ff62b139dc2fa71592a3b956d1bc75760b51fa94d6262bdd` |
| `videomae_base_k400_full` | VideoMAE-Base, Kinetics-400, converted | `7a5e119de29ff8b4530b1f54c224b606cb114bef06ae45c1c1bbd1d0e9556390` |
| `videomae_base_ssv2_full` | VideoMAE-Base, Something-Something V2, converted | `ae97a59abe7049c47e2b99c67dbca9a8a014ae4f6d8390f92312549b0d7bdef6` |

The pretrained arms are written to
`outputs/pretrain/<arm>/checkpoints/final_encoder_only.pt`, the baseline
arms to `outputs/baseline_encoders/<arm>/final_encoder_only.pt`
(`scripts/export_baseline_encoders.py`). Only the `uniform_90` encoder is part of
the weights package. See [ablations.md](ablations.md) and
[probe_suite_design.md](probe_suite_design.md).

## Phase 3: external adaptation

Phase 3 (nested, patient-disjoint external adaptation) starts each of five outer
folds from the Stage 3 checkpoint and fine-tunes on MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI
with [`configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml`](../configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml)
(biplane target) or
[`configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml`](../configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml)
(A4C target), refitting the volume normalisation on each fold's TRAIN partition.
These runs used `torch 2.11.0+cu130`. Each fold's provenance records the
Stage 3 hash as its source checkpoint. The fold checkpoints are derived from
credentialed data and are not distributed. Procedure:
[phase3_adaptation.md](phase3_adaptation.md).

## Verifying a checkpoint

```bash
sha256sum final_encoder_only.pt best_finetune.pt norms.pt
```

Compare against the training-time hashes above, or, for files from the weights
package, against its `SHA256SUMS` and the supplied hashes in
[Supplied weights](#supplied-weights). A retrained checkpoint has its own hash;
compare its `run_provenance.json` (manifest hash, selected epoch, validation
approximate CRPS) instead.
