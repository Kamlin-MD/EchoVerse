# Ablations: initialisation, read-out and masking

This document covers the three controlled comparisons that sit beside the
reported model: the initialisation comparison (which encoder weights the
pipeline starts from), the read-out comparison (which head reads the encoder),
and the masking comparison (how the MAE encoder is pretrained). For each it
gives the protocol, the commands, the inputs and outputs, and the design
choices needed to interpret the result. The reported model is the uniform-90
encoder (MAE pretraining with uniform random 90% tube masking) fine-tuned with
the shared-volume quantile MIL head through Phase 1 (frozen encoder) and
Phase 2 (layer-wise learning-rate decay, LLRD).

## Build environments

The reported model was trained on a PyTorch 2.10 nightly build
(`2.10.0.dev20251208+cu128`) that is no longer installable. The ablation arms
were trained on stable builds: the initialisation comparison on
`torch 2.10.0+cu128`, the read-out comparison on `torch 2.11.0+cu130`. Each
runner records the build in every run's `run_provenance.json` and refuses to
mix builds within one queue (`ECHOVERSE_EXPECT_TORCH` overrides the expected
build). For the initialisation comparison, the reported run is therefore the
reference for every contrast, and uniform-90 re-trained inside the ablation
build is reported only as a drift yardstick: its difference from the reported
run bounds build change and run-to-run non-determinism together. See
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for the environment pins.

## Initialisation comparison

### Arms

| arm | encoder weights |
|---|---|
| `uniform_90` | EchoVerse MAE, EchoNet-Dynamic TRAIN, uniform 90% tube masking (the reported encoder) |
| `random_init` | untrained `EchoVerseEncoder`, seed 42 |
| `videomae_base_k400_full` | VideoMAE-Base, Kinetics-400, converted |
| `videomae_base_ssv2_full` | VideoMAE-Base, Something-Something V2, converted |

All arms follow the same phase-specific schedule
(`configs/finetune_curve_mil_phase1.yaml`, `configs/finetune_curve_mil_phase2.yaml`,
seed 42, label noise off), each through its own selected checkpoints: Phase 2
starts from the arm's own Phase 1 winner, and both phases select the epoch with
the lowest validation approximate CRPS. The shared settings come from a search
on this architecture with a frozen echo encoder; they were not re-tuned per
encoder, because per-encoder tuning would mix representation quality with
search budget. A consequence is that the control arms run on a schedule that
was not searched for them; the frozen ridge read-out below is the
schedule-free check.

### Converting the external encoders

VideoMAE weights are published by third parties and are not redistributed.
Fetching needs network access; conversion is offline and deterministic.

```bash
python scripts/fetch_external_encoders.py --only videomae_base_k400 videomae_base_ssv2
python scripts/convert_external_encoders.py --only videomae_base_k400 videomae_base_ssv2
python scripts/export_baseline_encoders.py --all
```

`fetch_external_encoders.py` writes raw base-model state dicts to
`checkpoints/external/`. `convert_external_encoders.py` rewrites them into the
EchoVerse encoder layout at two tiers in `checkpoints/converted/`:
`{name}_blocks_only.pt` (transformer blocks only) and `{name}_full.pt` (blocks
plus a tubelet embedding adapted to one grayscale channel and the target patch
size). The initialisation comparison uses `full`. VideoMAE has no CLS token, so
under `full` transfer the CLS token is initialised; the downstream MIL head
pools chunk embeddings and does not read it. `export_baseline_encoders.py`
materialises `random_init` and the two `full` encoders as native
`echoverse-encoder-only/1` checkpoints in `outputs/baseline_encoders/<arm>/`
with embedded provenance, so every arm travels the same strict-load path
(`--verify_only` re-checks existing exports).

### Running

```bash
bash scripts/run_pretraining_ablation.sh --list
bash scripts/run_pretraining_ablation.sh                        # all arms, all stages
bash scripts/run_pretraining_ablation.sh --stages export,phase1 random_init
```

Stages are `export`, `phase1`, `phase2` and `eval`; finished stages are
skipped on a re-run. Evaluation uses the shared cohort definitions in
`scripts/lib/eval_cohorts.sh` (EchoNet-Dynamic TEST, MIMIC A4C and biplane
zero-shot), each under the entropy top-three and grid middle windows.
Environment overrides: `ECHOVERSE_ABL_FT` (fine-tuning root, default
`outputs/finetune_pretraining_ablation`), `ECHOVERSE_ABL_EVAL` (evaluation
root, default `outputs/eval_pretraining_ablation`), `ECHOVERSE_ABL_ENC`
(exported encoders), `ECHOVERSE_EXPECT_TORCH`, `ECHOVERSE_DISABLE_WANDB`,
`ECHOVERSE_DRY_RUN`, `ECHOVERSE_PYTHON`. The runner reads the reported run's
outputs but never writes to them.

### Summaries

```bash
python scripts/summarise_pretraining_ablation.py --reference published \
    --out outputs/paper/pretraining_ablation_published

python scripts/pretraining_ablation_clustered.py --reference published \
    --out outputs/paper/pretraining_ablation_published/patient_clustered.csv
```

With `--reference published`, every difference is measured against the
reported uniform-90 run (`--reference_finetune_root`, `--reference_eval_root`
locate it), and the in-build re-run appears as its own row, `uniform_90_rerun`.
`--reference rerun` measures against the re-run instead. The summariser
recomputes per-study scores from each `predictions.csv` and checks that their
means reproduce the evaluator's `metrics.json` before reporting an interval
(`--no_check` disables this). It writes `finetune_val.csv` (per arm and phase:
selected validation score and its delta to the reference), `heldout.csv`
(per arm, cohort and window), `paired_differences.csv` (columns `arm`,
`cohort`, `window`, `metric`, `n_paired`, `ref_mean`, `arm_mean`, `delta`,
`ci95_lo`, `ci95_hi`, `p_two_sided`, `favours`; metrics `crps_edv_ml`,
`crps_esv_ml`, `edv_mae_ml`, `esv_mae_ml`, `ef_mae`), `summary.md` and
`summary.json`. Paired intervals there resample studies (`--n_boot 10000`,
`--bootstrap_seed 0`). `pretraining_ablation_clustered.py` recomputes the
external paired differences with whole patients resampled (10,000 resamples,
seed 42), since a MIMIC patient can contribute several studies; its columns are
`arm`, `cohort`, `window`, `metric`, `unit`, `n_studies`, `n_patients`,
`reference_mean`, `arm_mean`, `delta_arm_minus_reference`, `ci95_lo`,
`ci95_hi`.

### Frozen ridge read-out

When a control arm's fine-tuned model predicts nearly the same volume for every
study, two explanations are possible: the frozen features carry no per-study
volume information, or the training schedule does not retain it. A closed-form
ridge regression from mean-pooled frozen chunk embeddings to EDV and ESV
separates them, because it has no schedule, initialisation or local minimum.

```bash
python scripts/encode_frozen_embeddings.py --splits TRAIN VAL TEST --window middle
python scripts/probe_frozen_volume_signal.py --source encoded
```

`encode_frozen_embeddings.py` encodes every study in each split with each frozen
encoder on the evaluator's centred window, using the probe suite's encoder
builder, and writes the probe cache format (`z` [N, chunks, dim], `stems`) to
`outputs/paper/frozen_volume_probe/embeddings/`. `probe_frozen_volume_signal.py`
fits ridge on TRAIN, selects the penalty on a held-in 15% of TRAIN, and
evaluates on VAL and the 1,277 TEST studies. `--source probe_cache` runs the
same fit on the probe suite's phase-annotated cache instead. It writes
`frozen_volume_probe_<source>.csv` with `arm`, `n_fit`, `n_eval`, `cos_dist`
(mean pairwise cosine distance between pooled study embeddings),
`edv_pred_sd`, `edv_r`, `edv_mae`, `edv_vs_const` (MAE minus that of a constant
predictor) and the ESV equivalents, plus a JSON record. Ridge is a floor on
what a representation supports, not a ceiling, and it shows linear
accessibility rather than what the MIL head would reach under another schedule.

### Reference values

From the manuscript: the reported model's validation approximate CRPS is 0.1899
(Phase 1) and 0.1706 (Phase 2). Frozen ridge recovers EDV on TEST at r = 0.810
(uniform-90), 0.620 (K400), 0.584 (SSv2) and 0.489 (random initialisation);
fine-tuned EDV correlations are 0.877, -0.061 and 0.078 for uniform-90, K400
and SSv2. Mean pooled-feature cosine distance is 0.476 for uniform-90.

## Read-out comparison

### Arms

Six read-outs on the same uniform-90 encoder, defined in
`src/echoverse_mae/models/readout_ablation.py`:

| arm | read-out | outputs |
|---|---|---|
| `ef_cls` | EF quantiles from the CLS token | EF only |
| `ef_attn` | EF quantiles from learned temporal attention | EF only |
| `independent_cls` | separate EDV and ESV heads on CLS, separately normalised | EDV, ESV |
| `independent_attn` | separate EDV and ESV attention-pooling heads | EDV, ESV |
| `decoupled_selector` | shared volume-value sequence, ED/ES selector logits from separate heads | EDV, ESV |
| `shared_mil` | the shared-volume quantile MIL head: selector logits are the shared values themselves | EDV, ESV |

In `shared_mil` the ED and ES weights are opposing softmaxes of one value
sequence, so EDV >= ESV holds for every input by construction; no other arm has
that property, and the `enforce_edv_ge_esv` label option is off for every arm.
The arms are not a sequence of pure single-factor changes: the independent
heads also carry more read-out capacity. `decoupled_selector` against
`shared_mil` isolates value-selector coupling.

### Protocol

Every arm, including `shared_mil`, receives its own W&B Bayesian search: eight
Phase 1 and four Phase 2 trials over the same space. The space is the one in
`configs/sweeps/sweep_phase1_full.yaml` and `configs/sweeps/sweep_phase2_llrd.yaml`,
with `labels.noise.level` removed and the Phase 1 learning-rate range widened
to 5e-5 to 1e-3 for all arms. Parameters with no counterpart in an arm
(`mil.alpha.*`, `mil.smooth.*`) are omitted for that arm and nothing replaces
them. `scripts/make_readout_sweep_configs.py` writes each sweep config
(`--arm`, `--phase`, `--out_dir`, `--run_out_dir`, `--epochs`).
`scripts/select_best_trial.py --phase_dir <dir>` picks the winner from the
trials' `run_provenance.json` (lowest value of the selection metric among
finished trials) and writes `selected_trial.json`; it never queries W&B. Volume
arms are selected on validation volume CRPS in millilitres, EF arms on their EF
score. The independent arms normalise each volume separately; `shared_mil` and
`decoupled_selector` share one normalisation; EF arms normalise EF.

Every arm is evaluated on one centred window (`--window middle`), the only
inference policy available to all six; the principal model's entropy top-three
results come from `scripts/eval_curve_mil.py` and are reported separately.
Cohorts are EchoNet VAL, EchoNet TEST and the MIMIC A4C and biplane cohorts,
all zero-shot.

```bash
bash scripts/run_readout_ablation.sh --list
bash scripts/run_readout_ablation.sh                           # every arm and stage
bash scripts/run_readout_ablation.sh --stages sweep1,select1 independent_attn
```

Stages are `sweep1`, `select1`, `sweep2`, `select2`, `eval` and
`eval_entropy` (selector arms only, under the entropy protocol). Overrides
include `ECHOVERSE_RA_FT`, `ECHOVERSE_RA_EVAL`, `ECHOVERSE_RA_SWEEPS`,
`ECHOVERSE_RA_ENCODER`, `ECHOVERSE_RA_P1_TRIALS` (8), `ECHOVERSE_RA_P2_TRIALS`
(4), `ECHOVERSE_RA_P1_EPOCHS` (12), `ECHOVERSE_RA_P2_EPOCHS` (5),
`ECHOVERSE_RA_SWEEP` (`bayes`, or `off` for one run per arm without W&B),
`ECHOVERSE_RA_WINDOW` (`middle`) and `ECHOVERSE_EXPECT_TORCH`.

`scripts/eval_readout_arms.py` scores one arm on one cohort and writes
`predictions.csv` and `metrics.json`: structural validity counts (EDV below
ESV, non-positive volumes, EF outside [0, 1)), CRPS, WIS, MAE, signed bias,
interval coverage and width, and EF coverage and width over `--rho_sweep`. For
volume arms the EF distribution is derived through the Gaussian copula
(rho = 0.8, the earlier working value, 2,000 samples; the reported model uses
the VAL-selected 0.82, see `docs/inference_and_uncertainty.md`); for EF arms it is fitted directly, so it needs no
dependence assumption.

### Summaries

```bash
python scripts/summarise_readout_ablation.py \
    --finetune_root outputs/finetune_readout_ablation \
    --eval_root     outputs/eval_readout_ablation \
    --out           outputs/paper/readout_ablation

python scripts/analyse_clinical_utility.py \
    --eval_root outputs/eval_readout_ablation \
    --out       outputs/paper/readout_clinical
```

`summarise_readout_ablation.py` writes `searches.csv` (trial counts, epoch
budgets and winning hyperparameters per arm), `heldout.csv`,
`paired_differences.csv` (each arm against `shared_mil` per cohort, metrics
`ef_mae`, `ef_crps`, `crps_edv_ml`, `crps_esv_ml`, `edv_mae_ml`, `esv_mae_ml`),
`ef_rho_sweep.csv` with an `ef_distribution_source` column, `entropy_protocol.csv`,
`summary.md` and `summary.json`. Paired intervals use 10,000 paired
study-level bootstrap resamples (`--n_boot 10000`, `--bootstrap_seed 0`),
including on MIMIC; whether each paired interval excludes zero is unchanged
under 2,000 patient-clustered resamples.

`analyse_clinical_utility.py` fits each arm's mean EF error on VAL
(`--val_cohort`), subtracts it unchanged on every other cohort, and writes EF
MAE and bias before and after the offset (`ef_offset.csv`, `summary.md`,
`summary.json`). This additive offset is a diagnostic of systematic bias, not
part of the principal model. Reference values: `shared_mil` EF MAE 5.63 to
4.78 pp on EchoNet TEST and 9.50 to 8.28 pp on MIMIC biplane.

### Reference values

From the manuscript, native predictions on the centred window against the
biplane reference: `shared_mil` EDV and ESV MAE 39.86 mL and 16.98 mL, the
lowest of the four component read-outs, and EF MAE 9.50 pp, the highest.

## Masking comparison

Seven echo-specific encoders were pretrained on EchoNet-Dynamic TRAIN: uniform
random tube masking at 50%, 75%, 90% and 95%, and masking weighted towards
high-motion tubelets by TV-L1 optical-flow magnitude at 50%, 75% and 90%
(`configs/pretrain/{uniform,flow}_{50,75,90}.yaml`,
`configs/pretrain/uniform_95.yaml`; `masking_strategy` is `uniform_random` or
`flow_guided`). The motion-guided arms read per-study optical-flow sidecars produced by
`scripts/compute_flow_raw.py`. All arms reconstruct [0,1]-scaled intensities
without per-patch normalisation (masked MSE).

```bash
bash scripts/run_pretrain_grid.sh                     # all seven encoders
bash scripts/run_finetune_pair.sh                     # uniform_90 and flow_75, Phases 1 and 2
bash scripts/run_matched_pair_chain.sh                # uniform_75 and flow_90, Phases 1 and 2

# Phase 1 only, for the Fig. 2 downstream column (uniform_50, then flow_50)
python scripts/train_finetune_curve_mil.py --config configs/finetune_curve_mil_phase1.yaml \
    --set run.out_dir=outputs/finetune_matched/uniform_50/phase1 \
    --set run.pretrained_encoder_ckpt=outputs/pretrain/uniform_50/checkpoints/final_encoder_only.pt
```

The 50% arms are taken through Phase 1 only (validation nCRPS 0.2269 for
uniform-50, 0.2203 for motion-50), which is the quantity Fig. 2 reports.

`run_pretrain_grid.sh` calls `scripts/train_pretrain.py --config` for each
encoder. The fine-tuning chains apply the reported Phase 1 and Phase 2 settings
unchanged to each encoder, which yields strategy-matched comparisons at 75% and
90% and ratio-matched comparisons within each strategy. The frozen probe
suite read alongside these runs is a qualitative representation profile, not a
selection rule ([probe_suite_design.md](probe_suite_design.md)). Masking
weighted by optical flow was compared and did not outperform uniform masking
for volume estimation; the reported encoder is uniform-90. The `flow_75`
encoder can also be carried through Phase 3
([phase3_adaptation.md](phase3_adaptation.md)).
