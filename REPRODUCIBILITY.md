# Reproducibility

This document describes how to reproduce the reported EchoVerse model and its
evaluations at three levels, what each level requires, and what cannot be
reproduced from this repository.

| Level | What is reproduced | Requires |
|---|---|---|
| A. Exact-checkpoint inference | Predictions and metrics of the reported model | Weights (on request) and preprocessed clips |
| B. Published evaluation | EchoNet-Dynamic TEST, MIMIC zero-shot, nested Phase 3 adaptation, inference-time analyses | Level A inputs, both datasets, the data preparation chain |
| C. Training replication | Pretraining, Phase 1 and Phase 2 from scratch | EchoNet-Dynamic and one CUDA GPU |

Commands are run from the repository root. Paths under `data/`, `manifests/`
and `outputs/` are the default locations the scripts and runners expect; they
are created locally.

## Environment

| Lockfile | Role |
|---|---|
| `requirements-lock.txt` | Reference environment: Python 3.12, `torch 2.10.0+cu128` (stable) from the PyTorch CUDA 12.8 index. Install target. |
| `requirements-lock-published.txt` | Environment in which the reported model was trained, `torch 2.10.0.dev20251208+cu128`. Provenance only; that nightly build is no longer distributed. |

Install PyTorch from the CUDA 12.8 index, then `pip install -r
requirements-lock.txt`, then the package ([README.md](README.md#installation)).
The lockfile was produced by installing this package with all extras into a
clean environment; the full test suite passes in it. Use pip only: a conda install of any
package that depends on `pytorch` can replace the pip-installed stack.

Builds recorded in `run_provenance.json` for each stage:

| Runs | PyTorch build |
|---|---|
| Pretraining, Phase 1, Phase 2 of the reported model | `2.10.0.dev20251208+cu128` |
| Initialisation comparison ([docs/ablations.md](docs/ablations.md)) | `2.10.0+cu128` |
| Read-out comparison and nested Phase 3 | `2.11.0+cu130` |

All reported runs used one NVIDIA RTX 5090.

## Level A: exact-checkpoint inference

Requires the weights folder (see
[DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md#model-weights))
and EchoNet-Dynamic preprocessed and manifested as in Level B. Verify the folder
with `sha256sum -c SHA256SUMS` inside it, then:

```bash
W=<weights folder>/phase2
python scripts/eval_curve_mil.py \
    --ckpt "$W/best_finetune.pt" --norms "$W/norms.pt" \
    --npz_dir data/echonet_dynamic_npz \
    --manifest manifests/echonet_labelled.csv \
    --split TEST --out_dir outputs/eval/echonet_test_entropy \
    --batch_size 16 --num_workers 6 \
    --window entropy --entropy_position_stride 16 --entropy_top_k 3
```

For unlabelled clips add `--inference_only`; `--split` is then optional and no
cohort metrics are computed. The output schema is described in
[docs/inference_and_uncertainty.md](docs/inference_and_uncertainty.md#output-schema).

The supplied fine-tuning checkpoints omit optimiser state, so their file hashes
differ from the training-time hashes recorded in provenance; the mapping is in
[docs/checkpoint_lineage.md](docs/checkpoint_lineage.md#supplied-weights).

**Reference values** (manuscript; EchoNet-Dynamic TEST, 1,277 studies, entropy
top-three): EDV MAE 15.82 mL (95% CI 14.93–16.71), ESV MAE 8.41 mL
(7.91–8.94), EF MAE 4.60 pp (4.38–4.82), EF correlation 0.887, EF bias
−1.99 pp. In `metrics.json`, `edv_mae_ml` and `esv_mae_ml` are in mL, `ef_mae`
is a fraction (multiply by 100) and `ef_bias_pp` is in percentage points. The
manuscript intervals come from separate bootstrap analyses, not from the
evaluator's own bias intervals.

## Level B: published evaluation

### EchoNet-Dynamic preparation

Obtain EchoNet-Dynamic, install the preprocessing extra and EchoROI
([docs/preprocessing.md](docs/preprocessing.md#2-stage-1--region-of-interest-and-de-identification-echoroi)),
then:

```bash
pip install -e ".[preprocess]"

python scripts/preprocess_to_npz.py \
    --source avi \
    --input_dir  data/echonet_dynamic/Videos \
    --output_dir data/echonet_dynamic_npz \
    --roi_onnx   models/echoroi_unified.onnx \
    --num_workers 8 \
    --write_manifest manifests/preprocessed.csv

python scripts/build_manifest.py \
    --npz_dir data/echonet_dynamic_npz \
    --labels  data/echonet_dynamic/FileList.csv \
    --out     manifests/echonet_labelled.csv

# Annotation-derived inputs for the temporal and attention analyses
# (scripts/run_paper_analysis.sh); built from the EchoNet-Dynamic CSVs alone.
python scripts/build_ed_es_labels.py \
    --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
    --filelist        data/echonet_dynamic/FileList.csv \
    --out             data/echonet_dynamic/echonet_ed_es_with_filelist.csv
python scripts/build_tracing_masks.py \
    --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
    --filelist        data/echonet_dynamic/FileList.csv \
    --out_dir         data/echonet_dynamic_probe_masks_npz
```

The manifest holds 10,029 labelled studies (TRAIN 7,464, VAL 1,288, TEST 1,277)
sorted by record key. Built this way over the full preprocessed set, its SHA-256
is `aa947265b33fbcd73420bc7c761a9e0dfcdeabfc61f4d8697fbf7b1929891e9e`, the value
recorded by every reported EchoNet run. The manifest depends only on the record
keys and labels, so this hash also checks a preparation made with the public
EchoROI model.

### MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI preparation

The external dataset ships ROI-applied 256 × 256 clips, so only resizing and
normalisation remain. The patient key comes from the MIMIC-IV-ECHO record list
(`echo-record-list.csv`), and is replaced by a salted one-way hash when the
manifest is built. Use one salt for every MIMIC manifest.

```bash
EXT=<dataset folder>    # FileList_BP.csv, FileList_A4C.csv, npz/
python scripts/preprocess_to_npz.py \
    --source npz --no_roi \
    --input_dir  "$EXT/npz" \
    --output_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz

for CONV in BP A4C; do
  python scripts/build_mimic_labels.py \
      --filelist    "$EXT/FileList_${CONV}.csv" \
      --record_list <MIMIC-IV-ECHO folder>/echo-record-list.csv \
      --out         "$EXT/FileList_${CONV}_subject.csv"
done
```

Then, for each convention (`bp` with `FileList_BP_subject.csv`, `a4c` with
`FileList_A4C_subject.csv`), a labelled manifest for adaptation and a zero-shot
manifest for evaluation:

```bash
python scripts/build_manifest.py \
    --npz_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz \
    --labels  "$EXT/FileList_BP_subject.csv" \
    --group_col subject_id --hash_group_ids --group_salt "<salt>" \
    --assign_split TRAIN --require_labels --min_frames 32 \
    --out manifests/mimic_bp_labelled.csv

python scripts/build_manifest.py \
    --npz_dir data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz \
    --labels  "$EXT/FileList_BP_subject.csv" \
    --group_col subject_id --hash_group_ids --group_salt "<salt>" \
    --assign_split TEST --require_labels --min_frames 32 \
    --out manifests/mimic_bp_zeroshot.csv
```

Outer folds and nested manifests (patient-disjoint TRAIN, VAL and TEST within
each outer fold; the A4C arm copies the biplane partitions row for row):

```bash
python scripts/generate_cv_folds.py \
    --manifest manifests/mimic_bp_labelled.csv \
    --out      manifests/mimic_bp_folds.csv \
    --n_folds 5 --n_bins 10 --seed 42
python scripts/generate_cv_folds.py \
    --manifest manifests/mimic_a4c_labelled.csv \
    --out      manifests/mimic_a4c_folds.csv \
    --n_folds 5 --n_bins 10 --seed 42

python scripts/generate_nested_cv_manifests.py \
    --manifest manifests/mimic_bp_folds.csv \
    --out_dir  manifests/mimic_bp_nested \
    --val_frac 0.2 --n_bins 10 --seed 42
python scripts/generate_nested_cv_manifests.py \
    --manifest manifests/mimic_a4c_folds.csv \
    --out_dir  manifests/mimic_a4c_nested \
    --partitions_from manifests/mimic_bp_nested
```

Each step writes a JSON sidecar recording fold level and patient overlap. The
design is described in [docs/phase3_adaptation.md](docs/phase3_adaptation.md).

### Running the evaluations

The runners look for the reported Phase 2 checkpoint at
`outputs/finetune/uniform_90/phase2/checkpoints/<run>/`
(`best_finetune.pt` and `norms.pt`). Copy the supplied `phase2/` files there,
or point `ECHOVERSE_FT_OUT` at another root with the same layout. Every runner
accepts `--list` and honours `ECHOVERSE_DRY_RUN=1`, and skips completed stages
on a re-run.

| Runner | Produces | Documentation |
|---|---|---|
| `bash scripts/run_eval_pair.sh uniform_90` | EchoNet TEST, MIMIC A4C and biplane zero-shot, each under entropy top-three and grid middle | [docs/inference_and_uncertainty.md](docs/inference_and_uncertainty.md), [docs/distribution_shift_bias.md](docs/distribution_shift_bias.md) |
| `bash scripts/run_mimic_adapt_nested.sh uniform_90` | Phase 3 (nested, patient-disjoint external adaptation), biplane target; `ECHOVERSE_ADAPT_TARGET=a4c` for the A4C target | [docs/phase3_adaptation.md](docs/phase3_adaptation.md) |
| `bash scripts/run_paper_analysis.sh` | Latent volume-time curves, temporal localisation, cycle pairs, window-shift equivariance, encoder pointing game | [docs/temporal_analyses.md](docs/temporal_analyses.md), [docs/interpretability.md](docs/interpretability.md) |
| `bash scripts/run_volume_time_consilience.sh` | Full-clip trajectory against EchoNet-Dynamic segmented LV area, ED/ES event timing, inference-stride replay (needs the third-party EchoNet-Dynamic segmentation weights) | [docs/temporal_analyses.md](docs/temporal_analyses.md#full-clip-trajectory-against-segmented-lv-area) |

Summaries:

```bash
python scripts/summarise_eval_pair.py --root outputs/eval
python scripts/summarise_nested_adaptation.py \
    --root outputs/mimic_adapt_nested \
    --out_json outputs/mimic_adapt_nested/summary.json
```

The `gsa_pretrain` stage of `run_paper_analysis.sh` compares ten encoders and
needs each of them (Level C and [docs/ablations.md](docs/ablations.md)); only
the uniform-90 encoder is part of the weights package. The initialisation,
read-out and masking comparisons are described in
[docs/ablations.md](docs/ablations.md), and the probe suite in
[docs/probe_suite_design.md](docs/probe_suite_design.md).

**Reference values** (manuscript; MIMIC biplane, 1,018 studies, 781 patients):
zero-shot EF MAE 8.17 pp; after nested biplane adaptation EF MAE 7.49 pp and
AUC (reference EF below 50%) 0.864. Further reference values are listed in each
analysis document.

**Expected runtimes** on one RTX 5090: nested Phase 3 about 13 minutes per
outer fold; the stages of `run_paper_analysis.sh` about 12, 6, 6, 11 and 80
minutes (`--list` prints them).
`run_volume_time_consilience.sh` takes about two hours, almost all of it in
the two dense-window cache stages.

### Validation-selected settings

Two analyses select settings on EchoNet-Dynamic VAL and apply them unchanged to
TEST. The stitching is selected on the 1,142 VAL studies evaluable at every
frame stride, and the copula correlation on all 1,288.

**Full-clip trajectory and event timing.** `run_volume_time_consilience.sh`
runs six stages: `seg`, `cache_val`, `cache_test`, `eval`, `event_timing` and
`inference_stride`. The `eval` stage stitches the window trajectories onto each
clip's frame axis and selects the stitching on VAL; the `event_timing` stage
selects the prominence floor of the ED/ES detector on VAL. The third-party
segmentation weights must be in place first
([docs/temporal_analyses.md](docs/temporal_analyses.md#reference-a-second-model-not-ground-truth)).

```bash
bash scripts/run_volume_time_consilience.sh
python -m pytest tests/test_stitch.py tests/test_volume_time_frozen.py -q
```

The second command checks the analysis code, and the selections in the new
outputs, against `configs/analysis/volume_time_consilience.frozen.json`.

**EF copula correlation.** The correlation that joins the EDV and ESV quantiles
into the EF interval is the VAL argmin of the EF CRPS. The selection reads
stored predictions and needs no GPU. `run_eval_pair.sh` scores held-out cohorts
only, so the VAL predictions are produced separately:

```bash
W=<weights folder>/phase2
python scripts/eval_curve_mil.py \
    --ckpt "$W/best_finetune.pt" --norms "$W/norms.pt" \
    --npz_dir data/echonet_dynamic_npz \
    --manifest manifests/echonet_labelled.csv \
    --split VAL --out_dir outputs/eval/uniform_90/echonet_val_entropy \
    --batch_size 16 --num_workers 6 \
    --window entropy --entropy_position_stride 16 --entropy_top_k 3

python scripts/analyse_copula_rho.py \
    --cohort val=outputs/eval/uniform_90/echonet_val_entropy/predictions.csv \
    --cohort test=outputs/eval/uniform_90/echonet_test_entropy/predictions.csv \
    --select val --out outputs/paper/copula_rho
```

Pass the cohorts explicitly: the script's default paths are those of the
development runs. Only the cohort named by `--select` chooses the correlation;
the others are scored as diagnostics. The volume quantiles do not depend on it,
so the VAL predictions can be produced with any `--rho`.

| Setting | Value selected on VAL | TEST reference value |
|---|---|---|
| Trajectory stitching | frame stride 1, window step 4, mean | median per-study r with segmented LV area 0.923 (1,264 studies) |
| Point-value stitching | frame stride 3, window step 1, taper | EF MAE at the traced frames 2.19 pp above the reported read-out (1,232 studies) |
| Event-detector prominence floor | 0 | timing MAE 63 ms (ES) and 91 ms (ED); segmentation 61 and 70 ms |
| EF copula correlation | 0.82 (bootstrap 0.81–0.84) | applied by default in `scripts/eval_curve_mil.py` |

## Level C: training replication

```bash
pip install -e ".[tracking]"
export WANDB_MODE=offline         # or `wandb login`, or set wandb.enable: false

python scripts/train_pretrain.py --config configs/pretrain/uniform_90.yaml
python scripts/train_finetune_curve_mil.py --config configs/release/phase1_selected.yaml
python scripts/train_finetune_curve_mil.py --config configs/release/phase2_selected.yaml \
    --set run.pretrained_encoder_ckpt=outputs/release/phase1/checkpoints/<run>/best_finetune.pt
```

| Stage | Configuration | Runtime (one RTX 5090) |
|---|---|---|
| Pretraining, 800 epochs, TRAIN only | `configs/pretrain/uniform_90.yaml` | about 13 h |
| Phase 1, 20 epochs | `configs/release/phase1_selected.yaml` | about 38 min |
| Phase 2, 5 epochs | `configs/release/phase2_selected.yaml` | about 17 min |

Pretraining writes `outputs/pretrain/uniform_90/checkpoints/final_encoder_only.pt`,
which `phase1_selected.yaml` reads. Fine-tuning run directories are named after
the W&B run identifier, or a timestamp when tracking is off. Phase 1 can also be
started from the supplied encoder, and Phase 2 from the supplied Phase 1
checkpoint. The other masking-comparison arms use the other files in
`configs/pretrain/` (`scripts/run_pretrain_grid.sh` runs them in sequence).

A retrained model is comparable to, not identical with, the reported one. The
selected validation approximate CRPS of the reported runs is 0.1899 (Phase 1,
epoch 10) and 0.1706 (Phase 2, epoch 5); a retraining should land close to these
and need not select the same epoch. Hyperparameters were chosen with W&B
Bayesian sweeps ([docs/checkpoint_lineage.md](docs/checkpoint_lineage.md#hyperparameter-selection));
re-running a sweep is a new search, not a reproduction.

## Determinism

`set_global_seed` seeds Python, NumPy and PyTorch (seed 42 throughout). The
remaining sources of nondeterminism are:

- **cuDNN autotuning in training.** Training runs with `cudnn.benchmark = True`
  and without deterministic kernels, as recorded in each provenance file
  (`exact_reproducibility`). Kernel selection varies between sessions, so
  training is not bitwise reproducible even on the same machine.
  `run.deterministic: true` turns autotuning off at a cost in throughput.
- **fp16 autocast in evaluation.** On CUDA the evaluator runs the forward pass
  under float16 autocast. Results differ at floating-point level across
  PyTorch builds and GPU architectures.
- **Discrete window ranking.** Entropy top-three keeps the three windows with
  the highest selector concentration. When two windows are nearly tied, a
  floating-point difference can swap them and change that study's prediction
  by more than the arithmetic difference itself.
- **EF copula samples.** The Gaussian-copula samples are drawn with a fixed seed
  as one block for the whole cohort. A study's EF interval therefore depends on
  the cohort's size and row order, not only on that study's quantiles.
- **Bootstrap intervals.** Every bootstrap is seeded (default 42) and the number
  of resamples is a command-line argument (for example `--bias_bootstrap`,
  default 5,000, in `scripts/eval_curve_mil.py`; `--n_boot`, default 2,000, in
  `scripts/summarise_nested_adaptation.py`). The manuscript uses 2,000 resamples,
  patient-clustered on MIMIC, and 10,000 paired study-level resamples for the
  read-out comparison.

## Provenance

Every training and evaluation entry point writes `run_provenance.json`: code
version, git commit, environment (PyTorch, CUDA, GPU, cuDNN settings), dataset
manifest SHA-256 and split, seed, effective configuration after overrides, and
the SHA-256 of every checkpoint loaded or written. `predictions.csv` rows carry
`prov_*` columns with the split, manifest and checkpoint hashes, code version and
seed. The reported runs record a development commit from the authors' private
history, which cannot be resolved in this repository; the release itself is
identified by its version and by [RELEASE_MANIFEST.md](RELEASE_MANIFEST.md).
`scripts/preprocess_to_npz.py --write_manifest` additionally records the SHA-256
of the ROI model used.

## EchoROI model

The publicly released EchoROI ONNX model differs slightly from the model used to
prepare the stored EchoNet clips (Dice about 0.997 between their masks). With the
original model, re-preprocessing reproduces the stored clips bit-identically
(verified on a sample). Clips prepared with the public model are therefore
near-identical to the reported inputs, not identical, and downstream metrics
should be expected to differ slightly. The MIMIC dataset is distributed with its
ROI already applied and is unaffected. Details:
[docs/preprocessing.md](docs/preprocessing.md#7-reproducing-the-reported-cohorts-exactly).

## Not reproducible from this repository

- **Manuscript figures and tables.** The scripts produce the underlying outputs;
  the figure and table code is not part of this release.
- **Competitor predictions.** Predictions of the comparison models on the
  external benchmark were produced with each model's released weights,
  following its authors' guidance. That code is not part of this release.
- **Exact MIMIC fold assignment.** The reported folds were built from patient
  keys hashed with a private salt. `StratifiedGroupKFold` assigns groups in an
  order that depends on the keys, so a rebuild yields equivalent, equally valid
  patient-disjoint folds, not the same ones. Phase 3 results from a rebuild
  should agree within fold-assignment variability.
- **Phase 3 checkpoints.** They are derived from credentialed data and are not
  distributed.

## Verified equivalence

The following checks were run for this release on one NVIDIA RTX 5090 with
`requirements-lock.txt` (torch 2.10.0+cu128). Inference used the principal
EchoNet-Dynamic TEST command (Level B, 1,277 studies), wrapped to enforce
deterministic kernels (`torch.backends.cudnn.deterministic = True`,
`benchmark = False`, `torch.use_deterministic_algorithms(True)`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`).

| Check | Result |
|---|---|
| Same code, same checkpoint, two deterministic runs | `predictions.csv` byte-identical; `metrics.json` identical |
| Release code and the weights package supplied on request, against the development code and the training-time checkpoint | Every prediction column and every metric bitwise identical; only the provenance fields (checkpoint hash, code version) differ |
| Weights package against training-time checkpoints | All 156 model tensors identical in value, dtype and shape; only optimiser state removed |
| Stable build against the reported predictions (nightly build, non-deterministic kernels) | Per-study volume quantiles: median absolute difference 0.007 mL, 99th percentile 0.06 mL; 6 of 1,277 studies differ by more than 0.1 mL (maximum 2.5 mL), each through a change in which near-tied windows enter the top three. EF MAE 4.5958 vs 4.5965 pp; EDV MAE 15.82 mL and ESV MAE 8.41 mL in both |
| `scripts/build_manifest.py` against the manifest used for training | Byte-identical (`aa947265…`) |
| `scripts/preprocess_to_npz.py` with the EchoROI model used for the stored clips | Re-preprocessed clips array-identical to the stored inputs (sample of three studies) |
| `scripts/build_tracing_masks.py` against the archives used by the pointing game | 3,734 of 3,734 archives identical |
| `scripts/eval_temporal_localisation.py --summarise_csv` on the stored per-study table of the reported model | Both phases in window 58.07%, exact ED 10.92%, exact ES 12.42% of 1,264 studies, matching the manuscript |
| `scripts/build_ed_es_labels.py` against the ED/ES label table used by the temporal analyses | 9,931 rows in the same order; every column read by the analyses identical; the two area-proxy columns agree to 15 significant digits (the stored table was written at that precision) |
| Refactored scripts (`summarise_nested_adaptation.py`, `eval_beat_readout_cross_policy.py`) against their stored outputs | Byte-identical |
| Test suite in a clean environment built from `requirements-lock.txt` | All tests pass (`pytest -q`) |

Training was not repeated for this release. Training uses cuDNN autotuning and
is not bitwise reproducible; a retrained model is expected to be comparable,
not identical (see [Determinism](#determinism)).
