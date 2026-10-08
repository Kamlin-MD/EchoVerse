# External evaluation and Phase 3 adaptation

This document describes the external cohort, the zero-shot evaluation, Phase 3
(nested, patient-disjoint external adaptation), the controlled comparison of
A4C and biplane (BP) adaptation targets, and the reference-convention audit.
It covers what each step computes, how to run it, and what it writes. Access
conditions for the data and weights are in
[DATA_AND_MODEL_AVAILABILITY.md](../DATA_AND_MODEL_AVAILABILITY.md).

## External cohort

External evaluation uses the MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI v1.0.0
derivative of MIMIC-IV-ECHO. It provides A4C video with sector ROI masks and
two volume references: single-plane A4C (1,059 studies, 806 patients) and
biplane Simpson (1,018 studies, 781 patients). Every study with a biplane
reference also carries an A4C reference, so the 1,018-study set supports fully
paired comparisons between the two conventions. The model input is always the
A4C clip; the biplane reference additionally uses the A2C view, which the model
never sees.

The label files are keyed by study and carry no patient key. Because a patient
can contribute several studies, every fold, interval and paired contrast on
this cohort is defined at patient level. The patient key is attached from the
MIMIC-IV-ECHO record list and then replaced by a salted one-way hash when the
manifest is built:

```bash
python scripts/build_mimic_labels.py \
    --filelist    <external dir>/FileList_BP.csv \
    --record_list <external dir>/echo-record-list.csv \
    --out         <external dir>/FileList_BP_subject.csv

python scripts/build_manifest.py \
    --npz_dir <external dir>/npz \
    --labels  <external dir>/FileList_BP_subject.csv \
    --group_col subject_id --hash_group_ids --group_salt "<your salt>" \
    --assign_split TRAIN --require_labels --min_frames 32 \
    --out manifests/mimic_bp_labelled.csv
```

Repeat both steps with `FileList_A4C.csv` to obtain
`manifests/mimic_a4c_labelled.csv`. Use the same salt for both conventions:
the A4C-target arm below inherits the biplane partitions by patient key, and
the keys only match if they were hashed identically. The zero-shot manifests
(`manifests/mimic_{a4c,bp}_zeroshot.csv`) are built the same way with
`--assign_split TEST`. Preprocessing to `.npz` is described in
[preprocessing.md](preprocessing.md).

## Zero-shot evaluation

Zero-shot evaluation applies the EchoNet-trained Phase 2 model to the external
cohort without any external labels. The cohort and window definitions are
shared with every other runner through `scripts/lib/eval_cohorts.sh`:
`mimic_a4c` and `mimic_bp`, each under the reported entropy top-three window
(`entropy_top3`, written `--window entropy --entropy_top_k 3`) and the grid
middle window.

```bash
bash scripts/run_eval_pair.sh --list        # cohorts, windows, arms
bash scripts/run_eval_pair.sh uniform_90
```

Output goes to `outputs/eval_prediction_test/<arm>/<cohort>_<window>/`, for
example `mimic_bp_entropy/`, written by `scripts/eval_curve_mil.py`
(`predictions.csv`, `metrics.json`, `run_provenance.json`). In
`predictions.csv` the key columns are `stem`, `edv_true_ml`, `esv_true_ml` and
the predictive quantiles `edv_q<tau>_ml`, `esv_q<tau>_ml` (for example
`edv_q0.50_ml`). The EF point estimate is the ratio of the median volumes,
100(1 - ESV_0.5/EDV_0.5).

## Outer folds

Outer folds are formed on the biplane manifest with
`scripts/generate_cv_folds.py`. With a `group_id` column present, it uses
scikit-learn `StratifiedGroupKFold` with five splits, grouping studies by
patient and stratifying on deciles of biplane EDV. `StratifiedGroupKFold` has
no shuffle parameter, so the studies are first put through a seeded random
permutation (seed 42). Patient disjointness is asserted on the output and
recorded in the `.folds.json` sidecar (`fold_level`, `group_overlap_per_fold`).

```bash
python scripts/generate_cv_folds.py \
    --manifest manifests/mimic_bp_labelled.csv \
    --out      manifests/mimic_bp_folds.csv \
    --n_folds 5 --n_bins 10 --seed 42
```

Run the same command on `mimic_a4c_labelled.csv` to produce
`manifests/mimic_a4c_folds.csv`; only its volume labels are used downstream.

## Nested split within each outer fold

`scripts/generate_nested_cv_manifests.py` turns the fold manifest into one
manifest per outer fold, `outer{k}.csv`, whose `split` column holds three
patient-disjoint partitions: TEST is outer fold k, scored once; the remaining
patients are divided approximately 80/20 into TRAIN (gradients) and VAL
(epoch selection). The inner division reuses the same procedure as the outer
folds (EDV-stratified `StratifiedGroupKFold` after a seeded permutation) and
takes its first of `round(1/val_frac)` splits as VAL, so the realised share
varies slightly because it is cut by patient.

```bash
python scripts/generate_nested_cv_manifests.py \
    --manifest manifests/mimic_bp_folds.csv \
    --out_dir  manifests/mimic_bp_nested \
    --val_frac 0.2 --n_bins 10 --seed 42

python scripts/generate_nested_cv_manifests.py \
    --manifest manifests/mimic_a4c_folds.csv \
    --out_dir  manifests/mimic_a4c_nested \
    --partitions_from manifests/mimic_bp_nested
```

The second command draws no new partition: it copies `stem`, `group_id`, `split` and
`outer_fold` from the biplane manifests row for row and takes only the A4C
volumes, so both adaptation targets use identical TRAIN, VAL and TEST patients.
Each `outer{k}.nested.json` sidecar records the partition sizes, the realised
validation fraction, the seed, the three pairwise patient overlaps (all must be
zero) and the SHA-256 of the manifest it describes; relabelled manifests also
record `partitions_from` and its hash.

The nested manifests carry `outer_fold` but no `fold` column, and the Phase 3
configs keep `data.fold: null`, so the training script and evaluator read the
`split` column directly and a fold-based selection cannot be applied to them by
mistake.

**Design rationale.** Selecting the epoch on a fold that is also scored is
optimistic even when that fold contributes no gradients, because its labels
still choose the checkpoint. Holding out VAL within each outer fold keeps TEST
untouched by both training and selection. `scripts/eval_curve_mil.py` enforces
this at scoring time: a TEST split is checked against TRAIN and VAL, at record
and at patient level (`--require_patient_isolation`), before any metric is
written.

## Phase 3 training and scoring

Phase 3 starts each outer fold from the arm's EchoNet Phase 2 checkpoint and
fine-tunes the full model for 15 epochs (learning rate 2e-5, weight decay 0.01,
layer-wise decay 0.85). Volume normalisation is refit on that fold's TRAIN
labels, and the epoch with the lowest validation approximate CRPS on VAL is
kept. The selected checkpoint then scores the fold's TEST partition under the
entropy top-three window.

| file | target |
|---|---|
| `configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml` | biplane EDV/ESV (the reported `BP-adapted` arm) |
| `configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml` | A4C EDV/ESV (the `A4C-adapted` arm) |

The two configs differ only in run name, output root, manifest and logging
labels; `tests/test_nested_cv_selection.py` fails if any other key differs.

`scripts/run_mimic_adapt_nested.sh` runs five folds of training and TEST
evaluation per arm, preflights every nested manifest against its sidecar (hash,
patient overlap, and for relabelled manifests the template partitions), and
skips finished stages so an interrupted queue resumes.

```bash
bash scripts/run_mimic_adapt_nested.sh --list
bash scripts/run_mimic_adapt_nested.sh uniform_90
```

| variable | meaning | default |
|---|---|---|
| `ECHOVERSE_ADAPT_TARGET` | `bp` or `a4c`; selects the config and `manifests/mimic_<target>_nested/` | `bp` |
| `ECHOVERSE_ADAPT_SEED` | `run.seed`; any value other than 42 is a replicate with its own output root | `42` |
| `ECHOVERSE_ADAPT_OUT` | output root | `outputs/mimic_adapt_nested[_a4c][_seed<N>]` |
| `ECHOVERSE_FT_OUT` | root holding the EchoNet Phase 2 starting checkpoints | `outputs/finetune_prediction_test` |
| `ECHOVERSE_PYTHON` | interpreter | `python3` on `PATH` |
| `ECHOVERSE_DRY_RUN` | `1` prints the commands without running them | `0` |

The reported model is the `uniform_90` arm. The runner also accepts the
`flow_75` and `uniform_95` encoders from the masking comparison
([ablations.md](ablations.md)). Per arm and fold it writes
`<root>/<arm>/fold<k>/` (training run, `checkpoints/<run>/best_finetune.pt`,
`norms.pt`, `run_provenance.json` with `best_epoch`) and `<root>/<arm>/fold<k>_test/`
(the evaluator outputs described above).

Pool the five TEST partitions into one out-of-fold estimate per arm:

```bash
python scripts/summarise_nested_adaptation.py \
    --root outputs/mimic_adapt_nested \
    --out_json outputs/mimic_adapt_nested/summary.json
```

The script refuses a partial arm (fewer than five folds) and any study scored
twice, attaches patient keys from `--manifest` (default
`manifests/mimic_bp_folds.csv`), and reports EF MAE, bias and AUC (reference EF
below 50%), and EDV/ESV MAE and bias, with 2,000 patient-clustered bootstrap
resamples (`--n_boot`, `--seed 42`). Per arm, `summary.json` holds
`n_studies`, `n_patients`, `ef_mae`, `ef_bias`, `ef_auc` with `_lo`/`_hi`
bounds, `edv_mae_ml`, `esv_mae_ml` (with bounds), `edv_bias_ml`,
`esv_bias_ml`, and `selected_epochs`.

## Controlled comparison of adaptation targets

The A4C-target arm asks whether the gain from Phase 3 depends on which
reference convention supervises it. Both arms see the same A4C clips, the same
1,018 paired studies, the same per-fold patients, the same starting checkpoint,
budget and selection rule; only the volume labels differ. By the same rule in
both arms, volume normalisation is refit on the arm's own TRAIN labels and VAL
scores epochs against the arm's own labels.

`scripts/run_convention_pair.sh` drives `run_mimic_adapt_nested.sh` through
three stages for `uniform_90`, assuming the biplane seed-42 arm already exists:

| stage | target | seed | role |
|---|---|---|---|
| 1 | A4C | 42 | the `A4C-adapted` arm |
| 2 | BP | 43 | repeat of `BP-adapted`; the same-target training-noise control |
| 3 | A4C | 43 | repeat of `A4C-adapted`; reliability of the per-study difference |

```bash
bash scripts/run_convention_pair.sh --list
bash scripts/run_convention_pair.sh          # all stages; or e.g. "1"
python scripts/analyse_convention_adaptation.py \
    --out outputs/paper/convention_adaptation
```

Before computing anything, the analysis checks per fold that the arms' training
configurations agree except for name, output root, manifest, seed and logging
labels; that starting checkpoint, TRAIN/VAL sizes, epochs run and selection
metric match; that each fold's TEST predictions cover exactly that fold's TEST
split; that each arm's `*_true_ml` columns hold its own training reference; and
that the scored checkpoint is the one its run selected. Intervals use 2,000
patient-clustered resamples (`--n_boot`, `--seed 42`), shared by every
statistic so paired quantities use identical draws. Outputs:

| file | contents |
|---|---|
| `matrix.csv`, `matrix.md` | zero-shot, `A4C-adapted` and `BP-adapted`, each scored against both references for EDV, ESV and EF: MAE, bias, r, slope, Lin's CCC; plus `a4c_mapped`, the A4C-adapted prediction passed through a BP-on-A4C line fitted on each fold's TRAIN labels |
| `paired.csv` | paired contrasts on identical studies: arm versus arm per reference, each arm's home-reference advantage and their crossover sum |
| `cancellation.csv` | correlation of signed EDV and ESV errors, and EF MAE with that coupling broken by permutation (a diagnostic) |
| `directional.csv`, `directional_per_fold.csv` | per-study D_model = BP-adapted - A4C-adapted against D_label = Y_BP - Y_A4C: means, Pearson and Spearman r, slope, sign agreement, and partial r given the A4C-adapted prediction, with the affine and same-target controls |
| `reliability.csv` | agreement of the two replicate D_model estimates and the disattenuated correlation |
| `pairings.csv` | between-arm contrasts for every seed pairing, and the BP-versus-BP repeat |
| `intervals.csv` | 90% interval width and coverage per arm against both references |
| `study_level.csv`, `qc.json` | the joined study table (patient key, outer fold, predictions, references) and the checks above with input hashes |

The slope of D_model on D_label is the fraction of the per-study convention
gap reproduced from the A4C clip. The partial correlation removes what a
size-dependent global conversion would explain, and the BP-versus-BP repeat
gives the value expected with no target change at all; a convention effect is
read against both.

## Reference-convention audit

`scripts/audit_reference_convention.py` asks, without re-running any model, how
much of the external error is attributable to the reference convention. On the
1,018 paired studies it joins both references, the zero-shot biplane-cohort
predictions (entropy top-three) and the `BP-adapted` out-of-fold predictions,
each study taken from the outer fold that held it out. Signs are
Δref = BP - A4C and error = prediction - reference. Predicted EF is derived
from the median volumes; reference EF is the stored `LVEF_A4C`/`LVEF_BP`
(`--ef_reference derived` uses 100(1 - ESV/EDV) from the reference volumes
instead). The decomposition bias_BP = bias_A4C - mean(BP - A4C) is checked
exactly for every target and prediction set.

```bash
python scripts/audit_reference_convention.py \
    --out outputs/paper/reference_convention
```

It writes `convention.csv` (paired difference, mean absolute difference,
correlation and Bland-Altman limits of the two references), `scoring.csv`
(MAE and bias of each prediction set against each reference),
`paired_changes.csv` (paired per-study changes in absolute error; MAE
differences are not additive, so they are reported this way),
`identity_check.csv`, `model_vs_convention.csv`, `summary.csv`/`summary.md`,
`study_level.csv` and `qc.json`. Intervals use 2,000 patient-clustered
resamples with seed 42.

## Reference values

From the manuscript, for checking a reproduction on the 1,018 biplane studies:

| quantity | value |
|---|---|
| zero-shot EDV MAE / bias vs biplane | 39.41 mL / -36.71 mL |
| `BP-adapted` EF MAE, bias, AUC | 7.49 pp, -0.72 pp, 0.864 |
| `BP-adapted` EDV / ESV MAE vs biplane | 23.96 / 12.90 mL |
| `A4C-adapted` EDV MAE vs A4C / biplane | 26.00 / 24.35 mL |
| mean BP - A4C EDV reference difference | -2.14 mL |

## What is reproducible

The fold procedure is fully specified, but a rebuilt partition is equivalent
rather than byte-identical. `StratifiedGroupKFold` assigns groups in an order
that depends on the patient keys, and the published runs hashed those keys
with a private salt; a different salt yields different, equally valid
patient-disjoint folds. Results from a rebuild should therefore agree within
fold-assignment variability, not to the last digit. Phase 3 fold checkpoints
are derived from credentialed data and are not distributed. The nested Phase 3
runs were executed with torch 2.11.0+cu130, a different build from the one
used to train the EchoNet source model (see
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md)); runs are not bit-reproducible
across builds or GPU architectures.
