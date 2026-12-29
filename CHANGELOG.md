# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-29

First public release. It accompanies the manuscript *EchoVerse: Learning a
Probabilistic Volume–Time Analog for Echocardiographic Ejection Fraction* (IEEE
Transactions on Medical Imaging). Version 1.0.0 was assembled in a private
repository from 2026-10-08; no earlier version was published. Dates recorded in
configurations and provenance refer to the experiments, not to this release.

### Added

- `echoverse_mae` package: ViT-B video encoder, masked autoencoder with uniform
  random and flow-guided tube masking, and the shared-volume quantile MIL head
  with soft-extremum pooling to EDV and ESV.
- Pinball loss, approximate CRPS, WIS, interval coverage and sharpness, and
  signed bias (`prediction − reference`) with bootstrap intervals.
- Preprocessing to the input contract (`scripts/preprocess_to_npz.py`), with
  EchoROI scan-sector masking and native frame counts preserved.
- Manifest, label and fold builders: `scripts/build_manifest.py`,
  `scripts/build_mimic_labels.py`, `scripts/generate_cv_folds.py` and
  `scripts/generate_nested_cv_manifests.py` (patient-disjoint, with sidecars
  recording fold level and patient overlap); annotation-derived inputs from the
  EchoNet-Dynamic CSVs (`scripts/build_ed_es_labels.py`,
  `scripts/build_tracing_masks.py`).
- Pretraining (`scripts/train_pretrain.py`) and phased fine-tuning
  (`scripts/train_finetune_curve_mil.py`): Phase 1 (frozen encoder), Phase 2
  (LLRD) and Phase 3 (nested, patient-disjoint external adaptation).
- Configurations for the reported model (`configs/pretrain/uniform_90.yaml`,
  `configs/release/phase{1,2}_selected.yaml`), the masking-comparison arms, the
  Phase 3 targets and the W&B Bayesian sweeps.
- Evaluation CLI (`scripts/eval_curve_mil.py`) with entropy top-three and grid
  middle windows, label-free inference, derived EF with a Gaussian-copula
  interval, and a split-isolation check before any labelled result is written.
- Runners for the published evaluation: `scripts/run_eval_pair.sh`,
  `scripts/run_mimic_adapt_nested.sh` and `scripts/run_paper_analysis.sh`, with
  shared cohort and window definitions in `scripts/lib/eval_cohorts.sh`.
- Window-policy study (entropy top-three, minimum delta-method EF sigma, grid
  middle, all windows, label-using oracle) and EF-uncertainty derivation.
- Temporal analyses of the latent volume-time coordinate: curves, temporal
  localisation, cycle pairs and window-shift equivariance.
- Interpretability: attention read-out, encoder-only spatial pointing game and
  integrated gradients for decoded EDV and ESV.
- Ablation pipelines for the initialisation, read-out and masking comparisons,
  including conversion of third-party encoders.
- Frozen-encoder probe suite (`probes/`), Suites A, B1 and B2.
- Run provenance (`run_provenance.json`) for every training and evaluation
  entry point, and `prov_*` columns in every prediction table.
- Synthetic data generator and a CPU test suite covering the full pipeline.
- Full-clip trajectory analysis (`docs/temporal_analyses.md`, "Full-clip
  trajectory against segmented LV area"). `src/echoverse_mae/inference/stitch.py`
  lays window trajectories onto each clip's frame axis.
  `scripts/cache_dense_windows.py` caches the model on every window start at
  frame strides 1–4. `scripts/segment_lv_area.py` computes per-frame LV area
  with EchoNet-Dynamic's released segmentation model; the weights are third
  party, not redistributed, and SHA-256 checked.
  `scripts/eval_volume_time_consilience.py` selects the stitching on VAL and
  scores it on TEST. `scripts/eval_event_timing.py` measures ED/ES timing with
  one event per cycle, against the segmentation as yardstick.
  `scripts/eval_inference_stride.py` replays the reported prediction at fixed
  inference strides. The runner is `scripts/run_volume_time_consilience.sh`.
  The selections are frozen in
  `configs/analysis/volume_time_consilience.frozen.json` and guarded by
  `tests/test_volume_time_frozen.py`. No reported prediction changes.
- `scripts/analyse_copula_rho.py` selects the Gaussian-copula correlation that
  joins the EDV and ESV marginals into EF. It holds the marginals fixed and
  takes the VAL argmin of the sample EF CRPS, with a study bootstrap,
  interval-score and PIT cross-checks, and diagnostic scoring of other cohorts.
- Fig. 2 profile completed. `probes/configs/registry_sweep_a_uniform95.yaml`
  probes uniform-95 under the Sweep A settings. `scripts/export_baseline_encoders.py`
  exports ViViT-Kinetics and ViT-ImageNet, and the `gsa_pretrain` stage of
  `scripts/run_paper_analysis.sh` reads out their attention. uniform-50 and
  motion-50 are taken through Phase 1.
- Release tooling: `scripts/check_release_hygiene.py`,
  `scripts/generate_release_manifest.py` and `RELEASE_MANIFEST.md`.
- Documentation: README, reproducibility levels, data and model availability,
  checkpoint lineage with SHA-256 hashes, and per-analysis documents under
  `docs/`.
- Citation metadata (`CITATION.cff`, `.zenodo.json`).

### Changed before publication

Relative to the private 1.0.0 candidate of 2026-10-08:

- The EF copula correlation is now selected on VAL (rho = 0.82, bootstrap
  0.81-0.84), not assumed at 0.8. `scripts/eval_curve_mil.py` defaults to
  `--rho 0.82`. Volume predictions, the EF point estimate and every
  volume metric are unchanged. Only EF interval coverage, width and EF CRPS
  move.
- The probe-to-downstream association now spans ten encoders: rho = -0.806,
  exact p = 0.0072 (it was seven encoders, -0.929). Within the seven
  echo-pretrained arms it is -0.46, p = 0.30.
- `scripts/export_baseline_encoders.py` merges `export.provenance.json` by arm,
  so a partial export no longer drops the records of earlier arms.
- Documentation names the masking arms as the manuscript does: *motion-guided*
  (optical-flow) masking for the `flow_*` arms. The README gives the mapping;
  identifiers, configs and checkpoint hashes are unchanged.
- uniform-95 pretraining is part of `scripts/run_pretrain_grid.sh`.
- `scripts/run_probe_grid.sh` runs the manuscript probe sweep and its summary
  only.
- `scripts/analyse_clinical_utility.py` reports only the VAL-fitted additive EF
  offset diagnostic.

### Removed before publication

- Analyses that do not contribute to the manuscript: the prediction-registration
  gate and the uniform-95 fine-tuning chain, the probe follow-up sweeps
  (relaxed-window, blocks-only and component-ablation), probe suites C, D and E
  with their pixel-space period reference, the population attention-map
  summary, the EF-uncertainty escalation analysis, the clinical-utility
  non-inferiority endpoints, and two superseded configurations (the early 75%
  pretraining config and the non-nested Phase 3 config).
- Setup-specific names and paths: the `tmi` prefix in output folders and W&B
  names, default checkpoint paths named after individual run IDs, and a
  GPU-utilisation check.

### Not included

- Imaging data, data derivatives, record-level outputs and manuscript
  figures and tables.
- Trained weights, available on request for non-commercial research; no
  MIMIC-derived weights.
