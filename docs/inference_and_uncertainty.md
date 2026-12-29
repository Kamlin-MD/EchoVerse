# Inference protocol and derived uncertainty

This document describes how the principal model turns a full-length video into
EDV, ESV and EF predictions, how the EF interval and the delta-method EF sigma
are constructed, and the three supporting analyses that stress the inference
choices: the window-policy study, the selector-sharpness (alpha) sensitivity
analysis and the beat read-out stress test. Signed bias, its sign convention
and its bootstrap are documented separately in
[distribution_shift_bias.md](distribution_shift_bias.md).

## Window protocol

Every model input is 32 frames. Inside a window, frames are sampled at a
native-frame stride that depends on video length: 1 for fewer than 64 frames,
2 for 64-159 frames and 4 for 160 or more (`get_stride` in
`src/echoverse_mae/data/finetune_dataset.py`). Clips shorter than 32 frames are
zero-padded; if the length-dependent stride would overshoot the clip, the
stride falls back to 1.

`generate_strided_windows` in `src/echoverse_mae/inference/windows.py`
enumerates overlapping candidate windows whose start frames advance by a
position stride of 16 frames, with the last admissible start always included.
Starts are even-aligned when the sampling stride is even, matching training.
The position stride moves where a window starts; it does not change the
sampling inside it.

Each candidate is scored by `compute_entropy_score`, the concentration of the
median-quantile ED/ES selector weights:

```
C = 1 - (H(w_ED,0.5) + H(w_ES,0.5)) / (2 log K),   K = 16 temporal chunks
```

Inference uses selector sharpness alpha = 12, the trained value.
`scripts/eval_curve_mil.py --window entropy` sorts candidates by C (a stable
sort, so ties keep enumeration order), keeps the top three, or all candidates
if fewer exist, and averages their EDV and ESV quantile vectors in the
model's normalised volume space before decoding to mL (equivalent, as the
decoder is affine). This is entropy top-three. Averaged quantiles are not a
mixture distribution, and overlapping windows need not span distinct beats.
`--window middle` evaluates one window and is the compute-matched baseline.

## Derived EF and its interval

The EF point estimate is the ratio of the median volumes,
`EF = 100 * (1 - ESV_0.5 / EDV_0.5)`. There is no separate EF head.

The EF interval is propagated from the two volume marginals by
`sample_correlated_edv_esv` in `scripts/eval_curve_mil.py`. It draws 2,000
pairs per study from a Gaussian copula with rho = 0.82 (`--ef_samples`,
`--rho`), inverts each marginal by linear interpolation between the five
predicted quantiles (0.05-0.95) with constant tails beyond the outermost ones,
constrains samples to `0 <= ESV <= EDV`, and reads EF quantiles from the
per-sample ratio. Interpolation, tail handling, the physical constraint and
the dependence all shape the interval.

### Selecting rho

The volume marginals alone do not identify rho. Paired references do: rho is the
dependence between where a study's reference EDV and ESV fall within the
model's own predicted marginals. It is neither the between-patient EDV-ESV
correlation (the marginals already condition on the video) nor the
repeat-reader correlation (one reference pair per study cannot identify that).
Assuming one copula for all studies, it is estimated from one pair per study
across many studies, as an effective dependence of the model-reference pairing.

`scripts/analyse_copula_rho.py` selects it on VAL. It reads the per-study
volume quantiles in `predictions.csv`, holds them fixed, and scores the EF
draws at each rho on a 0.01 grid. The scores are the exact sample CRPS (energy
form, which includes the tails, where rho acts) and the 50% and 90% interval
scores. The draws use common random numbers across rho. rho is the CRPS argmin,
with a study bootstrap of the argmin. Other cohorts are scored at that value and
their own argmins are printed as diagnostics; they select nothing. As a
cross-check it also reports a rank-based copula estimate: Kendall's tau of the
reference PITs, restricted to interior PITs because the flat tails censor the
rest.

```bash
python scripts/analyse_copula_rho.py \
    --cohort val=outputs/eval/uniform_90/echonet_val_entropy/predictions.csv \
    --cohort test=outputs/eval/uniform_90/echonet_test_entropy/predictions.csv \
    --select val --out outputs/paper/copula_rho
```

The VAL predictions are not written by `scripts/run_eval_pair.sh`, which scores
held-out cohorts only; the command that produces them is in
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md#validation-selected-settings).

For the reported model (uniform-90, `entropy_top3`), VAL selects rho = 0.82
(bootstrap 0.81-0.84). The interval scores give 0.80 (50%) and 0.83 (90%), and
the PIT cross-check gives 0.80. CRPS is flat near the optimum: the earlier
working value of 0.8 costs 0.003 pp, with an interval that includes zero.
Under external shift the CRPS-optimal value falls (0.67 against the MIMIC
biplane reference and 0.61 against A4C, zero-shot), which is why rho is
reported as a property of the model-reference pairing and not carried across
sites unexamined.

The read-out ablation (`scripts/eval_readout_arms.py`) still defaults to rho =
0.8 and sweeps `--rho_sweep`. Its manuscript table reports no rho-dependent
quantity.

The copula draws use a fixed seed (42) and are drawn as one block across all
evaluated studies. A study's draws therefore depend on its position in the
evaluated set, and its EF interval can change slightly if the cohort size or
row order changes. Cohort-level summaries are reproducible for a fixed manifest;
per-study EF intervals should not be compared across differently composed runs.

Predicted volume intervals are not calibrated coverage guarantees. They are
quantile-regression outputs fitted on the source cohort, and their empirical
coverage depends on the cohort they are applied to; it changes under
distribution shift and after adaptation. Report observed coverage with any
interval.

### Coupling of the EDV and ESV quantiles

The two marginals do not identify their dependence.
`scripts/analyse_ef_coupling.py` measures the effect of the coupling on EF
interval coverage. It reads one descending limb per study from the latent
curves written by `scripts/eval_cycle_pairs.py` (`cycle_curves.npz`, the
exact-window subset), takes the five quantiles at its ED and ES chunks, and
forms 90% EF intervals under comonotone (rho = 1), independent (rho = 0) and
Gaussian-copula couplings. On EchoNet-Dynamic TEST (235 of 243 studies with a
limb), `--seed 0` gives the values reported in the manuscript: the comonotone
interval covers 0.438 at a mean width of 7.3 pp, and independence covers 0.996.
The intervals are Monte Carlo estimates, so coverage depends slightly on the
seed: across 20 seeds the comonotone coverage ranges from 0.434 to 0.447 and
converges to 0.447 as the number of draws grows (two studies lie at an interval
endpoint). Independence covers 0.996 at every seed.

### Delta-method EF sigma

The window-policy study uses a scalar score, implemented in
`ef_and_sigma` (`src/echoverse_mae/inference/window_policy.py`):

```
sigma_V   = |V_0.75 - V_0.25| / 1.349                (for EDV and ESV)
sigma_EF  = 100 * sqrt( (sigma_ESV / EDV_0.5)^2 + (ESV_0.5 * sigma_EDV / EDV_0.5^2)^2 )
```

It sets the EDV-ESV covariance to zero, ignores disagreement between windows,
and is not reduced for the number of pooled windows. It is a ranking heuristic,
distinct from the copula interval. Holding ESV and both spreads fixed, a larger
EDV lowers sigma.

## Principal EchoNet TEST evaluation

`scripts/run_eval_pair.sh` takes cohorts and window protocols from
`scripts/lib/eval_cohorts.sh`. For the reported encoder on EchoNet TEST it
executes:

```bash
python scripts/eval_curve_mil.py \
  --ckpt     outputs/finetune/uniform_90/phase2/checkpoints/<run>/best_finetune.pt \
  --norms    outputs/finetune/uniform_90/phase2/checkpoints/<run>/norms.pt \
  --npz_dir  data/echonet_dynamic_npz \
  --manifest manifests/echonet_labelled.csv \
  --split    TEST \
  --out_dir  outputs/eval/uniform_90/echonet_test_entropy \
  --batch_size 16 --num_workers 6 \
  --window entropy --entropy_position_stride 16 --entropy_top_k 3
```

`bash scripts/run_eval_pair.sh uniform_90` runs this together with the MIMIC
zero-shot cohorts and the `middle` baseline; `--list` prints the plan and
`ECHOVERSE_DRY_RUN=1` prints the commands. The evaluator aborts before writing
if any evaluated record is in the manifest's TRAIN split. Reference value for
a reproduction: EF MAE 4.596 pp on EchoNet TEST under entropy top-three.

### Output schema

`predictions.csv`, one row per study:

| Columns | Content |
|---|---|
| `stem`, `edv_true_ml`, `esv_true_ml`, `has_gt` | record key and reference volumes |
| `edv_q0.05_ml` ... `esv_q0.95_ml` | pooled volume quantiles in mL; EF is derived from the `q0.50` pair |
| `edv_sharpness_90`, `edv_sharpness_50`, `edv_rel_dispersion` (and `esv_*`) | interval widths and relative dispersion |
| `entropy_score`, `H_ed50_norm`, `H_es50_norm`, `p_best_ed50`, `p_best_es50` | concentration score and normalised selector entropies of the best window; peak selector weight |
| `H_ed50_norm_mean`, `H_es50_norm_mean` | the same entropies averaged over the pooled windows |
| `edv_temporal_std`, `_mean`, `_range` (and `esv_*`) | spread of median volumes across all candidate windows |
| `window`, `position_stride`, `top_k`, `T_original`, `temporal_stride`, `num_windows` | window protocol actually applied |
| `prov_*` | split, fold, manifest and checkpoint SHA-256, code version, seed |

Per-study EF intervals are not written by this evaluator.
`scripts/eval_readout_arms.py` writes per-study propagated EF quantiles
(`ef_q*` columns) for the controlled read-out arms.

`metrics.json` holds cohort summaries: `crps_edv_ml`, `crps_esv_ml`,
`crps_norm` (approximate CRPS), `wis_*`, `edv_mae_ml`, `esv_mae_ml`, `ef_mae`,
the signed-bias keys (`edv_bias_ml`, `esv_bias_ml`, `ef_bias_pp`, each with
`_ci95_lo`/`_ci95_hi`), volume interval coverage and width (`edv_cov50`,
`edv_w50`, `edv_cov90`, `edv_w90` and `esv_*`), `ef_crps` from the copula
samples, and window diagnostics (`edv_temporal_std_*`,
`*_temporal_std_vs_error_*`). `run_provenance.json` records hashes, split
isolation and the effective configuration.

Units differ within the file: `ef_mae` and `ef_crps` are fractions (multiply by
100 for percentage points), while `ef_bias_pp` is in percentage points. The bias
intervals use 5,000 study-level resamples (`--bias_bootstrap`); they are a
convenience of the evaluator and are not quoted in the manuscript, whose
intervals come from separate bootstrap analyses (2,000 resamples,
patient-clustered on MIMIC; the controlled read-out comparison uses 10,000).

## Window-policy study

`scripts/eval_window_policies.py` enumerates the same candidate windows as the
evaluator, runs the model once per window, caches every window's quantiles,
latent curve, selector weights and score, and then applies each fixed policy to
identical candidates. Policies are implemented in
`src/echoverse_mae/inference/window_policy.py`:

| Code name | Policy |
|---|---|
| `entropy_top3` | entropy top-three (principal policy) |
| `entropy_best` | single best concentration score |
| `middle_grid` | grid middle: the existing candidate nearest the midpoint of the start range |
| `all_windows` | all windows, quantiles averaged |
| `min_sigma` | minimum delta-method EF sigma |
| `oracle_ef` | label-using oracle: lowest absolute single-window EF error |

Only the oracle reads labels; it is a retrospective comparator, not a
deployable policy. All policies except grid middle require scoring every
candidate and therefore have the same encoder cost. Paired differences against
entropy top-three use 2,000 bootstrap resamples, clustered by `group_id` when the
manifest has one.

```bash
python scripts/eval_window_policies.py \
  --ckpt <phase-2 best_finetune.pt> --norms <phase-2 norms.pt> \
  --npz_dir data/echonet_dynamic_npz --manifest manifests/echonet_labelled.csv \
  --split TEST --bootstrap 2000 \
  --out_dir outputs/paper/window_policies/echonet_test
# statistics only, from a completed cache:
python scripts/eval_window_policies.py \
  --out_dir outputs/paper/window_policies/echonet_test --analyse_only
```

Run `echonet_val` the same way with `--split VAL`. The external cohorts are
driven by `scripts/run_window_policy_external.sh` (`--list` for stages): the
`zs_*` stages apply the source checkpoint unchanged to MIMIC biplane and A4C,
the `bp_llrd_fold*` stages score each nested Phase-3 checkpoint on its own
held-out outer fold, and `pool_bp_llrd` calls `scripts/pool_window_policies.py`,
which concatenates the five held-out folds (each study once) and draws one
patient-clustered bootstrap. Per-fold summaries should not be averaged.

Outputs are per-study window caches (`windows/<stem>.npz`,
`cache_manifest.csv`), `window_predictions.csv`, `policy_predictions.csv`,
`policy_summary.csv`, `risk_coverage.csv`, `failures.csv` and provenance JSON. A
failed candidate fails the study for every policy.

Entropy top-three remains the principal policy because its selection variable
reflects the coupled temporal pooling directly, whereas the advantage of
minimum sigma depends on the model's volume-scale bias and did not persist once
adaptation changed that bias. Reference value: minimum sigma minus entropy
top-three on EchoNet TEST, -0.133 pp [-0.206, -0.060].

## Selector-sharpness (alpha) sensitivity

The head pools its latent curve with `w_ED = softmax(alpha v)` and
`w_ES = softmax(-alpha v)`. Alpha is annealed from 1 to 12 over the first 30% of
Phase 1 and held at 12 thereafter. Two analyses test robustness; neither
re-selects alpha.

- **Phase-1 training sweep.** `scripts/run_alpha_training_sweep.sh` (`--list`
  for stages) varies only `mil.alpha.end` over {4, 8, 12, 16, 24, 32} with seeds
  42, 43 and 44, other settings from `configs/finetune_curve_mil_phase1.yaml`,
  and caches every EchoNet VAL and TEST window at each arm's alpha.
  `scripts/analyse_alpha_training_sweep.py` writes `per_arm.csv`,
  `by_alpha.csv` and `summary.json`, reading each arm as deployed and as the
  hard maximum/minimum of the same windows, which separates pooling shrinkage
  from the curve's own excursion.
- **Inference sweep.** `scripts/sweep_inference_alpha.py` recomputes weights,
  pooled volumes and scores from the window-policy caches for alpha in
  {4, 8, 12, 16, 24, 32, infinity}, with windows fixed at alpha = 12 or
  re-selected, after checking that alpha = 12 reproduces the cache. It writes
  `summary.csv`, `study_level_<cohort>.csv` and `validation.json`; no model is
  run.

The sweep shows that the latent curve's amplitude depends on the alpha it was
trained against, so only the pooled EDV and ESV are calibrated to the labels.
Reference values: Phase-1 validation approximate CRPS 0.188-0.190 across the
sweep; source EF MAE 4.60 pp at alpha = 12 and 4.26 pp at alpha = 32 at
inference.

## Beat read-out stress test

The selector pair need not lie in one cardiac cycle.
`src/echoverse_mae/inference/beat_readout.py` defines read-out arms evaluated
on the cached curves: `selector` (the deployed read-out), `global` (hard
argmax/argmin), `amplitude` (deepest descending limb), `amp_prom`, `centre`,
`mean`, `mean_ef` and `mean_ef_dominant`. Limbs are enumerated by
`echoverse_mae.inference.cycles` with the same prominence thresholds as the
cycle-pair analysis (2 mL absolute, 10% of range); curves with no limb fall back
to the selector read-out and remain counted. The window policy is resolved once,
so every arm sees identical windows.

```bash
python scripts/eval_beat_readout.py \
  --windows outputs/paper/window_policies/echonet_test/windows \
  --cache_manifest outputs/paper/window_policies/echonet_test/cache_manifest.csv \
  --window_policy entropy_top3 \
  --out_dir outputs/paper/beat_readout/echonet_test
python scripts/eval_beat_readout_cross_policy.py \
  --windows_root outputs/paper/window_policies \
  --out_root outputs/paper/beat_readout
```

The second command crosses every arm with entropy top-three, minimum sigma and
all windows, paired against `entropy_top3::selector`, and writes
`cross_<split>/cross_summary.csv`; it produces the paired EF-MAE change for the
deepest single limb. Intervals are 2,000-resample paired bootstraps, not
adjusted for multiplicity. Reference values on EchoNet TEST under entropy
top-three: EF bias -1.987 pp (selector) and -0.327 pp (deepest limb); EF MAE
4.596 and 4.592 pp; paired change -0.004 pp [-0.174, +0.159].

Tests: `python -m pytest tests/test_window_policy.py tests/test_window_curves.py
tests/test_beat_readout.py -q`.
