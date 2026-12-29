# Temporal analyses of the latent volume-time coordinate

The shared-volume quantile MIL head computes, for every temporal chunk of a
window, a value on a common volume scale, and pools that sequence into EDV and
ESV with opposing soft extrema. The model is supervised on two study-level
volumes and never on a frame index. The intermediate sequence is therefore a
latent volume-time coordinate, not a calibrated physiological volume curve:
only the pooled EDV and ESV are calibrated to the references, and the curve's
amplitude depends on the selector sharpness it was trained against (see
[inference_and_uncertainty.md](inference_and_uncertainty.md)). Its timing and
shape can be examined; its instantaneous value should not be read in mL.

The analyses below ask whether that coordinate carries phase-related structure.
All are post-hoc measurements of the reported Phase-2 checkpoint on EchoNet
TEST, and none changes a reported prediction. The full-clip trajectory analysis
selects its stitching and event-detector settings on VAL and applies them once
to TEST; the other analyses select nothing. MIMIC has no frame annotations, so
the annotation-based analyses cannot be run there.

## Resolution

A window is 32 sampled frames in 16 chunks of two (`tubelet_t = 2`). One chunk
covers `2 * stride` original frames: two, four or eight at strides 1, 2 and 4.
No statement here is finer than a chunk, and a tolerance of one chunk is eight
original frames at stride 4. The reference is two traced frames per study,
chosen by a human; a neighbouring frame is often indistinguishable.

## Running the stages

`scripts/run_paper_analysis.sh` drives four temporal stages against the
reported checkpoint (directory overridable with `ECHOVERSE_ZS_DIR`):

| Stage | Script | Output (under `outputs/paper/`) |
|---|---|---|
| `curves` | `scripts/eval_curve_mil.py --save_curves` on EchoNet TEST and MIMIC (A4C, biplane) | `curves/zs/<cohort>/` |
| `temporal` | `scripts/eval_temporal_localisation.py` | `temporal/zs/` |
| `cycles` | `scripts/build_probe_dataset.py`, then `scripts/eval_cycle_pairs.py` | `cycle_pairs/test/` |
| `equivariance` | `scripts/eval_cycle_shift_equivariance.py` | `cycle_pairs/shift_equivariance/` |

```bash
bash scripts/run_paper_analysis.sh --list
bash scripts/run_paper_analysis.sh curves temporal cycles equivariance
```

A stage whose `metrics.json` exists is skipped, so an interrupted queue
resumes; `ECHOVERSE_DRY_RUN=1` prints the commands. The `curves` stage repeats
the principal evaluation with the same window protocol, so its metrics must
agree with `scripts/run_eval_pair.sh`.

## Cycle-pair analysis

### Candidate table

The candidate table gives, per study, one deterministic 32-frame window and the
traced ED/ES frames as chunk indices. It is built over TEST with no probe
partition, so it cannot enter encoder selection:

```bash
python scripts/build_probe_dataset.py \
  --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
  --filelist        data/echonet_dynamic/FileList.csv \
  --out_dir         data/echonet_dynamic \
  --prefix          cycle_candidates_test \
  --splits TEST --split_mode none
```

Under the default `--window_match exact`, a study qualifies only if the start,
middle or end window samples both traced frames exactly and places them in
different chunks. This gives the 243-study exact-phase subset. Qualification
depends on the stride dividing the ED-to-ES interval, which correlates with
heart rate, so the subset is not a random sample of TEST. `--window_match
nearest` admits most of the split at the cost of approximate chunk labels.

`scripts/eval_cycle_pairs.py` refuses TRAIN or VAL rows unless
`--allow_seen_data` is passed, which stamps `seen_data: true` into the outputs;
the probe tables hold TRAIN and VAL only and took part in encoder selection.

### Candidates: descending limbs

`decompose` in `src/echoverse_mae/inference/cycles.py` takes the decoded
median-quantile curve, finds turning points (flat runs whose neighbours lie on
the same side; a run at chunk 0 or 15 counts when its inward neighbour allows),
and keeps those whose topographic prominence clears both thresholds:

- `--min_prominence_ml 2.0`, absolute;
- `--min_prominence_frac 0.10`, as a fraction of the curve's range.

Surviving points are collapsed to an alternating maximum/minimum sequence, and
each consecutive (maximum, minimum) pair is one candidate: a descending limb.
Candidates are ranked by excursion (`--rank_by amplitude`). Pairs anchored at a
window edge are flagged `boundary_anchored`.

### Match classes and statistics

`classify_match` assigns each study one class per tolerance (0 and 1 chunk):
`solid` (the top-ranked limb matches both events), `derived` (a lower-ranked
limb does), `phase_shifted` (a limb matches a whole beat away, detectable only
where a beat length is admissible), `half`, `none` or `degenerate` (no limb).
Every row with a loadable clip stays in the denominator; annotated pairs with
ED at or after ES are kept and can only fail.

Two statistics are reported, each against its own null: the rank-1 rate
(`solid_rate`) and the any-rank rate (`hit_rate`, solid plus derived), which
rises with the number of admitted candidates and is therefore reported with
its candidate-count stratification (`hit_rate_by_n_candidates`).

### Nulls and comparator

- **Label permutation (the test).** Each study's candidates are scored against
  another study's annotation, permuted within strata of (window mode, stride),
  so the positional prior and window geometry are preserved
  (`--permutation_draws 1000`). Singleton strata are excluded and counted.
- **Circular shift.** Each curve is rolled by a random non-zero offset,
  preserving shape while destroying alignment (`--shift_draws 200`).
- **Combinatorial.** Uniform ordered chunk pairs; a reference only.
- **Global selector extrema.** The argmax/argmin of the same windows, scored
  with the same rule (`selector_hit_rate`), and `selector_pair_is_limb_frac`,
  the fraction of studies whose global extremum pair is one descending limb.

`prominence_sensitivity.csv` recomputes every class over the grid
`--sweep_prominence_ml 0,1,2,4` x `--sweep_prominence_frac 0,0.05,0.10,0.20`.
The rank-1 rate varies little across the grid; the any-rank rate tracks the
candidate count. `latent_ef_corroboration` correlates the EF implied by the
top-ranked limb with reference EF without using frame annotation; that latent
EF is not a reported EF.

Outputs: `study_matches.csv`, `cycle_pairs.csv`, `cycle_curves.npz` (from which
the nulls and sweep can be recomputed without a GPU), `nulls.json`,
`prominence_sensitivity.csv`, `metrics.json` (blocks `tolerance_0` and
`tolerance_1`) and `run_provenance.json`.

Reference values on the 243-study subset at one-chunk tolerance: top-ranked
limb 42.0% against a 17.9% label-permutation null. `metrics.json` also reports
the match rate of the global selector extrema on the same subset
(`selector_hit_rate`).

## Window-shift equivariance

`scripts/eval_cycle_shift_equivariance.py` uses no annotation. It shifts the
window by a whole number of chunks (`--chunk_shifts 1,2`, both directions),
re-runs the model, and maps each candidate's chunk back to original frames.
For a shift of `delta = n * 2 * stride` frames the chunk index moves by exactly
`n`, so a model anchored to the video returns the identical frames; a model
keyed to input position disagrees by exactly the shift. Only limbs wholly inside
the overlapping span of the two windows, inset one chunk at each end, are
compared, one-to-one within `--match_tolerance_chunks 2.0`; unmatched limbs are
reported, not paired with the nearest. A half-chunk shift is also run as the
quantisation floor and is kept separate. Contrasts for a window-locked and a
uniformly random detector are computed per study. Equivariance is necessary for
phase localisation, not sufficient; the annotation-based cycle-pair agreement
is its complement.

Outputs: `shift_limbs.csv`, `shift_studies.csv`, `metrics.json` (`by_shift`,
`whole_chunk_shifts_pooled`) and `run_provenance.json`. All TEST studies are
eligible, so this analysis carries no exact-phase selection effect.

## Temporal localisation (supporting)

`scripts/eval_temporal_localisation.py` records where the global selectors fall
under two protocols: `gt_win`, a deterministic window centred on the traced
ED/ES midpoint, and `ent_win`, the single highest-concentration window from the
deployed candidate grid (`--position_stride 16`). It writes:

- `temporal_localisation.csv`: per study the traced frames, and per protocol
  the selector peaks (`*_ed_pred_frame`, `*_es_pred_frame`, `*_ed_tubelet`,
  `*_ed_gt_tubelet` and ES equivalents), frame and tubelet distances, and the
  window span (`*_start`, `*_stride`);
- `temporal_curves.npz`: per study and protocol the decoded curve, the selector
  weights and the sampled frame indices;
- `window_shift.csv`: localisation under displaced windows on a subsample
  (`--shift_deltas`, `--shift_max_studies`); `metrics.json`; `run_provenance.json`.

Distances under `ent_win` are computed even when an annotation falls outside
the chosen window. Window containment scores such annotations as failures: a
traced frame `f` is inside the window when
`ent_win_start <= f <= ent_win_start + 31 * ent_win_stride`, that is, between
the first and last sampled frames inclusive. `metrics.json` reports, for the
`ent_win` protocol:

| Key | Meaning |
|---|---|
| `ent_win_both_in_window_frac` | both traced frames inside the chosen window |
| `ent_win_ed_exact_in_window_frac`, `ent_win_es_exact_in_window_frac` | traced frame inside the window and its nearest tubelet is the selector's peak |
| `ent_win_ed_in_window_frac`, `ent_win_es_in_window_frac` | traced frame inside the window |

The same summary can be recomputed from an existing per-study table without a
model:

```bash
python scripts/eval_temporal_localisation.py \
    --summarise_csv outputs/paper/temporal/zs/temporal_localisation.csv
```

Reference values (reported model, 1,264 annotated EchoNet TEST studies): both
phases inside the selected window 58.1%; exact ED and ES matches 10.9% and
12.4%.

`scripts/eval_cycle_pairs.py --curves_npz ... --curves_protocol ent_win` reuses
these curves to apply the cycle decomposition to the deployed window without a
second inference pass.

## Full-clip trajectory against segmented LV area

The analyses above read the trajectory inside one window. This one asks whether
the trajectory, laid back onto each clip's own frame axis, rises and falls with
the left-ventricular cavity frame by frame, and whether its extrema fall on the
traced ED and ES frames. The model was supervised on two volumes per study and
never on a frame, so agreement on the frames in between is unsupervised.

### Reference: a second model, not ground truth

The frame-level reference is the LV area from EchoNet-Dynamic's released
segmentation model (Ouyang et al., *Nature* 2020): torchvision
DeepLabV3-ResNet50 with a single logit,
`deeplabv3_resnet50_random.pt`. It is third-party and not redistributed here.
Obtain it from the EchoNet-Dynamic release:

```bash
mkdir -p weights/third_party/echonet_dynamic
curl -L -o weights/third_party/echonet_dynamic/deeplabv3_resnet50_random.pt \
  https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/deeplabv3_resnet50_random.pt
# SHA-256 b32ea45b8200e11298ff4021166ff8d187204fb0c27a937bcdb4c518ffcbe1ed (checked by the script)
```

`scripts/segment_lv_area.py` reproduces EchoNet-Dynamic's own inference:
- the original RGB AVIs are the input;
- per-channel normalisation uses a mean and SD estimated from 128 random
  TRAIN videos (seed 42; the values are recorded in the run provenance);
- area is the number of pixels with logit > 0 on every frame.

The segmenter was trained on EchoNet TRAIN tracings drawn at ED and ES only, so
its intermediate frames are an extrapolation too. Our splits are identical to
EchoNet-Dynamic's `FileList.csv`, so it never saw VAL or TEST. Its area at the
traced frames correlates r = 0.91 with the traced-area proxy at both ED and ES
(TEST and VAL together).

### Stitching (`src/echoverse_mae/inference/stitch.py`)

- **Placement:** each window's 16 chunk values are placed at the midpoint of
  their two source frames (the convention of `inference/windows.py`).
- **Interpolation:** linear between that window's own midpoints, never beyond
  them.
- **Overlap:** windows are combined per frame, by mean, taper or median.
- **Uncovered frames:** frames outside every window are left undefined. A value
  needed there is taken from the nearest covered frame and flagged.
- **Spread:** the across-window SD per frame is also returned, as a coherence
  measure.

`scripts/cache_dense_windows.py` runs the model once on every admissible window
start at frame strides 1–4, so every coarser window step is a subsample and the
sweep needs no further forward pass.

### Selection on VAL, evaluation on TEST

`scripts/eval_volume_time_consilience.py` sweeps frame stride
{1, 2, 3, 4, length-set} × window step {1, 2, 4, 8, 16, 32 frames} ×
aggregation {mean, taper, median}, which gives 90 configurations.

- **Trajectory configuration:** the one with the highest median per-study
  Pearson r with segmented area, measured on the 1,142 VAL studies evaluable at
  every stride (clips of at least 125 frames). This is stride 1, step 4, mean.
- **Point-value configuration:** the one with the lowest MAE_EDV + MAE_ESV at
  the traced frames. This is stride 3, step 1, taper.

Both are applied once to TEST. The full TEST grid is written as a sensitivity
table only.

Correlation conventions:

| Quantity | Definition |
|---|---|
| trajectory r | signed Pearson r at zero lag over jointly defined frames |
| brightness control | \|r\| between frame mean intensity and area; conservative, because the signed relation is positive in most studies |
| mismatched-study control | signed r of each trajectory with a different study's area (seeded derangement), truncated to the shorter clip |
| lag | integer shift within ±12 frames maximising r (positive: area trails); reported, never used to align |

### Event timing (`scripts/eval_event_timing.py`)

ED and ES events are detected on the stitched trajectory, and with the
identical detector on the segmented area, which serves as the yardstick.

- **Events:** one peak (ED) and one trough (ES) per cycle. Same-type events
  must be at least 0.7 cycle apart, with the cycle length estimated from each
  signal's own autocorrelation (30–180 bpm).
- **Matching:** each traced frame is matched to the nearest event of its type
  over the whole clip.
- **Units:** errors are in frames and in ms at the video's own frame rate.

Nearest-event matching rewards over-detection, which is why the
one-per-cycle rule exists. Two looser rules were rejected on VAL before TEST was
examined: no spacing gave about 14 events/s, and a fixed 0.3 s refractory gave
about two events per beat. The VAL-selected prominence floor is 0, so the
spacing rule is the only constraint.

### Inference stride (`scripts/eval_inference_stride.py`)

The reported prediction (top three windows by concentration, averaged volume
quantiles) is replayed from the same cache at fixed inference strides. The
length-set stride with a 16-frame step reproduces the reported TEST EF MAE
(4.600; 4.596 reported). This separates two read-outs. The trajectory is
stitched at a VAL-selected stride, while prediction keeps the length-set stride
the model was trained with.

### Running and expected values

```bash
bash scripts/run_volume_time_consilience.sh --list
bash scripts/run_volume_time_consilience.sh   # seg, cache_val, cache_test, eval, event_timing, inference_stride
```

The run takes about two hours on one RTX 5090, almost all of it in the two
cache stages. Outputs go under `outputs/paper/volume_time_consilience/`. The
reported TEST values (n = 1,264 studies with traced frames; 1,232 for the point
read-out, 1,277 for the stride replay) are:

| Quantity | Value |
|---|---|
| median trajectory r, VAL-selected stitching (IQR) | 0.923 (0.875–0.947) |
| median trajectory r, length-set stride with 16-frame step | 0.904 |
| brightness \|r\| / mismatched-study r, medians | 0.639 / 0.099 |
| ES timing MAE, trajectory / segmentation | 63 / 61 ms |
| ED timing MAE, trajectory / segmentation | 91 / 70 ms (trajectory tends early) |
| EF MAE at traced frames minus reported read-out | +2.19 pp |
| EF MAE at inference stride 1 minus reported | +4.96 pp |

The selections and detector settings are frozen in
`configs/analysis/volume_time_consilience.frozen.json`, together with SHA-256
of the six scripts. `tests/test_volume_time_frozen.py` checks the code against
the record and, when outputs are present, checks the selections.

Interpretation limits: the trajectory is faithful in shape and timing, but its
value at a single frame is compressed toward the clip mean, so it is not a
frame-level volume estimate. Segmented area is not volume (volume scales
roughly as area^1.5 under the area-length model), which is why a rank
correlation is reported alongside Pearson.

## Tests

```bash
python -m pytest tests/test_cycle_pairs.py tests/test_cycle_shift_equivariance.py \
    tests/test_temporal_containment.py tests/test_stitch.py tests/test_volume_time_frozen.py -q
```
