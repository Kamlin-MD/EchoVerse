# Interpretability: attention read-out, spatial pointing game and integrated gradients

This document describes the three interpretability tools in the release: a
received-attention read-out from the ViViT encoder, the encoder-only spatial
pointing game that compares that read-out with the EchoNet-Dynamic left-ventricular
tracings, and integrated gradients (IG) for the decoded EDV and ESV outputs. It
states what each computes, how to run it, what it writes, and the design choices
needed to read its output. None of these analyses changes a model or a reported
prediction.

Install the optional dependencies with pip:

```bash
pip install -e ".[interpretability]"   # captum, matplotlib, imageio-ffmpeg
```

Captum is needed only for IG. Matplotlib is needed by the pointing game when the
cavity is reconstructed from the tracings (`--tracings`). Install the extra with
pip rather than conda: the conda captum package declares its own PyTorch
dependency and can replace an existing CUDA build of PyTorch.

Tests: `tests/test_gsa_attention.py`, `tests/test_gsa_study.py` and
`tests/test_integrated_gradients.py` (the IG tests skip if captum is absent).

## 1. Attention read-out

Code: `src/echoverse_mae/interpretability/gsa.py` (read-out and map descriptors),
`src/echoverse_mae/interpretability/study.py` (token geometry, window selection,
head-file validation). File and function names abbreviate this read-out as GSA.

### Token layout

The encoder prepends one CLS token to `16 x 14 x 14 = 3,136` patch tokens (32
input frames at 112 x 112, tubelet 2 x 8 x 8), so each layer returns attention of
shape `(1, 12, 3137, 3137)`. Column 0 is CLS. The key columns of temporal chunk
`t` are `1 + t*196 : 1 + (t+1)*196`; `chunk_attention_map` derives this offset from
the token layout and rejects a matrix whose width does not match, because slicing
without the CLS offset shifts every map by one patch and still produces a
plausible-looking image. `model_token_grid` reads the geometry from the loaded
model rather than from command-line defaults.

### Definition

For layer `l`, head `h` and chunk `t`, the map is the attention received by each of
the chunk's 196 patch keys, averaged over query tokens and normalised to sum to
one within the chunk:

```
r_t(s) = mean_q A[q, k(t, s)]        p_t(s) = r_t(s) / sum_u r_t(u)
```

With `query_tokens="all"` (the default) the average runs over all 3,137 query
rows, including CLS; `"patch"` excludes the CLS query row. The CLS key column is
never read, and CLS remains in the encoder in both cases. A multi-head map is the
weighted sum `G_t(s) = sum_(l,h) g_lh p_t^(l,h)(s)` with non-negative weights
summing to one. No attention rollout, residual adjustment, gradient weighting or
cross-layer product is applied. Because maps are normalised within a chunk, they
compare spatial shape across chunks, not magnitude, and should not be compared
across conditions that add or remove tokens.

Descriptors in `gsa.py`: normalised spatial entropy (0 focused, 1 uniform),
total-variation distance between two maps, `centre_bias` (mean of a centred
8 x 8 block minus the surrounding patches) and `apex_band` (mean mass per patch
in the top two rows; multiply by 28 for the band's mass fraction).

### Head selection for the fine-tuned model

`scripts/audit_attention_heads.py` ranks all 144 layer/head pairs of a fine-tuned
Curve-MIL checkpoint on validation studies. For each study it uses the window with
the highest selector-concentration score (the score used by entropy top-three) and
the model's median-quantile ED/ES selector peaks. The score is
`(1 - minmax(mean normalised entropy)) * minmax(mean ED/ES total variation)`, plus
an optional linear depth term (`--layer_depth_bonus`, default 0). The top `--top_k`
heads receive weights proportional to their scores. The script refuses a non-VAL
split unless `--allow_non_val_split` is given, and writes `gsa_heads.json` (read-out
convention, architecture, selection settings, token grid, selected heads and
weights), `head_grid.csv`, `per_study_phase.csv`, `head_audit.npz` and
`run_provenance.json`.

`scripts/analyse_gsa_maps.py` applies a head file to every study of a split and
writes per-chunk descriptors (`chunk_profiles.csv`, `chunk_aggregate.csv`), mean
maps and `gsa_summary.json`. Neither script, nor the selected-head mode of the
pointing game below, contributes to the manuscript's reported analyses; in the
manuscript pipeline the head audit is run only to produce the token-grid geometry
consumed by the encoder-only analysis.

## 2. Encoder-only spatial pointing game

Code: `scripts/eval_gsa_spatial.py --encoder_only`. Run by the `gsa_pretrain`
stage of `scripts/run_paper_analysis.sh`.

### Question and design

The analysis asks whether a pretrained encoder, before any volume supervision,
places its peak received attention on the left-ventricular wall more often than
the wall's area would predict. It is designed so that nothing differs between
encoders except their weights:

- **No head selection.** Head selection needs MIL selectors, which a bare encoder
  does not have. All 144 heads are therefore weighted equally (`1/144` each), with
  the all-query read-out. The `--heads` file is read only for its token-grid
  geometry (16 chunks x 14 x 14), which is identical for every ViT-B encoder here.
- **Phase from the annotation.** The ED and ES chunks are those containing the
  traced ED and ES frames, not a model's selector output.
- **Window spanning both traced frames.** The first strided 32-frame window whose
  sampled span contains both traced frames is used; each traced frame is assigned
  to the chunk of its nearest sampled frame. Studies with no such window are
  skipped and counted (`n_no_covering_window` in `metrics.json`), not snapped to a
  boundary.

### Regions

The LV cavity is reconstructed from `VolumeTracings.csv`. Each traced frame stores
the long axis followed by the Simpson's-disc chords from apex to base; walking the
`(X1, Y1)` disc endpoints down one wall and the `(X2, Y2)` endpoints back up the
other closes the cavity outline (`cavity_polygon`, `cavity_from_tracings`), which is
rasterised at 112 x 112. The wall ring is the cavity dilated outward by
`--wall_dilation` pixels (default 8, about one patch) with a 3 x 3 structuring
element, minus the cavity. It is a geometric proxy for the myocardium, not a
segmentation. Both regions are coarsened to the 14 x 14 patch grid: a patch belongs
to a region if at least `--patch_threshold` (default 0.5) of its pixels do.
Without `--tracings` the script falls back to the rasterised chord mask, which does
not close and therefore under-fills the cavity and over-fills the ring;
`metrics.json` records `cavity_source` and any per-study `cavity_polygon_fallbacks`.

The mask archives in `--mask_dir` supply, per study, `masks` (binary 112 x 112
masks indexed by processed frame), `frame_ed` / `frame_es` (indices into `masks`)
and `frame_ed_original` / `frame_es_original` (frame numbers matching
`VolumeTracings.csv`). They are built from the public EchoNet-Dynamic annotation
files alone (no video, no ROI model), and the build reproduces the archives
behind the reported pointing game exactly (3,734 studies):

```bash
python scripts/build_tracing_masks.py \
    --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
    --filelist data/echonet_dynamic/FileList.csv \
    --out_dir data/echonet_dynamic_probe_masks_npz
```

### Scores and nulls

Scores are computed at the native 14 x 14 patch grid, for ED and ES, for the wall
ring and the cavity:

- **pointing game**: 1 if the single highest-attention patch lies in the region;
- **mass fraction**: the share of total attention inside the region.

The **coverage null** for both is the region's fraction of the 196 patches, the
score of a uniform map, computed per study and averaged. The randomly initialised
encoder is run through the identical pipeline and provides an **empirical null**:
an encoder with no learned structure, read out with the same geometry, windows and
regions. Cohort means carry 95% percentile bootstrap intervals over studies
(`--bootstrap 2000`, seed 42).

### Running it

```bash
bash scripts/run_paper_analysis.sh --list           # stages and run times
bash scripts/run_paper_analysis.sh gsa_pretrain
ECHOVERSE_DRY_RUN=1 bash scripts/run_paper_analysis.sh gsa_pretrain   # print commands only
```

The stage first runs `scripts/audit_attention_heads.py` on 150 VAL studies of the
reported Phase-2 checkpoint to produce the geometry file, then calls, for each of
ten encoders (`uniform_90`, `random_init`, `videomae_k400`, `videomae_ssv2`,
`uniform_50`, `uniform_75`, `uniform_95`, `flow_50`, `flow_75`, `flow_90`):

```bash
python scripts/eval_gsa_spatial.py \
  --encoder_only <encoder>/final_encoder_only.pt \
  --heads outputs/paper/head_audit/top12_uniform_90/gsa_heads.json \
  --npz_dir data/echonet_dynamic_npz \
  --manifest manifests/echonet_labelled.csv --split VAL \
  --mask_dir data/echonet_dynamic_probe_masks_npz \
  --tracings data/echonet_dynamic/VolumeTracings.csv \
  --max_tubelet_error -1 \
  --out_dir outputs/paper/gsa_pretrain/<arm> \
  --bootstrap 2000 --save_maps 20
```

Encoders whose checkpoint is absent are skipped. `--geometry_config` (default
`configs/finetune_curve_mil_phase1.yaml`) supplies the encoder architecture. The
script refuses to score studies that appear in the manifest's TRAIN split.

### Outputs

Per encoder, under `outputs/paper/gsa_pretrain/<arm>/`:

| File | Content |
|---|---|
| `gsa_spatial_studies.csv` | one row per study: window start/stride, ED/ES chunk, and `{ed,es}_{ring,cav}_{pointing,mass_frac,null_frac}` |
| `gsa_spatial_bootstrap_ci.csv` | event, region, score, mean, `ci_lo`, `ci_hi`, null, `gain_pp`, n |
| `chunk_profiles.csv`, `chunk_aggregate.csv` | per-chunk entropy, centre bias and apex band |
| `mean_maps.npz` | cohort-mean map per chunk |
| `maps.npz` | per-study maps, chunks, window, scored cavity and background frames for the first `--save_maps` studies |
| `metrics.json` | counts, read-out (`encoder_only_all_heads`), phase source (`annotation`), cavity source, fallbacks, bootstrap summary |
| `run_provenance.json` | manifest and checkpoint SHA-256, effective configuration, split-isolation check |

### Reference values

From the manuscript, on 477 VAL studies: uniform-90 placed the peak patch in the
wall ring in 82.0% (ED) and 84.3% (ES) of studies, against ring coverage of
14.1% and 12.1%; random initialisation gave 6.7% / 6.9%; VideoMAE-K400 9.2% / 8.8%;
VideoMAE-SSv2 15.3% / 13.4%.

### Other modes

With `--ckpt` instead of `--encoder_only`, the script reads a fine-tuned model
through the selected heads in `--heads`, takes ED/ES from the model's selectors
(or from `--temporal_csv`, restricted to studies within `--max_tubelet_error`
tubelets of the annotation), and can run without `--mask_dir` to export maps only.
This mode is not used in the manuscript.

## 3. Integrated gradients for decoded EDV and ESV

Code: `src/echoverse_mae/interpretability/integrated_gradients.py`,
`scripts/export_volume_ig.py`. Method: Sundararajan, Taly and Yan (2017),
*Axiomatic Attribution for Deep Networks*.

### Target

For target EDV or ESV, the attributed function is the single-window decoded median
volume in mL,

```
F(x) = mean + std * model(x)[target_q][:, median_index]
```

using the checkpoint's own volume normalisation (`norms.pt`) and `median_index=2`
(the tau = 0.5 output). The model is in evaluation mode with parameters frozen and
selector sharpness alpha = 12. Input gradients pass through the full encoder, the
quantile head and the selector weights; the window itself is held fixed, so IG
explains the window's pooled output, not the discrete window choice or the
entropy top-three ensemble.

### Baselines

- `temporal_mean`: every frame replaced by the window's per-pixel temporal mean.
  An attribution then measures how a tubelet's departure from the window average
  changes the volume estimate. This baseline retains static appearance and is not
  a pure motion intervention.
- `black`: all-zero preprocessed intensity, which may lie far from the image
  distribution.

The two baselines ask different questions and may disagree.

### Integration and numerical checks

`attribute_volume` runs captum's `IntegratedGradients` with Gauss-Legendre
quadrature twice, at `steps` (default 32) and `2 * steps` (64) points, in float32
with autocast disabled (`export_volume_ig.py` also disables TF32). The 64-step
attribution is retained; the 32-step pass is the check. Diagnostics per target and
baseline:

- **completeness residual**: `sum(attribution) - (F(x) - F(baseline))` in mL;
  passes if `|residual| <= 0.05 mL + 0.01 * |F(x) - F(baseline)|`;
- **step stability**: relative L1 change between the 32- and 64-step
  attributions; passes at or below 0.05;
- captum's own convergence deltas for both step counts.

These are numerical tolerances, not quality criteria for the explanation.
Pixel attributions are also summed, signed and absolute, over each 2 x 8 x 8
tubelet (`aggregate_tubelets`). Reference value (manuscript): attributions
complete to within 10^-4 mL of the output difference.

### Running it

```bash
python scripts/export_volume_ig.py \
  --checkpoint zero_shot <run_dir>/best_finetune.pt <run_dir>/norms.pt \
  --manifest <manifest.csv> --split TEST \
  --npz_dir <npz_dir> \
  --out_dir outputs/paper/volume_ig/<run> \
  --stems <stem> [<stem> ...] \
  --baselines temporal_mean black --steps 32
```

`--checkpoint NAME CKPT NORMS` is repeatable; the first checkpoint selects each
study's window and every later checkpoint reuses the same source-frame indices
(or pass `--windows_json` to fix them). Stems must belong to the requested VAL or
TEST split (with `--fold` for fold manifests) and, where the manifest carries
patient groups, must not share a patient with TRAIN. Without `--stems` the first
study of the split is used. The output directory must be new or empty.

Outputs: `<out_dir>/<NAME>/<stem>/attributions.npz` (frames, frame indices,
decoded quantiles and curves, ED/ES selector weights, baselines, raw pixel IG and
tubelet sums and masses per baseline and target), `diagnostics.csv` (one row per
checkpoint, study, baseline and target), `matched_windows.json` and
`run_provenance.json` (hashes, split checks, and whether every completeness and
stability check passed).

Case-level rendering (overlays, videos, ECG alignment) is not part of the release.

## 4. Limitations

Attention weights describe where the encoder routes information, not why it
predicts a volume; received attention is not an explanation and mass in a region
is not contribution to the output. The pointing game measures spatial agreement
between the peak attention patch and a tracing-derived geometric ring at the
annotated phase; it is not a causal or perturbation test, and the ring is a proxy
for the myocardium. Late-layer keys mix information from other tokens, so a key's
position does not identify the input pixels that informed it. IG is
output-specific and satisfies completeness, but its maps depend on the baseline,
explain one fixed window, and do not establish anatomical validity.
