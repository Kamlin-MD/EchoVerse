# Preprocessing: from echocardiograms to model inputs

This is the authoritative specification of the input pipeline. Follow it and an
independent group can build the dataset the reported results were computed on,
or prepare their own echocardiograms for the same model.

Two datasets were used: EchoNet-Dynamic (development) and MIMIC-IV-ECHO
(external evaluation). Neither is distributed here; see
[DATA_AND_MODEL_AVAILABILITY.md](../DATA_AND_MODEL_AVAILABILITY.md).

---

## 1. The input contract

One compressed NPZ per study, named `<stem>.npz`:

| Key | Shape | Dtype | Range |
|---|---|---|---|
| `video` | `(T, 112, 112, 1)` | `float32` | `[0, 1]` |

`T` is the study's **native frame count**. It varies per study (roughly 30–350 in
the cohorts used here) and **must not be resampled to a fixed length**.

### Why full-length clips, not 32-frame clips

The encoder consumes exactly 32 frames, so it is tempting to write 32-frame files
and be done. That would silently destroy the method. Temporal window selection is
a **load-time** operation, and it needs the whole sequence:

* **Length-dependent stride.** The datasets pick a sampling stride from the study's
  own length, so that a 32-frame window spans a physiologically useful interval
  rather than a fixed number of frames:

  | Native length `T` | Stride `s` | Span covered `1 + 31s` |
  |---|---|---|
  | `T < 64` | 1 | 32 frames |
  | `64 <= T < 160` | 2 | 63 frames |
  | `T >= 160` | 4 | 125 frames |

  Implemented in `get_stride` / `compute_span` in
  `src/echoverse_mae/data/pretrain_dataset.py` and `finetune_dataset.py`. On files
  that are already 32 frames long, every study collapses to stride 1 — the stride
  rule has no effect and long studies lose their multi-cycle coverage.

* **Window position.** Pretraining samples a random start index per epoch; probing
  cycles through start / middle / end to find a window containing both annotated
  frames. With `T = 32` there is exactly one window and none of this applies.

* **Entropy-guided multi-window inference.** The headline evaluation protocol tiles
  each study into overlapping 32-frame windows (position stride 16), ranks them by
  the normalised entropy of the ED/ES selector weights, and averages the top
  `k = 3`. A 32-frame file yields one window, so the protocol degenerates to the
  compute-matched single-window baseline and the reported numbers cannot be
  reproduced.

* **Interpolation artefacts.** Squeezing a 250-frame study into 32 frames by
  index resampling or interpolation changes the apparent heart rate and blurs wall
  motion — the exact signal flow-guided masking is built to learn.

`scripts/preprocess_to_npz.py` asserts that the output frame count equals the
input frame count and fails the record otherwise. `tests/test_preprocessing_contract.py`
guards the same invariant.

---

## 2. Stage 1 — Region of interest and de-identification (EchoROI)

Clinical echo frames carry burned-in scanner output: ECG traces, scale bars, depth
markers, probe and vendor text, sometimes patient identifiers. Two reasons to
remove it before anything else:

1. **Shortcut learning.** Overlays are stable, high-contrast and often correlate
   with site or scanner. A masked autoencoder will happily spend capacity
   reconstructing a scale bar.
2. **De-identification.** Text burned into pixel data survives DICOM header
   scrubbing.

The reported pipeline masked everything outside the ultrasound scan sector using
a U-Net scan-sector segmenter, released as a standalone tool:

> **EchoROI** — scan-sector segmentation and de-identification for echocardiography.
> <https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation>

EchoROI handles the front of the pipeline — DICOM and frame ingestion, sector
segmentation, masking, optional cropping, and NPZ export — and its notebooks walk
through the process interactively. Install it:

```bash
pip install echoroi
```

The PyPI wheel ships the library and CLI but not the weights (they exceed PyPI's
size limit). Clone the repository, or download the model from its `models/`
directory:

```bash
git lfs install     # without this the clone leaves 134-byte pointer stubs
git clone https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation.git
# models/echoroi_unified.onnx   (124 MB, git-lfs)
# models/echoroi_unified.keras
```

The weights are git-lfs objects. Check what you actually got before running a
10,000-study job on it:

| File | Bytes | SHA-256 |
|---|---|---|
| `echoroi_unified.onnx` | 124,136,277 | `63ddab0437a75a7258c890fa16df55e437969882b12bc5d442c87d0605a0f01d` |

A 134-byte file is an LFS pointer, not a model, and `onnxruntime` will refuse it.
This repository also needs `pip install -e ".[preprocess]"` for `onnxruntime`.

The ONNX export runs under `onnxruntime` on CPU and needs no TensorFlow, which is
why this repository's preprocessing script takes the ONNX file.

### Which frame the mask comes from

One mask is predicted from a single representative frame — the middle frame of the
study — and broadcast across all frames. The scan sector is fixed by the probe and
display geometry for the duration of a recording, so per-frame segmentation would
add mask jitter to a static boundary at 100× the cost. Mask probabilities are
thresholded at 0.5, resized to the source frame size with nearest-neighbour
interpolation, and applied multiplicatively (non-sector pixels become 0).

---

## 3. Stage 2 — Standardise to the input contract

```bash
python scripts/preprocess_to_npz.py --help
```

The script does exactly four things, in this order, and nothing else:

1. Decode the study at its **native frame count**.
2. Apply the EchoROI scan-sector mask (skip with `--no_roi` if already masked).
3. Convert to single-channel and normalise to `float32 [0, 1]`.
4. Resize to 112 × 112 and save as `video`.

Normalisation precedes resizing. On a source that is not already 112 × 112 the two
orders differ by up to 0.5/255 per pixel, because resizing 8-bit data quantises the
interpolated result; normalising first is what produced the reported clips.

### EchoNet-Dynamic

EchoNet-Dynamic ships AVI files that the dataset authors have already de-identified
and cropped to 112 × 112, so only overlay removal is needed:

```bash
python scripts/preprocess_to_npz.py \
  --source avi \
  --input_dir  data/echonet_dynamic/Videos \
  --output_dir data/echonet_dynamic_npz \
  --roi_onnx   models/echoroi_unified.onnx \
  --num_workers 8 \
  --write_manifest manifests/preprocessed.csv
```

### External cohort (MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI)

The external cohort is published as a PhysioNet dataset:
<https://doi.org/10.13026/713s-z339>. It ships ROI-applied, 256x256 NPZ
derivatives alongside the full-resolution manual ROI masks, so no segmentation
step is needed and the ROI stage is already done. Each study is a `frames` array
of shape `(T, 256, 256, 1)` uint8. Only resize and normalisation remain:

```bash
python scripts/preprocess_to_npz.py \
  --source npz \
  --input_dir  data/mimic_iv_echo/npz \
  --output_dir data/mimic_iv_echo/npz_112 \
  --no_roi
```

`--source npz` accepts `video` or `frames` as the array key, `(T,H,W)`,
`(T,H,W,1)`, `(T,H,W,3)`, `(1,T,H,W)` and `(T,1,H,W)` layouts, and `uint8`,
`uint16` or float input. Name the key explicitly with `--in_key` if your export
uses another one.

### Provenance

With `--write_manifest`, a `.provenance.json` sidecar records the source and output
directories, the record count, the output contract, the resize mode, the observed
frame-count distribution, and the **SHA-256 of the ROI model** — so a preprocessed
set states which segmenter produced it.

---

## 4. Stage 3 — Optical flow sidecars

Flow-guided masking needs per-frame motion magnitude, precomputed over the
**full-length** masked sequence (TV-L1, which lives in OpenCV's contrib modules —
verify with `python -c "import cv2; cv2.optflow.DualTVL1OpticalFlow_create()"`, and
see [REPRODUCIBILITY.md](../REPRODUCIBILITY.md#environment) if that raises):

```bash
python scripts/compute_flow_raw.py \
  --npz_dir  data/echonet_dynamic_npz \
  --flow_dir data/echonet_dynamic_flow_raw \
  --no-overwrite
```

One `<stem>.npy` of shape `(T-1, 112, 112)` float32 per study. The training loop
applies the same temporal indices to the video and its flow sidecar, so the two
must share a timeline — another reason the NPZ keeps native length. Flow is needed
for pretraining only, not for fine-tuning or evaluation.

---

## 5. Stage 4 — Manifest

```bash
python scripts/build_manifest.py \
  --npz_dir data/echonet_dynamic_npz \
  --labels  data/echonet_dynamic/FileList.csv \
  --out     manifests/echonet_labelled.csv
```

`build_manifest.py` prints the manifest SHA-256, which every run's
`run_provenance.json` records. Use `--min_frames 32` to exclude studies shorter
than the model input rather than zero-padding them, and `--group_col subject_id
--hash_group_ids` on cohorts with repeat imaging so folds can be patient-disjoint.

---

## 6. Probe dataset (encoder selection)

Selecting the pretrained encoder used a suite of frozen-encoder probes that ask
whether embeddings carry cardiac phase information. Those probes need a table of
studies in which **both** annotated frames are visible in one deterministic
window, which is a separate derived artefact from the clips:

```bash
python scripts/build_probe_dataset.py \
  --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
  --filelist        data/echonet_dynamic/FileList.csv \
  --out_dir         data/echonet_dynamic
```

Outputs `probe_candidates.csv`, `_train.csv`, `_val.csv` and a provenance
sidecar. Point the probe registry's `data.train_csv` and `data.val_csv` at the
`_train`/`_val` files ([probes/README.md](../probes/README.md)).

### Construction rules

1. Keep traced frames whose Simpson disc count is plausible (18–22; the
   annotation protocol uses ~20). A truncated tracing gives a meaningless area.
2. Compute a disc-summation area proxy per traced frame. Each row is a disc with
   endpoints `(X1,Y1)`–`(X2,Y2)`: width is the disc length, thickness is the
   central difference of disc midpoints along the long axis. Disc rows are read
   in file order, which is apex-to-base, and are deliberately not re-sorted.
3. Per study, **ED is the maximum-area traced frame and ES the minimum.** The
   ordering ED > ES in area therefore holds by construction — there is no case
   where the labels need swapping.
4. Try window positions `start`, `middle`, `end` in that order under the shared
   temporal sampler and keep the first whose stride-sampled indices represent
   both ED and ES. Under `--window_match exact` (the default) the sampled indices
   must land on the traced frames themselves; under `nearest` the closest sampled
   frame within `--match_tolerance` stands in, and `ED_match_err`/`ES_match_err`
   record by how much. Studies where no position works are dropped: the probe
   label would otherwise refer to a frame the encoder never sees.
5. Convert in-clip positions to chunk indices (`t // 2`), giving the 16 temporal
   chunks the encoder emits for a 32-frame clip.
6. Partition on the official split (`--split_mode official`, the default): probe
   heads fit on EchoNet TRAIN studies and are scored on VAL studies, so one
   partition boundary runs through every stage of the pipeline.
   `--split_mode stratified` restores the earlier behaviour, a `--val_frac` draw
   stratified by (window mode, ED chunk, ES chunk), and is kept only to
   reproduce earlier runs.

### The split filter matters

Encoder selection is a model-selection decision. Letting it see the held-out TEST
split — even only through ED/ES annotations — is leakage, so the script filters to
`TRAIN VAL` by default and partitions on the official split:

| `--splits` | `--split_mode` | Candidates | Train / Val | Held-out studies included |
|---|---|---|---|---|
| `TRAIN VAL` (default) | `official` (default) | 1,425 | 1,220 / 205 | none |
| `TRAIN VAL` | `stratified` | 1,425 | 1,132 / 293 | none |
| `ALL` | `stratified` | 1,668 | 1,325 / 343 | 243 EchoNet TEST |

The last row draws on TEST studies and is not used for any probe result; probe
partitions are built from TRAIN and VAL only. See
[probe_suite_design.md](probe_suite_design.md).

### Exact and nearest window matching

Exact matching is selective: only about one study in six qualifies, and whether
one does depends on whether the stride divides the ED-to-ES interval — which
correlates with video length, and so with heart rate and acquisition. The effect
is measurable, so a larger, less selectively drawn table exists as a
sensitivity check.

| `--window_match` | Candidates | Train / Val | stride 2 / stride 4 | Mean label error |
|---|---|---|---|---|
| `exact` (default, primary) | 1,425 | 1,220 / 205 | 60% / 38% | 0 frames |
| `nearest` (sensitivity) | 8,636 | 7,364 / 1,272 | 38% / 61% | 0.80 frames (max 2) |

At `tubelet_t = 2` a 2-frame error can move a chunk label by one, which is why
`exact` stays primary and `nearest` is the check rather than the headline.

### What reproduces, and what does not

The candidate table is fully determined by the two input CSVs and the sampler, and
is reproduced exactly — verified in both configurations: 1,425 rows under the
default filter, and 1,668 rows identical in all twelve columns against the
superseded unfiltered table.

Under `--split_mode official` the partition is determined by the inputs alone and
needs no seed. Under `stratified` it is drawn per stratum from stem-sorted members
under `--seed`, which makes it independent of input row order; the originally
reported partition was drawn in a row order the input CSVs do not determine, so
its exact membership is not recoverable from them — sizes (1,325 / 343) and
per-window-mode balance match, individual assignments do not.

---

## 7. Reproducing the reported cohorts exactly

The pipeline is deterministic: same inputs and same ROI checkpoint give
byte-identical NPZ files. Verified on this repository's script against the clips
the reported results were computed on:

| Cohort | ROI checkpoint | Result |
|---|---|---|
| EchoNet-Dynamic (20 studies) | the checkpoint used for the reported run | 20/20 byte-identical |
| MIMIC-IV-ECHO (6 studies) | none needed (pre-masked source) | 6/6 byte-identical |

One caveat, stated precisely. The reported EchoNet run used an
EchoNet-specific U-Net checkpoint predating EchoROI's public release; the
distributed `echoroi_unified.onnx` is a later checkpoint of the same architecture,
trained on 1,355 annotated frames across eight datasets and covering more views and
vendors. Substituting it changes the mask slightly, so the resulting clips are not
byte-identical to the reported ones. Measured over 120 EchoNet studies:

* native frame counts identical: 120/120
* scan-sector agreement (Dice over the retained-pixel support): median 0.997,
  5th percentile 0.982, minimum 0.960; 109/120 studies above 0.99
* pixel intensity: median MAE 0.00025 (max 0.0034); median 0.25% of pixels
  differ by more than 1/255 (max 3.8%)

Every differing pixel lies inside the region where the two masks disagree (checked
across 30 studies: no pixel differs anywhere the masks agree), so the divergence is
entirely a sector-boundary effect and not a change to the image content. It is
small, but it is not zero, and downstream metrics are not claimed to be
bit-reproducible across the two checkpoints. Use `echoroi_unified.onnx` — it is the citable, obtainable,
better-validated model — and record its SHA-256 in your provenance.

---

## 8. Bringing your own echocardiograms

The model takes a grayscale 112 × 112 cine loop, so any B-mode echo can be fed
through it. What it was trained and evaluated on is apical four-chamber (A4C) views
with left-ventricular volume labels; other views and modalities are out of
distribution and there is no evidence here about how it behaves on them.

1. **Export the pixel data.** DICOM, AVI, MP4, or frame directories. Keep one
   study per file and keep every frame. If your export has a fixed-length or
   "representative frames" option, do not use it.
2. **Run EchoROI.** Its CLI de-identifies frame directories in one step:

   ```bash
   echoroi predict \
     --model-path models/echoroi_unified.keras \
     --input  path/to/frames/ \
     --output path/to/masked/ \
     --deidentify
   ```

   For DICOM, its dataset-preprocessing notebook (`notebooks/04_dataset_preprocessing.ipynb`)
   goes from a DICOM directory to compressed NPZ. Aim for a square,
   sector-masked array per study — 256 × 256 is what the external cohort used.
3. **Standardise** with `scripts/preprocess_to_npz.py` (`--source npz --no_roi`, or
   `--source avi --roi_onnx ...` to mask video files directly). Add `--letterbox`
   if your frames are **not** square: it preserves aspect ratio and zero-pads to
   centre the sector, matching `preprocess_video_spatial` in
   `src/echoverse_mae/data/eval_dataset.py`. A direct resize of a non-square frame
   stretches the sector anisotropically and distorts chamber geometry, which
   matters for a model that estimates volume.
4. **Check the contract** (section 9).
5. **Build a manifest.** Evaluation needs `stem` plus `edv_ml` / `esv_ml` for
   labelled metrics; unlabelled inference needs only `stem`. Add
   `--group_col`/`--hash_group_ids` if a patient contributes several studies.
6. **Frame rate.** The stride table assumes roughly 30–60 fps, as in both cohorts.
   Much slower or faster acquisition changes the physiological span a 32-frame
   window covers, and the thresholds would need revisiting.

Predictions on data unlike the development distribution carry a systematic offset,
not just wider scatter, and the prediction intervals are uncalibrated there. See
[distribution_shift_bias.md](distribution_shift_bias.md) before reporting anything.

---

## 9. Validating a preprocessed set

```bash
python - <<'PY'
import glob, numpy as np
files = sorted(glob.glob("data/echonet_dynamic_npz/*.npz"))
lengths, bad = [], []
for f in files:
    with np.load(f) as z:
        if "video" not in z:
            bad.append((f, f"keys={list(z.keys())}")); continue
        v = z["video"]
        if v.ndim != 4 or v.shape[1:] != (112, 112, 1): bad.append((f, f"shape={v.shape}"))
        elif v.dtype != np.float32:                     bad.append((f, f"dtype={v.dtype}"))
        elif v.min() < -1e-3 or v.max() > 1 + 1e-3:     bad.append((f, f"range=[{v.min():.3f},{v.max():.3f}]"))
        else: lengths.append(v.shape[0])
print(f"{len(files)} files, {len(bad)} malformed")
for f, why in bad[:10]: print("  ", f, why)
if lengths:
    a = np.array(lengths)
    print(f"frames: min={a.min()} median={int(np.median(a))} max={a.max()}")
    print(f"unique lengths: {len(set(lengths))}  (1 means the set was resampled — wrong)")
    print(f"studies shorter than 32 frames: {(a < 32).sum()}")
PY
```

A healthy set has many distinct frame counts. If `unique lengths` is 1, the clips
were resampled to a fixed length and section 1 applies.

---

## 10. Pitfalls

| Symptom | Cause |
|---|---|
| Every file has `T = 32` | Fixed-length resampling in preprocessing. Section 1. |
| Entropy windowing gives the same answer as the single-window baseline | Only one window fits, i.e. `T = 32` clips. |
| Overlays visible in reconstruction panels | ROI masking skipped. |
| `KeyError: 'video'` | Array stored under another key. Pass `--in_key`. |
| Flow sidecar length mismatch | Flow computed on a different (e.g. trimmed) version of the clips. Recompute from the final NPZ. |
| Stretched, squashed sector | Non-square source resized directly. Use `--letterbox`. |
| Cohort size differs from the reported count | Short studies zero-padded instead of excluded. Use `build_manifest.py --min_frames 32`. |

---

## 11. Citation

Cite EchoROI alongside this software if you use the ROI stage:

```bibtex
@software{ekambaram2026echoroi,
  author       = {Ekambaram, Kamlin and Arnab, Anurag and Herbst, Philip and Theart, Rensu},
  title        = {{EchoROI}: Scan-sector Segmentation and De-identification for Echocardiography},
  version      = {0.1.0},
  date         = {2026-02-21},
  url          = {https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation},
  license      = {MIT},
  year         = {2026},
  note         = {Python package \texttt{echoroi} on PyPI (0.1.0, 2026-03-21)}
}
```

Cite EchoNet-Dynamic and MIMIC-IV-ECHO directly as their publishers require.
