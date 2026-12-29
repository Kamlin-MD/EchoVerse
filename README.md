# EchoVerse

EchoVerse estimates left-ventricular end-diastolic volume (EDV) and
end-systolic volume (ESV), each as a set of predictive quantiles, from an
apical four-chamber (A4C) echocardiography clip, and derives ejection fraction
(EF) and its uncertainty from those two volumes. It needs no segmentation and no
frame-level labels: training uses study-level EDV and ESV only.

This repository is the code release (version 1.0.0) accompanying the manuscript

> K. Ekambaram, A. Arnab, P. Herbst, R. Theart. *EchoVerse: Learning a
> Probabilistic Volume–Time Analog for Echocardiographic Ejection Fraction.*
> Manuscript for IEEE Transactions on Medical Imaging.

- **Zenodo archive:** <https://doi.org/10.5281/zenodo.24310922>

It contains code, configurations and documentation only. No imaging data,
record-level outputs or model weights are distributed; see
[DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md).

## Method in brief

| Component | Reported configuration |
|---|---|
| Input | Grayscale A4C clip, scan sector masked with EchoROI, 112 × 112 pixels, native frame count kept |
| Windows | 32 frames at a length-dependent temporal stride (1, 2 or 4 for T < 64, 64 ≤ T < 160, T ≥ 160) |
| Encoder | ViT-B video transformer (12 layers, 768 dimensions, 12 heads), tubelet 2 × 8 × 8 |
| Pretraining | Masked autoencoder with uniform random 90% tube masking ("uniform-90"), 800 epochs, EchoNet-Dynamic TRAIN only |
| Head | Shared-volume quantile MIL head: one shared latent volume-time coordinate per window, pooled to EDV and ESV by soft extrema (softmax with sharpness ±α, α = 12) |
| Quantiles | 0.05, 0.25, 0.50, 0.75, 0.95, trained with the pinball loss on a single TRAIN-fitted volume normalisation |
| Training | Phase 1 (frozen encoder), then Phase 2 (layer-wise learning-rate decay, LLRD); checkpoints selected on validation approximate CRPS |
| External adaptation | Phase 3 (nested, patient-disjoint external adaptation) on MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI |
| Inference | Overlapping windows at a position stride of 16 frames; the entropy top-three windows (ranked by concentration of the median-quantile selector weights) are averaged |

**Outputs.** For each study, EDV and ESV quantiles in millilitres. EF is not
predicted directly. Its point estimate is the ratio of the median volumes,

    EF = 100 × (1 − ESV_0.5 / EDV_0.5)

and its interval is obtained by coupling the EDV and ESV quantiles with a
Gaussian copula (ρ = 0.82, selected on VAL by EF CRPS; 2,000 samples) and transforming each paired sample
to EF. The evaluation CLI uses the copula for cohort-level EF scores; it does
not write per-study EF intervals. Details:
[docs/inference_and_uncertainty.md](docs/inference_and_uncertainty.md).

**Naming.** The manuscript calls the pretrained encoders *uniform-r* and
*motion-r*, for uniform and motion-guided tube masking at ratio *r*. Motion is
measured as TV-L1 optical-flow magnitude per tubelet, so in this repository the
motion-guided arms are named `flow_r` (`masking_strategy: flow_guided`, configs
`configs/pretrain/flow_{50,75,90}.yaml`); the uniform arms are `uniform_r`
(`masking_strategy: uniform_random`). The identifiers are kept so that configs,
checkpoint hashes and the archived release stay traceable.

## Installation

Python 3.12 and pip. Install with pip only: a conda install of a package that
depends on `pytorch` can replace the pip-installed PyTorch stack.

GPU (reference environment, CUDA 12.8):

```bash
git clone https://github.com/Kamlin-MD/EchoVerse.git && cd EchoVerse
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0+cu128 torchvision==0.25.0+cu128
pip install -r requirements-lock.txt
pip install -e ".[dev]"
```

CPU only (sufficient for the test suite and the synthetic pipeline):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Optional extras: `.[preprocess]` (ONNX Runtime for EchoROI), `.[tracking]`
(Weights & Biases), `.[external]` (Hugging Face `transformers`, for converting
third-party encoders). `requirements-lock.txt` pins every package of the
tested reference environment; `requirements-lock-published.txt` records the
environment in which the reported model was trained (see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md#environment)).

## Quick start on synthetic data

No licensed data, GPU or network access is needed.

```bash
pytest -q -m "not slow"    # unit tests
pytest -q -m slow          # end-to-end synthetic pipeline
pytest -q                  # both
```

The `slow` tests generate synthetic clips, build manifests and folds, pretrain
a small MAE, export the encoder, fine-tune and evaluate. The same chain can be
run by hand:

```bash
export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=""
python scripts/make_synthetic_dataset.py --out_dir data/synthetic --n_records 12
python scripts/train_pretrain.py --config configs/smoke/pretrain_synthetic.yaml
python scripts/train_finetune_curve_mil.py --config configs/smoke/finetune_synthetic.yaml
RUN=$(ls -d outputs/smoke/finetune/checkpoints/*/ | tail -n 1)
python scripts/eval_curve_mil.py \
    --ckpt "${RUN}best_finetune.pt" --norms "${RUN}norms.pt" \
    --npz_dir data/synthetic/npz \
    --manifest data/synthetic/manifests/synthetic_labelled.csv \
    --split TEST --num_workers 0 --out_dir outputs/smoke/eval_test \
    --window entropy --entropy_position_stride 16 --entropy_top_k 3
```

The synthetic clips are moving geometric shapes. Their metrics carry no
information about model quality.

## Data preparation

EchoNet-Dynamic and MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI must be obtained from
their publishers ([DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md)).
Preprocessing masks the scan sector with
[EchoROI](https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation),
converts each study to a `(T, 112, 112, 1)` float32 array in [0, 1] at its
native frame count, and builds a manifest whose SHA-256 every run records. The
input contract, the commands and the procedure for other echocardiograms are in
[docs/preprocessing.md](docs/preprocessing.md); the full chain for both cohorts
is in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#level-b-published-evaluation).

## Model weights

The trained weights (encoder, Phase 1, Phase 2 and the volume normalisation) are
not public. They are available on reasonable request to peer reviewers and to
academic researchers for non-commercial research, under separate terms of use.
No weights derived from MIMIC data are shared. See
[DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md#model-weights).
The model can also be regenerated with the released code
([REPRODUCIBILITY.md](REPRODUCIBILITY.md#level-c-training-replication)).

One analysis also uses a third-party model as its frame-level reference: the
EchoNet-Dynamic segmentation network (DeepLabV3-ResNet50,
`deeplabv3_resnet50_random.pt`; Ouyang et al., *Nature* 2020). Its weights are
not redistributed here. Download them from the EchoNet-Dynamic release into
`weights/third_party/echonet_dynamic/`; the script checks the SHA-256 before
use. See
[docs/temporal_analyses.md](docs/temporal_analyses.md#full-clip-trajectory-against-segmented-lv-area).

## Inference

With the weights folder and preprocessed clips:

```bash
W=<weights folder>/phase2
python scripts/eval_curve_mil.py \
    --ckpt "$W/best_finetune.pt" --norms "$W/norms.pt" \
    --npz_dir data/echonet_dynamic_npz \
    --manifest manifests/echonet_labelled.csv \
    --split TEST --out_dir outputs/eval/echonet_test_entropy \
    --window entropy --entropy_position_stride 16 --entropy_top_k 3
```

For unlabelled clips, build a manifest with `scripts/build_manifest.py` and add
`--inference_only` (`--split` is then optional). The evaluator writes
`predictions.csv` (one row per study: EDV and ESV quantiles, window and selector
diagnostics, provenance columns), `metrics.json` (cohort metrics; labelled runs
only) and `run_provenance.json`. Before writing a labelled result it re-derives
the manifest's TRAIN membership and aborts if any evaluated study is in it.

## Reproducing the evaluations

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) describes three levels: inference with
the exact checkpoints, the published evaluation from raw data (EchoNet-Dynamic
TEST, MIMIC zero-shot, nested Phase 3 adaptation and the inference-time
analyses), and replication of training. The checkpoint chain and its hashes are
in [docs/checkpoint_lineage.md](docs/checkpoint_lineage.md);
[RELEASE_MANIFEST.md](RELEASE_MANIFEST.md) lists every distributed file with its
SHA-256.

Two parts of the evaluation depend on choices made on the EchoNet-Dynamic
validation split (VAL). The choices are fixed before TEST is scored:

| Analysis | Selected on VAL | Entry point |
|---|---|---|
| Full-clip trajectory: window trajectories stitched onto each clip's frame axis, compared with segmented LV area, with ED/ES event timing | Stitching configuration (frame stride, window step, aggregation) and event-detector prominence floor, frozen in `configs/analysis/volume_time_consilience.frozen.json` | `scripts/run_volume_time_consilience.sh`; [docs/temporal_analyses.md](docs/temporal_analyses.md#full-clip-trajectory-against-segmented-lv-area) |
| EF interval: Gaussian copula joining the EDV and ESV quantiles | Copula correlation, ρ = 0.82 | `scripts/analyse_copula_rho.py`; [docs/inference_and_uncertainty.md](docs/inference_and_uncertainty.md#selecting-rho) |

## Repository layout

```
src/echoverse_mae/
  models/            encoder, MAE, shared-volume quantile MIL model, read-out ablation heads, loading
  data/              manifests, pretraining / fine-tuning / evaluation datasets, augmentation
  inference/         window policies, latent curves, full-clip stitching, cycle analysis, beat read-out
  losses/            pinball loss
  metrics/           approximate CRPS, WIS, signed bias, bootstrap statistics
  masking/           motion-guided (optical-flow) masking (masking comparison)
  interpretability/  attention read-out, integrated gradients
  utils/             seeding, provenance, checkpointing, schedules, tracking, normalisation
  viz/               reconstruction panels
scripts/             preprocessing, manifests, training, evaluation, analyses, runners, release checks
configs/
  pretrain/          masking-comparison arms (uniform_90.yaml is the reported encoder)
  release/           effective configurations of the reported Phase 1 and Phase 2 runs
  sweeps/            W&B Bayesian sweep definitions
  smoke/             CPU-sized synthetic configurations
  analysis/          frozen VAL selections of the full-clip trajectory analysis
  finetune_curve_mil_phase*.yaml   canonical Phase 1, Phase 2 and Phase 3 configurations
probes/              frozen-encoder probe suite
tests/               synthetic test suite
docs/                method and analysis documentation
```

`data/`, `manifests/` and `outputs/` are created locally and are not part of the
release.

## Documentation

| Document | Contents |
|---|---|
| [docs/preprocessing.md](docs/preprocessing.md) | Input contract, EchoROI masking, NPZ format, manifests, other echocardiograms |
| [docs/checkpoint_lineage.md](docs/checkpoint_lineage.md) | Reported checkpoint chain, hashes, hyperparameter selection |
| [docs/inference_and_uncertainty.md](docs/inference_and_uncertainty.md) | Window protocol, derived EF and its interval, output schema |
| [docs/phase3_adaptation.md](docs/phase3_adaptation.md) | External cohort, zero-shot evaluation, nested Phase 3 adaptation |
| [docs/distribution_shift_bias.md](docs/distribution_shift_bias.md) | Signed bias against a named reference |
| [docs/ablations.md](docs/ablations.md) | Initialisation, read-out and masking comparisons |
| [docs/temporal_analyses.md](docs/temporal_analyses.md) | Latent volume-time curves, cycle pairs, window-shift equivariance, full-clip trajectory against EchoNet-Dynamic segmentation, ED/ES timing |
| [docs/interpretability.md](docs/interpretability.md) | Attention read-out, spatial pointing game, integrated gradients |
| [docs/probe_suite_design.md](docs/probe_suite_design.md) | Frozen-encoder probe suite (Suites A, B1, B2) |
| [probes/README.md](probes/README.md) | Running the probe suite |

## Intended use and limitations

EchoVerse is research software. It is not a medical device, has not been
prospectively validated and must not be used for clinical decision-making.
Predictive intervals are model-based and their coverage varies by cohort; on
the source cohort the volume intervals under-cover their nominal levels.
External evaluation covers one institution. The latent volume-time coordinate
is supervised only through its pooled extrema and is not a calibrated
frame-level volume curve.

## Citation

Cite the software with [CITATION.cff](CITATION.cff), and the manuscript once it
is published. Cite EchoNet-Dynamic, MIMIC-IV-ECHO,
MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI and, if you use the preprocessing pipeline,
EchoROI, as their publishers require; `CITATION.cff` lists them as references.

## Licence

The code and documentation are released under the MIT licence
([LICENSE](LICENSE)). The licence does not cover the model weights and confers
no rights over EchoNet-Dynamic, MIMIC-IV-ECHO or any derivative of either.
