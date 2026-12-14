# Data and model availability

This repository distributes code, configurations and documentation. It does not
distribute imaging data, data derivatives, record-level outputs or trained
model weights. Each dataset must be obtained from its publisher under its own
licence or data-use agreement.

## What is and is not distributed

| Artefact | Distributed here | How to obtain | Terms |
|---|---|---|---|
| Source code, configurations, tests, documentation | Yes | This repository | MIT |
| Synthetic test data | Generated on demand (`scripts/make_synthetic_dataset.py`) | Run the script | MIT; not valid for reporting results |
| EchoNet-Dynamic videos and labels | No | <https://echonet.github.io/dynamic/> | Stanford AIMI research use agreement |
| MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI v1.0.0 | No | PhysioNet, credentialed access: <https://doi.org/10.13026/713s-z339> | PhysioNet Credentialed Health Data License v1.5.0 |
| MIMIC-IV-ECHO v0.1 (record list for patient keys) | No | PhysioNet, credentialed access: <https://doi.org/10.13026/ef48-v217> | PhysioNet Credentialed Health Data Use Agreement |
| Preprocessed clips, optical-flow sidecars, manifests, fold files, probe tables | No | Rebuilt locally with the scripts ([REPRODUCIBILITY.md](REPRODUCIBILITY.md#level-b-published-evaluation)) | Derivatives of the datasets |
| EchoROI scan-sector model | No | <https://github.com/Kamlin-MD/UNET-Echocardiography-ROI-segmentation> (`pip install echoroi`; ONNX weights in the repository via git-lfs) | MIT (upstream) |
| Trained EchoVerse weights (encoder, Phase 1, Phase 2, normalisation) | No | On request; see [Model weights](#model-weights) | Separate terms of use |
| Phase 3 (MIMIC-adapted) checkpoints | No | Not shared | Derived from credentialed data |
| Third-party encoders (VideoMAE, ViViT, ViT) | No | Hugging Face, via `scripts/fetch_external_encoders.py` and `scripts/convert_external_encoders.py` ([docs/ablations.md](docs/ablations.md)) | Each under its upstream licence |
| Comparison models (EchoNet-Dynamic, EchoGNN, MCSDR, PanEcho, EchoCLIP, UVT, CoReEcho) | No | Each project's own repository | Each under its upstream licence |
| EchoNet-Dynamic segmentation weights (`deeplabv3_resnet50_random.pt`), the frame-level reference of the full-clip trajectory analysis | No | EchoNet-Dynamic release: <https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/deeplabv3_resnet50_random.pt>; place under `weights/third_party/echonet_dynamic/` (SHA-256 checked by `scripts/segment_lv_area.py`) | EchoNet-Dynamic code is MIT; the weights were trained on EchoNet-Dynamic, whose data use agreement applies |
| Record-level predictions, latent curves, attention maps, case figures | No | Regenerated locally | Derivatives of the datasets |
| Manuscript sources, figures and tables | No | Not part of the software release | — |

## Datasets

### EchoNet-Dynamic

Request access at <https://echonet.github.io/dynamic/> and accept the Stanford
AIMI research use agreement. Download the videos, `FileList.csv` (which carries
the TRAIN/VAL/TEST assignment used as released: 7,464/1,288/1,277 of 10,029
labelled studies) and `VolumeTracings.csv` (needed for the probe suite, the
temporal analyses and the pointing game). Preprocessing applies EchoROI to the
AVI files; see [docs/preprocessing.md](docs/preprocessing.md).

### MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI

The external cohort is the PhysioNet dataset MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI
v1.0.0 (<https://doi.org/10.13026/713s-z339>), derived from MIMIC-IV-ECHO v0.1.
Access requires PhysioNet credentialing, completion of the required human
subjects training and acceptance of the data use agreement. The dataset
provides A4C clips with the scan-sector ROI already applied and A4C and
biplane (BP) volume references keyed by study. The patient key needed for
patient-disjoint folds is joined from the MIMIC-IV-ECHO record list by
`scripts/build_mimic_labels.py` and is replaced by a salted one-way hash when
the manifest is built. Commands:
[REPRODUCIBILITY.md](REPRODUCIBILITY.md#mimic-iv-echo-ext-lvvolumes-a4c-roi-preparation).

### EchoROI

Scan-sector masking uses EchoROI, a separately released tool. Its public ONNX
model differs slightly from the model used to prepare the reported EchoNet
clips; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#echoroi-model). Cite EchoROI
if you use the preprocessing pipeline.

## Model weights

The trained weights of the reported model are not public. They were trained on
EchoNet-Dynamic under its research use agreement and are available on
reasonable request to:

- peer reviewers of the associated manuscript, and
- academic researchers, for non-commercial research.

Weights are supplied under separate terms of use, which restrict them to
non-commercial research, exclude clinical use and redistribution, and require
recipients to hold or obtain access to EchoNet-Dynamic under its own terms. The
package contains the pretrained encoder, the Phase 1 and Phase 2 checkpoints,
the volume normalisation, the effective configurations, the training provenance
files and SHA-256 checksums. The training-time hashes are listed in
[RELEASE_MANIFEST.md](RELEASE_MANIFEST.md) and
[docs/checkpoint_lineage.md](docs/checkpoint_lineage.md). Requests should be
addressed to the corresponding author (contact details in the manuscript) or
made through the repository's issue tracker.

No weights trained on MIMIC data are shared. The Phase 3 checkpoints are
derivatives of credentialed data, whose data use agreement does not permit
redistribution.

The model can be regenerated from the released code and EchoNet-Dynamic
(about 13 hours of pretraining and under an hour of fine-tuning on one RTX
5090); see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#level-c-training-replication).

## Licences

| Component | Licence |
|---|---|
| Code and documentation in this repository | MIT ([LICENSE](LICENSE)); commercial use permitted |
| Trained EchoVerse weights | Not covered by MIT; separate terms of use, non-commercial research only |
| EchoNet-Dynamic, MIMIC-IV-ECHO, MIMIC-IV-ECHO-Ext-LVVOLUMES-A4C-ROI and their derivatives | The respective dataset licences and data use agreements |
| Third-party weights used as references (EchoNet-Dynamic segmentation model) | Their upstream terms; not redistributed here |

The MIT licence confers no rights over the datasets, their derivatives or
weights trained on them. The authors cannot grant access to either dataset;
direct access questions to the data stewards.
