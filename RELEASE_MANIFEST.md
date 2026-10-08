# Release manifest

Every artefact distributed in this release, with its SHA-256.

```bash
python scripts/check_release_hygiene.py                  # gate: no restricted material
python scripts/generate_release_manifest.py --check      # gate: this file is current
```

`RELEASE_MANIFEST.md` is excluded from its own inventory: a file cannot carry the
hash of its own final bytes. Verify it with `--check`, which recomputes every
other hash and compares.

## Contents at a glance

- **223 files** (excluding this manifest), 2024 KiB total
- Every file is source code, configuration, documentation or release metadata
- **No** data, imaging, clinical text, record-level outputs or model weights
- Largest file is 68 KiB

## What is not in this release

See [DATA_AND_MODEL_AVAILABILITY.md](DATA_AND_MODEL_AVAILABILITY.md) for how to
obtain each item.

| Excluded | Reason |
|---|---|
| EchoNet-Dynamic and MIMIC-IV-ECHO data, in any form | Dataset licence / data-use agreement; obtain independently |
| Preprocessed clips, optical-flow sidecars, dataset manifests and fold files | Dataset derivatives; rebuilt locally by the scripts |
| Trained model weights | Trained on research-use data; available to reviewers and academic researchers on request |
| Record-level predictions, curves, attention maps and case figures | Dataset derivatives |
| Manuscript sources and figure-generation notebooks | Not part of the software release |

## Licence

All files listed below are distributed under the MIT licence (`LICENSE`).
The licence covers this repository's code and documentation only. It grants no
rights over EchoNet-Dynamic, MIMIC-IV-ECHO, any derivative of either, or any
model weights trained on them.

## Third-party provenance

| Component | Origin | Notes |
|---|---|---|
| ViViT-style encoder blocks | Original implementation in this repository, following the ViViT architecture (Arnab et al., 2021) | Independent implementation, not vendored code |
| MAE training scheme | Original implementation, following He et al. (2022) | Independent implementation |
| `requirements-lock.txt` pins | PyPI and the PyTorch CUDA 12.8 index | Each under its own upstream licence; not vendored here |

No third-party source code is vendored into this repository.

## File inventory

### Release metadata and documentation

| File | Bytes | SHA-256 |
|---|---:|---|
| `.github/workflows/ci.yml` | 2954 | `09d69fbf1611c8ca4addf934a0b56025cbc01c5d7b8f4a65b78f65b7a8471b38` |
| `.gitignore` | 1776 | `94a9e90867ae4a1b750d7cd9b13c21419d9bcca40286aa9b7e09fa49be93431a` |
| `.zenodo.json` | 2864 | `7215fd400b14227ffd9ab06a04d7056491412efa7bf7645ea575ef58c5b73546` |
| `CHANGELOG.md` | 3490 | `6d57c3f09f2997c3029f3f1ff808eeab79862485915d4912ebf2cbba634134c6` |
| `CITATION.cff` | 5406 | `6c3b90c3b8607adf9d44535f9495fc6b911f9f1a289bb61766c3108202565b94` |
| `DATA_AND_MODEL_AVAILABILITY.md` | 5911 | `19049d76e9712b1912d91e6cd965ba519c831813f3f19ba6b8dbeb4fd590fdd3` |
| `LICENSE` | 1073 | `a3b1a0950ff9dfd736631f16f1a1332ff708ccf38bfbd893eff1ea106f754cc9` |
| `README.md` | 11348 | `f22937dfd5030e529ccfc016143063b4df9a0af90bf27e8bf454d672e1089b23` |
| `REPRODUCIBILITY.md` | 18653 | `020b8eeb9a09f26582a19d02ef2c830af121cf46168223008caff0616098040d` |
| `docs/ablations.md` | 15964 | `0526e45cecddf8efccc4a462d53a8252b282c70e66ee3d697d405ca3f0a8491f` |
| `docs/checkpoint_lineage.md` | 12228 | `64f289f162f17c7365e819f35b3e79941ada844698b236779600d9bded58c644` |
| `docs/distribution_shift_bias.md` | 7239 | `3ff4f39114402fc2898fdf403d509724a4d1b8eedda312740293406f7c87b772` |
| `docs/inference_and_uncertainty.md` | 13571 | `d6f95db8740b45a15f4f1ad249660ad664224e23c1195082d23020376ad7485e` |
| `docs/interpretability.md` | 15212 | `30957659594688d45fb7ee0018d8783b102d08cfbf7e7df1e220e5931f61dcff` |
| `docs/phase3_adaptation.md` | 15326 | `c7151c185e4bf89c53fd940084d0820dbdaf6e54c8f0e442a5c1e59daac48d26` |
| `docs/predictions/flow_90.json` | 2447 | `e92f0a7d6785836ab859d32763fc8bd283a9085258c41d589375390415f73500` |
| `docs/predictions/uniform_75.json` | 2451 | `33fd5e993d3a693efafddafd6a0cc6d44b5e28954a8a47e868e40fc8481c259c` |
| `docs/predictions/uniform_95.json` | 2209 | `bcbd16e9fb51459577778eff8bc8a62b74a9746dbf8653c8c2d1f1a27d901024` |
| `docs/preprocessing.md` | 20364 | `6966abf5bb5560e06f4bcc4bb3bb7758f71b9a4e23d8af3adc9c1d91c61228f8` |
| `docs/probe_suite_design.md` | 13059 | `1fa44bbe11920c817494d7420d55b3f015aa1d2e5449f8e2d5f9cbe8260d39a9` |
| `docs/temporal_analyses.md` | 10347 | `d58a985549a49d3957675e90376267baf1165b675c4b39bcea49e719bbcbad6c` |
| `pyproject.toml` | 4402 | `5f87fdea2bc196d838b7c671be08b8faaad76c873a1389643bdca8f9e41e358d` |
| `requirements-lock-published.txt` | 3410 | `db30de5985ba27cd95c1cc17cf8b6dc8cb176fbbfe7f5259b59a74b157a0a2b3` |
| `requirements-lock.txt` | 2698 | `a9828492e50fbb1a34dbc571437aafdc8b17f4b3ac52eb134a3bf40f00e00845` |

### Package source (`src/echoverse_mae`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `src/echoverse_mae/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/data/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/data/augmentation.py` | 11504 | `224de1bd7e36bd41f7c90be46b9f0574348c349b3945e3857e97814eb3280f2c` |
| `src/echoverse_mae/data/eval_dataset.py` | 12758 | `30ebda991d0a3a5530e10c50df8d12fd4a1974b0777b65f4c0790a4c6db4af02` |
| `src/echoverse_mae/data/finetune_dataset.py` | 16409 | `a0294402f4d63acd4e33932beaaf2236a6a2374fbdc5bdfba44f4ac7cbe11446` |
| `src/echoverse_mae/data/manifest.py` | 17942 | `5cf763652df78ac23396a18555de8f39e640c1871d59a2e21cdd02cd659e1aaf` |
| `src/echoverse_mae/data/pretrain_dataset.py` | 13248 | `25f1ca061ddd33953ee9ead96a074f87dbf26dfa1b21ecaaede781ca1c0b0c09` |
| `src/echoverse_mae/inference/__init__.py` | 134 | `1f5d215f92c425f3cd589f3f95555d2a25c0e1192e151fa3704a499787507aee` |
| `src/echoverse_mae/inference/beat_readout.py` | 11792 | `4b03a957c50838cd5a59f910aa28d9169c72ce9246c4d0192d5d8291426a4353` |
| `src/echoverse_mae/inference/curves.py` | 1621 | `8727e7cd1dd38f701e51224331eea49660a5fb7ce29637cd3e6fcf6acb5c3dea` |
| `src/echoverse_mae/inference/cycles.py` | 23058 | `5715eba521d5f946026e835dd5b0abd33b0891f915dbfa1be8a4e21d2368606e` |
| `src/echoverse_mae/inference/forward.py` | 2463 | `572413db01161a89c0611173d279836fbfe3bf67a875015362ab6e501a09caaf` |
| `src/echoverse_mae/inference/window_policy.py` | 10028 | `27e0894a1b2214881051923f744b6e2be1adb11dd776b8246090fbbc6a64a0ed` |
| `src/echoverse_mae/inference/windows.py` | 4302 | `419537b10510cc0a26e637286a9b6f21e4d595413a85740b7e9986428678ad35` |
| `src/echoverse_mae/interpretability/__init__.py` | 538 | `bbc66925309fedc1964bd6104b90744bbef4ba87bf828c55fedf2146e710306c` |
| `src/echoverse_mae/interpretability/gsa.py` | 9890 | `93fd90ac54195024db68d5ac5c7a7c48a80070ca394cc31fdbbf9eb2e83fdc93` |
| `src/echoverse_mae/interpretability/integrated_gradients.py` | 4462 | `bec5b4e2c00ce52b57454157454a7567f8b9b6e26cd5782a64f6f0725037be64` |
| `src/echoverse_mae/interpretability/study.py` | 4238 | `72e408d3f9552b952d689c5bc4a1d23313aff9e0192434adb5e11674c5494eda` |
| `src/echoverse_mae/losses/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/losses/quantile.py` | 704 | `bfd12464aadec746396db1a3dd1b38c13cb1bd8cc67e4ac8b56ad18154b0c287` |
| `src/echoverse_mae/masking/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/masking/flow_masking.py` | 13411 | `5fd84cfa9e7b9be9cd508fe311ee02fdf37ecb96d6223d5c79ec895300750dc1` |
| `src/echoverse_mae/metrics/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/metrics/bias.py` | 3854 | `62a49b94d80ef13124536add7a518b19b256ee5123e15cce29224a4c2f1cee5c` |
| `src/echoverse_mae/metrics/ordering.py` | 9096 | `2268b92665b0018bf582089d7f2f1045b89476eb10421002aa632398f6aad3ed` |
| `src/echoverse_mae/metrics/proper_scoring.py` | 6230 | `56317c95f74f83376abfe1ef4032272f75e51ea03fe82c2b3bf76044d9490665` |
| `src/echoverse_mae/metrics/stats.py` | 2860 | `507e98d764c87e067461957e6e4112e1594d7a0f0b06603e8cd2f69f98e83c52` |
| `src/echoverse_mae/models/__init__.py` | 299 | `0a1c54bc5df8999a5049aa6d6a5919aa74018e06156657f9c2b05ad0a4ffc182` |
| `src/echoverse_mae/models/blocks.py` | 10299 | `729269604802d2bdf95b005e061b6b8bb104475f58eddd0a9a8fc0158f6254df` |
| `src/echoverse_mae/models/encoder.py` | 7350 | `186dc031351091a93eeca14171175b606f48286ac0a82c3e42cfc826e0bb3790` |
| `src/echoverse_mae/models/encoder_probe.py` | 2842 | `0c875907d53254b073f8847486d86ec3fe7cf6f54e782c9898f90479ae96e2bd` |
| `src/echoverse_mae/models/loading.py` | 5167 | `74c78344b48e92fcb58ece4762cb1bf126b534ce530afde1ad70ec0afd5d406c` |
| `src/echoverse_mae/models/mae.py` | 17717 | `4f4ed8236942d2da57d3761a4fe8c834e972513d4884623e431110bd4c221477` |
| `src/echoverse_mae/models/readout_ablation.py` | 20666 | `17832922a6c6eed54da2869c41f57180028617554752e6f43c4b334d27080691` |
| `src/echoverse_mae/models/vivit_curve_mil.py` | 7639 | `2b0eac4849b5f4cdc1066ffd64571acb3229c40a91bf5ee476b5d0c29c949f4f` |
| `src/echoverse_mae/utils/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/utils/checkpointing.py` | 7185 | `7f34b7888b5d2561e2ffb4cf7d055ff2ff1f77e96959739ae2665bc4a2392530` |
| `src/echoverse_mae/utils/device.py` | 1371 | `c50ab51daed8272be56ff1e36bd5cb0ea4c344be0fbcc58fe8338690645bf8d3` |
| `src/echoverse_mae/utils/label_noise.py` | 3399 | `86484e34901b509ae12c5fe562ef3370f7bd16e33314152bfaf55cac88bf3b0b` |
| `src/echoverse_mae/utils/lr_schedules.py` | 1407 | `ab5f21b733a61fb17b34c328161edc6d5b345cdd673e260c6f9b5da61b0d067f` |
| `src/echoverse_mae/utils/normalization.py` | 6816 | `5c11fbf2c4619c0716291ea9a8743c18164b9ce0ecbc3fc9bde1b8386b43ecf3` |
| `src/echoverse_mae/utils/provenance.py` | 6451 | `3fb1326b5a0dfb45f14ea4e1b524f4787fae645f4e1997f1276e80528d31d669` |
| `src/echoverse_mae/utils/seed.py` | 1349 | `e6e7beb2108b4d400297015e7e8fbd1f0c6e9bfa0d40c846a799847e6b38943b` |
| `src/echoverse_mae/utils/tracking.py` | 8681 | `bac2946ea481aef6dcd9267163035748d010395d94474cd6bfb3f7f0de927ff1` |
| `src/echoverse_mae/viz/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/viz/pretrain_viz.py` | 9021 | `5b5e5cef5dbf6bcaa75f01bc53f126a57e4dc9cd2db3a34bab47c74bff56e794` |

### Scripts

| File | Bytes | SHA-256 |
|---|---:|---|
| `scripts/analyse_alpha_training_sweep.py` | 7789 | `6d169b9f0e0c75e624f4ebeb9484677639eebfbbf69317456fd438d94573abdc` |
| `scripts/analyse_clinical_utility.py` | 22197 | `f0f495195be0a567c495530f9137a5853f5db6390283ba44582515d9b23bd935` |
| `scripts/analyse_convention_adaptation.py` | 28886 | `6cadba2e8dc6c38d2c3501b1630c7fa9b2d962ccf657eb4730ca69bb8dee8308` |
| `scripts/analyse_gsa_maps.py` | 9573 | `1599c23008d8a785323c3c0740f2cedc46af4aca62200927ed69762294f168d9` |
| `scripts/audit_attention_heads.py` | 10858 | `621928b17876c3dedfc31edaa632336a8d42ffeecd0a849ef4e3168ecb6cb1b0` |
| `scripts/audit_reference_convention.py` | 19835 | `f47d1e39cb05c5bcea4310dea3632a5f01d564d80b0d2d200d135f095845c25f` |
| `scripts/build_ed_es_labels.py` | 6911 | `5358b0689de8838e8ab3516d51a083aed7bf18ee9eec8fef53f165f05f87a57e` |
| `scripts/build_manifest.py` | 12020 | `8dc5314823f1a12e7771298914dc2a033af462229200cd19602830b59b6631ee` |
| `scripts/build_mimic_labels.py` | 6246 | `af318cd9ebfdbdce16632b8f96dfc23d2584bf1b85a5bf295c2f4f94f5040f63` |
| `scripts/build_probe_dataset.py` | 22744 | `527022e7f62a1d2a553354ab1fa929318108ee53d0721349f067fb375fc5d9b5` |
| `scripts/build_ssim_reference.py` | 12718 | `14e01c366eb2c5ce3c54c863eac84b2be4b140e826577a0b09fa01567d4942ac` |
| `scripts/build_tracing_masks.py` | 7352 | `e25b5b305bf7a29977c52fcd81b44f981fbc2de8bd9773cb7fb6f06b6634acbe` |
| `scripts/check_release_hygiene.py` | 10682 | `a7bed58483388fbbfb182e97b70af22aafb0ef4751912671b6b12b65398d24e1` |
| `scripts/compute_flow_raw.py` | 6841 | `274bc5989a15caf12160b3eaa9e843d501f0733e0f2774e88291be1ad683908a` |
| `scripts/convert_external_encoders.py` | 21959 | `dd45b0947e067f8f6ddf8b33487c0bc89be293a9d07f961fc5ee01a444d17cf0` |
| `scripts/derive_ef_uncertainty.py` | 19523 | `1d93d70de1a62b0ad42a17db92089029914343fa6e77279c3d3f9d7befa4ec20` |
| `scripts/encode_frozen_embeddings.py` | 8629 | `b8fb6a1a76a33de5bcdeb1b360b217a71d0c6c0cd1b8a7345ff6307c05074735` |
| `scripts/eval_beat_readout.py` | 6843 | `81f633ae24fff9685f869d273939f0a6b6d36a1ef7af58707ffe3c5e27ec46f4` |
| `scripts/eval_beat_readout_cross_policy.py` | 3623 | `ebabd4974f295aefe93017a61821411ff4727f80c8d71145cfc0f4ec6ecf6448` |
| `scripts/eval_curve_mil.py` | 69407 | `841bfa8c1f441ed0faf693c0728dbd2004c5be10b3de4eb33c6ae6b5e7b28d81` |
| `scripts/eval_cycle_pairs.py` | 50433 | `b6adfbef2f07d355c84e3a5b7f4584a133b8dbbe477e21c7f47fcdd0a7018bb5` |
| `scripts/eval_cycle_shift_equivariance.py` | 24449 | `fbb84031922109f2beff755adb39edf6c72a80cc9129816c30f9f3b3aca9df4e` |
| `scripts/eval_gsa_spatial.py` | 34017 | `27c398a8a9fa4736ace632e62332668b7ec0d1dae4b5c423e19d95accbe593bb` |
| `scripts/eval_readout_arms.py` | 23708 | `b9b3fad46f19f05c06c7bf119af1fb9fa885ffb741b5c9f9212c10eda08c708a` |
| `scripts/eval_temporal_localisation.py` | 24952 | `4f901aaac27e2c6317ca6e27fe1f7f3089c08d435d8ae1fbfbaaaf2af22dcd2d` |
| `scripts/eval_window_policies.py` | 14282 | `8861d488ff9ca8d70f63203318729fa7bcdf4d91cb20cdf5af5822bcf62fab1b` |
| `scripts/evaluate_probe_cascade.py` | 38627 | `1c206655a45ca398c8d522a7800b3220b0e1826fbf4b5ce2ac623c9580e32f77` |
| `scripts/export_baseline_encoders.py` | 16313 | `969d467733d7f218e0e4f3cb361a31529d6f22ed5944c270ab3a78e961725fda` |
| `scripts/export_encoder_checkpoint.py` | 8414 | `00fa0f6aa711d39cf47c4fae4d85b91ae29e54db844c28af48bb27ef583f8e99` |
| `scripts/export_volume_ig.py` | 8850 | `b4202389904470d34b3fb150506acf8ab6c601cf5e4efe31a7185344a586b9b2` |
| `scripts/fetch_external_encoders.py` | 7636 | `6a072c0e4f137bed9305ca5b602653f4d1cd83a0dfcffdf9ff18bdf54086c1f7` |
| `scripts/generate_cv_folds.py` | 8004 | `cd65c3140bd48ca8c805d5eb725ab8d9b9ac9b4758b7b5df0c2c57853213e384` |
| `scripts/generate_nested_cv_manifests.py` | 16149 | `f712bab1b3045c90cf39a20288af8f40c472f2473aee7c2da4104b33b883beb9` |
| `scripts/generate_release_manifest.py` | 11676 | `265b67efd8550882a63f1d823292b10fef282aec1bc09f71da1f1799d56d3db7` |
| `scripts/lib/eval_cohorts.sh` | 2142 | `8ee71e4562fb0c5a3f28430b7189b2211a4cc2470d9074f4e9e1b030b3670103` |
| `scripts/make_probe_followup_configs.py` | 22254 | `ebbc246a37d21096b4cae93c8ce5b2bc438254aabd20c2271834cbd3e4a704bc` |
| `scripts/make_readout_sweep_configs.py` | 8636 | `2697adf46c2b204c1f73c938e1706d64b9fa8a41101ef482d53dd302c5de3cdc` |
| `scripts/make_synthetic_dataset.py` | 6441 | `96309844c59cd787da5e27c657e0c262029a9919d6bdf232671699a8b70e6966` |
| `scripts/pool_window_policies.py` | 4428 | `a0d0c045c78e0cc31de12683ea0945b7b2c3ee4932d703a94986bf625b509d6d` |
| `scripts/preprocess_to_npz.py` | 22042 | `eeae88f8757aec528842badc186e0ce0dbd9c5bb8c47d66935cd98f4a1328bf0` |
| `scripts/pretraining_ablation_clustered.py` | 4414 | `92d42e542dbf659a780b0b8ad51b1627024dfea6e0ee33b7ddf4fdb5bb837da3` |
| `scripts/probe_frozen_volume_signal.py` | 18602 | `e3238f3682fca5f69910b110550deae3c62d825d1be00c066266afbcac558c8e` |
| `scripts/register_prediction.py` | 11807 | `be37498cc9d1b8564b6dd91edaf93af21d9b6e8d0277270bdbaee45d3fa79eb1` |
| `scripts/run_alpha_training_sweep.sh` | 8606 | `4292c7a1fc7dc2777aa54ccc734c45946645ac0bfc4c51a2af22ab836f4fe7b4` |
| `scripts/run_convention_pair.sh` | 2554 | `72eb679da2c099291471d295fa7ac6ce8dd808b255927d562d6eed768e480266` |
| `scripts/run_eval_pair.sh` | 5989 | `c78ad6472d74ac3be34f5a701875a8527d076377634c5ed7784daaac69836323` |
| `scripts/run_finetune_pair.sh` | 6855 | `238d9ab84516218d43ac2089a4537f5b491326db722b23a573496de9dee219de` |
| `scripts/run_matched_pair_chain.sh` | 6701 | `02aff4f69312d13c1224e11e83473ed944f0246c09a03663ef29bd79aa46649d` |
| `scripts/run_mimic_adapt_nested.sh` | 10718 | `f12eeec60225e8c2005d683e366dad51e5b8dd1d9643ec822e2b49cc43d60aa2` |
| `scripts/run_paper_analysis.sh` | 13379 | `b8bb9794b60f5462af9f4a1456b41db4fae422b8a217bf135015e5467d7f6a77` |
| `scripts/run_pretrain_grid.sh` | 1953 | `ac77a7ec715205f4abe32e8767a001207526c2b8bead48d8db9269713f6e3f8f` |
| `scripts/run_pretraining_ablation.sh` | 18761 | `467cae3fa7f4008cceec2c4f9eb2184b9f8bee25cc3298ea755e6ce7aa16b7de` |
| `scripts/run_probe_grid.sh` | 11341 | `df018210d81d057986145c32818ed5374bccc7096e24d62151e6d07f8b7a5e9e` |
| `scripts/run_readout_ablation.sh` | 23114 | `5135128700ee0699622d2099570b72fc2a812db38fcc9193e365fadb6c82cd0c` |
| `scripts/run_uniform95_chain.sh` | 7100 | `b1906bdeb433177b8bd3b6833d839088a7c950a6f221a4bf3583d5c717149937` |
| `scripts/run_window_policy_external.sh` | 5725 | `29a3fac355ef9597959be0a116b06655a8ed095edccbd1ef73d1d9e7a5fa57e4` |
| `scripts/select_best_trial.py` | 8132 | `767088dcaf2ad95363470b075f507555f2d32ce43e68c0916c5ad1cc68ec6653` |
| `scripts/slim_finetune_checkpoints.py` | 6503 | `6b4b82b9912c88380b64be1c839cd6549b36d79b8de089972f840d7b49505acf` |
| `scripts/summarise_eval_pair.py` | 3659 | `38d4140ea4e9867fef482259fc89488750a6ffb7ea42822dd40714d0759c899c` |
| `scripts/summarise_nested_adaptation.py` | 10400 | `a950f5f403f8dc87919122d87ee5951f872b9ce52a8d6ab905fdb3e7df8f52f2` |
| `scripts/summarise_pretraining_ablation.py` | 32471 | `811ae4409656d3b5358f198a20cc8fa4034f30d5f3bf1d90796a19e8b8f9dbc8` |
| `scripts/summarise_readout_ablation.py` | 33588 | `2df8a64331def937c470d126a79a3b19f135f9bb4ebf49f71b4c0700fd004361` |
| `scripts/sweep_finetune.py` | 3235 | `17aa166402986795556f5ab7c83de3a260d657b457cbe772462368a061dbe896` |
| `scripts/sweep_inference_alpha.py` | 13029 | `b34ba96affdd88847c226098027f989c8a231469c534b863a877ef2f0d615178` |
| `scripts/train_finetune_curve_mil.py` | 53744 | `e99275ebeba297b5b154d101d7abbe6587fc60f875c29bec48c7cd364f8181fd` |
| `scripts/train_pretrain.py` | 27279 | `8c333b5d2b0d670ad2bd59a69f16511be0ed22a1a2ba1b19318570fe90fe85f2` |

### Configurations

| File | Bytes | SHA-256 |
|---|---:|---|
| `configs/base/pretrain_full_75_masking.yaml` | 2372 | `541aff0a9cf46a7a3732e1fc60adeb6789a184a80b4b11bc0623b79685740948` |
| `configs/finetune_curve_mil_phase1.yaml` | 3017 | `6df190e9d0c047c7557cca0ffc9d0890217ac6decd2337413c1cd72b32567e3b` |
| `configs/finetune_curve_mil_phase2.yaml` | 3093 | `8b4cdada3469e0601ac7bc4c81d24f847b40c4f29ccdad95d51048d082df4a54` |
| `configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml` | 4988 | `57d75802beae89d615ac09386500cb7d43abdfe178dc10b039fa91783217decf` |
| `configs/finetune_curve_mil_phase3_mimic_bp.yaml` | 3260 | `7aa726f38be639aca7b56fba4d5a6f389a2fffb956c473cbd54fbb4a54ccc5c2` |
| `configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml` | 4939 | `a3b5158519f9ab71fca7f5307b73fbb316d860635534fd1ce56dd31c9a02dcae` |
| `configs/pretrain/flow_50.yaml` | 3235 | `df37c604afafbdbdbb6a5e8d3a430882acf55f7e2be05b8ecf87ae07816a134b` |
| `configs/pretrain/flow_75.yaml` | 3235 | `a1b90eae84f55593ef679af8914407fedec0f8f6029b180345104a8545acdc6d` |
| `configs/pretrain/flow_90.yaml` | 3235 | `8ce331f49e57215a4dab10ce6cc72925752d3e5b06c5d53e48408989fb7d4a45` |
| `configs/pretrain/uniform_50.yaml` | 3290 | `f5ad8febd36f836273bff3980ec5e5f2530a2c3aa5f489b8099c6a45b09cd01c` |
| `configs/pretrain/uniform_75.yaml` | 3290 | `49124aa9fefa7c9e6ced9e921571025cbfb49d39b811ff35a5e4d0367b4691fa` |
| `configs/pretrain/uniform_90.yaml` | 3290 | `eb304cfd6bd68e77384e9a17a57e7b5645ce9f39baa81c5301a4082bc1620330` |
| `configs/pretrain/uniform_95.yaml` | 4151 | `e3ba96f7fc7a36e29549421bcdf8e5ada1d8fe2c1d0770092be0f76828b48231` |
| `configs/release/phase1_selected.yaml` | 2553 | `b55a1ab32b2fbb87412bcef527c42f1716c3234e1f807d81aab60264fc5b26c4` |
| `configs/release/phase2_selected.yaml` | 2478 | `3218291569399d47db2f6432a28eeef83078326f1e3b5fcab2f6e378bd5e8cb5` |
| `configs/smoke/finetune_synthetic.yaml` | 1922 | `61a9eea93d3f79f1692b4c5797d615348818a6724453669450ff7984ad6e02ac` |
| `configs/smoke/pretrain_synthetic.yaml` | 1627 | `3a1ebdb6b544bc87ae9786a99c473684b1d6317399c4ead9248e64fac0bc102b` |
| `configs/sweeps/sweep_phase1_full.yaml` | 1576 | `0108fd0fe4faf5e729a2c95d869b956409c470b9bfb7e6008461cfb07b177269` |
| `configs/sweeps/sweep_phase2_llrd.yaml` | 1002 | `0d28c47c5f62129b7dfb464b72841431234da72c48386b2db511397c997aa82b` |

### Probe suite

| File | Bytes | SHA-256 |
|---|---:|---|
| `probes/README.md` | 7962 | `4e80d5df8b3f52d6b487b68b796770d5b26d2a1639b5c882928f190b7e54f1e2` |
| `probes/configs/registry.yaml` | 7738 | `59f95dc78dae4f86cf4b3545d8cf80e0a78b555e125ac784e01125fcb985e5ce` |
| `probes/configs/registry_sweep_a_relaxed.yaml` | 2788 | `71760179db7fb324aefcfa2fedc9bc48d3f52fc3d1c7290eb5a96e6b382cd3b8` |
| `probes/configs/registry_sweep_b_blocks_only.yaml` | 1819 | `51f5d1722c8bb3e964900d709e8f71841fe7a5e3d4361c0167305747672247eb` |
| `probes/configs/registry_sweep_c_ablation.yaml` | 5974 | `97f65dc79d4112d0d139a9c022640d6b1e2c494f4120a6d43371cf3e38416f43` |
| `probes/configs/registry_uniform95_probe.yaml` | 5029 | `9a2e1b70c9303c9ffd5e72db45dfe1f8ef719fd9f964122311146323987ce6bc` |
| `probes/configs/smoke_test.yaml` | 1855 | `a502723abb4899e0bdc97b15b2f896e48d03e4e3344290ec65f2c7c7ca8d4db7` |
| `probes/echoverse_probe_suite/__init__.py` | 460 | `b00b73e7dbccc0ce12f85e7867cfd4b49d5b62040d6a89cc10fe5939455c25f0` |
| `probes/echoverse_probe_suite/config.py` | 3572 | `515bbc2dd27cac47c2c1f318daa3c963072afab649a73f296d5a626ac7ad686f` |
| `probes/echoverse_probe_suite/cyclicality.py` | 11852 | `0657c01c3f962abcc8edbe6fbeb00221bf197a71c66c66b7b7b49ab700212f0f` |
| `probes/echoverse_probe_suite/data.py` | 13995 | `7fe15aef17a1bffae5a00fcd38a5a455bbb896b8f3a49cf4020f49830032bc0c` |
| `probes/echoverse_probe_suite/encoders/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `probes/echoverse_probe_suite/encoders/block_transfer.py` | 4012 | `beb55d8f22d0d43eb808d1a7954881402802782262bb130bd0f20a5fe503eb92` |
| `probes/echoverse_probe_suite/encoders/echoverse_builder.py` | 16446 | `87999642b266bd4a48c25d6e1d2240b83ba7994341a8bdcd3b5ccc44f03c12f9` |
| `probes/echoverse_probe_suite/heads.py` | 9086 | `ca6cc09cffaa801000a03214e4200f008c459fd9d3329907bad0e9c8acc17dae` |
| `probes/echoverse_probe_suite/periodicity.py` | 4587 | `26ac17d3f28e367b7452eabb19931d5de555beafeda7c62b8e258efdc04456df` |
| `probes/echoverse_probe_suite/run_probes.py` | 20560 | `775d5a0fe155e9d2d0758c98702a3c91f5a2de824f32cc6f2e69be6dd9114977` |
| `probes/echoverse_probe_suite/stats.py` | 9086 | `034dbf2d847ea4bf7e6d7c37630c0708d1e0308f201ba8ee1e0b7147c5acb3a0` |
| `probes/echoverse_probe_suite/suites/__init__.py` | 1945 | `d7f2f11035d566ae1df66ee1f47e20e89d7347e0aed32013cad840c8a06eefbc` |
| `probes/echoverse_probe_suite/suites/registry.py` | 3425 | `83ff0abc4c3604558b2bab98fe2fdf7521ef8318cb98b14bedf3fe0fb022be74` |
| `probes/echoverse_probe_suite/suites/suite_a_context.py` | 22080 | `733649d5a72ed8cf2c79b6e0084d73f58b929fe386729e1c0c3c36550da8ecec` |
| `probes/echoverse_probe_suite/suites/suite_b1_discriminator.py` | 6540 | `ccc3d83b239afb1b246f815c71b593bd4997b7a927b68e4fae970039f158531e` |
| `probes/echoverse_probe_suite/suites/suite_b2_soft_extrema.py` | 6790 | `15bf8021de510b09d2d0df281196b0a304f30a1b295ad61db824de45a77a98f9` |
| `probes/echoverse_probe_suite/suites/suite_c_cyclicality.py` | 4456 | `429e0212e10d20c76a38b5864d1924ca73f8a0f6031af845566831e0d4628975` |
| `probes/echoverse_probe_suite/suites/suite_d_phase_identity.py` | 8626 | `947d4146facf007fc626810f98ba98252813393a28dadfdf186f9eacd3a01a85` |
| `probes/echoverse_probe_suite/suites/suite_e_order.py` | 8227 | `b615c39233dfc0e2f8b5f24a1244e59ad999fe17488a0a72d268617e64108f24` |
| `probes/echoverse_probe_suite/tokens.py` | 2210 | `fb10a8e5007967ab1812cbe9ef6855dcc27c1e19501222950b447bd47842d339` |
| `probes/echoverse_probe_suite/utils.py` | 555 | `5f79c3063332c5dc44243c3eed7ef14cbb991371d3fb0212b266e906c1a568c1` |
| `probes/requirements.txt` | 31 | `6a36c87a9d33501bdcc144cff00ed7824a224cc2ca72c896d3797561941d6fca` |

### Tests

| File | Bytes | SHA-256 |
|---|---:|---|
| `tests/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `tests/conftest.py` | 2127 | `84eb12faf01fc2cd26d092c1aaa86e3fc50d971d25e523493a06dd15f82a2323` |
| `tests/test_beat_readout.py` | 5355 | `8435df679dc3a2c113229f398337fd67f23fa8c33368325e6aa15f606dba908d` |
| `tests/test_build_ed_es_labels.py` | 3712 | `f86af3b70d5ddf0dc97f30d514d551ecaa84ade1796872e8c18438ea1682ba08` |
| `tests/test_build_tracing_masks.py` | 2954 | `268dbc8a97bbe04f152ca8314fed07c91df846ca3497b15646b5adc194906a5e` |
| `tests/test_checkpoint_transfer.py` | 9251 | `684cdbbb7a465a1dd3c509c5fc6666ab3017fc573e2e4eab9e34284f257df449` |
| `tests/test_cycle_pairs.py` | 12356 | `d26430e128fa8760f62843d39a808f2a75facf80fc68b0c502d5d16f47658c96` |
| `tests/test_cycle_shift_equivariance.py` | 10044 | `99eb0ab7b771d44cbde90969cc03ecd03b3d4a4b424f45129961612cc10a76df` |
| `tests/test_ef_uncertainty.py` | 8618 | `bc7d39fcb35a579ee16771e96906399cde7ac90d6e57b64c41edca5b22e82dbe` |
| `tests/test_finetune_cli_overrides.py` | 4228 | `c483d560c84fbc16bc98811426e6dd33898613d06c33d10abc9ed848e450d174` |
| `tests/test_frozen_volume_probe.py` | 6429 | `dcfb0c3d6a638e4210bd9c0ff3061a6f21b76bb11237393d507baa7a679b7c67` |
| `tests/test_gsa_attention.py` | 10993 | `8c09fa0df68c593563bab83d8ea9cd6008c41f6957dc9d761f6ff9efdb24db92` |
| `tests/test_gsa_study.py` | 2096 | `58f4d37c14b42b845520f32f0e410769b74a8c839729f88e569caf30f52c19ad` |
| `tests/test_integrated_gradients.py` | 2689 | `8fa893a2450f9c20571d2289ff643b380ef729718d6ecb1a9c4a1e8f2a70e542` |
| `tests/test_label_noise_reaches_loss.py` | 8284 | `ceb0c736c9e6e736bf9be73bef2936d693a8a888d41a39084da6d9e8e650cbd7` |
| `tests/test_manifest_and_splits.py` | 11879 | `a794cfbefb470851fff63fea021e40bd349f7d700b4b1b47e4fa973d4a5f9f1e` |
| `tests/test_nested_cv_selection.py` | 14897 | `f4f4f794de8e1c510ad3151a5e1b50b8100e45a7e020953be6eabf96926cf2ca` |
| `tests/test_preprocessing_contract.py` | 6775 | `6aad5cded3603d5732c4e36ab312bda52b374c485aeba5939c240b3d8c16719d` |
| `tests/test_pretraining_ablation.py` | 13157 | `ddbb8f053e86bb6c807860c6b64e6d9395b1bee919da93a7e99d376c89e8fee1` |
| `tests/test_probe_cascade.py` | 22100 | `e1c4b8e1a0eeb144ccf7c748fc6999a50d9dce39433ccc0459ef0520aea9b319` |
| `tests/test_probe_config_inheritance.py` | 5297 | `5eaf9d6a5988ea65bd263a39b5cb8bf8e1685b3c7c35e6dba951c0f7e8f15895` |
| `tests/test_probe_cyclicality.py` | 13287 | `bd7f36369e87c5a16dff844977177319c8222f19dfb448dc1f690b0b93fab4d5` |
| `tests/test_probe_dataset_builder.py` | 11268 | `6bbe95b973b6cf49159685439dbfb5d1a84ca585746cc8aab9665c966f21f648` |
| `tests/test_probe_embedding_cache.py` | 6308 | `c6fdbf5992d9b9f34b6d6863e520ef17c4146b6b32942e8e2c08929b8b4fe7ca` |
| `tests/test_probe_positional_ablation.py` | 8935 | `7f6eb27cd6e084b3e1b6b6dbe1f48a951d7f9cf4baa79294599a6fef6ea33e5d` |
| `tests/test_probe_split_discipline.py` | 5188 | `48b2fb54cbce566d5ae22621f4cd07eaf2f46120d079b350c9d2d83647dce67e` |
| `tests/test_probe_suite_a_contrasts.py` | 12526 | `ef635af5a07ea09b31507eb7c11c3944aa542a19cfcb484d51fe38c52555f601` |
| `tests/test_probe_suite_registry.py` | 10983 | `dbcd9a584ddfd98484c537c755cf0be5602b6f14f5b5d380ea5cdccba30eed37` |
| `tests/test_probe_transfer_coverage.py` | 9484 | `ffecd22d38ba8adb505bc499255fa372844a8f0120618f6d2e11e8a4cc4d72a5` |
| `tests/test_proper_scoring.py` | 2576 | `b39433d948af42746251bd2271a1805ec765829d0f21c1fb4908e43cb68c4be9` |
| `tests/test_readout_ablation_pipeline.py` | 10476 | `d5e3795fcf720e62dd018fd2bb3f397f93e91524aba53e9fc205dfe2e60e57a8` |
| `tests/test_readout_heads.py` | 16253 | `dc107d18d299c8f337f4c69842f4b7ca07032df912cb5e020634e20fdee5072f` |
| `tests/test_release_manifest.py` | 4543 | `3fc26a750e7e22c952f7b4cc7adf0f78254ddd84d7a0ea97659f776b73ee6a86` |
| `tests/test_signed_bias.py` | 8365 | `a16abbbf6c7ffc2b129489fc771eb2f3544e3f046da83adb0134feb3876ff6ac` |
| `tests/test_smoke_pipeline.py` | 15664 | `d0975ea42979b0e3d1188161a04a861dde391010ad382f6f89de1df651f4dce8` |
| `tests/test_ssim_reference.py` | 5440 | `0688743a5946df35142d39723af34a1354acbc6c6465cef7195740997c31226b` |
| `tests/test_temporal_containment.py` | 1827 | `2702245eac72e9819ec3da283bb612cfd4e29a1d973d4d18a945d4c7c503db7e` |
| `tests/test_window_curves.py` | 1718 | `aca13c8f09b243392e2a0be52dee4d072db4aeb23152a695b27df315a21ab125` |
| `tests/test_window_policy.py` | 6253 | `b58ce5f6ab9927799afac2fb45103870631c065f274483219e0b03de377871a1` |

## Referenced artefacts, not distributed

These hashes identify the artefacts behind the reported results: the training
files recorded in each run's provenance, and the dataset manifest those runs
read. A copy of the weights supplied on request can be checked against them;
an independent retraining can be compared against the recorded metrics.
Full lineage: [docs/checkpoint_lineage.md](docs/checkpoint_lineage.md).

| Artefact | Bytes | SHA-256 |
|---|---:|---|
| Pretrained encoder, uniform 90% masking (`final_encoder_only.pt`) | 340,672,364 | `aab5191fdcb85c52a1ac830170fed12f2d20d05e13f0a5359389f8118ebdabde` |
| Phase-1 selected checkpoint, run `v5t1w2vk` (`best_finetune.pt`) | 348,614,771 | `505ef4ade1874138db8c545af54e375b72de7b8fce4bfb1c52b0f40c62182926` |
| Phase-2 selected checkpoint, run `olm10c4l` (`best_finetune.pt`) | 1,029,979,223 | `1f5c82942bbca8821e75bd7200921fe60ed80990b211899bccafb56c284067dc` |
| Volume normalisation (`norms.pt`) | 1,313 | `14a06a587a630df8317e56951d50014524630fd7e18ad43f28bdc1e11934ee66` |
| EchoNet-Dynamic labelled manifest (`echonet_labelled.csv`, built by `scripts/build_manifest.py`) | — | `aa947265b33fbcd73420bc7c761a9e0dfcdeabfc61f4d8697fbf7b1929891e9e` |

| Artefact | Status |
|---|---|
| Phase-3 fold-adapted checkpoints | Derived from credentialed data; not distributed |
| MIMIC manifests and fold files | Built locally from the credentialed dataset |

## Verification

`scripts/check_release_hygiene.py` checks that no tracked file is a prohibited
path or extension, contains an absolute local path, a credential pattern or a
record identifier, is an executed notebook, or exceeds the size limit.
`scripts/generate_release_manifest.py --check` verifies this file is current.
Both run in CI.

Both take their inventory from `git ls-files` in a Git checkout and from a
filtered scan of this directory otherwise, so `--check` works on an archive
downloaded from Zenodo as well as on a clone. Caches, build output, virtual
environments and the ignored data/output directories are excluded either way.
