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

- **223 files** (excluding this manifest), 2040 KiB total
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
| `.github/workflows/ci.yml` | 3067 | `01158d0a915fc45aa5f648980c6ccf56ab793c5c545774f1267a6fb17f35039b` |
| `.gitignore` | 1776 | `94a9e90867ae4a1b750d7cd9b13c21419d9bcca40286aa9b7e09fa49be93431a` |
| `.zenodo.json` | 2864 | `7215fd400b14227ffd9ab06a04d7056491412efa7bf7645ea575ef58c5b73546` |
| `CHANGELOG.md` | 3490 | `6d57c3f09f2997c3029f3f1ff808eeab79862485915d4912ebf2cbba634134c6` |
| `CITATION.cff` | 5406 | `6c3b90c3b8607adf9d44535f9495fc6b911f9f1a289bb61766c3108202565b94` |
| `DATA_AND_MODEL_AVAILABILITY.md` | 5911 | `19049d76e9712b1912d91e6cd965ba519c831813f3f19ba6b8dbeb4fd590fdd3` |
| `LICENSE` | 1073 | `a3b1a0950ff9dfd736631f16f1a1332ff708ccf38bfbd893eff1ea106f754cc9` |
| `README.md` | 11348 | `f22937dfd5030e529ccfc016143063b4df9a0af90bf27e8bf454d672e1089b23` |
| `REPRODUCIBILITY.md` | 18689 | `d9d31365ff5c6636889e4be9635c46989d3bf45e44c6dc125e11f4e9222bcb20` |
| `docs/ablations.md` | 15964 | `0526e45cecddf8efccc4a462d53a8252b282c70e66ee3d697d405ca3f0a8491f` |
| `docs/checkpoint_lineage.md` | 12232 | `e7511dcec633ecb15abd03cbbfe6bbd1780686ecb54fcc05474064c94e4f10f2` |
| `docs/distribution_shift_bias.md` | 7227 | `b3163049438ba919c2dc165b364baf37e1f5e81762ba3c5e6e2d6c114860e1f1` |
| `docs/inference_and_uncertainty.md` | 13619 | `48f6d0246b504a56c0ca598807fc725334fa3c772a52586c65751d571d3571fa` |
| `docs/interpretability.md` | 15212 | `30957659594688d45fb7ee0018d8783b102d08cfbf7e7df1e220e5931f61dcff` |
| `docs/phase3_adaptation.md` | 15348 | `14b6c8b6f196a73920e16365f8ac32e4071aacec4bca8ce649f4bbd7bc6f61f3` |
| `docs/predictions/flow_90.json` | 2447 | `e92f0a7d6785836ab859d32763fc8bd283a9085258c41d589375390415f73500` |
| `docs/predictions/uniform_75.json` | 2451 | `33fd5e993d3a693efafddafd6a0cc6d44b5e28954a8a47e868e40fc8481c259c` |
| `docs/predictions/uniform_95.json` | 2209 | `bcbd16e9fb51459577778eff8bc8a62b74a9746dbf8653c8c2d1f1a27d901024` |
| `docs/preprocessing.md` | 20555 | `2e0f9e0eedfbf80ad9f870d0cbbaee1169acf3286381ba7d2a325e123042dbf6` |
| `docs/probe_suite_design.md` | 13059 | `179db4ef30b651a5a3a0744e9e76b204482bbf0a826d358a4890a94d2698dd9e` |
| `docs/temporal_analyses.md` | 10347 | `d58a985549a49d3957675e90376267baf1165b675c4b39bcea49e719bbcbad6c` |
| `pyproject.toml` | 4402 | `5f87fdea2bc196d838b7c671be08b8faaad76c873a1389643bdca8f9e41e358d` |
| `requirements-lock-published.txt` | 3410 | `db30de5985ba27cd95c1cc17cf8b6dc8cb176fbbfe7f5259b59a74b157a0a2b3` |
| `requirements-lock.txt` | 2698 | `a9828492e50fbb1a34dbc571437aafdc8b17f4b3ac52eb134a3bf40f00e00845` |

### Package source (`src/echoverse_mae`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `src/echoverse_mae/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/data/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/data/augmentation.py` | 11517 | `8e19b72dd76a661809b0bbccf3ddf04171788c8270b147fae0f70af5ba43c04c` |
| `src/echoverse_mae/data/eval_dataset.py` | 12758 | `30ebda991d0a3a5530e10c50df8d12fd4a1974b0777b65f4c0790a4c6db4af02` |
| `src/echoverse_mae/data/finetune_dataset.py` | 16442 | `a1ad41eeb892d3da6f6aef9c32c28cfd1ba671a0015691cfc1c8f5f95b449cce` |
| `src/echoverse_mae/data/manifest.py` | 18116 | `ea998b7f6691d8fe316472693eaef79247e52bf5648d6482598e93afd8f1b15f` |
| `src/echoverse_mae/data/pretrain_dataset.py` | 13248 | `25f1ca061ddd33953ee9ead96a074f87dbf26dfa1b21ecaaede781ca1c0b0c09` |
| `src/echoverse_mae/inference/__init__.py` | 134 | `1f5d215f92c425f3cd589f3f95555d2a25c0e1192e151fa3704a499787507aee` |
| `src/echoverse_mae/inference/beat_readout.py` | 11887 | `f37e3de5293b621d9aeef14042e3243982d4e7795ea181c94d7e2ca4a80147be` |
| `src/echoverse_mae/inference/curves.py` | 1621 | `8727e7cd1dd38f701e51224331eea49660a5fb7ce29637cd3e6fcf6acb5c3dea` |
| `src/echoverse_mae/inference/cycles.py` | 23259 | `99bb961f78337163893afac212adddfa2e61bd1555ee04dbd0705933047935da` |
| `src/echoverse_mae/inference/forward.py` | 2549 | `ab3cf3a3d318bf21ecd5b1dd98ba5b66e2fbe0640e531ded40c7fa0612c559c0` |
| `src/echoverse_mae/inference/window_policy.py` | 10028 | `27e0894a1b2214881051923f744b6e2be1adb11dd776b8246090fbbc6a64a0ed` |
| `src/echoverse_mae/inference/windows.py` | 4302 | `419537b10510cc0a26e637286a9b6f21e4d595413a85740b7e9986428678ad35` |
| `src/echoverse_mae/interpretability/__init__.py` | 538 | `bbc66925309fedc1964bd6104b90744bbef4ba87bf828c55fedf2146e710306c` |
| `src/echoverse_mae/interpretability/gsa.py` | 9869 | `22cb73d25bc3c012e7c28318fa48aaaebb73780c19097ebc05f2f79b67fd0741` |
| `src/echoverse_mae/interpretability/integrated_gradients.py` | 4462 | `bec5b4e2c00ce52b57454157454a7567f8b9b6e26cd5782a64f6f0725037be64` |
| `src/echoverse_mae/interpretability/study.py` | 4238 | `72e408d3f9552b952d689c5bc4a1d23313aff9e0192434adb5e11674c5494eda` |
| `src/echoverse_mae/losses/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/losses/quantile.py` | 704 | `bfd12464aadec746396db1a3dd1b38c13cb1bd8cc67e4ac8b56ad18154b0c287` |
| `src/echoverse_mae/masking/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/masking/flow_masking.py` | 13457 | `154e6fb08d5cb10afc6fd02656fd23ad11224768faeedf76957de0737dec72aa` |
| `src/echoverse_mae/metrics/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/metrics/bias.py` | 3855 | `efa2cd0b95e647ffe8ddb2bce43de49fcd925e4624a2474d66e0786317f98801` |
| `src/echoverse_mae/metrics/ordering.py` | 9272 | `bda7f561034e614e878cd190c291d0c2b60ccb03dd6e37324cb85882279ba8aa` |
| `src/echoverse_mae/metrics/proper_scoring.py` | 6230 | `56317c95f74f83376abfe1ef4032272f75e51ea03fe82c2b3bf76044d9490665` |
| `src/echoverse_mae/metrics/stats.py` | 2860 | `507e98d764c87e067461957e6e4112e1594d7a0f0b06603e8cd2f69f98e83c52` |
| `src/echoverse_mae/models/__init__.py` | 299 | `0a1c54bc5df8999a5049aa6d6a5919aa74018e06156657f9c2b05ad0a4ffc182` |
| `src/echoverse_mae/models/blocks.py` | 10318 | `ece1ad64eaed884c11c2397d2444be536b4f5dee4c4f13d3e268c907e69d330a` |
| `src/echoverse_mae/models/encoder.py` | 7350 | `186dc031351091a93eeca14171175b606f48286ac0a82c3e42cfc826e0bb3790` |
| `src/echoverse_mae/models/encoder_probe.py` | 2847 | `faf462cfd946b7f553700d02e1e0d81c284e2d5fdbb2d5435ab7fd90ae3fd18b` |
| `src/echoverse_mae/models/loading.py` | 5244 | `78a80bddf97c960af0ba9245455e94dd7bc68adaba305e460b1d5dc0d3db66a1` |
| `src/echoverse_mae/models/mae.py` | 17654 | `97d649dcbfbdf43fea7fbce4573134a5e1c2c92669e6b390b972a9f90f29264a` |
| `src/echoverse_mae/models/readout_ablation.py` | 20884 | `2d58ef35e443226267a7628a7bc365f56b83fdeeea7176f2223809a24584488e` |
| `src/echoverse_mae/models/vivit_curve_mil.py` | 7639 | `2b0eac4849b5f4cdc1066ffd64571acb3229c40a91bf5ee476b5d0c29c949f4f` |
| `src/echoverse_mae/utils/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/utils/checkpointing.py` | 7185 | `7f34b7888b5d2561e2ffb4cf7d055ff2ff1f77e96959739ae2665bc4a2392530` |
| `src/echoverse_mae/utils/device.py` | 1450 | `b7af4eb200ceaee744acb08d0196346f709ce2fd6cd53f3e05f8848e1d163b08` |
| `src/echoverse_mae/utils/label_noise.py` | 3399 | `86484e34901b509ae12c5fe562ef3370f7bd16e33314152bfaf55cac88bf3b0b` |
| `src/echoverse_mae/utils/lr_schedules.py` | 1407 | `ab5f21b733a61fb17b34c328161edc6d5b345cdd673e260c6f9b5da61b0d067f` |
| `src/echoverse_mae/utils/normalization.py` | 6897 | `21fc33331ff5570434e37e43c9f75ae80dcc57fe38293431d5321697a75d90f6` |
| `src/echoverse_mae/utils/provenance.py` | 6451 | `3fb1326b5a0dfb45f14ea4e1b524f4787fae645f4e1997f1276e80528d31d669` |
| `src/echoverse_mae/utils/seed.py` | 1349 | `e6e7beb2108b4d400297015e7e8fbd1f0c6e9bfa0d40c846a799847e6b38943b` |
| `src/echoverse_mae/utils/tracking.py` | 8723 | `94bf376c1545e10a37a2bcaaeef0c47c48ec186d7ed92f2030adf0c595727f26` |
| `src/echoverse_mae/viz/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/echoverse_mae/viz/pretrain_viz.py` | 9021 | `5b5e5cef5dbf6bcaa75f01bc53f126a57e4dc9cd2db3a34bab47c74bff56e794` |

### Scripts

| File | Bytes | SHA-256 |
|---|---:|---|
| `scripts/analyse_alpha_training_sweep.py` | 7441 | `7f8151e366ed3520a5e3c409084dbdfe17b7bfbb53b690b21bc471b5b179c495` |
| `scripts/analyse_clinical_utility.py` | 22508 | `17dfa5ce8973dc4c38664ee5e144c0e6c7dbade5a7c2568cd9fcc3c032694ab1` |
| `scripts/analyse_convention_adaptation.py` | 28907 | `be6372a61a95c948155585391fdd60c7623236bbff2d463c702cc99e75a0cb07` |
| `scripts/analyse_gsa_maps.py` | 9586 | `5ac4da00c2144f08206d8d2af6d1a44aa60169c7b3357b3c1cefa9f706901d1c` |
| `scripts/audit_attention_heads.py` | 10891 | `9d16fd7e1b9f814c31ff05563393278ba96effe6f8382c3cbc1728f91021a4c0` |
| `scripts/audit_reference_convention.py` | 19865 | `21ea1e8d297341f69206044967feaa76954ee6e18eadb5356d07dea5abe0a1fd` |
| `scripts/build_ed_es_labels.py` | 6915 | `7bc9bddeec4032065ce2bebabdc43c7fa39df6ee79091414732f725774b3d1aa` |
| `scripts/build_manifest.py` | 12020 | `8dc5314823f1a12e7771298914dc2a033af462229200cd19602830b59b6631ee` |
| `scripts/build_mimic_labels.py` | 6262 | `4e517e6b0ef4a1f5b7c61eee6f6a91ea78c1d145855c05e037b201ecc7b69fbd` |
| `scripts/build_probe_dataset.py` | 22889 | `f837b307bd0595e733acf9db96cfec3bd26f0d54d51313914eba8228cb9583d2` |
| `scripts/build_ssim_reference.py` | 12865 | `3ca99b3f46bab64ae94bfe2f6ae9983643772ec01218b47947d2ffc35b0d5f13` |
| `scripts/build_tracing_masks.py` | 7359 | `90baa6ab70887dd10201df17e63447e6e8bce64e865c54908a1be3ee9d588b53` |
| `scripts/check_release_hygiene.py` | 10704 | `12ab48dd94462ca33d31007eb95394424228fe8e2fa2ff1244954ffad625ba04` |
| `scripts/compute_flow_raw.py` | 6841 | `274bc5989a15caf12160b3eaa9e843d501f0733e0f2774e88291be1ad683908a` |
| `scripts/convert_external_encoders.py` | 22488 | `362a580c07bfde5f08f5e25ebb2bbe6731ce98ac3a76268d2f44ee3d837327c3` |
| `scripts/derive_ef_uncertainty.py` | 19529 | `c0c7d6e34000b9c158dd434a27a8b94e9361c92a13d79e82770f9cffe5726adf` |
| `scripts/encode_frozen_embeddings.py` | 8704 | `6d339f8e599861225964786439579e42d6234eb44247ad6833a4893d14fdc128` |
| `scripts/eval_beat_readout.py` | 6847 | `3d97ca388f40f01e82ac6f137bfee50f5c34a445b1d940c3280484283b60db2d` |
| `scripts/eval_beat_readout_cross_policy.py` | 3623 | `ebabd4974f295aefe93017a61821411ff4727f80c8d71145cfc0f4ec6ecf6448` |
| `scripts/eval_curve_mil.py` | 69531 | `ad5b3692721cdd7a03639e68105c499d17c4d94d69b47db951f50ec2d656924d` |
| `scripts/eval_cycle_pairs.py` | 50542 | `e671254a77e6e566c426701f2698ea699432f1f18db73054c9faed511f62e72d` |
| `scripts/eval_cycle_shift_equivariance.py` | 24528 | `e55196450aa5543b4239dc394a8c0217f54ee298e72e02c55ebb5eb3ecc2fe7c` |
| `scripts/eval_gsa_spatial.py` | 34296 | `ea075947418920287270825a9ed8c4df82fc445f9b07939029f7cb166000ec01` |
| `scripts/eval_readout_arms.py` | 23987 | `f252bfb0b6e14046f40e27485a2edda1f4079303e0eb51716006649d4fef997f` |
| `scripts/eval_temporal_localisation.py` | 24941 | `d6dee25c5bcb463e9ef1db3333a039328eb75c172c02aeb9834d34c3cbcda9db` |
| `scripts/eval_window_policies.py` | 14282 | `8861d488ff9ca8d70f63203318729fa7bcdf4d91cb20cdf5af5822bcf62fab1b` |
| `scripts/evaluate_probe_cascade.py` | 39302 | `4289824edaf0d05a96b7a715c4a21a04b8b77f93b7bfbfc049a8c9429416d343` |
| `scripts/export_baseline_encoders.py` | 16827 | `e276fd4e3ef6f5c50ca57840ad663ae5fc4603b1911ec1b40a8ea77ec55a9fdb` |
| `scripts/export_encoder_checkpoint.py` | 8414 | `00fa0f6aa711d39cf47c4fae4d85b91ae29e54db844c28af48bb27ef583f8e99` |
| `scripts/export_volume_ig.py` | 8850 | `b4202389904470d34b3fb150506acf8ab6c601cf5e4efe31a7185344a586b9b2` |
| `scripts/fetch_external_encoders.py` | 7728 | `098ffe9178220ee93d59a3844b6e52dcc5a238d649d4e903343eceb64ee3ad93` |
| `scripts/generate_cv_folds.py` | 8004 | `cd65c3140bd48ca8c805d5eb725ab8d9b9ac9b4758b7b5df0c2c57853213e384` |
| `scripts/generate_nested_cv_manifests.py` | 16264 | `f7778a64a9da1d4909177ba6413393bc7819864e78da368ec2a2b39bc32ffb44` |
| `scripts/generate_release_manifest.py` | 11676 | `265b67efd8550882a63f1d823292b10fef282aec1bc09f71da1f1799d56d3db7` |
| `scripts/lib/eval_cohorts.sh` | 2396 | `b003c3a9cfa531a3172742aae45e2ca39fe30f72c3cbf0b0afab7d5c79057d43` |
| `scripts/make_probe_followup_configs.py` | 22502 | `0877cde75a53018e8bca73bbe168c7b98ecfaf84191026170c6fd2461291241a` |
| `scripts/make_readout_sweep_configs.py` | 9065 | `3eb39af9a5ab279fd2a9d943016f65408bf8aa7d39f9b2e989c64f519d3e9fd4` |
| `scripts/make_synthetic_dataset.py` | 6441 | `96309844c59cd787da5e27c657e0c262029a9919d6bdf232671699a8b70e6966` |
| `scripts/pool_window_policies.py` | 4428 | `a0d0c045c78e0cc31de12683ea0945b7b2c3ee4932d703a94986bf625b509d6d` |
| `scripts/preprocess_to_npz.py` | 22073 | `265655093af0e78a0b1473c6512dbae1fc3d489e98df0c87eca9b4fc0a7a6e8d` |
| `scripts/pretraining_ablation_clustered.py` | 4446 | `b7d04d0f83289c6358ba3cb701ae7294d2c8d56a261a1fc40763b71de5f77730` |
| `scripts/probe_frozen_volume_signal.py` | 18944 | `8be8b908a081c0497ebeed68392308f49c33f9b45f564622ad0a4dcfd3e233db` |
| `scripts/register_prediction.py` | 12049 | `a4b6df3c04e2b3c934ce60bb3c79ad8c5297ef629ab14d905b9003ba1579587e` |
| `scripts/run_alpha_training_sweep.sh` | 8820 | `1c2961867c732481fcd66b73808241d136cb3eef61ae57465034da184f10b48e` |
| `scripts/run_convention_pair.sh` | 2612 | `aa750c94b1e4286186f7d71bcbf41371f629e469d51f6647ab0db2d58d78f6d3` |
| `scripts/run_eval_pair.sh` | 6063 | `6d3a46dced31b731f5e2c48ce9ca159d07bfb65de304803dce81fb59368f5000` |
| `scripts/run_finetune_pair.sh` | 6976 | `b62770f3447a1389fd3333c01855bcb3031dc8b3d18062c2ef6fe6b7b419d2aa` |
| `scripts/run_matched_pair_chain.sh` | 6744 | `44184deef1f65331304fa351d5041023506e5f23f44206332017c2185a0b0e6e` |
| `scripts/run_mimic_adapt_nested.sh` | 10720 | `2894da356e2344ef073dc7ee710f458bf030c2ddeb95809d817d86cd407386c2` |
| `scripts/run_paper_analysis.sh` | 13277 | `fd78debadc9bf7d44d0aba6d632b522cf8aa46ce90dcd6395ecc650be0f4025a` |
| `scripts/run_pretrain_grid.sh` | 1973 | `e7b1faca4488c128a98f454c7892861384032de2b791f8454b374b3c951a7c41` |
| `scripts/run_pretraining_ablation.sh` | 19384 | `0e05fcb4966e601f0ea892d9dea60f54bb66d9f9f44ecf0e0cf713b022c5c2e5` |
| `scripts/run_probe_grid.sh` | 11420 | `2f5c41440c6ccec74f829f71a2f3d65849dcd7c9458e42bbc044331534b3e790` |
| `scripts/run_readout_ablation.sh` | 23606 | `e32605adb9f484a15fe2b2d5b7f53ea438a61f8b446f14239b79eb250db82283` |
| `scripts/run_uniform95_chain.sh` | 7185 | `062947a4c91d1b056571ea91e37c50fa362eaadd93893396d7aae5642dbb06ea` |
| `scripts/run_window_policy_external.sh` | 5804 | `741014376561b58d3a98190f726447435fbc8411ac5b5c99770dea466b81d75d` |
| `scripts/select_best_trial.py` | 8415 | `2d37fccafa7452509f230f555e7e86a79e3077b296d9d9c3b798106e03a7d081` |
| `scripts/slim_finetune_checkpoints.py` | 6963 | `01fab1466d60c84f8e169c7f5daa129bf96e2b6ea3ae02996ce3cad4c3ca9982` |
| `scripts/summarise_eval_pair.py` | 3715 | `c9d1a9fd0ea94d0fa14ac0abd0ad0e1da8a63cf59776a6e0defc8fdae91689ae` |
| `scripts/summarise_nested_adaptation.py` | 10409 | `83c414a69641b0721c356123841f8c131da331859904b3ebfdc08502e0f7c3ee` |
| `scripts/summarise_pretraining_ablation.py` | 33013 | `6839c37a52959706ca4cb32ceb167165042eafae13f8ce0e065c4f367ce1c927` |
| `scripts/summarise_readout_ablation.py` | 34361 | `c55cf1a8d9a70fb01da2882e926c953c837236772377b6347355fff03205833e` |
| `scripts/sweep_finetune.py` | 3235 | `17aa166402986795556f5ab7c83de3a260d657b457cbe772462368a061dbe896` |
| `scripts/sweep_inference_alpha.py` | 12988 | `3adcfed1e8ca7d928212b7d4ad512d9961945b960de43b191c5534a28ada75dc` |
| `scripts/train_finetune_curve_mil.py` | 54029 | `a5d4132e689e6cc5289440f0ac5abcb2c2590e4044cd9061735b9377d2c5ab63` |
| `scripts/train_pretrain.py` | 27279 | `8c333b5d2b0d670ad2bd59a69f16511be0ed22a1a2ba1b19318570fe90fe85f2` |

### Configurations

| File | Bytes | SHA-256 |
|---|---:|---|
| `configs/base/pretrain_full_75_masking.yaml` | 2372 | `541aff0a9cf46a7a3732e1fc60adeb6789a184a80b4b11bc0623b79685740948` |
| `configs/finetune_curve_mil_phase1.yaml` | 3017 | `7b86d3ade41587ebffa8dfe11ebfd26d0830959a19be20bd6a3218e25080722f` |
| `configs/finetune_curve_mil_phase2.yaml` | 3093 | `8b4cdada3469e0601ac7bc4c81d24f847b40c4f29ccdad95d51048d082df4a54` |
| `configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml` | 5150 | `10d062e4e3cf90e5dd58b6b000ccaade8f25a98a602cd8f4b81ef86111b3ded8` |
| `configs/finetune_curve_mil_phase3_mimic_bp.yaml` | 3403 | `508a343b00efb4a8eb9031170399205c90a831809fffc963b692e44ee13e6f9c` |
| `configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml` | 5204 | `77aaef9e5fdbf2d2d95f0368329ef30ba866ed5ea959ec2422271fec9430eb84` |
| `configs/pretrain/flow_50.yaml` | 3249 | `019218b045b92d540017bbb763acd2ff380db4fbc8d095e8891a27248eac7510` |
| `configs/pretrain/flow_75.yaml` | 3249 | `3a13dc518bffab26f307fa1aa303db11a48ce19533c9505641f4e4ca8d6de6d8` |
| `configs/pretrain/flow_90.yaml` | 3249 | `4d9c3e4219fcd4fea953706674f57a8de6d6ca982b2d5a6c03266a3a4c3e2b9c` |
| `configs/pretrain/uniform_50.yaml` | 3304 | `691800c601717ac0119c132a6d26f682513554e2a8df754f91e629daf189d7be` |
| `configs/pretrain/uniform_75.yaml` | 3304 | `c82cc733a66666b6e521573e4db10912b54e6230831fcbb877e11b88ec7fbe48` |
| `configs/pretrain/uniform_90.yaml` | 3304 | `e8441b12e93fc35f39a0e125b2d8df9e6ded9768a1e930c44e467ac2d4211dc4` |
| `configs/pretrain/uniform_95.yaml` | 4433 | `1e7adb21179c71b2cd9352168a2a3421fb2cc83540fda781f4db3836b3b92cd5` |
| `configs/release/phase1_selected.yaml` | 2557 | `a948145559f3c8c48b314a9e12db43da4ddf6124e2e9ab749160b5b9a9370ec8` |
| `configs/release/phase2_selected.yaml` | 2478 | `3218291569399d47db2f6432a28eeef83078326f1e3b5fcab2f6e378bd5e8cb5` |
| `configs/smoke/finetune_synthetic.yaml` | 1926 | `80642d6c4b29b6847fecf8fadab9ffa19c3308fd8de969fa56f4a58d9e03fd07` |
| `configs/smoke/pretrain_synthetic.yaml` | 1621 | `3387d2f5a776b3b00bda655d0ac22691fc9eab9d20725ce898d0c8130458a810` |
| `configs/sweeps/sweep_phase1_full.yaml` | 1576 | `0108fd0fe4faf5e729a2c95d869b956409c470b9bfb7e6008461cfb07b177269` |
| `configs/sweeps/sweep_phase2_llrd.yaml` | 1003 | `fbd1dd66a03cf050b702ededdb8205846c57b14c79bdbb7140b81b887be40ad0` |

### Probe suite

| File | Bytes | SHA-256 |
|---|---:|---|
| `probes/README.md` | 7966 | `f370cfb6a3de8e5517cb7961bfa758698372f359abe9037f6aec19ba2657aa8f` |
| `probes/configs/registry.yaml` | 7950 | `2357b504e050612e12abce7842704a597bf8e7611e8863d2a14af7dd6cba2ce9` |
| `probes/configs/registry_sweep_a_relaxed.yaml` | 3024 | `f858f17d7cf6e594f84f5d0aeadbabb29f0a26ae1d122959c3fe79cb9756ba61` |
| `probes/configs/registry_sweep_b_blocks_only.yaml` | 1842 | `e1e8f2ec6e6738742da685a36daee3b0a0a259617cb7cdd779ca9f422aa94e87` |
| `probes/configs/registry_sweep_c_ablation.yaml` | 6108 | `aad887f600664e47ad99fa39860d67b61666bc4084380099f126aa22308e64d4` |
| `probes/configs/registry_uniform95_probe.yaml` | 5156 | `e17dd408ef7692545e9e2647838e01be2f7f4db7188ba515c864e9bfc6c7a21c` |
| `probes/configs/smoke_test.yaml` | 1856 | `2fa75432e80b4e10867841dfa702c99a2cf86d4e34cadff2f2ad6c644c810e87` |
| `probes/echoverse_probe_suite/__init__.py` | 460 | `b00b73e7dbccc0ce12f85e7867cfd4b49d5b62040d6a89cc10fe5939455c25f0` |
| `probes/echoverse_probe_suite/config.py` | 3639 | `dcc0be944e962283c8a0a6373e421d84b4431da4a41822b02b4792c28d34b570` |
| `probes/echoverse_probe_suite/cyclicality.py` | 12262 | `39fa418ee8a1a0080a6c938801afd92e930e0a24d28932fa953e433be1bee09c` |
| `probes/echoverse_probe_suite/data.py` | 14435 | `5bfd3cc240dc35094291d1d5ef163e448020b509351f0458e51705d4abdb94ea` |
| `probes/echoverse_probe_suite/encoders/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `probes/echoverse_probe_suite/encoders/block_transfer.py` | 4012 | `beb55d8f22d0d43eb808d1a7954881402802782262bb130bd0f20a5fe503eb92` |
| `probes/echoverse_probe_suite/encoders/echoverse_builder.py` | 16626 | `bfc8ed0f29405bd48bfa17f7f345c73fe690de26e09aba81ae9fca70d166cf8b` |
| `probes/echoverse_probe_suite/heads.py` | 9358 | `7810ca04514f50e15aff39dea243d781699e8d49c5f7f655a9ead4ff8600d428` |
| `probes/echoverse_probe_suite/periodicity.py` | 4732 | `78df8089874d1e8d5238ff5ed9bbda5f91bc6eb4bf84c450d911c83f12459912` |
| `probes/echoverse_probe_suite/run_probes.py` | 20850 | `4be6f7f3dc8b2bced4a56c6c4c9bb7f7b81ed5d7142d60105e650f39d99eb129` |
| `probes/echoverse_probe_suite/stats.py` | 9124 | `f05e90d4f92460ddad54f1579883b5eba74650eb3b2bf04aacdb18db7724f962` |
| `probes/echoverse_probe_suite/suites/__init__.py` | 2001 | `5d85c2b6f9148e6df56839bdc43a7eb6bcfd1d7ee6bc8e7f4a34aef0b6c39763` |
| `probes/echoverse_probe_suite/suites/registry.py` | 3666 | `f81145db47b6faaf27a671c809c19717fcd7f5a3ad0023176a4e27bc0b278455` |
| `probes/echoverse_probe_suite/suites/suite_a_context.py` | 22755 | `95bbc2c59d96ec82702ce631f5c345ebc2a798916ef581c6b2dabbbb2d15222d` |
| `probes/echoverse_probe_suite/suites/suite_b1_discriminator.py` | 6540 | `ccc3d83b239afb1b246f815c71b593bd4997b7a927b68e4fae970039f158531e` |
| `probes/echoverse_probe_suite/suites/suite_b2_soft_extrema.py` | 6790 | `15bf8021de510b09d2d0df281196b0a304f30a1b295ad61db824de45a77a98f9` |
| `probes/echoverse_probe_suite/suites/suite_c_cyclicality.py` | 4496 | `17fa9c3fc3ed2d2cb7f458ab1d0c50c9547141653c2280049639d8073ee91616` |
| `probes/echoverse_probe_suite/suites/suite_d_phase_identity.py` | 9173 | `5fe67078d83b2a3f84bedad269219389830670cd66002ef4338567875aa0eda4` |
| `probes/echoverse_probe_suite/suites/suite_e_order.py` | 8806 | `4d931357143bec7c8c26f29cc0f7550670d3d16d83737af1f050f2fe4ed7e779` |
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
| `tests/test_cycle_pairs.py` | 12340 | `2966fd57b6d29e807fb7c163b5f8becf8324d3a81627750f35ffd9bd83201a93` |
| `tests/test_cycle_shift_equivariance.py` | 10083 | `eff0758609ef08c91a34522ce10884b22ae95d199597797676f64db9f5ed7f4b` |
| `tests/test_ef_uncertainty.py` | 8652 | `f8db6f79cce132bcc27db1516d64eddfb382e3234b4c237bf695612cbfea31a9` |
| `tests/test_finetune_cli_overrides.py` | 4307 | `253119d72118f48882d9d59398c3391062f01d48559779fc9faaa49866e3a16d` |
| `tests/test_frozen_volume_probe.py` | 6492 | `6c458b8c9d6c289ec1d5a0e1106e7ecc64eddaf8f1506fdb3409e24f6b5ea8f0` |
| `tests/test_gsa_attention.py` | 10993 | `8c09fa0df68c593563bab83d8ea9cd6008c41f6957dc9d761f6ff9efdb24db92` |
| `tests/test_gsa_study.py` | 2096 | `58f4d37c14b42b845520f32f0e410769b74a8c839729f88e569caf30f52c19ad` |
| `tests/test_integrated_gradients.py` | 2689 | `8fa893a2450f9c20571d2289ff643b380ef729718d6ecb1a9c4a1e8f2a70e542` |
| `tests/test_label_noise_reaches_loss.py` | 8300 | `b767be8188eb84063bfac12b65ba1590ae8d315437a240acecc2b0bf207ca157` |
| `tests/test_manifest_and_splits.py` | 11828 | `aa19126c3a79d239075d1964251bb450186d4c811a5cc42ed5d95e6e1b5f5a80` |
| `tests/test_nested_cv_selection.py` | 14904 | `08f42e7f6b5f2b3e18804352d38eb86a574f57701303411f93ac028a12016e51` |
| `tests/test_preprocessing_contract.py` | 6780 | `70658a5294f2a0810b13c9b40c73c01190c7f1428820590fada36d2705666475` |
| `tests/test_pretraining_ablation.py` | 13087 | `c240f41eaa3545711c4edf68e971bfceab84a9bd67603a27238519155289cb2e` |
| `tests/test_probe_cascade.py` | 22096 | `275e57d5d2f20adf1897563dba87c92b3d86d9c8bf845e19a7b8c6a884047dd5` |
| `tests/test_probe_config_inheritance.py` | 5299 | `897428add63973319203396c9e3dac2bad83b3e7b69d955633f1763411a51d44` |
| `tests/test_probe_cyclicality.py` | 13284 | `f532c26429eaf5314a12b4a10221c05bfbbb17d516aa5f0c00ffd025346a36b7` |
| `tests/test_probe_dataset_builder.py` | 11210 | `5f48c3d85e1b3930d54f6c89da1361150cd13280d344c1c6f4c66f44d152a008` |
| `tests/test_probe_embedding_cache.py` | 6328 | `542e8891fbc3df2fdc7ff6a279b1dbfe18e161cee58df95ac803b37b80eecb6e` |
| `tests/test_probe_positional_ablation.py` | 8944 | `dba713c71d3333282b032c94047085289d5f4a0afb7e664237df1073d127d279` |
| `tests/test_probe_split_discipline.py` | 5212 | `18b8854bad170a5029318c1b24d1b31540eb193297b006c99ad1d5d23667555a` |
| `tests/test_probe_suite_a_contrasts.py` | 12599 | `ee4be2d227ba91aa0a6c53fd5efdeb3aa221bce6624e00e4a195a2eed6f62827` |
| `tests/test_probe_suite_registry.py` | 10875 | `acb9382809e91fd7617932879802a82d6a485d83f130b3d2b5532eb168b9d35e` |
| `tests/test_probe_transfer_coverage.py` | 9531 | `b2dba4cd2c0c9d64a72f6cabcce5bd436c7fbfc2fc9c1821081017427f13ea69` |
| `tests/test_proper_scoring.py` | 2640 | `91bd170efc4b94c9c8bab457e1a75245a851785839b96e6c9739fe1538734984` |
| `tests/test_readout_ablation_pipeline.py` | 10481 | `44e9ee5e26f995e1ef9bfd96e42f6c3f70108157a0678891621d2a9aae8e0097` |
| `tests/test_readout_heads.py` | 16244 | `56ed684a0c5b778a71720bf7a4caffcfaac6fd1a8d0210d05f3d4d13bcb63ea1` |
| `tests/test_release_manifest.py` | 4552 | `f7f0a590ae0e4968e631595b48eaee04edf5c065cebdc9a6e22732350003b3cf` |
| `tests/test_signed_bias.py` | 8357 | `1c57f62c0722667ac4d2f39e46776b5c1ad340a7cafc77f56baf5c4afb312de8` |
| `tests/test_smoke_pipeline.py` | 15700 | `69c7c1d16fd63f52dbefec444644acfd3d6d87659e4b0daec7cc728fbded0378` |
| `tests/test_ssim_reference.py` | 5437 | `b177bdffa6e715d1bdbe2d2a1242dcaf806a624d3e2291d2acf811606247a869` |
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
