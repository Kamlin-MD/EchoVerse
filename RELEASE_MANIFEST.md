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

- **217 files** (excluding this manifest), 1956 KiB total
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
| `.zenodo.json` | 3050 | `f0b0cd0043a7027e1184f25ba40fbe352fab5468d49e1b857499c5dc29b2c524` |
| `CHANGELOG.md` | 7053 | `60c7bb6b69039c4bcf92f6df5ca69b7c26069679d89937810fa6fdc58983f643` |
| `CITATION.cff` | 5590 | `c02dd2fb5fdcce24d798f69981be1d15c278b6c541977885d635a32c95a7eaeb` |
| `DATA_AND_MODEL_AVAILABILITY.md` | 6517 | `830b98e2baa1c46d7adc0ac7cddab871c5739d861eaa088a078c19738631e515` |
| `LICENSE` | 1073 | `a3b1a0950ff9dfd736631f16f1a1332ff708ccf38bfbd893eff1ea106f754cc9` |
| `README.md` | 12560 | `0262583bdbcf2052cbd9b1985280f30dc6cff70db843b041c1388461ac4e78f6` |
| `REPRODUCIBILITY.md` | 19089 | `798fbc543b3a0c4b3e26df7c3f932baf30e2a69a2e6b39fb86fc9cabbcc886b3` |
| `docs/ablations.md` | 16027 | `9f1c4ae95e948ed4ea2886f5743921bd86ca6a6a5fd75b3f5dfdaac4e4f72f5a` |
| `docs/checkpoint_lineage.md` | 12396 | `c1f76f00079308a6f9f8b0e6ea0efafd13008619e66e81e0fa83cbfcc92c671c` |
| `docs/distribution_shift_bias.md` | 7239 | `3ff4f39114402fc2898fdf403d509724a4d1b8eedda312740293406f7c87b772` |
| `docs/inference_and_uncertainty.md` | 16502 | `84b3dad993e4d80bca471aa7007a6a83f50c083699d6db28307ffd9743fd8170` |
| `docs/interpretability.md` | 15032 | `9d1ccda763fe3b109044c868d5aebb3dd6d1c8641c9ea441099a44b6d1b682c8` |
| `docs/phase3_adaptation.md` | 15308 | `1b7ab6c6cec2c0eb0544002117b5e853633e34703c98d1f1235c64172a0ef44d` |
| `docs/preprocessing.md` | 20399 | `0432dc2c418a31afc178314e3599e1798a7cd8740b7c58348edfb173405262ab` |
| `docs/probe_suite_design.md` | 12999 | `06fe286e6442fd054164a01317b833f6e429cc782f2c8db4839e3924d4d4bd5f` |
| `docs/temporal_analyses.md` | 17210 | `5be2d0ee03f75603335de6b9c8beb19dd41b1e2f2d7e49e52e3690b4235c2384` |
| `pyproject.toml` | 4007 | `0352a128c7e2effcf7e5e2b20a09c6e54be31d2a59530f6b8cc8912ecacfe1c6` |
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
| `src/echoverse_mae/inference/stitch.py` | 9658 | `7c921453296bea19c3df694c4aa34fc22d3ffba2046a23ad2fafaa0dda03e4eb` |
| `src/echoverse_mae/inference/window_policy.py` | 10001 | `aba129b8512292a9decf5777ba7a51ec9a5bc600220a9de6e427da469d4afe0b` |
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
| `scripts/analyse_clinical_utility.py` | 4808 | `87f2e89048f93058b57fcf6e4df9672f9188434354ed530e7c35e4634a9cbadc` |
| `scripts/analyse_convention_adaptation.py` | 28886 | `6cadba2e8dc6c38d2c3501b1630c7fa9b2d962ccf657eb4730ca69bb8dee8308` |
| `scripts/analyse_copula_rho.py` | 10674 | `e23bc30dcfe46f4df376bf928ea357b5664923e9fd4ef2e21d336ec1d5d8faa8` |
| `scripts/analyse_ef_coupling.py` | 15433 | `3d53f07ae2218b39130b60d0307c2659ea2482a91a7299f3d5cc1134a46f02bd` |
| `scripts/analyse_probe_downstream_association.py` | 12068 | `4b195d496fdbd97d6d8000cf6217b95d6a9138a1ffe332e1e2541c0030a6b8eb` |
| `scripts/audit_attention_heads.py` | 10882 | `bb87f95c5dc33b86bb035efd75644f497b347bf95c945bb6129ede5f1f7e1b50` |
| `scripts/audit_reference_convention.py` | 19835 | `f47d1e39cb05c5bcea4310dea3632a5f01d564d80b0d2d200d135f095845c25f` |
| `scripts/build_ed_es_labels.py` | 6911 | `5358b0689de8838e8ab3516d51a083aed7bf18ee9eec8fef53f165f05f87a57e` |
| `scripts/build_manifest.py` | 12020 | `8dc5314823f1a12e7771298914dc2a033af462229200cd19602830b59b6631ee` |
| `scripts/build_mimic_labels.py` | 6246 | `af318cd9ebfdbdce16632b8f96dfc23d2584bf1b85a5bf295c2f4f94f5040f63` |
| `scripts/build_probe_dataset.py` | 22744 | `527022e7f62a1d2a553354ab1fa929318108ee53d0721349f067fb375fc5d9b5` |
| `scripts/build_tracing_masks.py` | 7352 | `e25b5b305bf7a29977c52fcd81b44f981fbc2de8bd9773cb7fb6f06b6634acbe` |
| `scripts/cache_dense_windows.py` | 9219 | `f93aa72aeafff611f7e53caaa25ab856be8fca64ea979334a2fa0e78f1275771` |
| `scripts/check_release_hygiene.py` | 10682 | `a7bed58483388fbbfb182e97b70af22aafb0ef4751912671b6b12b65398d24e1` |
| `scripts/compute_flow_raw.py` | 6841 | `274bc5989a15caf12160b3eaa9e843d501f0733e0f2774e88291be1ad683908a` |
| `scripts/convert_external_encoders.py` | 21926 | `1f678f4772a9af243fcc86f048a4eedd2633e452d95b399531760f3084434bed` |
| `scripts/encode_frozen_embeddings.py` | 8629 | `b8fb6a1a76a33de5bcdeb1b360b217a71d0c6c0cd1b8a7345ff6307c05074735` |
| `scripts/eval_beat_readout.py` | 6843 | `81f633ae24fff9685f869d273939f0a6b6d36a1ef7af58707ffe3c5e27ec46f4` |
| `scripts/eval_beat_readout_cross_policy.py` | 3623 | `ebabd4974f295aefe93017a61821411ff4727f80c8d71145cfc0f4ec6ecf6448` |
| `scripts/eval_curve_mil.py` | 69504 | `297ad46bdbaeab5a6a1a256373bea882dd0f85357aa0f86c2c79d1a1788dc2f5` |
| `scripts/eval_cycle_pairs.py` | 50497 | `7a4f70b5d3e3bf7973fdd7822b7ab1fd89d449bde09a73c407cdd9ab714c86e8` |
| `scripts/eval_cycle_shift_equivariance.py` | 24449 | `fbb84031922109f2beff755adb39edf6c72a80cc9129816c30f9f3b3aca9df4e` |
| `scripts/eval_event_timing.py` | 10872 | `5fb4fc473075a2dfb586409f33efd039ae1136491dc31f41e2ba2f7abcca9e7a` |
| `scripts/eval_gsa_spatial.py` | 33935 | `3456c0398e89ba4cafac42b5a16d27f8d65e7be8e198240905392ca9ad1b0a10` |
| `scripts/eval_inference_stride.py` | 6528 | `a3aa37df05aa596998e5053229f7fe7af28dc7522facab2e5a5beda04aa7b478` |
| `scripts/eval_readout_arms.py` | 23708 | `b9b3fad46f19f05c06c7bf119af1fb9fa885ffb741b5c9f9212c10eda08c708a` |
| `scripts/eval_temporal_localisation.py` | 24952 | `4f901aaac27e2c6317ca6e27fe1f7f3089c08d435d8ae1fbfbaaaf2af22dcd2d` |
| `scripts/eval_volume_time_consilience.py` | 16575 | `964cb5bef13fa5ab9d024ec94e8eff93f6c89da17353a5c27ba0367f0181bc4c` |
| `scripts/eval_window_policies.py` | 14247 | `c6112926d990fa7df371d0b35b80e6fbc00efff43edfc797adeb7b31fecbc2a6` |
| `scripts/evaluate_probe_cascade.py` | 38264 | `a9c096e7b973f39151285cda4b8199cc5ec4459a7a18fba75b815e43f53628c8` |
| `scripts/export_baseline_encoders.py` | 17760 | `a8e0484492f6f4209f2c3f952b53699cb6527fecfe2e57fb88ce994ad2d74503` |
| `scripts/export_encoder_checkpoint.py` | 8404 | `f8de51736e426168c236bab8321c263d0f99c58cb05c897c20129fcddc38f59d` |
| `scripts/export_volume_ig.py` | 8850 | `b4202389904470d34b3fb150506acf8ab6c601cf5e4efe31a7185344a586b9b2` |
| `scripts/fetch_external_encoders.py` | 7636 | `6a072c0e4f137bed9305ca5b602653f4d1cd83a0dfcffdf9ff18bdf54086c1f7` |
| `scripts/generate_cv_folds.py` | 8004 | `cd65c3140bd48ca8c805d5eb725ab8d9b9ac9b4758b7b5df0c2c57853213e384` |
| `scripts/generate_nested_cv_manifests.py` | 16149 | `f712bab1b3045c90cf39a20288af8f40c472f2473aee7c2da4104b33b883beb9` |
| `scripts/generate_release_manifest.py` | 11676 | `265b67efd8550882a63f1d823292b10fef282aec1bc09f71da1f1799d56d3db7` |
| `scripts/lib/eval_cohorts.sh` | 2091 | `3024f7c1bb5d658502a9d7b79d79aaf101c11a6265866abe41488cc03b6d622b` |
| `scripts/make_readout_sweep_configs.py` | 8636 | `2697adf46c2b204c1f73c938e1706d64b9fa8a41101ef482d53dd302c5de3cdc` |
| `scripts/make_synthetic_dataset.py` | 6441 | `96309844c59cd787da5e27c657e0c262029a9919d6bdf232671699a8b70e6966` |
| `scripts/pool_window_policies.py` | 4428 | `a0d0c045c78e0cc31de12683ea0945b7b2c3ee4932d703a94986bf625b509d6d` |
| `scripts/preprocess_to_npz.py` | 22042 | `eeae88f8757aec528842badc186e0ce0dbd9c5bb8c47d66935cd98f4a1328bf0` |
| `scripts/pretraining_ablation_clustered.py` | 4414 | `92d42e542dbf659a780b0b8ad51b1627024dfea6e0ee33b7ddf4fdb5bb837da3` |
| `scripts/probe_frozen_volume_signal.py` | 18602 | `e3238f3682fca5f69910b110550deae3c62d825d1be00c066266afbcac558c8e` |
| `scripts/run_alpha_training_sweep.sh` | 8606 | `4292c7a1fc7dc2777aa54ccc734c45946645ac0bfc4c51a2af22ab836f4fe7b4` |
| `scripts/run_convention_pair.sh` | 2554 | `72eb679da2c099291471d295fa7ac6ce8dd808b255927d562d6eed768e480266` |
| `scripts/run_eval_pair.sh` | 5870 | `fa56ec0a1bb12915e0ace93ab5a90e553c0375b3758955ab026b65178152c293` |
| `scripts/run_finetune_pair.sh` | 6867 | `bc2a465d96ddc153bec111e4d968c199ddcf0f1adb32911ff57708f243294761` |
| `scripts/run_matched_pair_chain.sh` | 5323 | `4c4b2aba55df3c7dfcbc0734a1e9bcae29ac0a2e9029510274f055926555fb9b` |
| `scripts/run_mimic_adapt_nested.sh` | 10584 | `9f62a22ab0145f5233c927089bbb2652f1090644487ca67f0a60c17571cfcd27` |
| `scripts/run_paper_analysis.sh` | 13622 | `7bfa1733fca1df58fb3e4537a4327514d79e45f6c4055b19f16b91c2996652d3` |
| `scripts/run_pretrain_grid.sh` | 2077 | `3618cf3f654570c4af076eb37f4d6c47a4187d85c21f5c40fd6a25229f496a12` |
| `scripts/run_pretraining_ablation.sh` | 18761 | `467cae3fa7f4008cceec2c4f9eb2184b9f8bee25cc3298ea755e6ce7aa16b7de` |
| `scripts/run_probe_grid.sh` | 5995 | `3e7ce2c21f7c2b1dd151fbab34287f41a4218a5225a172899b47eec826dd1ceb` |
| `scripts/run_readout_ablation.sh` | 23114 | `5135128700ee0699622d2099570b72fc2a812db38fcc9193e365fadb6c82cd0c` |
| `scripts/run_volume_time_consilience.sh` | 8168 | `38ee4eb6d38d4862d126aaa55391be037e7ddf81c547507e2211cba3bb69c3ee` |
| `scripts/run_window_policy_external.sh` | 5725 | `29a3fac355ef9597959be0a116b06655a8ed095edccbd1ef73d1d9e7a5fa57e4` |
| `scripts/segment_lv_area.py` | 10184 | `327ff6f7f9267f499fe475ce11500fc0b07e3230bacfa253ec1cd527b92f72a0` |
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
| `configs/analysis/volume_time_consilience.frozen.json` | 3578 | `2998bee733fab01446e80936639fe833765aadb4c75db4bed60eb06dc64df34d` |
| `configs/finetune_curve_mil_phase1.yaml` | 3017 | `6df190e9d0c047c7557cca0ffc9d0890217ac6decd2337413c1cd72b32567e3b` |
| `configs/finetune_curve_mil_phase2.yaml` | 3093 | `8b4cdada3469e0601ac7bc4c81d24f847b40c4f29ccdad95d51048d082df4a54` |
| `configs/finetune_curve_mil_phase3_mimic_a4c_nested.yaml` | 4988 | `57d75802beae89d615ac09386500cb7d43abdfe178dc10b039fa91783217decf` |
| `configs/finetune_curve_mil_phase3_mimic_bp_nested.yaml` | 4714 | `aae43c47414a5ebb112d46fbeb7b08bd9a2d3b09c379934b4efe8efad1d95ec0` |
| `configs/pretrain/flow_50.yaml` | 3235 | `df37c604afafbdbdbb6a5e8d3a430882acf55f7e2be05b8ecf87ae07816a134b` |
| `configs/pretrain/flow_75.yaml` | 3235 | `a1b90eae84f55593ef679af8914407fedec0f8f6029b180345104a8545acdc6d` |
| `configs/pretrain/flow_90.yaml` | 3235 | `8ce331f49e57215a4dab10ce6cc72925752d3e5b06c5d53e48408989fb7d4a45` |
| `configs/pretrain/uniform_50.yaml` | 3290 | `f5ad8febd36f836273bff3980ec5e5f2530a2c3aa5f489b8099c6a45b09cd01c` |
| `configs/pretrain/uniform_75.yaml` | 3290 | `49124aa9fefa7c9e6ced9e921571025cbfb49d39b811ff35a5e4d0367b4691fa` |
| `configs/pretrain/uniform_90.yaml` | 3290 | `eb304cfd6bd68e77384e9a17a57e7b5645ce9f39baa81c5301a4082bc1620330` |
| `configs/pretrain/uniform_95.yaml` | 4079 | `28c9f5c26e690ec0f8496583f9acc1578c2d7241fefc8d650d866e966f792788` |
| `configs/release/phase1_selected.yaml` | 2553 | `b55a1ab32b2fbb87412bcef527c42f1716c3234e1f807d81aab60264fc5b26c4` |
| `configs/release/phase2_selected.yaml` | 2478 | `3218291569399d47db2f6432a28eeef83078326f1e3b5fcab2f6e378bd5e8cb5` |
| `configs/smoke/finetune_synthetic.yaml` | 1922 | `61a9eea93d3f79f1692b4c5797d615348818a6724453669450ff7984ad6e02ac` |
| `configs/smoke/pretrain_synthetic.yaml` | 1603 | `72cad7634b11210165e711d9766f90912fd01e697e05d20e1f21186013ae5a0e` |
| `configs/sweeps/sweep_phase1_full.yaml` | 1576 | `0108fd0fe4faf5e729a2c95d869b956409c470b9bfb7e6008461cfb07b177269` |
| `configs/sweeps/sweep_phase2_llrd.yaml` | 1002 | `0d28c47c5f62129b7dfb464b72841431234da72c48386b2db511397c997aa82b` |

### Probe suite

| File | Bytes | SHA-256 |
|---|---:|---|
| `probes/README.md` | 6409 | `a7f755ffa4c616154c24056689f7cad35ef5e1113d94e7bb18fc66300d04a342` |
| `probes/configs/registry.yaml` | 7451 | `654cb377badf8eeff6a978f5763a2b8de4432c8612fab6cefac9ed2b0fe5b10e` |
| `probes/configs/registry_sweep_a_uniform95.yaml` | 3486 | `27f68b3938936f1cccc07871a8d7c8f381e67e660bbfb50835f2452b6591e546` |
| `probes/configs/smoke_test.yaml` | 1419 | `57941c475dd2643a6abe6b65e073563d071ead89d6a2301eb3aa68fab18b1002` |
| `probes/echoverse_probe_suite/__init__.py` | 460 | `b00b73e7dbccc0ce12f85e7867cfd4b49d5b62040d6a89cc10fe5939455c25f0` |
| `probes/echoverse_probe_suite/config.py` | 3463 | `44150e15f7d9b7619b0c2ec554b04b24013a390e698c6dc560cd286e0b769cf4` |
| `probes/echoverse_probe_suite/data.py` | 13995 | `7fe15aef17a1bffae5a00fcd38a5a455bbb896b8f3a49cf4020f49830032bc0c` |
| `probes/echoverse_probe_suite/encoders/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `probes/echoverse_probe_suite/encoders/block_transfer.py` | 4012 | `beb55d8f22d0d43eb808d1a7954881402802782262bb130bd0f20a5fe503eb92` |
| `probes/echoverse_probe_suite/encoders/echoverse_builder.py` | 16446 | `87999642b266bd4a48c25d6e1d2240b83ba7994341a8bdcd3b5ccc44f03c12f9` |
| `probes/echoverse_probe_suite/heads.py` | 9086 | `ca6cc09cffaa801000a03214e4200f008c459fd9d3329907bad0e9c8acc17dae` |
| `probes/echoverse_probe_suite/run_probes.py` | 20560 | `775d5a0fe155e9d2d0758c98702a3c91f5a2de824f32cc6f2e69be6dd9114977` |
| `probes/echoverse_probe_suite/stats.py` | 9086 | `034dbf2d847ea4bf7e6d7c37630c0708d1e0308f201ba8ee1e0b7147c5acb3a0` |
| `probes/echoverse_probe_suite/suites/__init__.py` | 1158 | `94a5c342173ddb276cdf57938588a01c1b19f9638a6c452ba431b022c1cd6114` |
| `probes/echoverse_probe_suite/suites/registry.py` | 3425 | `83ff0abc4c3604558b2bab98fe2fdf7521ef8318cb98b14bedf3fe0fb022be74` |
| `probes/echoverse_probe_suite/suites/suite_a_context.py` | 22080 | `733649d5a72ed8cf2c79b6e0084d73f58b929fe386729e1c0c3c36550da8ecec` |
| `probes/echoverse_probe_suite/suites/suite_b1_discriminator.py` | 6540 | `ccc3d83b239afb1b246f815c71b593bd4997b7a927b68e4fae970039f158531e` |
| `probes/echoverse_probe_suite/suites/suite_b2_soft_extrema.py` | 6790 | `15bf8021de510b09d2d0df281196b0a304f30a1b295ad61db824de45a77a98f9` |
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
| `tests/test_copula_rho.py` | 2683 | `99a60bf897f9948a0527c33be74dd3bef9d9896f63c7a189d85ecc499497b2e2` |
| `tests/test_cycle_pairs.py` | 12356 | `d26430e128fa8760f62843d39a808f2a75facf80fc68b0c502d5d16f47658c96` |
| `tests/test_cycle_shift_equivariance.py` | 10044 | `99eb0ab7b771d44cbde90969cc03ecd03b3d4a4b424f45129961612cc10a76df` |
| `tests/test_ef_coupling.py` | 4513 | `a63c6866b488f198ae5fe4fdd13dc3d1609b09c16910ecd8e6d04125ec9c3eb5` |
| `tests/test_finetune_cli_overrides.py` | 4228 | `c483d560c84fbc16bc98811426e6dd33898613d06c33d10abc9ed848e450d174` |
| `tests/test_frozen_volume_probe.py` | 6429 | `dcfb0c3d6a638e4210bd9c0ff3061a6f21b76bb11237393d507baa7a679b7c67` |
| `tests/test_gsa_attention.py` | 10993 | `8c09fa0df68c593563bab83d8ea9cd6008c41f6957dc9d761f6ff9efdb24db92` |
| `tests/test_gsa_study.py` | 2096 | `58f4d37c14b42b845520f32f0e410769b74a8c839729f88e569caf30f52c19ad` |
| `tests/test_integrated_gradients.py` | 2689 | `8fa893a2450f9c20571d2289ff643b380ef729718d6ecb1a9c4a1e8f2a70e542` |
| `tests/test_label_noise_reaches_loss.py` | 8284 | `ceb0c736c9e6e736bf9be73bef2936d693a8a888d41a39084da6d9e8e650cbd7` |
| `tests/test_manifest_and_splits.py` | 11879 | `a794cfbefb470851fff63fea021e40bd349f7d700b4b1b47e4fa973d4a5f9f1e` |
| `tests/test_nested_cv_selection.py` | 14424 | `d693e8cc826de783e760e19a692ba489c03d48b48771b73091901b0da1d2feb7` |
| `tests/test_preprocessing_contract.py` | 6775 | `6aad5cded3603d5732c4e36ab312bda52b374c485aeba5939c240b3d8c16719d` |
| `tests/test_pretraining_ablation.py` | 13157 | `ddbb8f053e86bb6c807860c6b64e6d9395b1bee919da93a7e99d376c89e8fee1` |
| `tests/test_probe_cascade.py` | 18327 | `d72e13dc1869465bd5b335b26370aeb00929b5df260a9df6555a1cf18f820eae` |
| `tests/test_probe_config_inheritance.py` | 2848 | `11265104267c06f224fcc348e587db8d0ec6b1ab4a150a6208b0504075945862` |
| `tests/test_probe_dataset_builder.py` | 11268 | `6bbe95b973b6cf49159685439dbfb5d1a84ca585746cc8aab9665c966f21f648` |
| `tests/test_probe_downstream_association.py` | 4315 | `a9acf929b4ac196b6f54a3acce9042f9d9d1fa2fcf5094fd25791c5faf9f438f` |
| `tests/test_probe_embedding_cache.py` | 6308 | `c6fdbf5992d9b9f34b6d6863e520ef17c4146b6b32942e8e2c08929b8b4fe7ca` |
| `tests/test_probe_positional_ablation.py` | 8935 | `7f6eb27cd6e084b3e1b6b6dbe1f48a951d7f9cf4baa79294599a6fef6ea33e5d` |
| `tests/test_probe_split_discipline.py` | 5188 | `48b2fb54cbce566d5ae22621f4cd07eaf2f46120d079b350c9d2d83647dce67e` |
| `tests/test_probe_suite_a_contrasts.py` | 12526 | `ef635af5a07ea09b31507eb7c11c3944aa542a19cfcb484d51fe38c52555f601` |
| `tests/test_probe_suite_registry.py` | 1792 | `5218cdaa01ec4c7a4cb39c7615a11952827e4d9bce07c4e3e7bce11bcf9b2b7b` |
| `tests/test_probe_transfer_coverage.py` | 9484 | `ffecd22d38ba8adb505bc499255fa372844a8f0120618f6d2e11e8a4cc4d72a5` |
| `tests/test_proper_scoring.py` | 2576 | `b39433d948af42746251bd2271a1805ec765829d0f21c1fb4908e43cb68c4be9` |
| `tests/test_readout_ablation_pipeline.py` | 10476 | `d5e3795fcf720e62dd018fd2bb3f397f93e91524aba53e9fc205dfe2e60e57a8` |
| `tests/test_readout_heads.py` | 16253 | `dc107d18d299c8f337f4c69842f4b7ca07032df912cb5e020634e20fdee5072f` |
| `tests/test_release_manifest.py` | 4543 | `3fc26a750e7e22c952f7b4cc7adf0f78254ddd84d7a0ea97659f776b73ee6a86` |
| `tests/test_signed_bias.py` | 8365 | `a16abbbf6c7ffc2b129489fc771eb2f3544e3f046da83adb0134feb3876ff6ac` |
| `tests/test_smoke_pipeline.py` | 15664 | `d0975ea42979b0e3d1188161a04a861dde391010ad382f6f89de1df651f4dce8` |
| `tests/test_stitch.py` | 3459 | `604c9c7e139e6f23c52a21a131650d22c641addc172e063d3f19f15f89cb45cf` |
| `tests/test_temporal_containment.py` | 1827 | `2702245eac72e9819ec3da283bb612cfd4e29a1d973d4d18a945d4c7c503db7e` |
| `tests/test_volume_time_frozen.py` | 1796 | `7b194339d89725a342cf7feb2da4a4450efe9a2a6d7f60363f93a12e73f582f7` |
| `tests/test_window_curves.py` | 1718 | `aca13c8f09b243392e2a0be52dee4d072db4aeb23152a695b27df315a21ab125` |
| `tests/test_window_policy.py` | 5969 | `67939895bdd81281c32c3a9a39f082c90ff129b4bfe5c86c12ce0167d89b47f7` |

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
