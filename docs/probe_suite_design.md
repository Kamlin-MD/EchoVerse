# Frozen-encoder probe suite: design

The probe suite (`probes/echoverse_probe_suite/`) measures what a pretrained
encoder's frozen chunk embeddings already contain about cardiac phase, before any
volume supervision. The manuscript reads three of its suites (A, B1 and B2),
together with the encoder-only spatial pointing game
([interpretability.md](interpretability.md)), as a qualitative representation
profile. The profile is set alongside downstream fine-tuning results; it is not
an automatic selection rule. This document describes what the suites measure, how
the probe table is built, how runs are seeded and scored, and how the profile was
used. Usage is in [probes/README.md](../probes/README.md).

## 1. Role in the study

The shared-volume quantile MIL head assumes that chunk embeddings carry a temporal
signal from which end-diastole (ED) and end-systole (ES) can be read as the
maximum and minimum of one latent sequence. The probes ask whether that structure
is present in the frozen encoder. They are a design aid:

- The probes use the EchoNet-Dynamic ED/ES phase labels, derived from the
  tracings, to fit and score their heads. They are therefore **not label-free**,
  although no numerical volume label is used.
- The profile was read alongside Phase 1 (frozen encoder) and Phase 2 (LLRD)
  fine-tuning of the candidate encoders. Its agreement with downstream learning is
  summarised as a probe-to-downstream Spearman rank correlation across
  configurations (for example, Suite B2 ED top-three localisation against Phase-1
  validation approximate CRPS). Configurations share data and development choices,
  so these associations are descriptive.
- No probe metric acts as a threshold or an automatic selection rule. The reported
  encoder, uniform-90, was chosen by reading the probe profile, attention
  inspection and Phase-1/2 validation approximate CRPS together.

## 2. Suites used in the manuscript

All suites operate on chunk embeddings: the encoder's output tokens reshaped to
16 temporal chunks x 196 spatial tokens and averaged over the spatial tokens,
giving one 768-dimensional vector per chunk (`tokens.py`). Encoders are frozen
throughout.

### Suite A: temporal context (`suites/suite_a_context.py`)

For a target chunk and a preservation radius `w`, chunks within `w` of the target
are kept and the rest are shuffled. The shift is the mean cosine distance between
the target chunk's tokens before and after, averaged over corruption draws. Nothing
is fitted. Configuration: radii `[0, 1, 2, 3, 4]`, five corruption draws, and
`target_selection: phase_vs_control`, which probes ED and ES and pairs each with a
position-matched control chunk (its mirror about the clip centre, displaced if it
falls on or beside a phase chunk).

| Metric | Meaning |
|---|---|
| `csp_w{w}`, `csp_auc` | shift level per radius, and summed over radii (the context-shift level) |
| `csp_local_frac` | locality: `1 - influence_per_chunk(w_max) / influence_per_chunk(w_min)`, normalised by the number of chunks actually shuffled |
| `csp_decay_frac` | the unnormalised `1 - shift(w_max) / shift(w_min)`; diagnostic |
| `csp_spec_frac` | phase specificity: `(shift_phase - shift_control) / (shift_phase + shift_control)` |
| `csp_ctrl_edge_match` | fraction of targets whose control kept an exact edge-distance match |

A large shift level can reflect context integration or plain instability, and a
randomly initialised encoder can produce a large shift. The level is therefore read
as a diagnostic and the dimensionless contrasts as the context measures. Because
shuffling permutes rather than replaces chunks, Suite A detects order-sensitive
context only.

### Suite B1: linear phase localisation (`suites/suite_b1_discriminator.py`)

A per-chunk scoring head produces 16 logits for ED and 16 for ES, trained with
cross-entropy. Two heads are fitted: `linear` (one linear layer per phase) and
`mlp` (768 -> 256 -> 1 with LayerNorm, GELU and dropout 0.1) as a capacity
control. Training: AdamW, learning rate 1e-3, weight decay 1e-4, up to 50 epochs
with patience 10. Per-study outputs for each phase: top-1, top-3, within-one and
within-two chunk indicators and absolute chunk error; `combined_top1` is the mean
of ED and ES top-1. The manuscript's linear ED/ES top-1 localisation is the
linear head's `combined_top1`. The linear head is the relevant one because MIL
selector pooling is itself a linear score over chunk embeddings.

### Suite B2: shared-scalar opposing selectors (`suites/suite_b2_soft_extrema.py`)

One head maps each chunk embedding to a scalar `s(t)` (768 -> 256 -> 1 MLP).
ED and ES weights are `softmax(+alpha * s)` and `softmax(-alpha * s)` with
alpha = 5, so the sign is fixed by construction: the same sequence must peak at ED
and dip at ES. This is the frozen analogue of the EchoVerse read-out. The loss is
the absolute error of the soft expected index for each phase. Training: AdamW,
learning rate 1e-3, weight decay 1e-4, cosine schedule, up to 30 epochs with
patience 10. Per-study outputs for each phase: expected-index absolute error
(`ed_mae`, `es_mae`, in chunks), weight entropy in bits, and argmax and top-three
hit indicators; `combined_mae` is the mean of the two errors. The manuscript's
scalar error is `combined_mae`, and ED top-three (scalar) is `ed_top3_acc`.

## 3. Additional suites (not used in the manuscript)

Suites C, D and E are registered in `suites/__init__.py` and are enabled through
`runner.suites` in a config. They are additional diagnostics and do not enter the
manuscript.

- **C, cyclicality** (`suite_c_cyclicality.py`): fits nothing; reads whether the
  chunk-embedding trajectory returns on itself over a per-study cardiac period
  measured in pixel space by `scripts/build_ssim_reference.py`
  (`suite_c.period_reference`).
- **D, phase identity** (`suite_d_phase_identity.py`): classifies each chunk on its
  own as ED, ES or neither, scored by balanced accuracy, with the ED/ES confusion
  reported separately.
- **E, temporal order** (`suite_e_order.py`): an antisymmetric scalar head predicts
  which of two chunks came first, on raw embeddings and after subtracting the
  per-index mean computed on the fit split.

## 4. Probe candidate table

`scripts/build_probe_dataset.py` builds the per-study table the probes consume:

1. Read `VolumeTracings.csv`, keep traced frames with 18-22 Simpson's discs
   (`--min_discs`, `--max_discs`), and compute a disc-summation area proxy per
   traced frame.
2. Per study, label the larger-area traced frame ED and the smaller ES. No
   numerical volume label is used.
3. Join frame counts and the official split from `FileList.csv`.
4. Under the shared temporal sampler, try the start, middle and end 32-frame window
   positions in order and keep the first whose sampled indices contain both traced
   frames (`--window_match exact`, the default). Studies with no such window are
   dropped.
5. Convert in-clip positions to chunk indices (`t // tubelet_t`, tubelet 2), giving
   `ED_chunk` and `ES_chunk` in `[0, 16)`.
6. Partition by the official split (`--split_mode official`, the default): TRAIN
   studies fit the probe heads and VAL studies score them. `--splits TRAIN VAL`
   keeps TEST out of the table entirely.

Outputs: `<prefix>.csv`, `<prefix>_train.csv`, `<prefix>_val.csv` and
`<prefix>.provenance.json`. Under the official partition the table is determined
by the two input CSVs and the sampler, so no seed is involved. The manuscript's
probe table has 1,220 TRAIN and 205 VAL studies.

`--window_match nearest` (with `--match_tolerance`, default 2 frames) admits many
more studies at the cost of chunk labels that may be off by one; it feeds the
relaxed-window configuration. `--split_mode none` writes an unpartitioned table and
is used only for post-hoc TEST analyses of an already-trained model
(`scripts/run_paper_analysis.sh`, stage `cycles`), never for probe fitting.
`--split_mode stratified` reproduces a pooled random partition and is retained for
compatibility only. Construction details are also in
[preprocessing.md](preprocessing.md#6-probe-dataset-encoder-selection).

## 5. Partitions, seeds and statistics

Three disjoint partitions are used, and only the last is scored:

| Partition | Source | Role |
|---|---|---|
| `fit` | 85% of probe-train | gradient steps |
| `inner_val` | 15% of probe-train | early stopping only |
| `val` | probe-validation (EchoNet VAL) | every reported metric |

The `fit`/`inner_val` boundary is a deterministic hash of the study identifier,
stratified by ED chunk (`data.inner_val_frac: 0.15`), so every encoder and seed
sees the same partition.

Probe heads are refitted under each seed in `runner.seeds` (`[0, 1, 2, 3, 4]` in
`probes/configs/registry.yaml`); the seed controls head initialisation and
minibatch order. Suites that fit nothing run once per fully loaded encoder. Every
per-study value is written to `per_sample.csv.gz`. Means are taken over studies;
each mean carries a percentile bootstrap interval over studies (`n_boot: 10000`,
`bootstrap_seed: 0`), and each encoder is compared with the best arm by a paired
bootstrap on the shared study set. Bootstrap intervals describe finite-sample
uncertainty and the across-seed spread describes head-initialisation and
data-order uncertainty; they are reported separately.

## 6. Encoders and transfer

`probes/configs/registry.yaml` probes a randomly initialised encoder, the six
EchoVerse MAE encoders (uniform and flow-guided masking at 50%, 75% and 90%) and
four external encoders (VideoMAE-Base SSv2 and Kinetics-400, ViViT-Base Kinetics,
ViT-Base ImageNet); the manuscript's temporal-probe profile comes from this
sweep. `probes/configs/registry_uniform95_probe.yaml` probes the uniform-95
encoder with Suites B1 and C only and is not part of that profile. All share the target architecture
(ViT-B, 12 blocks, 12 heads, tubelet 2 x 8 x 8, input 1 x 32 x 112 x 112).

External checkpoints are converted by `scripts/convert_external_encoders.py`
(RGB-to-grayscale channel pooling, patch-size interpolation, 2-D to 3-D tubelet
inflation where needed, CLS copied where present; positional embeddings are not
transferred). Each arm declares a `transfer_mode`: `native` (EchoVerse exports),
`full` (blocks, adapted tubelet and CLS) or `blocks_only` (blocks only; tubelet and
CLS randomly initialised). `assert_transfer_coverage` raises if a mode's required
parameters are absent, and each run writes `transfer_report.json` recording what
every arm loaded.

## 7. Per-encoder summary

`scripts/evaluate_probe_cascade.py` reads a sweep's `per_sample.csv.gz` and the
scored partition's CSV and computes, per encoder and per criterion, a paired
bootstrap comparison against the randomly initialised arm for the Suite A
contrasts, the Suite B2 errors and the Suite B1 linear-head accuracy, with
Bonferroni-adjusted and nominal verdicts. It writes a per-criterion CSV, a
diagnostics CSV, a JSON summary and a Markdown report to `--out_dir` (default: a
subdirectory of the sweep directory). `scripts/run_probe_grid.sh` runs it after
each sweep, and `scripts/make_probe_followup_configs.py` reads its JSON when
generating the follow-up configurations unless an encoder is named explicitly
(`ECHOVERSE_PROBE_CARRY`, passed as `--carry_forward`). These tables are one part
of the profile described in section 1, not a selection rule; the follow-up
configurations shipped in `probes/configs/` name uniform-90 explicitly.

## 8. Code and tests

| Component | Location |
|---|---|
| Runner and outputs | `probes/echoverse_probe_suite/run_probes.py` |
| Data loading and partitions | `probes/echoverse_probe_suite/data.py` |
| Encoder construction and transfer | `probes/echoverse_probe_suite/encoders/echoverse_builder.py` |
| Suite registry | `probes/echoverse_probe_suite/suites/registry.py`, `suites/__init__.py` |
| Bootstrap and rankings | `probes/echoverse_probe_suite/stats.py` |
| Candidate table | `scripts/build_probe_dataset.py` |
| Pixel-space period reference (Suite C) | `scripts/build_ssim_reference.py` |
| Per-encoder summary | `scripts/evaluate_probe_cascade.py` |
| Follow-up configurations | `scripts/make_probe_followup_configs.py` |

Tests: `tests/test_probe_dataset_builder.py`, `tests/test_probe_split_discipline.py`,
`tests/test_probe_suite_a_contrasts.py`, `tests/test_probe_suite_registry.py`,
`tests/test_probe_transfer_coverage.py`, `tests/test_probe_config_inheritance.py`,
`tests/test_probe_embedding_cache.py`, `tests/test_probe_positional_ablation.py`,
`tests/test_probe_cyclicality.py`, and the summary script's own test module.

## 9. Limitations

The probe cohort is selective: requiring one deterministic window to sample both
traced frames exactly retains a minority of studies and favours certain clip
lengths and heart rates. Probe metrics describe linear or shallow accessibility of
phase information on 205 VAL studies; they do not establish anatomical reasoning,
and their association with downstream learning across a small number of related
configurations is descriptive.
