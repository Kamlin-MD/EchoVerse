# EchoVerse probe suite

A deterministic, YAML-driven runner for frozen-encoder probes. Each probe reads
chunk embeddings from a frozen pretrained encoder and measures how accessible
cardiac-phase information is before any volume supervision. The manuscript uses
Suites A, B1 and B2 as a qualitative representation profile, read alongside
downstream fine-tuning; the profile is not an automatic encoder-selection rule.
The probes are fitted and scored with EchoNet-Dynamic ED/ES phase labels.

What each suite measures, how the probe table is built and how the results were
used are described in
[docs/probe_suite_design.md](../docs/probe_suite_design.md).

## Suites

| Suite | Question | Fits a head | Main per-study outputs |
|---|---|---|---|
| A | Does a chunk's embedding depend on its temporal context, and more at ED/ES than at position-matched controls? | No | `csp_w{w}`, `csp_local_frac`, `csp_spec_frac` |
| B1 | Can a linear (or MLP) read-out recover the ED and ES chunks? | Linear and MLP | `ed_top1`, `es_top1`, `combined_top1` |
| B2 | Can one shared scalar sequence place its soft maximum at ED and its soft minimum at ES? | Scalar MLP | `ed_mae`, `es_mae`, `combined_mae`, `ed_top3_acc` |

## Install

From the repository root:

```bash
pip install -e .                 # the echoverse_mae package
pip install -r probes/requirements.txt
```

The runner imports both the probe package and `echoverse_mae`, so put both on the
path:

```bash
export PYTHONPATH=probes:src
```

`probes/configs/registry.yaml` enables Weights & Biases tracking. Set
`ECHOVERSE_DISABLE_WANDB=1` to keep a local record only.

## Inputs

- EchoNet-Dynamic preprocessed clips in `data/echonet_dynamic_npz/`
  (see [docs/preprocessing.md](../docs/preprocessing.md)).
- The probe candidate table, built from `VolumeTracings.csv` and `FileList.csv`.
  The output prefix must match `data.train_csv` / `data.val_csv` in the config:

  ```bash
  PREFIX=$(python -c "import yaml; p = yaml.safe_load(open('probes/configs/registry.yaml'))['data']['train_csv']; print(p.rsplit('/', 1)[1].removesuffix('_train.csv'))")
  python scripts/build_probe_dataset.py \
    --volume_tracings data/echonet_dynamic/VolumeTracings.csv \
    --filelist        data/echonet_dynamic/FileList.csv \
    --out_dir         data/echonet_dynamic \
    --prefix          "$PREFIX" \
    --splits TRAIN VAL
  ```

  This writes `<prefix>.csv`, `<prefix>_train.csv`, `<prefix>_val.csv` and a
  provenance sidecar. TEST studies are excluded.
- Encoder checkpoints: the EchoVerse pretraining exports
  (`outputs/pretrain/<arm>/checkpoints/final_encoder_only.pt`) and the
  converted external encoders (`checkpoints/converted/`), built with

  ```bash
  python scripts/fetch_external_encoders.py
  python scripts/convert_external_encoders.py
  python scripts/convert_external_encoders.py --verify_only
  ```

Data and third-party weights are not distributed with the release; see
[DATA_AND_MODEL_AVAILABILITY.md](../DATA_AND_MODEL_AVAILABILITY.md).

## Configurations

All configs live in `probes/configs/`. A config may use `extends: <parent>.yaml`
and override only what differs, so shared settings are defined in one place.

| Config | Encoders | Suites | Used in the manuscript |
|---|---|---|---|
| `registry.yaml` | random init, six EchoVerse MAEs (uniform and motion-guided, 50/75/90%; motion-guided = `flow_*`), four external encoders (full transfer) | A, B1, B2; seeds 0-4 | yes |
| `smoke_test.yaml` | a handful of studies, all suites | A, B1, B2 | no (code-path check only) |

## Running

The grid runner executes stages in order, skips stages whose outputs exist, and
checks its inputs before starting:

```bash
bash scripts/run_probe_grid.sh --list               # stages and estimated run times
bash scripts/run_probe_grid.sh                      # sweep_a, then cascade_a
ECHOVERSE_DRY_RUN=1 bash scripts/run_probe_grid.sh  # print commands only
```

`sweep_a` runs the probes for `registry.yaml`; `cascade_a` runs
`scripts/evaluate_probe_cascade.py` on that sweep to write the per-encoder
summary tables.

Other environment variables: `ECHOVERSE_PYTHON` (interpreter),
`ECHOVERSE_PROBE_OUT` (output root, default `outputs/probe_results`). Logs go to
`logs/probes/`.

A single sweep can also be run directly:

```bash
PYTHONPATH=probes:src python -m echoverse_probe_suite.run_probes \
  --config probes/configs/registry.yaml \
  --outdir outputs/probe_results/sweep_a_selection \
  --embedding_cache outputs/probe_results/embedding_cache   # optional

python scripts/evaluate_probe_cascade.py \
  --sweep   outputs/probe_results/sweep_a_selection \
  --val_csv "data/echonet_dynamic/${PREFIX}_val.csv"
```

`--embedding_cache` stores chunk embeddings per encoder, split and (where it
matters) seed, and reuses them across runs; entries are keyed by checkpoint
fingerprint and encoder specification.

## Outputs

Per sweep (`--outdir`):

| File | Content |
|---|---|
| `metrics.jsonl` | append-only, one record per encoder x suite x head x seed |
| `metrics.csv` | the same, flattened |
| `per_sample.csv.gz` | per-study values, so intervals and comparisons can be recomputed without re-encoding |
| `summary.csv` | across-seed mean and spread per metric |
| `rankings.csv` | per-metric ranking with bootstrap intervals and a paired bootstrap against the best arm |
| `run_manifest.json` | resolved configuration and run metadata |
| `transfer_report.json` | which parameters each arm's checkpoint supplied |

Per summary (a subdirectory of the sweep directory, or `--out_dir`): a
per-criterion CSV, a diagnostics CSV, a JSON summary and a Markdown report.

Bootstrap intervals (10,000 resamples over studies) describe finite-sample
uncertainty; the across-seed spread describes head-initialisation and data-order
uncertainty. They are not interchangeable. Overlapping marginal intervals do not
imply that two encoders are indistinguishable; use the paired comparison.

## Extending

- `echoverse_probe_suite/encoders/echoverse_builder.py`: encoder construction and
  checkpoint transfer (`native`, `full`, `blocks_only`).
- `echoverse_probe_suite/data.py`: loaders yielding `video` `(B, 1, 32, 112, 112)`,
  `ED_chunk` `(B,)` and `ES_chunk` `(B,)`.
- `echoverse_probe_suite/suites/`: a new suite is a module with a `_probe`
  function, registered in `suites/__init__.py` with its `kind` (`frozen` or
  `cached`) and whether it fits a head.
