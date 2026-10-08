# Signed bias under distribution shift

The zero-shot external result is not only less accurate than the in-distribution
result; it is *systematically offset*. Mean absolute error cannot express that.
A model that underestimates every volume by 20 mL and one that overestimates
every volume by 20 mL have identical MAE and opposite bias, and only the signed
quantity distinguishes a calibration problem that local adaptation can correct
from irreducible scatter that it cannot.

This document defines how the signed quantity is computed, so a reader with
authorised access to the same cohorts can regenerate it. The analysis is
aggregate-only: this repository ships no predictions, no record-level outputs and
no figures, and none of the numbers behind the manuscript are stored here.

## Definition

For a cohort of `N` evaluated records, with `p_i` the model's prediction and
`r_i` the reference value carried by the evaluated manifest:

```
bias = (1 / N) * Σ (p_i − r_i)
```

The sign convention is **`prediction − reference`**, everywhere in this
repository. A negative bias means the model reads lower than the reference; a
positive bias means it reads higher.

| Quantity | Key in `metrics.json` | Unit | Prediction used |
|---|---|---|---|
| EDV bias | `edv_bias_ml` | mL | Median (τ = 0.50) EDV quantile |
| ESV bias | `esv_bias_ml` | mL | Median (τ = 0.50) ESV quantile |
| EF bias | `ef_bias_pp` | percentage points | `(EDV₅₀ − ESV₅₀) / EDV₅₀` |

EF is derived from the median volume predictions rather than from a separate EF
head, and is converted from a fraction to percentage points. Note the unit
difference within the same file: `ef_bias_pp` is in percentage points, while
`ef_mae`, `ef_crps`, `ef_wis` and the EF interval widths are fractions on the
model's native scale. Multiply those by 100 before quoting them next to
`ef_bias_pp`. Each key is
accompanied by `<key>_ci95_lo` and `<key>_ci95_hi`, and each `metrics.json`
records `bias_sign_convention`, `bias_bootstrap_resamples` and
`bias_bootstrap_seed` so the interval is self-describing.

## Confidence intervals

Percentile bootstrap over records: resample the `N` per-record differences with
replacement, take the mean of each resample, and report the 2.5th and 97.5th
percentiles.

| Setting | Default | Flag |
|---|---|---|
| Resamples | 5,000 | `--bias_bootstrap` |
| Seed | 42 | `--bias_seed` |
| Interval | 95%, two-sided | fixed |

The seed is fixed, so rerunning the evaluator on the same predictions reproduces
the interval exactly. `--bias_bootstrap 0` reports the point estimates without
intervals.

The resampling unit is the **record**, not the patient. Where a cohort contains
repeat studies from one patient, the interval is a study-level interval and
understates uncertainty at patient level. The reported external intervals and
folds are grouped by patient (see [phase3_adaptation.md](phase3_adaptation.md)).

## Which comparison

The bias result contrasts two evaluations of the **same external cohort** against
the **same reference labels**, so the two numbers are directly comparable:

| Arm | Model | Evaluation |
|---|---|---|
| Zero-shot | The Phase-2 checkpoint, unmodified | The whole external cohort, whose manifest rows are marked `TEST` because nothing was trained on them: `--split TEST` |
| Adapted | Phase-3 fine-tuned per fold | Out-of-fold: each record scored by the model whose training folds excluded it, `--split VAL --fold k` |

Pairing is by manifest record identifier (`stem` / `FileName`), which the
evaluator writes into `predictions.csv` alongside the provenance columns. The
out-of-fold arm is the concatenation of the `k` per-fold evaluations; every
record appears exactly once. `scripts/eval_curve_mil.py` re-derives the
manifest's TRAIN membership and aborts before writing if any evaluated record is
in it, so neither arm can silently score a record it was fitted on.

## Bias is relative to a reference, not to the truth

This is the main constraint on interpreting the bias result.

The external cohort admits more than one reference for the same encounter —
single-plane contour annotation, biplane contour annotation, and the
cardiologist-reported value from the clinical record — and those references do
not agree with each other. `bias` is therefore a property of a *(model,
reference)* pair, not of the model alone. Consequences:

* Report which reference was used. A bias computed against contour annotation is
  not comparable to one computed against a reported clinical value.
* Local adaptation reduces the offset against **the reference it is trained
  toward**. It can simultaneously *widen* the offset against a different
  reference, and in this work it does. "Phase 3 reduces bias" is only well-formed
  once the reference is named.
* Reference disagreement is reference discordance, not a noise floor. See the
  reference-convention audit in [phase3_adaptation.md](phase3_adaptation.md).

## Running it

Both arms use the ordinary evaluator; there is no separate bias script and no
separate pass over the data. Signed bias is computed whenever labelled evaluation
runs. `scripts/run_eval_pair.sh` runs the zero-shot evaluations, and
`scripts/run_mimic_adapt_nested.sh` the adapted ones.

Zero-shot:

```bash
python scripts/eval_curve_mil.py \
  --ckpt     <phase-2 checkpoint> \
  --norms    <phase-2 norms.pt> \
  --npz_dir  data/external_npz \
  --manifest manifests/external_labelled.csv \
  --split    TEST \
  --window   entropy --entropy_top_k 3 \
  --bias_bootstrap 5000 --bias_seed 42 \
  --out_dir  outputs/eval/external_zero_shot
```

Adapted, per fold:

```bash
for k in 0 1 2 3 4; do
  python scripts/eval_curve_mil.py \
    --ckpt     <phase-3 checkpoint for fold $k> \
    --norms    <phase-3 norms.pt for fold $k> \
    --npz_dir  data/external_npz \
    --manifest manifests/external_folds.csv \
    --split    VAL --fold "$k" \
    --window   entropy --entropy_top_k 3 \
    --bias_bootstrap 5000 --bias_seed 42 \
    --out_dir  "outputs/eval/external_fold${k}"
done
```

Each run writes `metrics.json` with the bias keys above and
`run_provenance.json` with the manifest hash, split or fold, seed, effective
config, checkpoint hash and split-isolation result. To pool the folds into one
out-of-fold estimate, concatenate the per-fold `predictions.csv` files and
recompute the bias over the pooled records with
`echoverse_mae.metrics.bias.bias_with_ci`; a per-fold mean of biases is not the
same statistic unless the folds are exactly equal in size.

## Implementation and tests

| Component | Location |
|---|---|
| `signed_bias`, `bootstrap_mean_ci`, `bias_with_ci` | `src/echoverse_mae/metrics/bias.py` |
| Evaluator integration | `scripts/eval_curve_mil.py` (`add_signed_bias_metrics`) |
| Tests | `tests/test_signed_bias.py` |

The tests run on synthetic arrays with no data access. They pin the sign
convention in both directions, show that MAE is invariant where bias is not,
check that symmetric scatter does not read as bias, check the millilitre and
percentage-point units, check that the intervals bracket the point estimate,
narrow with sample size and are reproducible for a fixed seed, and check that the
evaluator writes the documented keys.
