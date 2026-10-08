#!/usr/bin/env bash
# Shared evaluation protocol: which cohorts, which window policies.
#
# Sourced by every runner that evaluates a fine-tuned checkpoint
# (scripts/run_eval_pair.sh, scripts/run_pretraining_ablation.sh), so that all
# arms are evaluated on the same cohorts with the same window policies,
# regardless of when they are run. Separate copies in each runner could diverge,
# and a cohort changed in one runner but not the other would appear as a
# difference between encoders. The cohorts are therefore defined only here.
#
#   source "$REPO/scripts/lib/eval_cohorts.sh"
#
# Defines: COHORT, COHORT_ORDER, WINDOW, WINDOW_ORDER.

# cohort -> "npz_dir|manifest|batch_size|description"
declare -A COHORT=(
  [echonet_test]="data/echonet_dynamic_npz|manifests/echonet_labelled.csv|16|EchoNet-Dynamic TEST, 1277 studies, held out"
  [mimic_a4c]="data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz|manifests/mimic_a4c_zeroshot.csv|8|MIMIC A4C zero-shot, 1059 studies / 806 patients"
  [mimic_bp]="data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz|manifests/mimic_bp_zeroshot.csv|8|MIMIC biplane zero-shot, 1018 studies / 781 patients"
)
COHORT_ORDER=(echonet_test mimic_a4c mimic_bp)

# Both window protocols, on every cohort, for every arm. `entropy` is the
# reported protocol and `middle` the compute-matched baseline. Both are always
# run so that the protocol is not chosen after seeing held-out results.
declare -A WINDOW=(
  [entropy]="--window entropy --entropy_position_stride 16 --entropy_top_k 3"
  [middle]="--window middle"
)
WINDOW_ORDER=(entropy middle)

# EchoNet VAL is defined here but kept out of COHORT_ORDER: the main evaluation
# runners score held-out and out-of-distribution cohorts only.
#
# The read-out ablation uses it because an EF-uncertainty escalation threshold
# must be derived on a validation split and fixed before it is applied to any
# other cohort (scripts/derive_ef_uncertainty.py enforces this).
COHORT[echonet_val]="data/echonet_dynamic_npz|manifests/echonet_labelled.csv|16|EchoNet-Dynamic VAL, 1288 studies, for locking uncertainty thresholds"
COHORT_ORDER_WITH_VAL=(echonet_val "${COHORT_ORDER[@]}")
