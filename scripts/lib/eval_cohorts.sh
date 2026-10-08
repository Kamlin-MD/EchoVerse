#!/usr/bin/env bash
# Shared evaluation protocol: which cohorts, which window policies.
#
# Sourced by every runner that evaluates a fine-tuned checkpoint
# (scripts/run_eval_pair.sh, scripts/run_pretraining_ablation.sh). It exists so
# that two arms evaluated months apart are evaluated on the same thing. A
# comparison table whose rows came from independently-maintained copies of this
# table is not a comparison; a cohort silently swapped in one runner and not the
# other would show up as a difference between encoders.
#
# Change it here or not at all.
#
#   source "$REPO/scripts/lib/eval_cohorts.sh"
#
# Defines: COHORT, COHORT_ORDER, WINDOW, WINDOW_ORDER.

# cohort -> "npz_dir|manifest|batch_size|description"
declare -A COHORT=(
  [echonet_test]="data/echonet_dynamic_npz|manifests/echonet_labelled.csv|16|EchoNet-Dynamic TEST, 1277 studies, never touched"
  [mimic_a4c]="data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz|manifests/mimic_a4c_zeroshot.csv|8|MIMIC A4C zero-shot, 1059 studies / 806 patients"
  [mimic_bp]="data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz|manifests/mimic_bp_zeroshot.csv|8|MIMIC biplane zero-shot, 1018 studies / 781 patients"
)
COHORT_ORDER=(echonet_test mimic_a4c mimic_bp)

# Both window protocols, on every cohort, for every arm. `entropy` is the
# reported protocol and `middle` the compute-matched baseline; running only one
# would leave the choice open to be made after seeing the numbers, which is
# exactly the freedom a held-out evaluation is supposed to remove.
declare -A WINDOW=(
  [entropy]="--window entropy --entropy_position_stride 16 --entropy_top_k 3"
  [middle]="--window middle"
)
WINDOW_ORDER=(entropy middle)

# EchoNet VAL, defined here so it is defined once, but deliberately kept out of
# COHORT_ORDER: the runners that existed before the read-out ablation evaluate
# held-out and out-of-distribution cohorts only, and adding a fourth entry to
# their loop would change what those experiments report.
#
# The read-out ablation needs it because an EF-uncertainty escalation threshold
# has to be derived on a validation split and locked before it is applied
# anywhere else (scripts/derive_ef_uncertainty.py refuses otherwise).
COHORT[echonet_val]="data/echonet_dynamic_npz|manifests/echonet_labelled.csv|16|EchoNet-Dynamic VAL, 1288 studies, for locking uncertainty thresholds"
COHORT_ORDER_WITH_VAL=(echonet_val "${COHORT_ORDER[@]}")
