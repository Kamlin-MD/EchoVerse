#!/usr/bin/env bash
# A4C-adapted vs BP-adapted: the same A4C clips, trained toward each reference.
#
# The BP-adapted arm already exists (outputs/mimic_adapt_nested/uniform_90,
# the reported Phase 3). This queue adds what the comparison needs, through
# scripts/run_mimic_adapt_nested.sh so that every run goes through one code
# path with the same preflight, the same budget and the same TEST-only scoring:
#
#   1  a4c, seed 42   the control arm; with it the experiment is complete
#   2  bp,  seed 43   replicate of the reported arm: the training-noise floor
#   3  a4c, seed 43   replicate of the control arm
#
# Why the replicates. The directional test compares, per study, BP-adapted
# minus A4C-adapted against BP minus A4C. Two fine-tuned models also differ by
# run-to-run noise (cuDNN autotuning makes even a same-seed rerun inexact, and
# the selected epoch moves), so without a replicate a weak correlation could
# mean "no convention signal" or "signal buried in noise". Stage 2 alone gives
# the null: BP(43) - BP(42) has no target change at all. Stage 3 gives a second
# independent estimate of the per-study difference, so its reliability can be
# measured instead of assumed. Stage 1 is decisive and runs first.
#
#   bash scripts/run_convention_pair.sh            # all three stages
#   bash scripts/run_convention_pair.sh 1          # stage 1 only
#   bash scripts/run_convention_pair.sh --list
#
# Same environment overrides as run_mimic_adapt_nested.sh (ECHOVERSE_PYTHON,
# ECHOVERSE_DRY_RUN, ...). Each stage resumes where it stopped.
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM=uniform_90
STAGES=("a4c 42" "bp 43" "a4c 43")
NAMES=("A4C-adapted (control arm)" "BP-adapted replicate (noise floor)" "A4C-adapted replicate")

if [ "${1:-}" = "--list" ]; then
  for i in "${!STAGES[@]}"; do
    read -r t s <<<"${STAGES[$i]}"
    echo "stage $((i+1)): ${NAMES[$i]} — target $t, seed $s, 5 folds x (train + TEST eval), ~30 min"
  done
  echo "already present: BP-adapted seed 42 = outputs/mimic_adapt_nested/$ARM (not re-run)"
  echo "then:  python scripts/analyse_convention_adaptation.py"
  exit 0
fi

SELECT=("$@"); [ ${#SELECT[@]} -eq 0 ] && SELECT=(1 2 3)
for n in "${SELECT[@]}"; do
  read -r t s <<<"${STAGES[$((n-1))]}"
  echo "######## stage $n: ${NAMES[$((n-1))]} — $(date -Is)"
  ECHOVERSE_ADAPT_TARGET="$t" ECHOVERSE_ADAPT_SEED="$s" \
    bash "$REPO/scripts/run_mimic_adapt_nested.sh" "$ARM" || echo "stage $n exited non-zero"
  echo
done
echo "all stages finished: $(date -Is)"
echo "next: python scripts/analyse_convention_adaptation.py"
