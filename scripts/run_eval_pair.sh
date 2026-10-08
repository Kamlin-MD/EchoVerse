#!/usr/bin/env bash
# Held-out and external evaluation of the fine-tuned arms.
#
# Each arm's selected Phase-2 checkpoint is scored on EchoNet-Dynamic TEST and
# on the MIMIC-IV-ECHO A4C and biplane cohorts (zero-shot), under the entropy
# top-three window protocol and the grid-middle single-window protocol. The
# cohorts are defined in scripts/lib/eval_cohorts.sh. The reported model is the
# uniform_90 arm.
#
# TEST is evaluated once per arm, with the checkpoint, window protocol and
# cohorts fixed in advance.
#
#   bash scripts/run_eval_pair.sh                  # both arms, all cohorts
#   bash scripts/run_eval_pair.sh uniform_90       # one arm
#   bash scripts/run_eval_pair.sh --list           # what it will run
#
# Finished evaluations are skipped on a re-run, so an interrupted queue resumes.
#
# Environment
#   ECHOVERSE_PYTHON=...        interpreter (default: python3 on PATH)
#   ECHOVERSE_FT_OUT=...        fine-tuning root (default: outputs/finetune_prediction_test)
#   ECHOVERSE_EVAL_OUT=...      output root (default: outputs/eval_prediction_test)
#   ECHOVERSE_DRY_RUN=1         print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
FT="${ECHOVERSE_FT_OUT:-$REPO/outputs/finetune_prediction_test}"
OUT="${ECHOVERSE_EVAL_OUT:-$REPO/outputs/eval_prediction_test}"
LOGDIR="$REPO/logs/eval"
DRY="${ECHOVERSE_DRY_RUN:-0}"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
EVAL="$REPO/scripts/eval_curve_mil.py"

ARMS_DEFAULT=(uniform_90 flow_75 uniform_95)

# uniform_95 was produced by run_uniform95_chain.sh, which writes to its own
# root, so the fine-tuning root is per-arm rather than shared.
declare -A FT_ROOT=(
  [uniform_90]="$FT"
  [flow_75]="$FT"
  [uniform_95]="$REPO/outputs/finetune_uniform95"
)

# Cohorts and window policies come from the shared protocol definition, so that
# this runner and scripts/run_pretraining_ablation.sh cannot evaluate their arms
# on subtly different things and have the difference read as an encoder effect.
# shellcheck source=lib/eval_cohorts.sh
source "$REPO/scripts/lib/eval_cohorts.sh"

usage() { echo "usage: bash scripts/run_eval_pair.sh [--list] [arm ...]"; }
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then usage; exit 0; fi

if [ "${1:-}" = "--list" ]; then
  echo "arms:    ${ARMS_DEFAULT[*]}"
  echo "cohorts:"
  for c in "${COHORT_ORDER[@]}"; do
    IFS='|' read -r _ _ _ desc <<< "${COHORT[$c]}"
    printf '  %-14s %s\n' "$c" "$desc"
  done
  echo "windows: ${WINDOW_ORDER[*]}  (entropy = reported protocol, middle = matched baseline)"
  echo
  echo "total: ${#ARMS_DEFAULT[@]} arms x ${#COHORT_ORDER[@]} cohorts x ${#WINDOW_ORDER[@]} windows"
  echo "entropy windowing slides over full-length clips and dominates the runtime."
  exit 0
fi

ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=("${ARMS_DEFAULT[@]}")

# The Phase-2 checkpoint directory is named after its W&B run id.
resolve_ckpt() {
  # uniform_95's root has no per-arm level: the chain writes phase2 directly
  # under its own output directory.
  local base="${FT_ROOT[$1]:-$FT}"
  local dir="$base/$1/phase2/checkpoints"
  [ -d "$dir" ] || dir="$base/phase2/checkpoints"
  find "$dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1
}

mkdir -p "$LOGDIR"

echo "== preflight =="
fail=0
for arm in "${ARMS[@]}"; do
  d="$(resolve_ckpt "$arm")"
  if [ -z "$d" ] || [ ! -f "$d/best_finetune.pt" ]; then
    echo "MISSING Phase-2 checkpoint for $arm"; fail=1
  elif [ ! -f "$d/norms.pt" ]; then
    echo "MISSING norms.pt beside $arm's Phase-2 checkpoint"; fail=1
  else
    echo "  $arm -> ${d#$REPO/}/best_finetune.pt"
  fi
done
for c in "${COHORT_ORDER[@]}"; do
  IFS='|' read -r npz man _ _ <<< "${COHORT[$c]}"
  [ -d "$REPO/$npz" ] || { echo "MISSING clips for $c: $npz"; fail=1; }
  [ -f "$REPO/$man" ] || {
    echo "MISSING manifest for $c: $man"
    echo "  build it with scripts/build_manifest.py --assign_split TEST"; fail=1; }
done
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== held-out and OOD evaluation =="
echo "outputs : $OUT"
echo "arms    : ${ARMS[*]}"
echo "started : $(date -Is)"
echo
echo "TEST has not been used for anything in this project. Read the numbers once."
echo

for arm in "${ARMS[@]}"; do
  ckpt_dir="$(resolve_ckpt "$arm")"
  echo "── $arm"
  for cohort in "${COHORT_ORDER[@]}"; do
    IFS='|' read -r npz man bs desc <<< "${COHORT[$cohort]}"
    for win in "${WINDOW_ORDER[@]}"; do
      out="$OUT/$arm/${cohort}_${win}"
      log="$LOGDIR/${arm}_${cohort}_${win}.log"
      if [ -f "$out/metrics.json" ]; then
        echo "[$(date -Is)] SKIP  $arm/$cohort/$win — already evaluated"
        continue
      fi
      # shellcheck disable=SC2206
      local_win=(${WINDOW[$win]})
      cmd=("$PY" "$EVAL"
           --ckpt "$ckpt_dir/best_finetune.pt"
           --norms "$ckpt_dir/norms.pt"
           --npz_dir "$REPO/$npz"
           --manifest "$REPO/$man"
           --split TEST
           --out_dir "$out"
           --batch_size "$bs" --num_workers 6
           "${local_win[@]}")

      echo "[$(date -Is)] START $arm/$cohort/$win  -> $log"
      if [ "$DRY" = "1" ]; then printf '        %q' "${cmd[@]}"; echo; continue; fi
      start=$(date +%s)
      ( cd "$REPO" && "${cmd[@]}" ) >"$log" 2>&1
      rc=$?
      mins=$(( ($(date +%s) - start) / 60 ))
      if [ $rc -eq 0 ]; then
        echo "[$(date -Is)] DONE  $arm/$cohort/$win  rc=0  ${mins}m"
      else
        echo "[$(date -Is)] FAIL  $arm/$cohort/$win  rc=$rc  ${mins}m — last lines:"
        tail -n 15 "$log" | sed 's/^/        /'
      fi
    done
  done
  echo
done

echo "finished: $(date -Is)"
echo
echo "Every output directory holds predictions.csv, metrics.json and"
echo "run_provenance.json. The provenance records the manifest SHA-256 and the"
echo "split-isolation check; quote it alongside any number reported."
echo
echo "Collect the comparison with:"
echo "  python scripts/summarise_eval_pair.py --root $OUT"
