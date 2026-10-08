#!/usr/bin/env bash
# Fine-tune pretrained encoders through Phase 1 and Phase 2 under identical
# settings (configs/finetune_curve_mil_phase{1,2}.yaml), for the masking
# comparison. The reported model is the uniform_90 arm.
#
#   uniform_90   uniform random masking, 90%
#   flow_75      flow-guided masking, 75%
#
# Further arms of the masking grid are run by scripts/run_matched_pair_chain.sh
# and scripts/run_uniform95_chain.sh with the same settings.
#
#   bash scripts/run_finetune_pair.sh                    # both arms, both phases
#   bash scripts/run_finetune_pair.sh uniform_90         # one arm, both phases
#   bash scripts/run_finetune_pair.sh --list             # stages and estimates
#
# Finished stages are skipped on a re-run, so an interrupted queue resumes where
# it stopped. Delete the stage's output directory to force a redo.
#
# Phase 2 needs the Phase-1 checkpoint, whose directory is named after the W&B
# run id and so is not known until Phase 1 has started. This script resolves it
# rather than making you look it up: each arm gets its own output root, leaving
# exactly one run directory to find.
#
# Environment
#   ECHOVERSE_PYTHON=...        interpreter (default: python3 on PATH)
#   ECHOVERSE_FT_OUT=...        output root (default: outputs/finetune_prediction_test)
#   ECHOVERSE_WANDB_GROUP=...   W&B group (default: tmi-prediction-test)
#   ECHOVERSE_DRY_RUN=1         print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
OUT="${ECHOVERSE_FT_OUT:-$REPO/outputs/finetune_prediction_test}"
LOGDIR="$REPO/logs/finetune"
GROUP="${ECHOVERSE_WANDB_GROUP:-tmi-prediction-test}"
DRY="${ECHOVERSE_DRY_RUN:-0}"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

ARMS_DEFAULT=(uniform_90 flow_75)

declare -A NOTE=(
  [uniform_90]="predicted first by cycle_return (0.268); B1 linear top-1 0.520"
  [flow_75]="the production encoder; cycle_return 0.204, B1 linear top-1 0.506"
)

# Wall-clock on one RTX 5090. Phase 1 trains two heads over a frozen encoder for
# 20 epochs; Phase 2 unfreezes everything with layer-wise LR decay for 5, so its
# per-epoch cost is much higher despite the shorter schedule.
declare -A ESTIMATE=(
  [phase1]="~40 min  frozen encoder, 20 epochs, heads only"
  [phase2]="~55 min  full fine-tune with LLRD, 5 epochs"
)

usage() {
  echo "usage: bash scripts/run_finetune_pair.sh [--list] [arm ...]"
  echo "  arms: ${ARMS_DEFAULT[*]}"
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then usage; exit 0; fi

if [ "${1:-}" = "--list" ]; then
  echo "arms:"
  for a in "${ARMS_DEFAULT[@]}"; do printf '  %-12s %s\n' "$a" "${NOTE[$a]}"; done
  echo "phases:"
  for p in phase1 phase2; do printf '  %-12s %s\n' "$p" "${ESTIMATE[$p]}"; done
  echo
  echo "total for both arms: roughly 3 h 10 m"
  exit 0
fi

ARMS=("$@")
if [ ${#ARMS[@]} -eq 0 ]; then ARMS=("${ARMS_DEFAULT[@]}"); fi
for a in "${ARMS[@]}"; do
  if [ -z "${NOTE[$a]:-}" ]; then
    echo "unknown arm '$a'. Known: ${ARMS_DEFAULT[*]}" >&2; exit 2
  fi
done

mkdir -p "$LOGDIR"

echo "== preflight =="
fail=0
for arm in "${ARMS[@]}"; do
  ckpt="$REPO/outputs/pretrain/tmi/$arm/checkpoints/final_encoder_only.pt"
  [ -f "$ckpt" ] || { echo "MISSING encoder checkpoint: $ckpt"; fail=1; }
done
[ -f "$REPO/manifests/echonet_labelled.csv" ] || {
  echo "MISSING manifest: manifests/echonet_labelled.csv"; fail=1; }
[ -d "$REPO/data/echonet_dynamic_npz" ] || {
  echo "MISSING clips: data/echonet_dynamic_npz"; fail=1; }
for c in finetune_curve_mil_phase1 finetune_curve_mil_phase2; do
  [ -f "$REPO/configs/$c.yaml" ] || { echo "MISSING config: configs/$c.yaml"; fail=1; }
done
# W&B is how these two arms get compared, so a broken login is a setup error
# rather than something to discover an hour in.
if ! "$PY" -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null; then
  echo "W&B is not logged in. Run 'wandb login', or set WANDB_MODE=offline to"
  echo "record locally and sync later."
  fail=1
fi
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== finetune pair =="
echo "repo    : $REPO"
echo "python  : $PY"
echo "outputs : $OUT"
echo "wandb   : project echoverse-finetuning, group $GROUP"
echo "arms    : ${ARMS[*]}"
echo "started : $(date -Is)"
echo

# The Phase-1 checkpoint directory is named after the W&B run id. Each arm has
# its own output root, so exactly one such directory exists to resolve.
resolve_phase1_ckpt() {
  local p1_out="$1"
  find "$p1_out/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null \
    | sort | tail -n 1
}

run_stage() {
  local arm="$1" phase="$2"
  local out="$OUT/$arm/$phase"
  local log="$LOGDIR/${arm}_${phase}.log"
  local marker="$out/checkpoints"

  if [ -n "$(find "$marker" -name 'final_finetune.pt' 2>/dev/null | head -n 1)" ]; then
    echo "[$(date -Is)] SKIP  $arm/$phase — already finished"
    return 0
  fi

  local -a cmd=(
    "$PY" "$REPO/scripts/train_finetune_curve_mil.py"
    --config "configs/finetune_curve_mil_${phase}.yaml"
    --set "run.out_dir=$out"
    --set "wandb.group=$GROUP"
    --set "wandb.name=${arm}_${phase}"
    --wandb_tag "$arm"
    --wandb_tag "prediction_test"
  )

  if [ "$phase" = "phase1" ]; then
    cmd+=(--set "run.pretrained_encoder_ckpt=outputs/pretrain/tmi/$arm/checkpoints/final_encoder_only.pt")
  else
    local p1_ckpt
    p1_ckpt="$(resolve_phase1_ckpt "$OUT/$arm/phase1")/best_finetune.pt"
    if [ ! -f "$p1_ckpt" ]; then
      echo "[$(date -Is)] FAIL  $arm/phase2 — no Phase-1 checkpoint under" \
           "$OUT/$arm/phase1/checkpoints. Run phase1 for this arm first."
      return 1
    fi
    echo "        phase 1 checkpoint: ${p1_ckpt#$REPO/}"
    cmd+=(--set "run.pretrained_encoder_ckpt=${p1_ckpt#$REPO/}")
  fi

  echo "[$(date -Is)] START $arm/$phase  (${ESTIMATE[$phase]:-})  -> $log"
  if [ "$DRY" = "1" ]; then printf '        %q' "${cmd[@]}"; echo; return 0; fi

  local start rc
  start=$(date +%s)
  ( cd "$REPO" && "${cmd[@]}" ) >"$log" 2>&1
  rc=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $arm/$phase  rc=0  ${mins}m"
  else
    echo "[$(date -Is)] FAIL  $arm/$phase  rc=$rc  ${mins}m  — last lines:"
    tail -n 20 "$log" | sed 's/^/        /'
  fi
  return $rc
}

for arm in "${ARMS[@]}"; do
  echo "── $arm — ${NOTE[$arm]}"
  for phase in phase1 phase2; do
    if ! run_stage "$arm" "$phase"; then
      # Phase 2 has nothing to resume from without Phase 1, so this arm stops.
      # The other arm is independent and still worth having.
      echo "[$(date -Is)] skipping the rest of $arm"
      break
    fi
  done
  echo
done

echo "finished: $(date -Is)"
echo
echo "Compare the two arms:"
echo "  https://wandb.ai/  project echoverse-finetuning, group $GROUP"
echo
echo "Compare val/crps for"
echo "  ${ARMS_DEFAULT[0]}_phase1  against  ${ARMS_DEFAULT[1]}_phase1"
