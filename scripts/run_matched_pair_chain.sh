#!/usr/bin/env bash
# Fine-tune the two arms that complete the ratio-matched 2x2, with the same
# prediction gate as the uniform_95 chain.
#
#   uniform_75   completes 75%: uniform_75 vs flow_75, strategy matched
#   flow_90      completes 90%: uniform_90 vs flow_90, strategy matched
#
# Why both, when only the 90% pair was asked for. The 90% pair is where uniform
# wins and flow is broken, so a difference there is largely the collapse
# mechanism — flow masks high-motion tubelets, and at 90% the visible tenth is
# almost all static background. The 75% pair is where the probes say the
# opposite: flow beats uniform at matched ratio (winding +0.78, net_frac +0.36,
# B1 +0.010). That interaction is currently a probe-only claim with no
# downstream support at all, and uniform_75 is the run that tests it.
#
# Together with the four arms already fine-tuned, this closes every matched
# comparison:
#     90%      uniform_90 vs flow_90        strategy, ratio held
#     75%      uniform_75 vs flow_75        strategy, ratio held
#     flow     flow_75    vs flow_90        ratio, strategy held
#     uniform  uniform_75 vs uniform_90     ratio, strategy held
# and it removes the strategy/ratio confound standing in the loss-landscape
# comparison.
#
#   bash scripts/run_matched_pair_chain.sh              # both arms
#   bash scripts/run_matched_pair_chain.sh flow_90      # one arm
#   bash scripts/run_matched_pair_chain.sh --list
#
# Predictions for both are already registered from probe data alone, before any
# fine-tuning: docs/predictions/uniform_75.json and flow_90.json. The gate
# refuses to run an arm whose prediction file is missing.
#
# Environment
#   ECHOVERSE_PYTHON=...    interpreter (default: python3 on PATH)
#   ECHOVERSE_DRY_RUN=1     print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
LOGDIR="$REPO/logs/matched_pair"
OUT="$REPO/outputs/finetune_matched"
DRY="${ECHOVERSE_DRY_RUN:-0}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

ARMS_DEFAULT=(flow_90 uniform_75)
declare -A NOTE=(
  [flow_90]="completes the 90% pair; flow's collapsed arm, B1 backs the call"
  [uniform_75]="completes the 75% pair, where the probes say flow wins"
)
declare -A ESTIMATE=(
  [phase1]="~40 min  frozen encoder, 20 epochs"
  [phase2]="~17 min  full fine-tune with LLRD, 5 epochs"
)

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "usage: bash scripts/run_matched_pair_chain.sh [--list] [arm ...]"; exit 0; fi
if [ "${1:-}" = "--list" ]; then
  for a in "${ARMS_DEFAULT[@]}"; do printf '  %-11s %s\n' "$a" "${NOTE[$a]}"; done
  echo
  for p in phase1 phase2; do printf '  %-11s %s\n' "$p" "${ESTIMATE[$p]}"; done
  echo
  echo "roughly 1 h per arm, 2 h for both"
  exit 0
fi

ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=("${ARMS_DEFAULT[@]}")
for a in "${ARMS[@]}"; do
  [ -n "${NOTE[$a]:-}" ] || { echo "unknown arm '$a'. Known: ${ARMS_DEFAULT[*]}" >&2; exit 2; }
done
mkdir -p "$LOGDIR"

echo "== preflight =="
fail=0
for arm in "${ARMS[@]}"; do
  enc="outputs/pretrain/tmi/$arm/checkpoints/final_encoder_only.pt"
  [ -f "$REPO/$enc" ] || { echo "MISSING encoder: $enc"; fail=1; }
  pred="$REPO/docs/predictions/$arm.json"
  if [ -f "$pred" ]; then
    echo "  $arm  prediction registered $("$PY" -c \
      "import json,sys;print(json.load(open(sys.argv[1]))['registered_at'])" "$pred")"
  else
    echo "MISSING prediction: docs/predictions/$arm.json"
    echo "  register it from probe data before fine-tuning:"
    echo "    python scripts/register_prediction.py --arm echoverse_$arm \\"
    echo "        --embedding_cache outputs/probe_results/embedding_cache \\"
    echo "        --probe_sweep outputs/probe_results/cyclicality_scout \\"
    echo "        --period_reference outputs/probe_results/ssim_reference/period_reference.csv \\"
    echo "        --out docs/predictions/$arm.json"
    fail=1
  fi
done
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== matched-pair fine-tuning =="
echo "outputs : $OUT"
echo "arms    : ${ARMS[*]}"
echo "started : $(date -Is)"
echo

run() {
  local name="$1"; shift
  local log="$LOGDIR/$name.log"
  echo "[$(date -Is)] START $name  (${ESTIMATE[${name##*_}]:-})  -> $log"
  if [ "$DRY" = "1" ]; then printf '        %q' "$@"; echo; return 0; fi
  local start; start=$(date +%s)
  ( cd "$REPO" && "$@" ) >"$log" 2>&1
  local rc=$? mins=$(( ($(date +%s)-start)/60 ))
  if [ $rc -eq 0 ]; then echo "[$(date -Is)] DONE  $name  ${mins}m"; else
    echo "[$(date -Is)] FAIL  $name  rc=$rc  ${mins}m — last lines:"
    tail -n 20 "$log" | sed 's/^/        /'
  fi
  return $rc
}

for arm in "${ARMS[@]}"; do
  echo "── $arm — ${NOTE[$arm]}"
  enc="outputs/pretrain/tmi/$arm/checkpoints/final_encoder_only.pt"
  p1="$OUT/$arm/phase1"; p2="$OUT/$arm/phase2"

  if [ -z "$(find "$p1/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -1)" ]; then
    run "${arm}_phase1" "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
        --config configs/finetune_curve_mil_phase1.yaml \
        --set "run.out_dir=$p1" --set "run.pretrained_encoder_ckpt=$enc" \
        --set "wandb.group=tmi-prediction-test" \
        --set "wandb.name=${arm}_phase1" \
        --wandb_tag "$arm" --wandb_tag matched_pair || continue
  else
    echo "[$(date -Is)] SKIP  ${arm}_phase1 — already finished"
  fi

  ck="$(find "$p1/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)"
  if [ "$DRY" != "1" ] && [ ! -f "$ck/best_finetune.pt" ]; then
    echo "[$(date -Is)] FAIL  ${arm}_phase2 — no Phase-1 checkpoint under $p1/checkpoints"
    continue
  fi
  if [ -z "$(find "$p2/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -1)" ]; then
    run "${arm}_phase2" "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
        --config configs/finetune_curve_mil_phase2.yaml \
        --set "run.out_dir=$p2" \
        --set "run.pretrained_encoder_ckpt=${ck#$REPO/}/best_finetune.pt" \
        --set "wandb.group=tmi-prediction-test" \
        --set "wandb.name=${arm}_phase2" \
        --wandb_tag "$arm" --wandb_tag matched_pair || continue
  else
    echo "[$(date -Is)] SKIP  ${arm}_phase2 — already finished"
  fi
  echo
done

echo "finished: $(date -Is)"
echo
echo "Against the registered predictions:"
for a in "${ARMS[@]}"; do
  echo "  grep -E '^Epoch' logs/matched_pair/${a}_phase1.log | tail -1"
  echo "  cat docs/predictions/$a.json"
done
echo
echo "The interaction to read: the probes say flow beats uniform at 75% and"
echo "loses at 90%. flow_75 is 0.2150 already; if uniform_75 comes in worse,"
echo "the interaction holds downstream. Record it either way."
