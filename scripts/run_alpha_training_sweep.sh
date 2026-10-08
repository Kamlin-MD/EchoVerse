#!/usr/bin/env bash
# One-factor Phase-1 alpha sweep on the reported encoder (uniform_90).
#
# Question: does TRAINING at a sharper soft extremum remove the in-distribution
# EF bias, or does the head learn to compress the curve to compensate? The
# inference sweep (docs/inference_and_uncertainty.md) shows that at the trained
# alpha = 12 the soft extremum shortens stroke volume by ~4 mL, which is the
# principal model's EF bias. Only training can say whether a head trained at
# another alpha behaves differently.
#
# Design (fixed before any run):
#   encoder   uniform_90 only -- a question about the head, not the encoder
#   varied    mil.alpha.end in {4, 8, 12, 16, 24, 32}; the warm-up shape
#             (start 1, cosine, 30% of training) is unchanged
#   fixed     every other setting at configs/finetune_curve_mil_phase1.yaml,
#             which reproduces the reported run v5t1w2vk exactly
#   seeds     42, 43, 44 -- the alpha effect near 12 may be smaller than seed
#             variation, so one seed per alpha could not separate them
#   stage     Phase 1 only (frozen encoder); alpha is never changed in Phase 2/3
#   eval      every candidate window cached on EchoNet VAL (primary; also used
#             for epoch selection, equally in every arm) and TEST (secondary),
#             at the arm's own trained alpha, so any alpha can be analysed
#             offline afterwards
#   build     one torch build for every arm; the alpha=12 seed-42 arm is the
#             in-build reference and doubles as a reproduction of v5t1w2vk
#
# Order front-loads the decisive work: seed 42 across all alphas first (usable
# on its own), then 43, then 44; within a seed, 12 first, then the extremes.
#
#   bash scripts/run_alpha_training_sweep.sh --list
#   nohup setsid bash scripts/run_alpha_training_sweep.sh > logs/alpha_training_sweep.out 2>&1 &
#   disown
#
# Then:  python scripts/analyse_alpha_training_sweep.py
#
# Finished stages are skipped on a re-run. An interrupted eval directory is
# moved aside (.incomplete-<time>) rather than overwritten.
#
# Environment
#   ECHOVERSE_PYTHON=...          interpreter (default: python3 on PATH)
#   ECHOVERSE_AS_OUT=...          output root (default: outputs/alpha_training_sweep)
#   ECHOVERSE_AS_ALPHAS="..."     override the alpha list (space separated)
#   ECHOVERSE_AS_SEEDS="..."      override the seed list
#   ECHOVERSE_DISABLE_WANDB=1     train with wandb.enable=false
#   ECHOVERSE_DRY_RUN=1           print commands without running them
#   ECHOVERSE_AS_TRIAL=1          wiring trial: 64/32 files, 1 epoch, 4 eval studies
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
OUT="${ECHOVERSE_AS_OUT:-$REPO/outputs/alpha_training_sweep}"
LOGDIR="$REPO/logs/alpha_training_sweep"
DRY="${ECHOVERSE_DRY_RUN:-0}"
TRIAL="${ECHOVERSE_AS_TRIAL:-0}"
read -r -a ALPHAS <<< "${ECHOVERSE_AS_ALPHAS:-12 4 32 8 24 16}"
read -r -a SEEDS <<< "${ECHOVERSE_AS_SEEDS:-42 43 44}"
ENCODER="outputs/pretrain/tmi/uniform_90/checkpoints/final_encoder_only.pt"
MANIFEST="manifests/echonet_labelled.csv"
NPZ="data/echonet_dynamic_npz"
CONFIG="configs/finetune_curve_mil_phase1.yaml"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# Measured on one RTX 5090: v5t1w2vk took 38 min; the window caches took
# 279 s (VAL) and 305 s (TEST).
EST_TRAIN_MIN=38
EST_EVAL_MIN=10

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  sed -n '2,52p' "$0"; exit 0
fi

if [ "${1:-}" = "--list" ]; then
  n=$(( ${#ALPHAS[@]} * ${#SEEDS[@]} ))
  echo "arms (in run order):"
  for s in "${SEEDS[@]}"; do for a in "${ALPHAS[@]}"; do
    printf '  alpha=%-3s seed=%s   train ~%d min, VAL+TEST window caches ~%d min\n' \
      "$a" "$s" "$EST_TRAIN_MIN" "$EST_EVAL_MIN"
  done; done
  tot=$(( n * (EST_TRAIN_MIN + EST_EVAL_MIN) ))
  echo
  echo "$n arms, roughly $(( tot / 60 )) h $(( tot % 60 )) m on one RTX 5090"
  echo "seed 42 alone (usable on its own): roughly $(( ${#ALPHAS[@]} * (EST_TRAIN_MIN + EST_EVAL_MIN) / 60 )) h"
  echo "disk: ~0.7 GB per arm (best + final checkpoint) plus ~0.1 GB of caches"
  exit 0
fi

mkdir -p "$LOGDIR"

echo "== preflight =="
fail=0
for f in "$ENCODER" "$MANIFEST" "$CONFIG"; do
  [ -f "$REPO/$f" ] || { echo "MISSING: $f"; fail=1; }
done
[ -d "$REPO/$NPZ" ] || { echo "MISSING clips: $NPZ"; fail=1; }
"$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
  || { echo "CUDA not available to $PY"; fail=1; }
if [ "${ECHOVERSE_DISABLE_WANDB:-0}" != "1" ] && [ "${WANDB_MODE:-}" != "offline" ]; then
  "$PY" -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null || {
    echo "W&B is not logged in: run 'wandb login', or set WANDB_MODE=offline or ECHOVERSE_DISABLE_WANDB=1"
    fail=1; }
fi
free_gb=$(df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9')
need_gb=$(( ${#ALPHAS[@]} * ${#SEEDS[@]} + 5 ))
[ "$free_gb" -ge "$need_gb" ] || { echo "only ${free_gb} GB free, need ~${need_gb} GB"; fail=1; }
busy=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$busy" ] && [ "$busy" -gt 50 ] && echo "WARNING: GPU is ${busy}% busy; runtimes will be longer"
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== alpha training sweep =="
echo "repo    : $REPO"
echo "python  : $PY ($("$PY" -c 'import torch; print(torch.__version__)'))"
echo "outputs : $OUT"
echo "alphas  : ${ALPHAS[*]}"
echo "seeds   : ${SEEDS[*]}"
[ "$TRIAL" = "1" ] && echo "TRIAL   : wiring check only -- not a result"
echo "started : $(date -Is)"
echo

run_cmd() {  # label log cmd...
  local label="$1" log="$2"; shift 2
  echo "[$(date -Is)] START $label -> ${log#$REPO/}"
  if [ "$DRY" = "1" ]; then printf '        %q' "$@"; echo; return 0; fi
  local start rc
  start=$(date +%s)
  ( cd "$REPO" && "$@" ) >"$log" 2>&1
  rc=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $label  ${mins}m"
  else
    echo "[$(date -Is)] FAIL  $label  rc=$rc  ${mins}m -- last lines:"
    tail -n 20 "$log" | sed 's/^/        /'
  fi
  return $rc
}

train_arm() {
  local a="$1" s="$2" arm="a${1}_s${2}"
  local out="$OUT/$arm/phase1"
  if [ -n "$(find "$out/checkpoints" -name final_finetune.pt 2>/dev/null | head -n 1)" ]; then
    echo "[$(date -Is)] SKIP  $arm train -- finished"; return 0
  fi
  if [ -d "$out/checkpoints" ] && [ "$DRY" != "1" ]; then
    mv "$out" "$out.incomplete-$(date +%Y%m%d_%H%M%S)"
    echo "        moved an interrupted run aside"
  fi
  local -a cmd=(
    "$PY" scripts/train_finetune_curve_mil.py --config "$CONFIG"
    --set "run.out_dir=$out"
    --set "run.seed=$s"
    --set "run.pretrained_encoder_ckpt=$ENCODER"
    --set "mil.alpha.end=$a"
    --set "wandb.group=alpha-training-sweep"
    --set "wandb.name=uniform_90_phase1_alpha${a}_seed${s}"
    --wandb_tag alpha_training_sweep --wandb_tag "alpha${a}" --wandb_tag "seed${s}"
  )
  [ "${ECHOVERSE_DISABLE_WANDB:-0}" = "1" ] && cmd+=(--set "wandb.enable=false")
  [ "$TRIAL" = "1" ] && cmd+=(--set data.max_train_files=64 --set data.max_val_files=32 --set train.epochs=1)
  run_cmd "$arm train (~${EST_TRAIN_MIN}m)" "$LOGDIR/${arm}_train.log" "${cmd[@]}"
}

eval_arm() {
  local a="$1" s="$2" split="$3" arm="a${1}_s${2}"
  local lower; lower=$(echo "$split" | tr '[:upper:]' '[:lower:]')
  local out="$OUT/$arm/windows_$lower"
  if [ -f "$out/policy_summary.csv" ]; then
    echo "[$(date -Is)] SKIP  $arm eval $split -- finished"; return 0
  fi
  [ -d "$out" ] && [ "$DRY" != "1" ] && mv "$out" "$out.incomplete-$(date +%Y%m%d_%H%M%S)"
  local run; run=$(find "$OUT/$arm/phase1/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)
  if [ "$DRY" != "1" ] && [ ! -f "$run/best_finetune.pt" ]; then
    echo "[$(date -Is)] FAIL  $arm eval $split -- no trained checkpoint"; return 1
  fi
  local -a cmd=(
    "$PY" scripts/eval_window_policies.py --out_dir "$out"
    --ckpt "${run#$REPO/}/best_finetune.pt" --norms "${run#$REPO/}/norms.pt"
    --npz_dir "$NPZ" --manifest "$MANIFEST" --split "$split" --alpha "$a"
  )
  [ "$TRIAL" = "1" ] && cmd+=(--max_studies 4 --bootstrap 50)
  run_cmd "$arm eval $split (~5m)" "$LOGDIR/${arm}_eval_${lower}.log" "${cmd[@]}"
}

failed=()
for s in "${SEEDS[@]}"; do
  for a in "${ALPHAS[@]}"; do
    arm="a${a}_s${s}"
    echo "-- $arm"
    if train_arm "$a" "$s"; then
      eval_arm "$a" "$s" VAL || failed+=("$arm/VAL")
      eval_arm "$a" "$s" TEST || failed+=("$arm/TEST")
    else
      failed+=("$arm/train")
    fi
    echo
  done
done

echo "finished: $(date -Is)"
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed stages: ${failed[*]}  (re-run to retry; finished stages are skipped)"
fi
echo "analyse:  $PY scripts/analyse_alpha_training_sweep.py"
