#!/usr/bin/env bash
# Pretrain a 95%-masked uniform encoder, probe it, then fine-tune it — with a
# gate in the middle that refuses to fine-tune until a prediction is registered.
#
# Why the check. A probe-to-downstream relationship estimated on the arms it
# then ranks is in-sample; a further arm predicted before it is fine-tuned is an
# out-of-sample check, provided the prediction demonstrably comes first. The
# check makes that ordering a property of the pipeline
# (scripts/register_prediction.py).
#
#   bash scripts/run_uniform95_chain.sh              # run to the next stage that is due
#   bash scripts/run_uniform95_chain.sh --list       # stages and estimates
#   bash scripts/run_uniform95_chain.sh probe        # a named stage only
#
# Stages are skipped when their outputs exist, so this resumes. Expect to invoke
# it more than once: it stops at the gate by design.
#
# Environment
#   ECHOVERSE_PYTHON=...    interpreter (default: python3 on PATH)
#   ECHOVERSE_DRY_RUN=1     print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
LOGDIR="$REPO/logs/uniform95"
DRY="${ECHOVERSE_DRY_RUN:-0}"
export PYTHONPATH="$REPO/probes:$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

ARM=echoverse_uniform_95
ENC="outputs/pretrain/tmi/uniform_95/checkpoints/final_encoder_only.pt"
PROBE_OUT="$REPO/outputs/probe_results/uniform95_probe"
CACHE="$REPO/outputs/probe_results/embedding_cache"
PREDICTION="$REPO/docs/predictions/uniform_95.json"
FT_OUT="$REPO/outputs/finetune_uniform95"

ORDER=(pretrain probe gate finetune)
declare -A ESTIMATE=(
  [pretrain]="~11 h   800 epochs, 157 visible tokens per clip (~10 per chunk)"
  [probe]="~35 min  suites B1 and C; the reference arms are already cached"
  [gate]="you      register the prediction, then run this script again"
  [finetune]="~1 h    Phase 1 then Phase 2, identical settings to the pair run"
  # run() is called with these, not with "finetune", so they need their own
  # entries. The lookup below is guarded anyway: a missing label must never be
  # what kills an hour of GPU time.
  [finetune_phase1]="~40 min  frozen encoder, 20 epochs, heads only"
  [finetune_phase2]="~17 min  full fine-tune with LLRD, 5 epochs"
)

if [ "${1:-}" = "--list" ]; then
  for s in "${ORDER[@]}"; do printf '  %-9s %s\n' "$s" "${ESTIMATE[$s]}"; done
  echo
  echo "The gate is not a formality: the script exits there and will not"
  echo "fine-tune until $PREDICTION exists."
  exit 0
fi
[ "${1:-}" = "--help" ] && { echo "usage: bash scripts/run_uniform95_chain.sh [--list] [stage]"; exit 0; }

STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=("${ORDER[@]}")
mkdir -p "$LOGDIR"

run() {
  local name="$1"; shift
  local log="$LOGDIR/$name.log"
  echo "[$(date -Is)] START $name  (${ESTIMATE[$name]:-})  -> $log"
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

for stage in "${STAGES[@]}"; do
case "$stage" in

pretrain)
  if [ -f "$REPO/$ENC" ]; then
    echo "[$(date -Is)] SKIP  pretrain — $ENC exists"
  else
    run pretrain "$PY" "$REPO/scripts/train_pretrain.py" \
        --config configs/pretrain/uniform_95.yaml || exit 1
  fi
  ;;

probe)
  if [ -f "$PROBE_OUT/per_sample.csv.gz" ]; then
    echo "[$(date -Is)] SKIP  probe — $PROBE_OUT/per_sample.csv.gz exists"
  else
    [ -f "$REPO/$ENC" ] || { echo "cannot probe: $ENC is missing"; exit 1; }
    run probe "$PY" -m echoverse_probe_suite.run_probes \
        --config probes/configs/registry_uniform95_probe.yaml \
        --outdir "$PROBE_OUT" --embedding_cache "$CACHE" || exit 1
  fi
  ;;

gate)
  if [ -f "$PREDICTION" ]; then
    echo "[$(date -Is)] gate open — prediction registered $(
      "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['registered_at'])" "$PREDICTION")"
    "$PY" -c "
import json,sys
r=json.load(open(sys.argv[1]))
p=r['prediction']
print('  predicted order:', ' > '.join(p['predicted_order_by_phase1_crps_best_first']))
print('  cycle_return   :', round(r['measured']['cycle_return'],4))
" "$PREDICTION"
  else
    cat <<EOF

[$(date -Is)] STOP at the gate — no prediction registered.

  Register it, from the probe data alone, before the arm is fine-tuned:

    python scripts/register_prediction.py \\
        --arm $ARM \\
        --embedding_cache outputs/probe_results/embedding_cache \\
        --period_reference outputs/probe_results/ssim_reference/period_reference.csv \\
        --out docs/predictions/uniform_95.json

  Read what it writes and keep it whether or not it turns out right — a
  prediction that is revised after the result is not one. Then run this
  script again and it will continue to the fine-tune.

EOF
    exit 0
  fi
  ;;

finetune)
  [ -f "$PREDICTION" ] || { echo "refusing to fine-tune: no $PREDICTION"; exit 1; }
  p1="$FT_OUT/phase1"
  if [ -z "$(find "$p1/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -1)" ]; then
    run finetune_phase1 "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
        --config configs/finetune_curve_mil_phase1.yaml \
        --set "run.out_dir=$p1" \
        --set "run.pretrained_encoder_ckpt=$ENC" \
        --set "wandb.group=tmi-prediction-test" \
        --set "wandb.name=uniform_95_phase1" \
        --wandb_tag uniform_95 --wandb_tag prediction_test || exit 1
  else
    echo "[$(date -Is)] SKIP  finetune_phase1 — already finished"
  fi
  # Named after the W&B run id, so it cannot be known in advance. If Phase 1
  # finished without leaving one, stop here rather than handing Phase 2 a path
  # that is just "/best_finetune.pt".
  ck="$(find "$p1/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)"
  if [ "$DRY" != "1" ] && [ ! -f "$ck/best_finetune.pt" ]; then
    echo "[$(date -Is)] FAIL  finetune_phase2 — no Phase-1 checkpoint under" \
         "$p1/checkpoints"
    exit 1
  fi
  p2="$FT_OUT/phase2"
  if [ -z "$(find "$p2/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -1)" ]; then
    run finetune_phase2 "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
        --config configs/finetune_curve_mil_phase2.yaml \
        --set "run.out_dir=$p2" \
        --set "run.pretrained_encoder_ckpt=${ck#$REPO/}/best_finetune.pt" \
        --set "wandb.group=tmi-prediction-test" \
        --set "wandb.name=uniform_95_phase2" \
        --wandb_tag uniform_95 --wandb_tag prediction_test || exit 1
  else
    echo "[$(date -Is)] SKIP  finetune_phase2 — already finished"
  fi
  echo
  echo "Compare against the registered prediction:"
  echo "  grep -E '^Epoch' logs/uniform95/finetune_phase1.log | tail -1"
  echo "  cat docs/predictions/uniform_95.json"
  echo
  echo "Record the outcome in docs/probe_suite_design.md whichever way it goes."
  ;;

*) echo "unknown stage '$stage'. Known: ${ORDER[*]}" >&2; exit 2 ;;
esac
done
