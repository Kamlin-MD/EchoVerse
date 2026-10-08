#!/usr/bin/env bash
# Run the 3x2 pretraining grid (mask ratio x masking strategy) one job at a time.
#
# Order interleaves the two strategies so that each mask ratio yields a complete
# flow/uniform pair as early as possible: if the queue is stopped part way, what
# has finished is still a comparison rather than half a grid.
#
#   bash scripts/run_pretrain_grid.sh                  # whole grid
#   bash scripts/run_pretrain_grid.sh flow_75 uniform_75
#
# Set ECHOVERSE_DISABLE_WANDB=1 to keep the local record only.
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Defaults to whatever python3 is on PATH, so the script is portable. Point
# ECHOVERSE_PYTHON at a specific interpreter when the environment is not active.
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
LOGDIR="$REPO/logs/pretrain"
mkdir -p "$LOGDIR"

DEFAULT_ORDER=(flow_75 uniform_75 flow_50 uniform_50 flow_90 uniform_90)
JOBS=("${@:-}")
if [ -z "${1:-}" ]; then JOBS=("${DEFAULT_ORDER[@]}"); fi

echo "== pretraining grid =="
echo "repo   : $REPO"
echo "python : $PY"
echo "jobs   : ${JOBS[*]}"
echo "started: $(date -Is)"
echo

for job in "${JOBS[@]}"; do
  cfg="$REPO/configs/pretrain/${job}.yaml"
  log="$LOGDIR/${job}.log"
  if [ ! -f "$cfg" ]; then
    echo "[$(date -Is)] SKIP $job — no config at $cfg"; continue
  fi
  done_marker="$REPO/outputs/pretrain/tmi/${job}/checkpoints/final_encoder_only.pt"
  if [ -f "$done_marker" ]; then
    echo "[$(date -Is)] SKIP $job — already finished ($done_marker)"; continue
  fi

  echo "[$(date -Is)] START $job  -> $log"
  start=$SECONDS
  "$PY" "$REPO/scripts/train_pretrain.py" --config "$cfg" >"$log" 2>&1
  rc=$?
  dur=$(( SECONDS - start ))
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $job  rc=0  $((dur/3600))h$(( (dur%3600)/60 ))m"
  else
    echo "[$(date -Is)] FAIL  $job  rc=$rc  $((dur/3600))h$(( (dur%3600)/60 ))m  — see $log"
    tail -n 20 "$log"
  fi
done

echo
echo "finished: $(date -Is)"
