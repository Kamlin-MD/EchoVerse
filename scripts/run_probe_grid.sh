#!/usr/bin/env bash
# Run the probe sweep (Sweep A) over every encoder, then summarise it by property.
#
#   bash scripts/run_probe_grid.sh                       # both stages
#   bash scripts/run_probe_grid.sh sweep_a               # named stages only
#   bash scripts/run_probe_grid.sh --list                # stages and estimates
#
# Finished stages are skipped on a re-run, so an interrupted queue resumes
# where it stopped. Delete the stage's output directory to force a redo.
#
# Environment
#   ECHOVERSE_PYTHON=...        interpreter (default: python3 on PATH)
#   ECHOVERSE_DISABLE_WANDB=1   local record only, whatever the configs say
#   ECHOVERSE_PROBE_OUT=...     output root (default: outputs/probe_results)
#   ECHOVERSE_DRY_RUN=1         print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Defaults to whatever python3 is on PATH, so the script is portable. Point
# ECHOVERSE_PYTHON at a specific interpreter when the environment is not active.
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
OUT="${ECHOVERSE_PROBE_OUT:-$REPO/outputs/probe_results}"
LOGDIR="$REPO/logs/probes"
CONFIGS="$REPO/probes/configs"
DATA="$REPO/data/echonet_dynamic"
DRY="${ECHOVERSE_DRY_RUN:-0}"

# run_probes imports the probe package and, for tracking, the installed package
# from src/. Both have to be importable.
export PYTHONPATH="$REPO/probes:$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

PRIMARY_VAL="$DATA/probe_candidates_split_honest_val.csv"
SWEEP_DIR="$OUT/sweep_a_selection"

DEFAULT_ORDER=(sweep_a cascade_a)

# Wall-clock estimates on one RTX 5090, measured at 2.34 s/study for Suite A
# (8.2 min per pass over the 205-study scored partition) and 23 ms/study for
# encoding. Suite A dominates, and it is skipped after the first seed when the
# whole encoder is loaded from a checkpoint and nothing is re-randomised.
declare -A ESTIMATE=(
  [sweep_a]="~2.5 h   11 arms x 5 seeds; 15 Suite-A passes"
  [cascade_a]="~1 min  per-property summary of sweep A"
)

usage() {
  echo "== probe grid stages =="
  for s in "${DEFAULT_ORDER[@]}"; do printf '  %-12s %s\n' "$s" "${ESTIMATE[$s]}"; done
  echo
  echo "  Stages are skipped when their outputs already exist."
}

if [ "${1:-}" = "--list" ] || [ "${1:-}" = "-l" ]; then usage; exit 0; fi

mkdir -p "$LOGDIR" "$OUT"

JOBS=("${@:-}")
if [ -z "${1:-}" ]; then JOBS=("${DEFAULT_ORDER[@]}"); fi

# ── preflight ────────────────────────────────────────────────────────────
# Inputs are checked once before any stage runs, so that a missing candidate
# table stops the grid at launch rather than hours into the run.
fail=0
require_file() {
  if [ ! -f "$1" ]; then echo "MISSING  $1"; echo "         $2"; fail=1; fi
}
echo "== preflight =="
require_file "$PRIMARY_VAL" \
  "build it: $PY scripts/build_probe_dataset.py --splits TRAIN VAL --prefix probe_candidates_split_honest ..."
require_file "$CONFIGS/registry.yaml" "the Sweep A registry is missing from the repo"
for arm in flow_50 flow_75 flow_90 uniform_50 uniform_75 uniform_90; do
  require_file "$REPO/outputs/pretrain/$arm/checkpoints/final_encoder_only.pt" \
    "pretraining arm $arm has not finished; see scripts/run_pretrain_grid.sh"
done
for ext in videomae_base_ssv2 videomae_base_k400 vivit_base_kinetics vit_base_imagenet; do
  require_file "$REPO/checkpoints/converted/${ext}_full.pt" \
    "build it: $PY scripts/fetch_external_encoders.py && $PY scripts/convert_external_encoders.py"
done
if [ "$fail" -ne 0 ]; then echo; echo "preflight failed; nothing was run."; exit 1; fi
echo "ok"
echo

echo "== probe grid =="
echo "repo    : $REPO"
echo "python  : $PY"
echo "outputs : $OUT"
echo "wandb   : $([ "${ECHOVERSE_DISABLE_WANDB:-0}" = "1" ] && echo 'disabled (local record only)' || echo 'project echoverse-probe-grid, group probe-cascade')"
echo "stages  : ${JOBS[*]}"
echo "started : $(date -Is)"
echo

# ── stage definitions ────────────────────────────────────────────────────
# Each stage names its own completion marker, so a re-run resumes rather than
# repeating finished work.
run_stage() {
  local job="$1" log="$LOGDIR/${job}.log"
  local marker="" ; local -a cmd=()

  case "$job" in
    sweep_a)
      marker="$SWEEP_DIR/per_sample.csv.gz"
      cmd=("$PY" -m echoverse_probe_suite.run_probes
           --config "$CONFIGS/registry.yaml" --outdir "$SWEEP_DIR")
      ;;
    cascade_a)
      if [ ! -f "$SWEEP_DIR/per_sample.csv.gz" ]; then
        echo "[$(date -Is)] SKIP  $job — the sweep has not produced $SWEEP_DIR/per_sample.csv.gz"
        return 0
      fi
      marker="$SWEEP_DIR/cascade/cascade_selection.json"
      cmd=("$PY" "$REPO/scripts/evaluate_probe_cascade.py"
           --sweep "$SWEEP_DIR" --val_csv "$PRIMARY_VAL")
      ;;
    *)
      echo "[$(date -Is)] SKIP  $job — unknown stage (see --list)"; return 0 ;;
  esac

  if [ -n "$marker" ] && [ -e "$marker" ]; then
    echo "[$(date -Is)] SKIP  $job — already finished ($marker)"
    return 0
  fi

  if [ "$DRY" = "1" ]; then
    echo "[$(date -Is)] DRY   $job: ${cmd[*]}"
    return 0
  fi

  echo "[$(date -Is)] START $job  (${ESTIMATE[$job]:-})  -> $log"
  local start=$SECONDS
  "${cmd[@]}" >"$log" 2>&1
  local rc=$?
  local dur=$(( SECONDS - start ))
  local hm="$((dur/3600))h$(( (dur%3600)/60 ))m"
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $job  rc=0  $hm"
  else
    echo "[$(date -Is)] FAIL  $job  rc=$rc  $hm  — see $log"
    tail -n 20 "$log"
  fi
  return $rc
}

for job in "${JOBS[@]}"; do
  if ! run_stage "$job"; then
    echo
    echo "[$(date -Is)] ABORT — '$job' failed. Fix it and re-run; finished stages will be skipped."
    exit 1
  fi
done

echo
echo "finished: $(date -Is)"
f="$SWEEP_DIR/cascade/cascade.md"
[ -f "$f" ] && echo "summary : $f"
