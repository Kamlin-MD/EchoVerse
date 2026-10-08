#!/usr/bin/env bash
# Run the probe grid one stage at a time, then summarise each sweep by property.
#
# Ordered so that stopping part way still leaves a coherent result. The
# encoder profile comes first, then the ablations that attribute the signal,
# then the external fairness check, then the sensitivity replicate — which is
# the longest stage and the one whose absence costs least.
#
#   bash scripts/run_probe_grid.sh                       # the whole grid
#   bash scripts/run_probe_grid.sh sweep_a cascade_a     # named stages only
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
#   ECHOVERSE_PROBE_CARRY=...   encoder id for the follow-up sweeps to build on,
#                               instead of reading a winner out of the cascade
#   ECHOVERSE_PROBE_CARRY_WHY=  why that encoder, recorded in the generated configs
#
# Sweeps B and C probe variants of one base encoder. By default it is read from
# the cascade output; when no arm satisfies every criterion, set
# ECHOVERSE_PROBE_CARRY to name the base encoder explicitly. The criteria are
# still evaluated and reported either way.
#
#   ECHOVERSE_PROBE_CARRY=echoverse_uniform_90 \
#   ECHOVERSE_PROBE_CARRY_WHY="probe profile + attention inspection + P1/P2 CRPS" \
#     bash scripts/run_probe_grid.sh followups sweep_c cascade_c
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
CARRY="${ECHOVERSE_PROBE_CARRY:-}"
CARRY_WHY="${ECHOVERSE_PROBE_CARRY_WHY:-}"

# run_probes imports the probe package and, for tracking, the installed package
# from src/. Both have to be importable.
export PYTHONPATH="$REPO/probes:$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

PRIMARY_VAL="$DATA/probe_candidates_split_honest_val.csv"
RELAXED_VAL="$DATA/probe_candidates_relaxed_val.csv"

DEFAULT_ORDER=(
  sweep_a  cascade_a  followups
  sweep_c  cascade_c
  sweep_b  cascade_b
  sweep_a_relaxed  cascade_a_relaxed
)

# Wall-clock estimates on one RTX 5090, measured at 2.34 s/study for Suite A
# (8.2 min per pass over the 205-study scored partition) and 23 ms/study for
# encoding. Suite A dominates, and it is skipped after the first seed only when
# the whole encoder is loaded from a checkpoint and nothing is re-randomised.
# Blocks-only and random-CLS arms genuinely vary per seed, which is why Sweep B
# costs more than Sweep A despite having fewer arms, and why Sweep C's 15 arms
# cost 35 Suite-A passes rather than 15.
declare -A ESTIMATE=(
  [sweep_a]="~2.5 h   11 arms x 5 seeds; 15 Suite-A passes"
  [cascade_a]="~1 min  per-property summary of sweep A"
  [followups]="~1 s    writes the Sweep B and C configs from the carried-forward encoder"
  [sweep_c]="~5.5 h   15 arms: winner + matched control, 7 ablations each"
  [cascade_c]="~2 min  do the ablated encoders still hold each property?"
  [sweep_b]="~4.5 h   6 blocks-only arms, all seed-varying"
  [cascade_b]="~1 min  does the base encoder hold each property blocks-only?"
  [sweep_a_relaxed]="~8.5 h   6x the studies, at 3 seeds and 3 corruption draws"
  [cascade_a_relaxed]="~2 min  do the gate decisions survive the larger table?"
)

usage() {
  echo "== probe grid stages =="
  for s in "${DEFAULT_ORDER[@]}"; do printf '  %-18s %s\n' "$s" "${ESTIMATE[$s]}"; done
  echo
  echo "  whole grid: about 21 h sequential."
  echo "  Stages are skipped when their outputs already exist."
}

if [ "${1:-}" = "--list" ] || [ "${1:-}" = "-l" ]; then usage; exit 0; fi

mkdir -p "$LOGDIR" "$OUT"

JOBS=("${@:-}")
if [ -z "${1:-}" ]; then JOBS=("${DEFAULT_ORDER[@]}"); fi

# ── preflight ────────────────────────────────────────────────────────────
# Checked once, up front. A grid that dies eight hours in because a candidate
# table was never built is worse than one that refuses to start.
fail=0
require_file() {
  if [ ! -f "$1" ]; then echo "MISSING  $1"; echo "         $2"; fail=1; fi
}
echo "== preflight =="
require_file "$PRIMARY_VAL" \
  "build it: $PY scripts/build_probe_dataset.py --splits TRAIN VAL --prefix probe_candidates_split_honest ..."
require_file "$CONFIGS/registry.yaml" "the Sweep A registry is missing from the repo"
for arm in flow_50 flow_75 flow_90 uniform_50 uniform_75 uniform_90; do
  require_file "$REPO/outputs/pretrain/tmi/$arm/checkpoints/final_encoder_only.pt" \
    "pretraining arm $arm has not finished; see scripts/run_pretrain_grid.sh"
done
for ext in videomae_base_ssv2 videomae_base_k400 vivit_base_kinetics vit_base_imagenet; do
  require_file "$REPO/checkpoints/converted/${ext}_full.pt" \
    "build it: $PY scripts/fetch_external_encoders.py && $PY scripts/convert_external_encoders.py"
done
for job in "${JOBS[@]}"; do
  case "$job" in
    *relaxed) require_file "$RELAXED_VAL" \
      "build it: $PY scripts/build_probe_dataset.py --window_match nearest --prefix probe_candidates_relaxed ..." ;;
  esac
done
if [ "$fail" -ne 0 ]; then echo; echo "preflight failed; nothing was run."; exit 1; fi
echo "ok"
echo

echo "== probe grid =="
echo "repo    : $REPO"
echo "python  : $PY"
echo "outputs : $OUT"
echo "wandb   : $([ "${ECHOVERSE_DISABLE_WANDB:-0}" = "1" ] && echo 'disabled (local record only)' || echo 'project echoverse-probe-grid, group tmi-probe-cascade')"
echo "stages  : ${JOBS[*]}"
echo "carry   : $([ -n "$CARRY" ] && echo "$CARRY${CARRY_WHY:+ — $CARRY_WHY}" || echo 'from the cascade, if it names a winner')"
echo "started : $(date -Is)"
echo

# ── stage definitions ────────────────────────────────────────────────────
# Each stage names its own completion marker, so a re-run resumes rather than
# repeating hours of finished work.
sweep_config() {
  case "$1" in
    sweep_a)         echo "$CONFIGS/registry.yaml" ;;
    sweep_a_relaxed) echo "$CONFIGS/registry_sweep_a_relaxed.yaml" ;;
    sweep_b)         echo "$CONFIGS/registry_sweep_b_blocks_only.yaml" ;;
    sweep_c)         echo "$CONFIGS/registry_sweep_c_ablation.yaml" ;;
  esac
}
sweep_outdir() {
  case "$1" in
    sweep_a)         echo "$OUT/sweep_a_selection" ;;
    sweep_a_relaxed) echo "$OUT/sweep_a_relaxed" ;;
    sweep_b)         echo "$OUT/sweep_b_blocks_only" ;;
    sweep_c)         echo "$OUT/sweep_c_ablation" ;;
  esac
}
cascade_target() {  # -> "<sweep outdir> <val csv>"
  case "$1" in
    cascade_a)         echo "$OUT/sweep_a_selection $PRIMARY_VAL" ;;
    cascade_a_relaxed) echo "$OUT/sweep_a_relaxed $RELAXED_VAL" ;;
    cascade_b)         echo "$OUT/sweep_b_blocks_only $PRIMARY_VAL" ;;
    cascade_c)         echo "$OUT/sweep_c_ablation $PRIMARY_VAL" ;;
  esac
}

run_stage() {
  local job="$1" log="$LOGDIR/${job}.log"
  local marker="" ; local -a cmd=()

  case "$job" in
    sweep_*)
      local cfg outdir
      cfg="$(sweep_config "$job")"; outdir="$(sweep_outdir "$job")"
      if [ ! -f "$cfg" ]; then
        echo "[$(date -Is)] SKIP  $job — no config at $cfg"
        echo "                     (Sweep B and C configs are written by the 'followups' stage)"
        return 0
      fi
      marker="$outdir/per_sample.csv.gz"
      cmd=("$PY" -m echoverse_probe_suite.run_probes --config "$cfg" --outdir "$outdir")
      ;;
    cascade_*)
      local target sweepdir valcsv
      target="$(cascade_target "$job")"; sweepdir="${target%% *}"; valcsv="${target##* }"
      if [ ! -f "$sweepdir/per_sample.csv.gz" ]; then
        echo "[$(date -Is)] SKIP  $job — its sweep has not produced $sweepdir/per_sample.csv.gz"
        return 0
      fi
      marker="$sweepdir/cascade/cascade_selection.json"
      cmd=("$PY" "$REPO/scripts/evaluate_probe_cascade.py"
           --sweep "$sweepdir" --val_csv "$valcsv")
      # Sweeps B and C probe variants of one encoder, not candidates to carry
      # forward, so the gates are the whole point there: report whether each
      # variant still holds each property, and name no winner.
      case "$job" in
        cascade_b|cascade_c) cmd+=(--no_selection) ;;
      esac
      ;;
    followups)
      marker="$CONFIGS/registry_sweep_b_blocks_only.yaml"
      cmd=("$PY" "$REPO/scripts/make_probe_followup_configs.py"
           --cascade "$OUT/sweep_a_selection/cascade/cascade_selection.json"
           --out_dir "$CONFIGS")
      # An explicit carry-forward overrides the cascade, so the follow-up sweeps
      # run whether or not the gates selected anything. See the header.
      if [ -n "$CARRY" ]; then
        cmd+=(--carry_forward "$CARRY")
        [ -n "$CARRY_WHY" ] && cmd+=(--rationale "$CARRY_WHY")
      fi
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

# A failed sweep_a leaves nothing for the cascade or the follow-up configs to
# read, so the queue stops rather than emitting a cascade of empty skips.
for job in "${JOBS[@]}"; do
  if ! run_stage "$job"; then
    case "$job" in
      sweep_a|cascade_a|followups)
        echo
        echo "[$(date -Is)] ABORT — '$job' is a prerequisite for the stages after it."
        echo "Fix it and re-run; finished stages will be skipped."
        if [ "$job" = "followups" ] && [ -z "$CARRY" ]; then
          echo
          echo "If the cascade named no winner, that null is a result, not a"
          echo "blocker for Sweeps B and C. Name the base encoder instead:"
          echo "  ECHOVERSE_PROBE_CARRY=echoverse_uniform_90 \\"
          echo "  ECHOVERSE_PROBE_CARRY_WHY='...' \\"
          echo "    bash scripts/run_probe_grid.sh followups sweep_c cascade_c"
        fi
        exit 1 ;;
      *)
        echo "[$(date -Is)] continuing past the failure of '$job'" ;;
    esac
  fi
done

echo
echo "finished: $(date -Is)"
echo
echo "Selection decision:"
for c in sweep_a_selection sweep_a_relaxed sweep_b_blocks_only sweep_c_ablation; do
  f="$OUT/$c/cascade/cascade.md"
  [ -f "$f" ] && echo "  $f"
done
