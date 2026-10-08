#!/usr/bin/env bash
# Does the shared-volume quantile MIL read-out earn its place? — the queue.
#
# The project's encoder experiments vary the encoder and hold the read-out
# fixed. Nothing so far varies the read-out, so the manuscript's central
# methodological claim rests on argument rather than measurement, and it says so
# itself. This runs the missing comparison: one encoder (uniform_90), one
# dataset, one split, one window policy, six read-outs.
#
#   ef_cls              EF only, from the CLS token. No component volumes exist.
#   ef_attn             EF only, with temporal attention pooling.
#   independent_cls     EDV and ESV from separate heads on the CLS token,
#                       separately normalised, with no ordering constraint.
#   independent_attn    EDV and ESV from separate attention-MIL heads over the
#                       same chunk sequence the proposed model reads.
#   decoupled_selector  one shared value sequence, selectors from their own head.
#   shared_mil          the proposed model.
#
# Each step of that ladder adds exactly one structural commitment, so a
# difference between neighbours attributes to that commitment and not to a pile
# of them at once.
#
# Every arm is given its own Bayesian search
# ------------------------------------------
# A comparison in which the baselines run on hyperparameters swept for the
# proposed head answers a question nobody asked. Each arm therefore gets its own
# W&B Bayesian sweep at both phases, over the same space, with the same trial
# budget, including the reference arm — whose published hyperparameters are *not*
# reused here for exactly that reason. scripts/make_readout_sweep_configs.py
# builds the spaces; scripts/select_best_trial.py picks each winner from the
# runs' own provenance rather than from a dashboard.
#
# The reference arm is re-trained inside this queue
# -------------------------------------------------
# It has to be. The published runs are on torch 2.10.0.dev20251208+cu128 and the
# pretraining ablation on 2.10.0+cu128; this machine now has something else
# again (REPRODUCIBILITY.md). Reading the reference off one build while
# training the arms on another puts a torch version inside a comparison whose
# premise is that the arms differ only in read-out. The published numbers are
# never written to and are reported alongside, labelled, by the summariser.
#
#   bash scripts/run_readout_ablation.sh                 # everything
#   bash scripts/run_readout_ablation.sh --list          # arms, stages, projected hours
#   bash scripts/run_readout_ablation.sh shared_mil      # one arm
#   bash scripts/run_readout_ablation.sh --stages sweep1,select1 independent_attn
#   ECHOVERSE_DRY_RUN=1 bash scripts/run_readout_ablation.sh --list
#
# Finished stages are skipped on a re-run, so an interrupted queue resumes. Delete
# a stage's output directory to force a redo.
#
# Environment
#   ECHOVERSE_PYTHON=...          interpreter (default: python3 on PATH)
#   ECHOVERSE_RA_FT=...           fine-tuning root
#   ECHOVERSE_RA_EVAL=...         evaluation root
#   ECHOVERSE_RA_SWEEPS=...       where generated sweep configs go
#   ECHOVERSE_RA_ENCODER=...      the encoder every arm starts from
#   ECHOVERSE_RA_P1_TRIALS=8      Phase-1 sweep trials per arm
#   ECHOVERSE_RA_P1_EPOCHS=12     epochs per Phase-1 trial
#   ECHOVERSE_RA_P2_TRIALS=4      Phase-2 sweep trials per arm
#   ECHOVERSE_RA_P2_EPOCHS=5      epochs per Phase-2 trial
#   ECHOVERSE_RA_SWEEP=bayes|off  'off' trains one run per arm on the base config,
#                                 for a smoke test or a W&B-free checkout
#   ECHOVERSE_RA_WINDOW=middle    the single window policy every arm is scored on
#   ECHOVERSE_WANDB_GROUP=...     W&B group
#   ECHOVERSE_WANDB_PROJECT=...   W&B project
#   ECHOVERSE_EXPECT_TORCH=...    required torch build; defaults to whatever is
#                                 installed, recorded either way
#   ECHOVERSE_DRY_RUN=1           print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
FT="${ECHOVERSE_RA_FT:-$REPO/outputs/finetune_readout_ablation}"
EVAL_OUT="${ECHOVERSE_RA_EVAL:-$REPO/outputs/eval_readout_ablation}"
EVAL_ENTROPY="${ECHOVERSE_RA_EVAL_ENTROPY:-$REPO/outputs/eval_readout_ablation_entropy}"
SWEEPDIR="${ECHOVERSE_RA_SWEEPS:-$REPO/outputs/readout_ablation/sweeps}"
ENCODER="${ECHOVERSE_RA_ENCODER:-$REPO/outputs/pretrain/tmi/uniform_90/checkpoints/final_encoder_only.pt}"
LOGDIR="$REPO/logs/readout_ablation"
GROUP="${ECHOVERSE_WANDB_GROUP:-tmi-readout-ablation}"
PROJECT="${ECHOVERSE_WANDB_PROJECT:-echoverse-finetuning}"
P1_TRIALS="${ECHOVERSE_RA_P1_TRIALS:-8}"
P1_EPOCHS="${ECHOVERSE_RA_P1_EPOCHS:-12}"
P2_TRIALS="${ECHOVERSE_RA_P2_TRIALS:-4}"
P2_EPOCHS="${ECHOVERSE_RA_P2_EPOCHS:-5}"
SWEEP_MODE="${ECHOVERSE_RA_SWEEP:-bayes}"
EVAL_WINDOW="${ECHOVERSE_RA_WINDOW:-middle}"   # not WINDOW: eval_cohorts.sh owns that name as an array
DRY="${ECHOVERSE_DRY_RUN:-0}"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# Cohort definitions are shared with every other runner so that two arms
# evaluated weeks apart are evaluated on the same studies.
# shellcheck source=lib/eval_cohorts.sh
source "$REPO/scripts/lib/eval_cohorts.sh"

# Reference last, so an interrupted queue that reaches it has every arm it is
# measured against. Opposite of the pretraining ablation's ordering, and for the
# opposite reason: there, the reference was the scarce half of every contrast;
# here the ladder reads from the weakest structural commitment upward, and a
# partial queue is still a readable prefix of it.
ARMS_DEFAULT=(ef_cls ef_attn independent_cls independent_attn decoupled_selector shared_mil)
REFERENCE_ARM="shared_mil"

declare -A NOTE=(
  [ef_cls]="direct EF regression on the CLS token; no component volumes"
  [ef_attn]="direct EF regression with temporal attention pooling"
  [independent_cls]="independent EDV/ESV heads on CLS, separately normalised"
  [independent_attn]="independent EDV/ESV attention-MIL heads, separately normalised"
  [decoupled_selector]="shared value sequence, selectors from their own head"
  [shared_mil]="proposed: opposing soft extrema of one shared value sequence"
)

STAGES_ALL=(sweep1 select1 sweep2 select2 eval eval_entropy)

declare -A ESTIMATE=(
  [sweep1]="Phase-1 Bayesian sweep, frozen encoder"
  [select1]="pick the Phase-1 winner from the trials' provenance (seconds, CPU)"
  [sweep2]="Phase-2 Bayesian sweep, full fine-tune under layer-wise LR decay"
  [select2]="pick the Phase-2 winner (seconds, CPU)"
  [eval]="4 cohorts x 1 window through scripts/eval_readout_arms.py"
  [eval_entropy]="selector arms only: the same cohorts under the deployed entropy protocol"
)

usage() {
  cat <<EOF
usage: bash scripts/run_readout_ablation.sh [--list] [--stages S,S,...] [arm ...]
  arms  : ${ARMS_DEFAULT[*]}
  stages: ${STAGES_ALL[*]}
EOF
}

STAGES=("${STAGES_ALL[@]}")
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --list) LIST=1; shift ;;
    --stages) IFS=',' read -r -a STAGES <<< "${2:-}"; shift 2 ;;
    --stages=*) IFS=',' read -r -a STAGES <<< "${1#*=}"; shift ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

for s in "${STAGES[@]}"; do
  case " ${STAGES_ALL[*]} " in
    *" $s "*) ;;
    *) echo "unknown stage '$s'. Known: ${STAGES_ALL[*]}" >&2; exit 2 ;;
  esac
done

ARMS=("${ARGS[@]+"${ARGS[@]}"}")
if [ ${#ARMS[@]} -eq 0 ]; then ARMS=("${ARMS_DEFAULT[@]}"); fi
for a in "${ARMS[@]}"; do
  if [ -z "${NOTE[$a]:-}" ]; then
    echo "unknown arm '$a'. Known: ${ARMS_DEFAULT[*]}" >&2; exit 2
  fi
done

has_stage() {
  case " ${STAGES[*]} " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

# Measured on this project's own runs, not estimated: Phase 1 is 38 min for 20
# frozen-encoder epochs and Phase 2 is 17 min for 5 LLRD epochs
# (logs/finetune_pair.out). Everything below scales from those two numbers.
P1_MIN_PER_EPOCH=190     # hundredths of a minute, to stay in integer arithmetic
P2_MIN_PER_EPOCH=340
EVAL_MIN_PER_ARM=8

projected_hours() {
  local per_arm_cs=$(( P1_TRIALS * P1_EPOCHS * P1_MIN_PER_EPOCH
                     + P2_TRIALS * P2_EPOCHS * P2_MIN_PER_EPOCH
                     + EVAL_MIN_PER_ARM * 100 ))
  local total_cs=$(( per_arm_cs * ${#ARMS[@]} ))
  printf '%d.%02d h per arm, %d.%02d h for %d arms\n' \
    $(( per_arm_cs / 6000 )) $(( (per_arm_cs % 6000) * 100 / 6000 )) \
    $(( total_cs / 6000 )) $(( (total_cs % 6000) * 100 / 6000 )) "${#ARMS[@]}"
}

if [ "${LIST:-0}" = "1" ]; then
  echo "arms (the ladder, weakest structural commitment first):"
  for a in "${ARMS_DEFAULT[@]}"; do printf '  %-20s %s\n' "$a" "${NOTE[$a]}"; done
  echo
  echo "stages:"
  for s in "${STAGES_ALL[@]}"; do printf '  %-8s %s\n' "$s" "${ESTIMATE[$s]}"; done
  echo
  echo "budget   : sweep=$SWEEP_MODE  phase1 ${P1_TRIALS} trials x ${P1_EPOCHS} epochs"
  echo "           phase2 ${P2_TRIALS} trials x ${P2_EPOCHS} epochs"
  echo "projected: $(projected_hours)"
  echo
  echo "cohorts (all at the '$EVAL_WINDOW' window, the one policy every arm can use):"
  for c in "${COHORT_ORDER_WITH_VAL[@]}"; do
    IFS='|' read -r _ _ _ desc <<< "${COHORT[$c]}"
    printf '  %-14s %s\n' "$c" "$desc"
  done
  echo
  echo "encoder  : ${ENCODER#$REPO/}"
  exit 0
fi

mkdir -p "$LOGDIR" "$SWEEPDIR"

# ── preflight ────────────────────────────────────────────────────────────────
echo "== preflight =="
fail=0

for c in configs/finetune_curve_mil_phase1.yaml configs/finetune_curve_mil_phase2.yaml; do
  [ -f "$REPO/$c" ] || { echo "MISSING config: $c"; fail=1; }
done
[ -f "$ENCODER" ] || {
  echo "MISSING encoder: ${ENCODER#$REPO/}"
  echo "  every arm starts from the same pretrained encoder; set ECHOVERSE_RA_ENCODER"
  fail=1; }

for c in "${COHORT_ORDER_WITH_VAL[@]}"; do
  IFS='|' read -r npz man _ _ <<< "${COHORT[$c]}"
  [ -d "$REPO/$npz" ] || { echo "MISSING clips for $c: $npz"; fail=1; }
  [ -f "$REPO/$man" ] || { echo "MISSING manifest for $c: $man"; fail=1; }
done

# The build is part of what this reports, so it is pinned at launch and recorded
# rather than discovered in the results. With no expectation given, whatever is
# installed becomes the expectation for the whole queue — the requirement is
# that one build serves every arm, not that it is any particular build.
torch_actual="$("$PY" -c "import torch; print(torch.__version__)" 2>/dev/null)"
TORCH_EXPECTED="${ECHOVERSE_EXPECT_TORCH:-$torch_actual}"
if [ -z "$torch_actual" ]; then
  echo "MISSING working torch for $PY"; fail=1
elif ! "$PY" -c "import torchvision.transforms.functional" 2>/dev/null; then
  echo "BROKEN torchvision for $PY — it cannot bind against torch $torch_actual."
  echo "  See REPRODUCIBILITY.md."; fail=1
elif [ "$torch_actual" != "$TORCH_EXPECTED" ]; then
  echo "TORCH MISMATCH: found $torch_actual, expected $TORCH_EXPECTED."
  echo "  Every arm must run on one build or the comparison is confounded."; fail=1
else
  echo "  torch $torch_actual"
fi

case "$SWEEP_MODE" in
  bayes)
    command -v wandb >/dev/null 2>&1 || { echo "MISSING wandb CLI (pip install wandb)"; fail=1; }
    "$PY" -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null || {
      echo "W&B is not logged in, and the Bayesian sweep needs its controller."
      echo "  Run 'wandb login', or set ECHOVERSE_RA_SWEEP=off to train one run per"
      echo "  arm on the base config instead (not the reported protocol)."
      fail=1; }
    ;;
  off)
    echo "  sweeps disabled: one run per arm on the base config. Not the reported"
    echo "  protocol — every arm would inherit hyperparameters swept for shared_mil."
    ;;
  *) echo "unknown ECHOVERSE_RA_SWEEP='$SWEEP_MODE' (expected bayes or off)"; fail=1 ;;
esac

[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== read-out ablation =="
echo "repo      : $REPO"
echo "python    : $PY  (torch $torch_actual)"
echo "encoder   : ${ENCODER#$REPO/}"
echo "finetune  : ${FT#$REPO/}"
echo "eval      : ${EVAL_OUT#$REPO/}"
echo "sweep     : $SWEEP_MODE  p1 ${P1_TRIALS}x${P1_EPOCHS}ep  p2 ${P2_TRIALS}x${P2_EPOCHS}ep"
echo "window    : $EVAL_WINDOW"
echo "arms      : ${ARMS[*]}"
echo "stages    : ${STAGES[*]}"
echo "projected : $(projected_hours)"
echo "started   : $(date -Is)"
echo

run_cmd() {
  local label="$1" log="$2"; shift 2
  echo "[$(date -Is)] START $label  -> ${log#$REPO/}"
  if [ "$DRY" = "1" ]; then printf '        %q' "$@"; echo; return 0; fi
  local start rc mins
  start=$(date +%s)
  ( cd "$REPO" && "$@" ) >"$log" 2>&1
  rc=$?
  mins=$(( ($(date +%s) - start) / 60 ))
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $label  rc=0  ${mins}m"
  else
    echo "[$(date -Is)] FAIL  $label  rc=$rc  ${mins}m — last lines:"
    tail -n 20 "$log" | sed 's/^/        /'
  fi
  return $rc
}

selected_field() {
  # selected_field <phase_dir> <key>
  "$PY" -c "
import json,sys
print(json.load(open(sys.argv[1]))[sys.argv[2]])
" "$1/selected_trial.json" "$2" 2>/dev/null
}

# ── stages ───────────────────────────────────────────────────────────────────

sweep_stage() {
  # sweep_stage <arm> <phase> <trials> <epochs> [extra --set args...]
  local arm="$1" phase="$2" trials="$3" epochs="$4"; shift 4
  local out="$FT/$arm/phase$phase"
  local marker="$out/sweep_complete.json"
  if [ -f "$marker" ]; then
    echo "[$(date -Is)] SKIP  $arm/sweep$phase — already complete"
    return 0
  fi
  mkdir -p "$out"

  local cfg_args=()
  for s in "$@"; do cfg_args+=(--set "$s"); done

  if [ "$SWEEP_MODE" = "off" ]; then
    # One run on the base config. Same code path as a trial, no controller.
    local base="configs/finetune_curve_mil_phase${phase}.yaml"
    local sel; sel="$("$PY" -c "
import sys; sys.path.insert(0,'$REPO/src')
from echoverse_mae.models.readout_ablation import head_spec
print('val/crps_ef' if head_spec('$arm').is_ef_only else 'val/crps_vol_ml')")"
    run_cmd "$arm/phase$phase/single" "$LOGDIR/${arm}_phase${phase}.log" \
      "$PY" "$REPO/scripts/train_finetune_curve_mil.py" --config "$base" \
      --set "model.head=$arm" \
      --set "train.selection_metric=$sel" \
      --set "run.out_dir=$out" \
      --set "train.epochs=$epochs" \
      --set "labels.noise.enable=false" \
      --set "wandb.group=$GROUP" \
      --set "wandb.name=${arm}_phase${phase}" \
      "${cfg_args[@]}" \
      --wandb_tag readout_ablation --wandb_tag "$arm" || return 1
    [ "$DRY" = "1" ] || echo "{\"mode\":\"off\",\"trials\":1}" > "$marker"
    return 0
  fi

  # Generate the arm's sweep configuration, create the sweep, spend the budget.
  local sweep_cfg
  local gen_args=(--arm "$arm" --phase "$phase" --out_dir "$SWEEPDIR"
                  --run_out_dir "${out#$REPO/}" --wandb_group "$GROUP"
                  --project "$PROJECT" --epochs "$epochs")
  for s in "$@"; do gen_args+=(--set "$s"); done
  if [ "$DRY" = "1" ]; then
    echo "[$(date -Is)] START $arm/sweep$phase (dry run)"
    printf '        %q' "$PY" "$REPO/scripts/make_readout_sweep_configs.py" "${gen_args[@]}"; echo
    printf '        %q' wandb agent --count "$trials" "<sweep-id>"; echo
    return 0
  fi
  sweep_cfg="$("$PY" "$REPO/scripts/make_readout_sweep_configs.py" "${gen_args[@]}")" || return 1
  echo "        sweep config: ${sweep_cfg#$REPO/}"

  local create_log="$LOGDIR/${arm}_phase${phase}_sweep_create.log"
  ( cd "$REPO" && wandb sweep --project "$PROJECT" "$sweep_cfg" ) >"$create_log" 2>&1
  local sweep_id
  sweep_id="$(grep -oE 'wandb agent [^ ]+' "$create_log" | tail -n 1 | awk '{print $3}')"
  if [ -z "$sweep_id" ]; then
    echo "[$(date -Is)] FAIL  $arm/sweep$phase — could not read a sweep id from"
    echo "        ${create_log#$REPO/}"; tail -n 10 "$create_log" | sed 's/^/        /'
    return 1
  fi
  echo "        sweep: $sweep_id  ($trials trials)"

  run_cmd "$arm/sweep$phase" "$LOGDIR/${arm}_phase${phase}_agent.log" \
    wandb agent --count "$trials" "$sweep_id" || return 1

  "$PY" -c "
import json,sys
json.dump({'mode':'bayes','sweep_id':sys.argv[1],'trials':int(sys.argv[2]),
           'epochs':int(sys.argv[3]),'config':sys.argv[4]},
          open(sys.argv[5],'w'), indent=2)
" "$sweep_id" "$trials" "$epochs" "${sweep_cfg#$REPO/}" "$marker"
}

select_stage() {
  # select_stage <arm> <phase>
  local arm="$1" phase="$2"
  local out="$FT/$arm/phase$phase"
  if [ "$DRY" = "1" ]; then
    echo "[$(date -Is)] START $arm/select$phase (dry run)"
    printf '        %q' "$PY" "$REPO/scripts/select_best_trial.py" --phase_dir "$out"; echo
    return 0
  fi
  run_cmd "$arm/select$phase" "$LOGDIR/${arm}_phase${phase}_select.log" \
    "$PY" "$REPO/scripts/select_best_trial.py" --phase_dir "$out" || return 1
  local value; value="$(selected_field "$out" selected_value)"
  local run_id; run_id="$(selected_field "$out" selected_run_id)"
  local metric; metric="$(selected_field "$out" selection_metric)"
  echo "        winner: $run_id  $metric=$value"
}

stage_sweep1() {
  sweep_stage "$1" 1 "$P1_TRIALS" "$P1_EPOCHS" \
    "run.pretrained_encoder_ckpt=${ENCODER#$REPO/}"
}

stage_select1() { select_stage "$1" 1; }

stage_sweep2() {
  local arm="$1"
  local p1="$FT/$arm/phase1"
  local ckpt inherit
  if [ "$DRY" = "1" ]; then
    ckpt="$p1/checkpoints/<winner>/best_finetune.pt"; inherit=""
  else
    ckpt="$(selected_field "$p1" checkpoint)"
    if [ -z "$ckpt" ] || [ ! -f "$ckpt" ]; then
      echo "[$(date -Is)] FAIL  $arm/sweep2 — no selected Phase-1 trial under" \
           "${p1#$REPO/}. Run sweep1 and select1 first."
      return 1
    fi
    # The head's shape and selector sharpness are not free at Phase 2: the
    # checkpoint is loaded whole. They come from the winning Phase-1 trial.
    inherit="$("$PY" "$REPO/scripts/select_best_trial.py" --phase_dir "$p1" \
                --print inherit --quiet | tail -n 1)"
    echo "        inherited from Phase 1: $inherit"
  fi
  # shellcheck disable=SC2206
  local inherit_pairs=()
  for frag in $inherit; do
    [ "$frag" = "--set" ] && continue
    inherit_pairs+=("$frag")
  done
  sweep_stage "$arm" 2 "$P2_TRIALS" "$P2_EPOCHS" \
    "run.pretrained_encoder_ckpt=${ckpt#$REPO/}" "${inherit_pairs[@]+"${inherit_pairs[@]}"}"
}

stage_select2() { select_stage "$1" 2; }

# The deployed inference protocol, for the arms that can use it.
#
# Reported apart from everything else and never merged into the matched table.
# Entropy windowing scores candidate windows by selector concentration, so only
# shared_mil and decoupled_selector can run it at all; a table mixing it with
# the single-window arms would be comparing read-outs and inference rules at
# once. What it isolates is the other half of that question — how much of an
# arm's EF error is the read-out and how much is the single centred window the
# matched protocol imposes on it.
#
# alpha comes from the checkpoint rather than the evaluator's default, which
# would otherwise silently re-temper a model swept to a different sharpness.
stage_eval_entropy() {
  local arm="$1"
  local has_selector
  has_selector="$("$PY" -c "
import sys; sys.path.insert(0,'$REPO/src')
from echoverse_mae.models.readout_ablation import head_spec
print('yes' if head_spec('$arm').has_selectors else 'no')")"
  if [ "$has_selector" != "yes" ]; then
    echo "[$(date -Is)] SKIP  $arm/eval_entropy — no selector; the protocol is undefined for it"
    return 0
  fi

  local p2="$FT/$arm/phase2" ckpt norms alpha
  if [ "$DRY" = "1" ]; then
    ckpt="$p2/checkpoints/<winner>/best_finetune.pt"; norms="$p2/checkpoints/<winner>/norms.pt"; alpha="<ckpt>"
  else
    ckpt="$(selected_field "$p2" checkpoint)"
    norms="$(selected_field "$p2" norms)"
    if [ -z "$ckpt" ] || [ ! -f "$ckpt" ]; then
      echo "[$(date -Is)] FAIL  $arm/eval_entropy — no selected Phase-2 trial under ${p2#$REPO/}"
      return 1
    fi
    alpha="$("$PY" -c "
import torch,sys
print(float(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['model']['alpha']))
" "$ckpt")"
    echo "        alpha from checkpoint: $alpha"
  fi

  local rc_all=0
  for cohort in "${COHORT_ORDER_WITH_VAL[@]}"; do
    IFS='|' read -r npz man bs _ <<< "${COHORT[$cohort]}"
    local split="TEST"
    [ "$cohort" = "echonet_val" ] && split="VAL"
    local out="$EVAL_ENTROPY/$arm/${cohort}_entropy"
    if [ -f "$out/metrics.json" ]; then
      echo "[$(date -Is)] SKIP  $arm/eval_entropy/$cohort — already evaluated"
      continue
    fi
    run_cmd "$arm/eval_entropy/$cohort" "$LOGDIR/${arm}_${cohort}_entropy.log" \
      "$PY" "$REPO/scripts/eval_curve_mil.py" \
      --ckpt "$ckpt" --norms "$norms" \
      --npz_dir "$REPO/$npz" --manifest "$REPO/$man" \
      --split "$split" --out_dir "$out" \
      --window entropy --entropy_position_stride 16 --entropy_top_k 3 \
      --alpha "$alpha" --batch_size "$bs" --num_workers 6 || rc_all=1
  done
  return $rc_all
}

stage_eval() {
  local arm="$1"
  local p2="$FT/$arm/phase2"
  local ckpt norms
  if [ "$DRY" = "1" ]; then
    ckpt="$p2/checkpoints/<winner>/best_finetune.pt"
    norms="$p2/checkpoints/<winner>/norms.pt"
  else
    ckpt="$(selected_field "$p2" checkpoint)"
    norms="$(selected_field "$p2" norms)"
    if [ -z "$ckpt" ] || [ ! -f "$ckpt" ] || [ ! -f "$norms" ]; then
      echo "[$(date -Is)] FAIL  $arm/eval — no selected Phase-2 trial under ${p2#$REPO/}"
      return 1
    fi
  fi

  local rc_all=0
  for cohort in "${COHORT_ORDER_WITH_VAL[@]}"; do
    IFS='|' read -r npz man bs _ <<< "${COHORT[$cohort]}"
    local split="TEST"
    [ "$cohort" = "echonet_val" ] && split="VAL"
    local out="$EVAL_OUT/$arm/${cohort}_${EVAL_WINDOW}"
    if [ -f "$out/metrics.json" ]; then
      echo "[$(date -Is)] SKIP  $arm/eval/$cohort — already evaluated"
      continue
    fi
    run_cmd "$arm/eval/$cohort" "$LOGDIR/${arm}_${cohort}.log" \
      "$PY" "$REPO/scripts/eval_readout_arms.py" \
      --ckpt "$ckpt" --norms "$norms" \
      --npz_dir "$REPO/$npz" --manifest "$REPO/$man" \
      --split "$split" --out_dir "$out" \
      --window "$EVAL_WINDOW" --batch_size "$bs" --num_workers 6 || rc_all=1
  done
  return $rc_all
}

# ── queue ────────────────────────────────────────────────────────────────────
# Arm-major: an interrupted queue leaves whole arms rather than a Phase-1
# fragment of every arm.
failed=()
for arm in "${ARMS[@]}"; do
  echo "── $arm — ${NOTE[$arm]}"
  for stage in "${STAGES_ALL[@]}"; do
    has_stage "$stage" || continue
    if ! "stage_$stage" "$arm"; then
      echo "[$(date -Is)] skipping the rest of $arm"
      failed+=("$arm/$stage")
      break
    fi
  done
  echo
done

echo "finished: $(date -Is)"
if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED stages: ${failed[*]}"
  echo "Logs are under ${LOGDIR#$REPO/}. Re-running the script resumes from here."
fi
echo
echo "Collect the comparison:"
echo
echo "  python scripts/summarise_readout_ablation.py \\"
echo "      --finetune_root ${FT#$REPO/} --eval_root ${EVAL_OUT#$REPO/} \\"
echo "      --out outputs/paper/readout_ablation \\"
echo "      --paper_table outputs/paper/tab_readout_ablation.md"
echo
[ ${#failed[@]} -gt 0 ] && exit 1
exit 0
