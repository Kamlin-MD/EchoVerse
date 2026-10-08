#!/usr/bin/env bash
# What did echo-specific pretraining buy? — the two controls, end to end.
#
# The manuscript reports `uniform_90`: an EchoVerse MAE pretrained on EchoNet
# TRAIN, then fine-tuned through Phase 1 and Phase 2. Nothing in the project so
# far separates the contribution of *that* pretraining from two cheaper
# alternatives, so the reported numbers currently have no denominator. This
# script supplies it by running the same two phases, on the same data, with the
# same hyperparameters, over encoders that differ only in where their weights
# came from:
#
#   random_init               no pretraining at all — the floor
#   videomae_base_k400_full   VideoMAE-Base / Kinetics-400 — general video
#   videomae_base_ssv2_full   VideoMAE-Base / Something-Something V2 — general
#                             video, temporal-reasoning domain
#
# Two contrasts come out of it:
#
#   pretraining vs none         uniform_90  -  random_init
#   echo-specific vs general    uniform_90  -  videomae_*
#
# `uniform_90` IS re-run here, as a fourth arm. Its published runs were trained
# under a torch nightly that no longer exists (REPRODUCIBILITY.md), so
# the arms cannot be trained on the reference's build; re-training the reference
# alongside them is what keeps the table on one stack. The published output is
# read but never written to, and is reported as a separate labelled row.
#
#   bash scripts/run_pretraining_ablation.sh                       # everything
#   bash scripts/run_pretraining_ablation.sh random_init           # one arm
#   bash scripts/run_pretraining_ablation.sh --list                # stages, estimates
#   bash scripts/run_pretraining_ablation.sh --stages export,phase1,phase2
#
# Finished stages are skipped on a re-run, so an interrupted queue resumes where
# it stopped. Delete the stage's output directory to force a redo.
#
# What is held fixed, and the one place that is arguable
# ------------------------------------------------------
# Every arm uses configs/finetune_curve_mil_phase{1,2}.yaml unmodified: the same
# schedule, the same learning rates, the same seed, the same manifest. Those
# hyperparameters were swept on a *pretrained* encoder (see
# docs/checkpoint_lineage.md), which arguably handicaps random_init — five
# LLRD epochs tuned for a converged encoder are not what you would choose for
# one starting from noise.
#
# Re-sweeping per arm was considered and rejected: it would confound the
# representation with the tuning budget spent on it, and the resulting number
# would answer "how good can each encoder be made" rather than "what does this
# pipeline get from its pretraining". The fixed-hyperparameter reading is the
# one the manuscript needs; the caveat belongs in the text, not in the protocol.
# See docs/ablations.md.
#
# Environment
#   ECHOVERSE_PYTHON=...        interpreter (default: python3 on PATH)
#   ECHOVERSE_ABL_FT=...        fine-tuning root (default: outputs/finetune_pretraining_ablation)
#   ECHOVERSE_ABL_EVAL=...      evaluation root (default: outputs/eval_pretraining_ablation)
#   ECHOVERSE_ABL_ENC=...       baseline encoder root (default: outputs/baseline_encoders)
#   ECHOVERSE_WANDB_GROUP=...   W&B group (default: tmi-pretraining-ablation)
#   ECHOVERSE_DISABLE_WANDB=1   run without W&B
#   ECHOVERSE_DRY_RUN=1         print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
FT="${ECHOVERSE_ABL_FT:-$REPO/outputs/finetune_pretraining_ablation}"
EVAL_OUT="${ECHOVERSE_ABL_EVAL:-$REPO/outputs/eval_pretraining_ablation}"
ENC="${ECHOVERSE_ABL_ENC:-$REPO/outputs/baseline_encoders}"
LOGDIR="$REPO/logs/pretraining_ablation"
GROUP="${ECHOVERSE_WANDB_GROUP:-tmi-pretraining-ablation}"
DRY="${ECHOVERSE_DRY_RUN:-0}"
NO_WANDB="${ECHOVERSE_DISABLE_WANDB:-0}"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
EVAL_PY="$REPO/scripts/eval_curve_mil.py"

# Cohorts and window policies, shared with scripts/run_eval_pair.sh so the new
# arms meet exactly the protocol uniform_90 met.
# shellcheck source=lib/eval_cohorts.sh
source "$REPO/scripts/lib/eval_cohorts.sh"

# Reference first. Every difference in the table is measured against uniform_90,
# so an interrupted queue that has it plus one other arm yields a complete
# contrast, where one that has two baselines and no reference yields none.
ARMS_DEFAULT=(uniform_90 random_init videomae_base_k400_full videomae_base_ssv2_full)

declare -A NOTE=(
  [uniform_90]="the reported encoder, re-run in this environment as the reference"
  [random_init]="no pretraining; the floor both other contrasts are measured against"
  [videomae_base_k400_full]="VideoMAE-Base, Kinetics-400 — general video (action recognition)"
  [videomae_base_ssv2_full]="VideoMAE-Base, SSv2 — general video (temporal reasoning)"
)

REFERENCE_ARM="uniform_90"

# uniform_90 is re-run here rather than read from its published output.
#
# The published runs were trained under torch 2.10.0.dev20251208+cu128, a
# nightly that has since been purged from the index and cannot be reinstalled
# (see REPRODUCIBILITY.md). The arms in this queue therefore cannot
# run on the build the reference ran on. Comparing across two torch builds would
# put a version difference inside a comparison whose entire premise is that the
# arms differ only in encoder weights — and at the resolution this project works
# at (uniform_90 vs uniform_95 is 0.0004 nCRPS, session-to-session noise is
# 0.0002) that is not a difference to wave through.
#
# So the reference is re-trained alongside the arms, on one stack. The published
# numbers are untouched: this writes to the ablation roots, and
# scripts/summarise_pretraining_ablation.py reports the published run as a
# separate labelled row so the environment drift is visible rather than absorbed.
PUBLISHED_FT="$REPO/outputs/finetune_prediction_test/$REFERENCE_ARM"
PUBLISHED_EVAL="$REPO/outputs/eval_prediction_test/$REFERENCE_ARM"

# Per-arm encoder. The baselines are materialised by the export stage; the
# reference already has a native encoder-only checkpoint from pretraining and so
# skips that stage.
declare -A ENCODER_SRC=(
  [uniform_90]="$REPO/outputs/pretrain/tmi/uniform_90/checkpoints/final_encoder_only.pt"
)
encoder_for() {
  echo "${ENCODER_SRC[$1]:-$ENC/$1/final_encoder_only.pt}"
}

STAGES_ALL=(export phase1 phase2 eval)

# Wall-clock on one RTX 5090, measured on the uniform_90 / flow_75 pair
# (logs/finetune_pair.out, logs/eval_pair.out) rather than estimated.
declare -A ESTIMATE=(
  [export]="~1 min   per arm, CPU only — materialise the encoder checkpoint"
  [phase1]="~38 min  per arm, frozen encoder, 20 epochs, heads only"
  [phase2]="~17 min  per arm, full fine-tune with LLRD, 5 epochs"
  [eval]="~13 min  per arm, 3 cohorts x 2 window policies"
)

usage() {
  cat <<EOF
usage: bash scripts/run_pretraining_ablation.sh [--list] [--stages S,S,...] [arm ...]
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
    --stages)
      IFS=',' read -r -a STAGES <<< "${2:-}"; shift 2 ;;
    --stages=*)
      IFS=',' read -r -a STAGES <<< "${1#*=}"; shift ;;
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

if [ "${LIST:-0}" = "1" ]; then
  echo "arms:"
  for a in "${ARMS_DEFAULT[@]}"; do printf '  %-26s %s\n' "$a" "${NOTE[$a]}"; done
  echo
  echo "published run (read for comparison, never overwritten):"
  printf '  %-26s %s\n' "${PUBLISHED_FT#$REPO/}" "torch 2.10.0.dev20251208+cu128"
  echo
  echo "stages:"
  for s in "${STAGES_ALL[@]}"; do printf '  %-8s %s\n' "$s" "${ESTIMATE[$s]}"; done
  echo
  echo "cohorts (eval):"
  for c in "${COHORT_ORDER[@]}"; do
    IFS='|' read -r _ _ _ desc <<< "${COHORT[$c]}"
    printf '  %-14s %s\n' "$c" "$desc"
  done
  echo "windows: ${WINDOW_ORDER[*]}  (entropy = reported protocol, middle = matched baseline)"
  echo
  echo "total for ${#ARMS_DEFAULT[@]} arms, all stages: roughly 4 h 40 m"
  exit 0
fi

mkdir -p "$LOGDIR"

# ── preflight ────────────────────────────────────────────────────────────────
# Everything that could stop the queue hours in is checked here instead.
echo "== preflight =="
fail=0

for c in configs/finetune_curve_mil_phase1.yaml configs/finetune_curve_mil_phase2.yaml; do
  [ -f "$REPO/$c" ] || { echo "MISSING config: $c"; fail=1; }
done
[ -f "$REPO/manifests/echonet_labelled.csv" ] || {
  echo "MISSING manifest: manifests/echonet_labelled.csv"; fail=1; }
[ -d "$REPO/data/echonet_dynamic_npz" ] || {
  echo "MISSING clips: data/echonet_dynamic_npz"; fail=1; }

# The external arms cannot be exported without their converted source.
for arm in "${ARMS[@]}"; do
  if [ -n "${ENCODER_SRC[$arm]:-}" ]; then
    # Pretrained arms need their encoder to exist now; there is no stage that
    # would produce it.
    [ -f "${ENCODER_SRC[$arm]}" ] || {
      echo "MISSING pretrained encoder for $arm: ${ENCODER_SRC[$arm]#$REPO/}"; fail=1; }
  elif has_stage export; then
    src="$REPO/checkpoints/converted/${arm}.pt"
    case "$arm" in
      videomae_base_*)
        [ -f "$src" ] || {
          echo "MISSING converted checkpoint: checkpoints/converted/${arm}.pt"
          echo "  produce it with scripts/fetch_external_encoders.py then"
          echo "  scripts/convert_external_encoders.py"; fail=1; }
        ;;
    esac
  else
    [ -f "$ENC/$arm/final_encoder_only.pt" ] || {
      echo "MISSING baseline encoder: $ENC/$arm/final_encoder_only.pt"
      echo "  run the export stage first"; fail=1; }
  fi
done

# The environment this runs in is now part of what the ablation reports, so a
# broken or unexpected torch is a setup error rather than something to find in
# the results. See REPRODUCIBILITY.md.
TORCH_EXPECTED="${ECHOVERSE_EXPECT_TORCH:-2.10.0+cu128}"
torch_actual="$("$PY" -c "import torch; print(torch.__version__)" 2>/dev/null)"
if [ -z "$torch_actual" ]; then
  echo "MISSING working torch for $PY"; fail=1
elif ! "$PY" -c "import torchvision.transforms.functional" 2>/dev/null; then
  echo "BROKEN torchvision for $PY — it cannot bind against torch $torch_actual."
  echo "  Reinstall torch and torchvision together with pip from the CUDA 12.8"
  echo "  index; see REPRODUCIBILITY.md."; fail=1
elif [ "$torch_actual" != "$TORCH_EXPECTED" ]; then
  echo "TORCH MISMATCH: found $torch_actual, expected $TORCH_EXPECTED."
  echo "  Every arm must run on one build or the comparison is confounded."
  echo "  Override with ECHOVERSE_EXPECT_TORCH=$torch_actual if that is intended."; fail=1
else
  echo "  torch $torch_actual — matches the expected build"
fi

if has_stage eval; then
  for c in "${COHORT_ORDER[@]}"; do
    IFS='|' read -r npz man _ _ <<< "${COHORT[$c]}"
    [ -d "$REPO/$npz" ] || { echo "MISSING clips for $c: $npz"; fail=1; }
    [ -f "$REPO/$man" ] || { echo "MISSING manifest for $c: $man"; fail=1; }
  done
fi

if [ "$NO_WANDB" = "1" ]; then
  export WANDB_MODE=offline
  echo "  W&B disabled (ECHOVERSE_DISABLE_WANDB=1) — recording offline"
elif ! "$PY" -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null; then
  echo "W&B is not logged in. Run 'wandb login', set WANDB_MODE=offline, or set"
  echo "ECHOVERSE_DISABLE_WANDB=1."
  fail=1
fi

# Not fatal. The published run is only needed for the drift row; its absence
# costs that row, not the ablation.
if [ ! -d "$PUBLISHED_FT/phase2/checkpoints" ]; then
  echo "  NOTE: no published $REFERENCE_ARM run under ${PUBLISHED_FT#$REPO/};"
  echo "        the summary will have no environment-drift comparison."
fi

[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== pretraining ablation =="
echo "repo      : $REPO"
echo "python    : $PY"
echo "finetune  : $FT"
echo "eval      : $EVAL_OUT"
echo "encoders  : $ENC"
echo "wandb     : project echoverse-finetuning, group $GROUP"
echo "arms      : ${ARMS[*]}"
echo "stages    : ${STAGES[*]}"
echo "started   : $(date -Is)"
echo

run_cmd() {
  # run_cmd <label> <logfile> <cmd...>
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

# The Phase-1 and Phase-2 checkpoint directories are named after the W&B run id,
# which is not known until the run starts. Each arm has its own output root, so
# there is exactly one directory to resolve.
resolve_run_dir() {
  find "$1/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1
}

stage_export() {
  local arm="$1"
  if [ -n "${ENCODER_SRC[$arm]:-}" ]; then
    echo "[$(date -Is)] SKIP  $arm/export — pretrained encoder, nothing to materialise"
    return 0
  fi
  local out="$ENC/$arm/final_encoder_only.pt"
  if [ -f "$out" ]; then
    echo "[$(date -Is)] SKIP  $arm/export — already materialised"
    return 0
  fi
  run_cmd "$arm/export" "$LOGDIR/${arm}_export.log" \
    "$PY" "$REPO/scripts/export_baseline_encoders.py" \
    --arm "$arm" --out_root "$ENC"
}

stage_phase1() {
  local arm="$1"
  local out="$FT/$arm/phase1"
  if [ -n "$(find "$out/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -n 1)" ]; then
    echo "[$(date -Is)] SKIP  $arm/phase1 — already finished"
    return 0
  fi
  local ckpt
  ckpt="$(encoder_for "$arm")"
  if [ ! -f "$ckpt" ]; then
    echo "[$(date -Is)] FAIL  $arm/phase1 — no encoder at ${ckpt#$REPO/}"
    return 1
  fi
  # The published reference must never be overwritten by its own re-run.
  case "$out" in
    "$PUBLISHED_FT"*)
      echo "[$(date -Is)] FAIL  $arm/phase1 — refusing to write into the published"
      echo "        run at ${PUBLISHED_FT#$REPO/}. Point ECHOVERSE_ABL_FT elsewhere."
      return 1 ;;
  esac
  run_cmd "$arm/phase1" "$LOGDIR/${arm}_phase1.log" \
    "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
    --config configs/finetune_curve_mil_phase1.yaml \
    --set "run.out_dir=$out" \
    --set "run.pretrained_encoder_ckpt=${ckpt#$REPO/}" \
    --set "wandb.group=$GROUP" \
    --set "wandb.name=${arm}_phase1" \
    --wandb_tag "$arm" \
    --wandb_tag "pretraining_ablation"
}

stage_phase2() {
  local arm="$1"
  local out="$FT/$arm/phase2"
  if [ -n "$(find "$out/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -n 1)" ]; then
    echo "[$(date -Is)] SKIP  $arm/phase2 — already finished"
    return 0
  fi
  local p1 p1_ckpt
  p1="$(resolve_run_dir "$FT/$arm/phase1")"
  p1_ckpt="$p1/best_finetune.pt"
  if [ -z "$p1" ] || [ ! -f "$p1_ckpt" ]; then
    # Under a dry run, Phase 1 has not actually written anything, so the
    # absence of its checkpoint is expected rather than a fault. Show the rest
    # of the queue instead of stopping at the first unmet dependency.
    if [ "$DRY" = "1" ]; then
      p1_ckpt="$FT/$arm/phase1/checkpoints/<run-id>/best_finetune.pt"
    else
      echo "[$(date -Is)] FAIL  $arm/phase2 — no Phase-1 checkpoint under" \
           "${FT#$REPO/}/$arm/phase1/checkpoints. Run phase1 for this arm first."
      return 1
    fi
  fi
  echo "        phase 1 checkpoint: ${p1_ckpt#$REPO/}"
  run_cmd "$arm/phase2" "$LOGDIR/${arm}_phase2.log" \
    "$PY" "$REPO/scripts/train_finetune_curve_mil.py" \
    --config configs/finetune_curve_mil_phase2.yaml \
    --set "run.out_dir=$out" \
    --set "run.pretrained_encoder_ckpt=${p1_ckpt#$REPO/}" \
    --set "wandb.group=$GROUP" \
    --set "wandb.name=${arm}_phase2" \
    --wandb_tag "$arm" \
    --wandb_tag "pretraining_ablation"
}

stage_eval() {
  local arm="$1"
  local p2 ckpt norms
  p2="$(resolve_run_dir "$FT/$arm/phase2")"
  ckpt="$p2/best_finetune.pt"
  norms="$p2/norms.pt"
  if [ -z "$p2" ] || [ ! -f "$ckpt" ] || [ ! -f "$norms" ]; then
    if [ "$DRY" = "1" ]; then
      ckpt="$FT/$arm/phase2/checkpoints/<run-id>/best_finetune.pt"
      norms="$FT/$arm/phase2/checkpoints/<run-id>/norms.pt"
    else
      echo "[$(date -Is)] FAIL  $arm/eval — no Phase-2 checkpoint and norms under" \
           "${FT#$REPO/}/$arm/phase2/checkpoints"
      return 1
    fi
  fi

  local rc_all=0
  for cohort in "${COHORT_ORDER[@]}"; do
    IFS='|' read -r npz man bs _ <<< "${COHORT[$cohort]}"
    for win in "${WINDOW_ORDER[@]}"; do
      local out="$EVAL_OUT/$arm/${cohort}_${win}"
      if [ -f "$out/metrics.json" ]; then
        echo "[$(date -Is)] SKIP  $arm/eval/$cohort/$win — already evaluated"
        continue
      fi
      # shellcheck disable=SC2206
      local win_args=(${WINDOW[$win]})
      run_cmd "$arm/eval/$cohort/$win" "$LOGDIR/${arm}_${cohort}_${win}.log" \
        "$PY" "$EVAL_PY" \
        --ckpt "$ckpt" --norms "$norms" \
        --npz_dir "$REPO/$npz" --manifest "$REPO/$man" \
        --split TEST --out_dir "$out" \
        --batch_size "$bs" --num_workers 6 \
        "${win_args[@]}" || rc_all=1
    done
  done
  return $rc_all
}

# ── queue ────────────────────────────────────────────────────────────────────
# Arm-major: each arm runs to completion before the next starts, so an
# interrupted queue leaves whole arms rather than a phase-1-only fragment of
# every arm. random_init is first because it is the contrast the other two are
# read against.
failed=()
for arm in "${ARMS[@]}"; do
  echo "── $arm — ${NOTE[$arm]}"
  for stage in "${STAGES_ALL[@]}"; do
    has_stage "$stage" || continue
    if ! "stage_$stage" "$arm"; then
      # Later stages of this arm consume the output of this one. The other arms
      # are independent and still worth having.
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
echo "Collect the comparison — all four arms on one stack, plus the published"
echo "$REFERENCE_ARM run shown separately so the environment drift is visible:"
echo
echo "  python scripts/summarise_pretraining_ablation.py \\"
echo "      --finetune_root $FT --eval_root $EVAL_OUT \\"
echo "      --out outputs/paper/pretraining_ablation"
echo
[ ${#failed[@]} -gt 0 ] && exit 1
exit 0
