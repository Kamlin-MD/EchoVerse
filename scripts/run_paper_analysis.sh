#!/usr/bin/env bash
# Inference-time and interpretability analyses for the reported model.
#
# Every stage reads either the reported uniform-90 Phase-2 checkpoint, applied
# unchanged (zero-shot), or the pretrained encoders. No stage trains a model or
# changes a reported prediction: the principal metrics come
# from scripts/run_eval_pair.sh, and the external adaptation from
# scripts/run_mimic_adapt_nested.sh. This script adds the per-study latent
# volume-time curves, the temporal analyses and the encoder attention read-out.
#
#   bash scripts/run_paper_analysis.sh --list        # stages and estimates
#   bash scripts/run_paper_analysis.sh               # everything, in order
#   bash scripts/run_paper_analysis.sh cycles gsa_pretrain
#
# Completed stages are skipped on a re-run, so an interrupted queue resumes.
# Run times are measured on one RTX 5090.
#
# Adapted (Phase-3) models are not included. The reported adaptation is
# nested and patient-disjoint, so there is no single adapted model; its
# held-out predictions are produced fold by fold by run_mimic_adapt_nested.sh.
#
# Inputs (see REPRODUCIBILITY.md for how each is produced)
#   outputs/finetune/uniform_90/phase2/checkpoints/<run>/
#                                         reported Phase-2 checkpoint + norms.pt
#   outputs/pretrain/<arm>/checkpoints/final_encoder_only.pt
#   outputs/baseline_encoders/<arm>/final_encoder_only.pt
#   data/echonet_dynamic/{FileList.csv,VolumeTracings.csv,echonet_ed_es_with_filelist.csv}
#   data/echonet_dynamic_npz
#   data/echonet_dynamic_probe_masks_npz      (scripts/build_tracing_masks.py)
#   data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz, manifests/*.csv
#
# Environment
#   ECHOVERSE_PYTHON=...      interpreter (default: python3 on PATH)
#   ECHOVERSE_PAPER_OUT=...   output root (default: outputs/paper)
#   ECHOVERSE_ZS_DIR=...      Phase-2 checkpoint directory (default: the latest run
#                             under outputs/finetune/uniform_90/phase2/checkpoints)
#   ECHOVERSE_DRY_RUN=1       print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
OUT="${ECHOVERSE_PAPER_OUT:-$REPO/outputs/paper}"
LOGDIR="$REPO/logs/paper"
DRY="${ECHOVERSE_DRY_RUN:-0}"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# ---- the reported model ---------------------------------------------------
ZS_DIR="${ECHOVERSE_ZS_DIR:-$(find "$REPO/outputs/finetune/uniform_90/phase2/checkpoints" \
  -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)}"

# ---- data -----------------------------------------------------------------
ECHONET_NPZ="$REPO/data/echonet_dynamic_npz"
MIMIC_NPZ="$REPO/data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz"
ECHONET_MANIFEST="$REPO/manifests/echonet_labelled.csv"
A4C_MANIFEST="$REPO/manifests/mimic_a4c_zeroshot.csv"
BP_MANIFEST="$REPO/manifests/mimic_bp_zeroshot.csv"
ED_ES_CSV="$REPO/data/echonet_dynamic/echonet_ed_es_with_filelist.csv"
MASK_DIR="$REPO/data/echonet_dynamic_probe_masks_npz"
# Simpson's-discs coordinates. Without this the cavity falls back to the
# rasterised chord fan and the ring absorbs the inter-chord gaps.
TRACINGS="$REPO/data/echonet_dynamic/VolumeTracings.csv"
FILELIST="$REPO/data/echonet_dynamic/FileList.csv"
# Built by the cycles stage over TEST only. The probe candidate tables hold
# TRAIN and VAL, which took part in encoder selection.
CYCLE_TABLE="$REPO/data/echonet_dynamic/cycle_candidates_test.csv"

STAGES=(curves temporal cycles equivariance gsa_pretrain)
declare -A ESTIMATE=(
  [curves]="12 min  — latent volume-time curves, EchoNet TEST and MIMIC (A4C, biplane), zero-shot"
  [temporal]="6 min   — ED/ES localisation on EchoNet TEST"
  [cycles]="6 min   — candidate ED/ES cycle pairs vs traced pairs on EchoNet TEST, with nulls"
  [equivariance]="11 min  — stability of ED/ES candidates under whole-chunk window shifts"
  [gsa_pretrain]="80 min  — encoder-only attention vs LV tracings, ten encoders on EchoNet VAL"
)

usage() { echo "usage: bash scripts/run_paper_analysis.sh [--list] [stage ...]"; }
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then usage; exit 0; fi

if [ "${1:-}" = "--list" ]; then
  echo "output root: $OUT"
  echo
  total=0
  for s in "${STAGES[@]}"; do
    printf '  %-13s %s\n' "$s" "${ESTIMATE[$s]}"
    total=$(( total + ${ESTIMATE[$s]%% *} ))
  done
  echo
  echo "total: about $total minutes on one RTX 5090, in stage order."
  echo "model: ${ZS_DIR#$REPO/}"
  exit 0
fi

REQUESTED=("$@"); [ ${#REQUESTED[@]} -eq 0 ] && REQUESTED=("${STAGES[@]}")
for s in "${REQUESTED[@]}"; do
  found=0
  for known in "${STAGES[@]}"; do [ "$s" = "$known" ] && found=1; done
  [ "$found" -eq 1 ] || { echo "unknown stage: $s"; echo "known: ${STAGES[*]}"; exit 2; }
done

mkdir -p "$LOGDIR" "$OUT"

# ---- preflight: stop if a required input is missing ----------------------
echo "== preflight =="
fail=0
for f in "$ZS_DIR/best_finetune.pt" "$ZS_DIR/norms.pt" \
         "$ECHONET_MANIFEST" "$A4C_MANIFEST" "$BP_MANIFEST" "$TRACINGS" "$FILELIST"; do
  [ -f "$f" ] || { echo "MISSING $f"; fail=1; }
done
for d in "$ECHONET_NPZ" "$MIMIC_NPZ"; do
  [ -d "$d" ] || { echo "MISSING directory: $d"; fail=1; }
done
if [ ! -f "$ED_ES_CSV" ]; then
  echo "MISSING ED/ES labels: $ED_ES_CSV"
  echo "  build with: $PY scripts/build_ed_es_labels.py --volume_tracings $TRACINGS \\"
  echo "                --filelist $FILELIST --out $ED_ES_CSV"
  fail=1
fi
if [ ! -d "$MASK_DIR" ]; then
  echo "MISSING tracing masks: $MASK_DIR"
  echo "  build with: $PY scripts/build_tracing_masks.py --volume_tracings $TRACINGS \\"
  echo "                --filelist $FILELIST --out_dir $MASK_DIR"
  fail=1
fi
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== paper analysis =="
echo "outputs : $OUT"
echo "stages  : ${REQUESTED[*]}"
echo "started : $(date -Is)"
echo

run_step() {
  # run_step <name> <marker-file> <command...>
  local name="$1"; shift
  local marker="$1"; shift
  local log="$LOGDIR/${name}.log"
  if [ -e "$marker" ]; then
    echo "[$(date -Is)] SKIP  $name — $(basename "$marker") exists"
    return 0
  fi
  echo "[$(date -Is)] START $name  -> ${log#$REPO/}"
  if [ "$DRY" = "1" ]; then printf '        %q' "$@"; echo; return 0; fi
  local start; start=$(date +%s)
  ( cd "$REPO" && "$@" ) >"$log" 2>&1
  local rc=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ $rc -eq 0 ]; then
    echo "[$(date -Is)] DONE  $name  rc=0  ${mins}m"
  else
    echo "[$(date -Is)] FAIL  $name  rc=$rc  ${mins}m — last lines:"
    tail -n 15 "$log" | sed 's/^/        /'
  fi
  return $rc
}

wanted() { for s in "${REQUESTED[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

# =========================================================================
# 1. Latent volume-time curves.
#
# Repeats the principal evaluation with --save_curves so the curve and the
# selector weights exist per study. Same checkpoint and window protocol as
# scripts/run_eval_pair.sh, so the metrics must agree with that run.
# =========================================================================
if wanted curves; then
  for spec in \
    "echonet_test|$ECHONET_NPZ|$ECHONET_MANIFEST|16" \
    "mimic_a4c|$MIMIC_NPZ|$A4C_MANIFEST|8" \
    "mimic_bp|$MIMIC_NPZ|$BP_MANIFEST|8"
  do
    IFS='|' read -r cohort npz man bs <<< "$spec"
    run_step "curves_zs_$cohort" "$OUT/curves/zs/$cohort/metrics.json" \
      "$PY" "$REPO/scripts/eval_curve_mil.py" \
      --ckpt "$ZS_DIR/best_finetune.pt" --norms "$ZS_DIR/norms.pt" \
      --npz_dir "$npz" --manifest "$man" --split TEST \
      --out_dir "$OUT/curves/zs/$cohort" \
      --batch_size "$bs" --num_workers 6 \
      --window entropy --entropy_position_stride 16 --entropy_top_k 3 \
      --save_curves
  done
fi

# =========================================================================
# 2. Temporal localisation on EchoNet TEST.
#
# The only cohort with ED/ES frame annotations. Writes per-study selector
# peaks and window spans (temporal_localisation.csv) and the entropy-window
# curves reused by the cycles stage.
# =========================================================================
if wanted temporal; then
  run_step temporal_zs "$OUT/temporal/zs/metrics.json" \
    "$PY" "$REPO/scripts/eval_temporal_localisation.py" \
    --ckpt "$ZS_DIR/best_finetune.pt" --norms "$ZS_DIR/norms.pt" \
    --npz_dir "$ECHONET_NPZ" --manifest "$ECHONET_MANIFEST" \
    --ed_es_csv "$ED_ES_CSV" --split TEST \
    --out_dir "$OUT/temporal/zs" \
    --position_stride 16 --batch_size 16 --shift_max_studies 250
fi

# =========================================================================
# 3. Candidate cardiac cycles against the traced ED/ES pair.
#
# A 32-frame window at stride 4 spans 124 frames and can hold several beats.
# This stage decomposes the latent curve into descending limbs and scores
# whether the highest-excursion limb recovers the traced pair, against
# window-matched nulls and against the global selector extrema
# (docs/temporal_analyses.md).
#
# --split_mode none emits no probe partition, so the candidate table cannot
# re-enter encoder selection.
# =========================================================================
if wanted cycles; then
  run_step cycles_table "$CYCLE_TABLE" \
    "$PY" "$REPO/scripts/build_probe_dataset.py" \
    --volume_tracings "$TRACINGS" --filelist "$FILELIST" \
    --out_dir "$REPO/data/echonet_dynamic" \
    --prefix cycle_candidates_test --splits TEST --split_mode none

  run_step cycles_test "$OUT/cycle_pairs/test/metrics.json" \
    "$PY" "$REPO/scripts/eval_cycle_pairs.py" \
    --candidates "$CYCLE_TABLE" \
    --ckpt "$ZS_DIR/best_finetune.pt" --norms "$ZS_DIR/norms.pt" \
    --npz_dir "$ECHONET_NPZ" --manifest "$ECHONET_MANIFEST" \
    --labels_csv "$ED_ES_CSV" --filelist "$FILELIST" \
    --out_dir "$OUT/cycle_pairs/test" --batch_size 16
fi

# =========================================================================
# 4. Window-shift equivariance of the ED/ES candidates.
#
# Uses no annotation: shift the window by a whole number of chunks, re-run,
# map chunks back to frames, and test whether the same frames are returned.
# A whole-chunk shift makes the expected answer exact. Runs on every TEST
# study, so it carries no selection effect from the exact-phase filter.
# =========================================================================
if wanted equivariance; then
  run_step cycles_equivariance "$OUT/cycle_pairs/shift_equivariance/metrics.json" \
    "$PY" "$REPO/scripts/eval_cycle_shift_equivariance.py" \
    --ckpt "$ZS_DIR/best_finetune.pt" --norms "$ZS_DIR/norms.pt" \
    --npz_dir "$ECHONET_NPZ" --manifest "$ECHONET_MANIFEST" --split TEST \
    --out_dir "$OUT/cycle_pairs/shift_equivariance" \
    --chunk_shifts 1,2 --batch_size 16
fi

# =========================================================================
# 5. Encoder attention against the LV tracings (spatial pointing game).
#
# Each pretrained encoder is read out without any fine-tuned head: all 144
# heads carry equal weight, and the phase comes from the annotation, so no
# selection step can differ between encoders. random_init supplies an
# empirical chance level. Scored on EchoNet VAL.
#
# In encoder-only mode the --heads file supplies only the token-grid geometry
# (16 chunks x 14 x 14), which is identical for every ViT-B encoder here. It is
# produced first by a short head audit of the reported model.
# =========================================================================
if wanted gsa_pretrain; then
  run_step head_audit_geometry "$OUT/head_audit/top12_uniform_90/gsa_heads.json" \
    "$PY" "$REPO/scripts/audit_attention_heads.py" \
    --ckpt "$ZS_DIR/best_finetune.pt" \
    --npz_dir "$ECHONET_NPZ" --manifest "$ECHONET_MANIFEST" --split VAL \
    --out_dir "$OUT/head_audit/top12_uniform_90" --max_studies 150 --top_k 12

  declare -A ENC=(
    [random_init]="$REPO/outputs/baseline_encoders/random_init/final_encoder_only.pt"
    [videomae_k400]="$REPO/outputs/baseline_encoders/videomae_base_k400_full/final_encoder_only.pt"
    [videomae_ssv2]="$REPO/outputs/baseline_encoders/videomae_base_ssv2_full/final_encoder_only.pt"
    [vivit_kinetics]="$REPO/outputs/baseline_encoders/vivit_base_kinetics_full/final_encoder_only.pt"
    [vit_imagenet]="$REPO/outputs/baseline_encoders/vit_base_imagenet_full/final_encoder_only.pt"
  )
  for arm in uniform_50 uniform_75 uniform_90 uniform_95 flow_50 flow_75 flow_90; do
    ENC[$arm]="$REPO/outputs/pretrain/$arm/checkpoints/final_encoder_only.pt"
  done
  for arm in uniform_90 random_init videomae_k400 videomae_ssv2 \
             uniform_50 uniform_75 uniform_95 flow_50 flow_75 flow_90 \
             vivit_kinetics vit_imagenet; do
    enc="${ENC[$arm]}"
    if [ ! -f "$enc" ]; then
      echo "[$(date -Is)] SKIP  gsa_pretrain_$arm — no encoder at ${enc#$REPO/}"; continue
    fi
    run_step "gsa_pretrain_$arm" "$OUT/gsa_pretrain/$arm/metrics.json" \
      "$PY" "$REPO/scripts/eval_gsa_spatial.py" \
      --encoder_only "$enc" \
      --heads "$OUT/head_audit/top12_uniform_90/gsa_heads.json" \
      --npz_dir "$ECHONET_NPZ" --manifest "$ECHONET_MANIFEST" --split VAL \
      --mask_dir "$MASK_DIR" --tracings "$TRACINGS" \
      --max_tubelet_error -1 \
      --out_dir "$OUT/gsa_pretrain/$arm" \
      --bootstrap 2000 --save_maps 20
  done
fi

echo
echo "finished: $(date -Is)"
echo
echo "Every output directory holds run_provenance.json recording the manifest"
echo "SHA-256, the checkpoint SHA-256 and the split-isolation check."
