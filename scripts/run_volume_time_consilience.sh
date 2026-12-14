#!/usr/bin/env bash
# Volume-time consilience: the latent trajectory stitched across each clip,
# compared with EchoNet-Dynamic's segmented LV area and the traced ED/ES frames.
#
# Documentation: docs/temporal_analyses.md, section "Full-clip trajectory".
#
#   seg              EchoNet-Dynamic DeepLabV3 LV area for every frame, VAL + TEST (GPU)
#   cache_val        the model on every window start, frame strides 1-4, VAL (GPU)
#   cache_test       the same on TEST (GPU)
#   eval             stitching sweep (90 configurations) selected on VAL, scored on TEST (CPU)
#   event_timing     ED/ES timing against the traced frames, trajectory vs segmentation (CPU)
#   inference_stride the reported prediction replayed at fixed inference strides (CPU)
#
#   bash scripts/run_volume_time_consilience.sh --list
#   bash scripts/run_volume_time_consilience.sh                 # all stages, in order
#   nohup setsid bash scripts/run_volume_time_consilience.sh \
#       > logs/volume_time_consilience.out 2>&1 &              # detached
#
# A stage whose completion marker exists is skipped, and the cache stages also
# resume per study, so an interrupted queue continues. Estimates were measured on
# one RTX 5090 (7.5 ms per window, 2.9 s per study for the dense cache).
#
# Inputs
#   Phase-2 checkpoint directory with best_finetune.pt and norms.pt
#   data/echonet_dynamic/{Videos,FileList.csv,echonet_ed_es_with_filelist.csv}
#   data/echonet_dynamic_npz, manifests/echonet_labelled.csv
#   weights/third_party/echonet_dynamic/deeplabv3_resnet50_random.pt (third party;
#     download command printed by the preflight if missing; SHA-256 checked)
#   optional: outputs/paper/window_policies/echonet_{val,test}/policy_predictions.csv
#     (scripts/eval_window_policies.py) for the comparison with the reported read-out
#
# Environment
#   ECHOVERSE_PYTHON=...                 interpreter (default: python3 on PATH)
#   ECHOVERSE_ZS_DIR=...                 Phase-2 checkpoint directory (default: the latest
#                                        run under outputs/finetune/uniform_90/phase2/checkpoints)
#   ECHOVERSE_ECHONET_SEG_WEIGHTS=...    segmentation weights file
#   ECHOVERSE_VTC_OUT=...                output root (default: outputs/paper/volume_time_consilience)
#   ECHOVERSE_DRY_RUN=1                  print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
OUT="${ECHOVERSE_VTC_OUT:-$REPO/outputs/paper/volume_time_consilience}"
LOGDIR="$REPO/logs/volume_time_consilience"
DRY="${ECHOVERSE_DRY_RUN:-0}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

ZS_DIR="${ECHOVERSE_ZS_DIR:-$(find "$REPO/outputs/finetune/uniform_90/phase2/checkpoints" \
  -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)}"
SEG_WEIGHTS="${ECHOVERSE_ECHONET_SEG_WEIGHTS:-$REPO/weights/third_party/echonet_dynamic/deeplabv3_resnet50_random.pt}"
SEG_URL="https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/deeplabv3_resnet50_random.pt"
NPZ="$REPO/data/echonet_dynamic_npz"
VIDEOS="$REPO/data/echonet_dynamic/Videos"
MANIFEST="$REPO/manifests/echonet_labelled.csv"
ED_ES_CSV="$REPO/data/echonet_dynamic/echonet_ed_es_with_filelist.csv"
FILELIST="$REPO/data/echonet_dynamic/FileList.csv"
REPORTED_VAL="$REPO/outputs/paper/window_policies/echonet_val/policy_predictions.csv"
REPORTED_TEST="$REPO/outputs/paper/window_policies/echonet_test/policy_predictions.csv"

STAGES=(seg cache_val cache_test eval event_timing inference_stride)
declare -A ESTIMATE=(
  [seg]="3 min   — DeepLabV3 on ~450k frames, VAL + TEST"
  [cache_val]="58 min  — 1,288 studies, ~490k windows"
  [cache_test]="58 min  — 1,277 studies"
  [eval]="1 min   — CPU: 90 stitching configurations, selection on VAL, TEST bootstrap"
  [event_timing]="1 min   — CPU: ED/ES timing, detector settings selected on VAL"
  [inference_stride]="1 min   — CPU: reported prediction at fixed inference strides"
)

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0
fi
if [ "${1:-}" = "--list" ]; then
  echo "output root: $OUT"; echo; total=0
  for s in "${STAGES[@]}"; do
    printf '  %-17s %s\n' "$s" "${ESTIMATE[$s]}"; total=$(( total + ${ESTIMATE[$s]%% *} ))
  done
  echo; echo "total: about $total minutes on one RTX 5090."
  echo "checkpoint: ${ZS_DIR:-<none found; set ECHOVERSE_ZS_DIR>}"
  exit 0
fi

REQUESTED=("$@"); [ ${#REQUESTED[@]} -eq 0 ] && REQUESTED=("${STAGES[@]}")
for s in "${REQUESTED[@]}"; do
  [[ " ${STAGES[*]} " == *" $s "* ]] || { echo "unknown stage: $s (known: ${STAGES[*]})"; exit 2; }
done
wanted() { [[ " ${REQUESTED[*]} " == *" $1 "* ]]; }

echo "== preflight =="
fail=0
need_gpu=0
for s in seg cache_val cache_test; do wanted "$s" && need_gpu=1; done
if [ "$need_gpu" -eq 1 ] || wanted inference_stride; then
  [ -n "$ZS_DIR" ] && [ -f "$ZS_DIR/norms.pt" ] || { echo "MISSING Phase-2 checkpoint dir (set ECHOVERSE_ZS_DIR)"; fail=1; }
fi
if wanted cache_val || wanted cache_test; then
  [ -f "$ZS_DIR/best_finetune.pt" ] || { echo "MISSING $ZS_DIR/best_finetune.pt"; fail=1; }
  [ -d "$NPZ" ] || { echo "MISSING $NPZ"; fail=1; }
fi
if wanted seg; then
  [ -d "$VIDEOS" ] || { echo "MISSING $VIDEOS"; fail=1; }
  if [ ! -f "$SEG_WEIGHTS" ]; then
    echo "MISSING EchoNet-Dynamic segmentation weights: $SEG_WEIGHTS"
    echo "  mkdir -p \"$(dirname "$SEG_WEIGHTS")\" && curl -L -o \"$SEG_WEIGHTS\" $SEG_URL"
    fail=1
  fi
fi
for f in "$MANIFEST" "$ED_ES_CSV" "$FILELIST"; do [ -f "$f" ] || { echo "MISSING $f"; fail=1; }; done
if [ "$need_gpu" -eq 1 ]; then
  "$PY" -c "import torch, torchvision, cv2; assert torch.cuda.is_available()" 2>/dev/null \
    || { echo "interpreter $PY lacks torch/torchvision/cv2 or CUDA"; fail=1; }
fi
[ "$fail" -eq 0 ] && echo "ok" || { echo "preflight failed"; exit 1; }
mkdir -p "$LOGDIR" "$OUT"
echo "started : $(date -Is)   stages: ${REQUESTED[*]}"

run_step() {  # run_step <name> <marker> <command...>
  local name="$1" marker="$2"; shift 2
  local log="$LOGDIR/${name}.log"
  if [ -e "$marker" ]; then echo "[$(date -Is)] SKIP  $name"; return 0; fi
  echo "[$(date -Is)] START $name  -> ${log#$REPO/}"
  if [ "$DRY" = "1" ]; then printf ' %q' "$@"; echo; return 0; fi
  local start; start=$(date +%s)
  ( cd "$REPO" && "$@" ) >"$log" 2>&1
  local rc=$?
  local mins=$(( ($(date +%s) - start) / 60 ))
  if [ $rc -eq 0 ]; then echo "[$(date -Is)] DONE  $name  ${mins}m"
  else echo "[$(date -Is)] FAIL  $name rc=$rc ${mins}m"; tail -n 15 "$log" | sed 's/^/        /'; fi
  return $rc
}

if wanted seg; then
  run_step seg "$OUT/seg/run_provenance.json" \
    "$PY" scripts/segment_lv_area.py --video_dir "$VIDEOS" --manifest "$MANIFEST" \
      --ed_es_csv "$ED_ES_CSV" --splits VAL,TEST --weights "$SEG_WEIGHTS" \
      --out_dir "$OUT/seg" || exit 1
fi
for split in val test; do
  if wanted "cache_$split"; then
    run_step "cache_$split" "$OUT/cache_$split/run_provenance.json" \
      "$PY" scripts/cache_dense_windows.py --ckpt "$ZS_DIR/best_finetune.pt" \
        --norms "$ZS_DIR/norms.pt" --npz_dir "$NPZ" --manifest "$MANIFEST" \
        --split "${split^^}" --frame_strides 1,2,3,4 --out_dir "$OUT/cache_$split" || exit 1
  fi
done
if wanted eval; then
  extra=()
  [ -f "$REPORTED_VAL" ] && extra+=(--reported_val "$REPORTED_VAL")
  [ -f "$REPORTED_TEST" ] && extra+=(--reported_test "$REPORTED_TEST")
  run_step eval "$OUT/eval/report.json" \
    "$PY" scripts/eval_volume_time_consilience.py \
      --val_cache "$OUT/cache_val" --test_cache "$OUT/cache_test" --seg_dir "$OUT/seg" \
      --ed_es_csv "$ED_ES_CSV" "${extra[@]}" --out_dir "$OUT/eval" || exit 1
fi
if wanted event_timing; then
  run_step event_timing "$OUT/event_timing/report.json" \
    "$PY" scripts/eval_event_timing.py --root "$OUT" --ed_es_csv "$ED_ES_CSV" \
      --filelist "$FILELIST" || exit 1
fi
if wanted inference_stride; then
  run_step inference_stride "$OUT/inference_stride/report.json" \
    "$PY" scripts/eval_inference_stride.py --cache_root "$OUT" --manifest "$MANIFEST" \
      --out_dir "$OUT/inference_stride" || exit 1
fi
echo "finished: $(date -Is)"
