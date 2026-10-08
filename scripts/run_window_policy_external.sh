#!/usr/bin/env bash
# Window-policy comparison on the external MIMIC cohorts, under distribution shift.
#
# Extends the window-policy comparison, run on EchoNet VAL and TEST, to the
# MIMIC cohorts.
#
# Rationale: the advantage of min_sigma on EchoNet arises through the
# delta-method formula, in which EDV appears in the denominator of both sigma
# terms. argmin(sigma) is therefore partly argmax(EDV), and it helps on EchoNet
# because the model under-predicts EDV there by ~3 mL. Volume behaviour on MIMIC
# differs (adapted EDV MAE ~24 mL), so these runs test whether the mechanism
# generalises or is specific to the source dataset.
#
# Two configurations:
#
#   zs        the reported EchoNet Phase-2 checkpoint (uniform_90, olm10c4l)
#             applied unchanged to both cohorts. This is the primary test: the
#             weights are those of the EchoNet result, so a change in the
#             policy ranking is attributable to distribution shift alone.
#   bp_llrd   the nested MIMIC-biplane adapted checkpoints, scored on their own
#             held-out outer folds and pooled. Shift and adaptation are
#             confounded here, so this tests whether the ranking holds in a
#             locally adapted model.
#
# A4C is evaluated zero-shot (zs) only.
#
#   bash scripts/run_window_policy_external.sh --list
#   bash scripts/run_window_policy_external.sh
#   bash scripts/run_window_policy_external.sh zs_a4c
#
# Completed stages are skipped on a re-run, so an interrupted queue resumes.
# Run-time estimates are extrapolated from the measured EchoNet rate
# (38 ms/window, mean 6.2 windows/study on an RTX 5090).
#
# Environment
#   ECHOVERSE_PYTHON=...   interpreter (default: .venv/bin/python, else python3)
#   ECHOVERSE_OUT=...      output root (default: outputs/paper/window_policies_external)
#   ECHOVERSE_ZS_DIR=...   Phase-2 checkpoint directory (default: the latest run
#                          under outputs/finetune/uniform_90/phase2/checkpoints)
#   ECHOVERSE_DRY_RUN=1    print the commands without running them
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY="${ECHOVERSE_PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x "$REPO/.venv/bin/python" ]]; then PY="$REPO/.venv/bin/python"; else PY="python3"; fi
fi
OUT="${ECHOVERSE_OUT:-outputs/paper/window_policies_external}"
DRY="${ECHOVERSE_DRY_RUN:-0}"

ZS_DIR="${ECHOVERSE_ZS_DIR:-$(find outputs/finetune/uniform_90/phase2/checkpoints \
  -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1)}"
PUB_CKPT="$ZS_DIR/best_finetune.pt"
PUB_NORMS="$ZS_DIR/norms.pt"
NPZ="data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz"
NESTED="outputs/mimic_adapt_nested/uniform_90"

STAGES=(zs_bp zs_a4c bp_llrd_fold0 bp_llrd_fold1 bp_llrd_fold2 bp_llrd_fold3 bp_llrd_fold4 pool_bp_llrd)

usage() {
  cat <<EOF
stages (est. RTX 5090):
  zs_bp           ~6 min   publication ckpt, mimic_bp_zeroshot.csv  TEST  1018 studies / 781 patients
  zs_a4c          ~7 min   publication ckpt, mimic_a4c_zeroshot.csv TEST  1059 studies / 806 patients
  bp_llrd_fold0-4 ~2 min each   nested fold ckpt on its own outer TEST fold (~204 studies)
  pool_bp_llrd    <1 min   concatenate the five held-out folds, one clustered bootstrap
total: roughly 25 minutes plus analysis.
EOF
}

done_marker() { [[ -f "$1/run_provenance.json" ]] && grep -q '"complete": true' "$1/run_provenance.json"; }

run() {
  echo "+ $*"
  [[ "$DRY" == "1" ]] && return 0
  "$@"
}

policies_run() {  # out_dir manifest split extra...
  local out="$1" manifest="$2" split="$3" ckpt="$4" norms="$5"; shift 5
  if done_marker "$out"; then echo "-- skip (complete): $out"; return 0; fi
  if [[ -d "$out" && "$DRY" != "1" ]]; then
    echo "!! $out exists but is incomplete; move it aside or delete it" >&2; return 1
  fi
  run "$PY" scripts/eval_window_policies.py \
    --ckpt "$ckpt" --norms "$norms" --npz_dir "$NPZ" \
    --manifest "$manifest" --split "$split" --group_col group_id \
    --position_stride 16 --alpha 12.0 --batch_size 8 \
    --bootstrap 2000 --seed 42 --out_dir "$out" "$@"
}

stage_zs_bp() {
  policies_run "$OUT/zs/mimic_bp" manifests/mimic_bp_zeroshot.csv TEST "$PUB_CKPT" "$PUB_NORMS"
}
stage_zs_a4c() {
  policies_run "$OUT/zs/mimic_a4c" manifests/mimic_a4c_zeroshot.csv TEST "$PUB_CKPT" "$PUB_NORMS"
}
stage_bp_llrd_fold() {
  local fold="$1"
  local ckpt norms
  ckpt="$(ls "$NESTED/fold${fold}"/checkpoints/*/best_finetune.pt 2>/dev/null | head -1)"
  norms="$(dirname "$ckpt")/norms.pt"
  if [[ -z "$ckpt" ]]; then echo "!! no nested checkpoint for fold $fold" >&2; return 1; fi
  policies_run "$OUT/bp_llrd/fold${fold}" "manifests/mimic_bp_nested/outer${fold}.csv" \
    TEST "$ckpt" "$norms"
}
stage_pool_bp_llrd() {
  local folds=()
  for i in 0 1 2 3 4; do folds+=("$OUT/bp_llrd/fold${i}"); done
  for f in "${folds[@]}"; do
    done_marker "$f" || { echo "!! $f not complete; run the fold stages first" >&2; return 1; }
  done
  run "$PY" scripts/pool_window_policies.py --inputs "${folds[@]}" \
    --out_dir "$OUT/bp_llrd/pooled" --baseline entropy_top3 --bootstrap 2000 --seed 42
}

if [[ "${1:-}" == "--list" || "${1:-}" == "-l" ]]; then usage; exit 0; fi

requested=("${@}")
[[ ${#requested[@]} -eq 0 ]] && requested=("${STAGES[@]}")

mkdir -p logs
failed=()
for stage in "${requested[@]}"; do
  echo; echo "===== $stage ====="
  case "$stage" in
    zs_bp|zs_a4c|pool_bp_llrd) "stage_$stage" || failed+=("$stage") ;;
    bp_llrd_fold[0-4])         stage_bp_llrd_fold "${stage: -1}" || failed+=("$stage") ;;
    *) echo "unknown stage: $stage" >&2; failed+=("$stage") ;;
  esac
done

echo
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "FAILED: ${failed[*]}"; exit 1
fi
echo "all requested stages complete -> $OUT"
