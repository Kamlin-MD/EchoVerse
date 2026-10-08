#!/usr/bin/env bash
# Phase 3: external adaptation with nested, patient-disjoint cross-validation.
#
# Each outer fold k has a manifest (scripts/generate_nested_cv_manifests.py)
# with three patient-disjoint partitions:
#
#   TRAIN  ~651 studies   gradients
#   VAL    ~163 studies   selects the epoch
#   TEST   ~204 studies   outer fold k, scored once, seen by neither
#
# so no scored study contributes gradients or checkpoint selection. Pooling the
# five outer TEST folds gives one held-out prediction per study. See
# docs/phase3_adaptation.md.
#
#   bash scripts/run_mimic_adapt_nested.sh                # all arms, 5 folds
#   bash scripts/run_mimic_adapt_nested.sh uniform_90     # one arm
#   bash scripts/run_mimic_adapt_nested.sh --list         # what it will run
#
# Environment
#   ECHOVERSE_PYTHON=...          interpreter (default: python3 on PATH)
#   ECHOVERSE_FT_OUT=...          EchoNet fine-tuning root (Phase-2 starts)
#   ECHOVERSE_ADAPT_OUT=...       output root (default: outputs/mimic_adapt_nested)
#   ECHOVERSE_DRY_RUN=1           print the commands without running them
#   ECHOVERSE_ADAPT_TARGET=bp|a4c training target (default bp). a4c trains the
#                                 same A4C clips on the A4C volumes over the
#                                 BP partitions copied row for row; see
#                                 docs/phase3_adaptation.md
#   ECHOVERSE_ADAPT_SEED=42       run.seed; any other value is a replicate and
#                                 gets its own default output root
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ECHOVERSE_PYTHON:-$(command -v python3)}"
FT="${ECHOVERSE_FT_OUT:-$REPO/outputs/finetune_prediction_test}"
TARGET="${ECHOVERSE_ADAPT_TARGET:-bp}"
SEED="${ECHOVERSE_ADAPT_SEED:-42}"
case "$TARGET" in bp|a4c) ;; *) echo "ECHOVERSE_ADAPT_TARGET must be bp or a4c"; exit 2;; esac
# The reported BP run keeps its original names; every other target/seed pair
# gets a suffix so that it cannot overwrite the reported run.
TAG=""; [ "$TARGET" != "bp" ] && TAG="_$TARGET"; [ "$SEED" != "42" ] && TAG="${TAG}_seed$SEED"
OUT="${ECHOVERSE_ADAPT_OUT:-$REPO/outputs/mimic_adapt_nested$TAG}"
LOGDIR="$REPO/logs/mimic_adapt_nested$TAG"
DRY="${ECHOVERSE_DRY_RUN:-0}"
CONFIG="configs/finetune_curve_mil_phase3_mimic_${TARGET}_nested.yaml"
NESTED_DIR="manifests/mimic_${TARGET}_nested"
SEED_SET=(); [ "$SEED" != "42" ] && SEED_SET=(--set "run.seed=$SEED")
FOLDS=(0 1 2 3 4)

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
ARMS_DEFAULT=(uniform_90 flow_75 uniform_95)

# uniform_95 came from run_uniform95_chain.sh, which writes to its own root with
# no per-arm level, so the starting checkpoint is looked up per arm.
declare -A FT_ROOT=(
  [uniform_90]="$FT"
  [flow_75]="$FT"
  [uniform_95]="$REPO/outputs/finetune_uniform95"
)

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  echo "usage: bash scripts/run_mimic_adapt_nested.sh [--list] [arm ...]"; exit 0; fi
if [ "${1:-}" = "--list" ]; then
  echo "arms   : ${ARMS_DEFAULT[*]}"
  echo "target : $TARGET (seed $SEED) -> ${OUT#$REPO/}"
  echo "cohort : MIMIC biplane, 1018 studies / 781 patients"
  echo "splits : per outer fold, patient-disjoint TRAIN 651 / VAL 163 / TEST 204"
  echo "per run: 15 epochs, full fine-tune, LLRD 0.85, lr 2e-5, from the arm's"
  echo "         EchoNet Phase-2 checkpoint; epoch chosen on VAL, scored on TEST"
  echo "stages : ${#ARMS_DEFAULT[@]} arms x ${#FOLDS[@]} folds x (train + test eval)"
  echo "         roughly 13 min per fold, so about 3.5 h for all three arms"
  exit 0
fi

ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=("${ARMS_DEFAULT[@]}")
resolve_p2() {
  local base="${FT_ROOT[$1]:-$FT}"
  local dir="$base/$1/phase2/checkpoints"
  [ -d "$dir" ] || dir="$base/phase2/checkpoints"
  find "$dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1
}
mkdir -p "$LOGDIR"

echo "== preflight =="
fail=0
for arm in "${ARMS[@]}"; do
  d="$(resolve_p2 "$arm")"
  if [ -z "$d" ] || [ ! -f "$d/best_finetune.pt" ]; then
    echo "MISSING EchoNet Phase-2 checkpoint for $arm"; fail=1
  else
    echo "  $arm starts from ${d#$REPO/}/best_finetune.pt"
  fi
done
[ -f "$REPO/$CONFIG" ] || { echo "MISSING $CONFIG"; fail=1; }

# The TEST partition must have contributed to neither gradients nor checkpoint
# selection, so this is verified before training. The evaluator re-checks the
# same property from the manifest at scoring time and does not write metrics if
# it fails; this preflight detects an invalid split before any training time is
# spent.
for fold in "${FOLDS[@]}"; do
  m="$REPO/$NESTED_DIR/outer${fold}.csv"
  s="$REPO/$NESTED_DIR/outer${fold}.nested.json"
  if [ ! -f "$m" ] || [ ! -f "$s" ]; then
    echo "MISSING $NESTED_DIR/outer${fold}.{csv,nested.json} — build them with"
    echo "  python scripts/generate_nested_cv_manifests.py \\"
    if [ "$TARGET" = "bp" ]; then
      echo "      --manifest manifests/mimic_bp_folds.csv \\"
      echo "      --out_dir $NESTED_DIR --val_frac 0.2 --seed 42"
    else
      echo "      --manifest manifests/mimic_${TARGET}_folds.csv \\"
      echo "      --out_dir $NESTED_DIR --partitions_from manifests/mimic_bp_nested"
    fi
    fail=1; continue
  fi
  if ! "$PY" - "$s" "$m" "$REPO" <<'PYCHK'
import csv, hashlib, json, os, sys
side, man, repo = sys.argv[1], sys.argv[2], sys.argv[3]
s = json.load(open(side))
h = hashlib.sha256(open(man, "rb").read()).hexdigest()
ok = h == s.get("output_manifest_sha256")
if not ok:
    print(f"  outer {s.get('outer_fold')}: manifest changed since the sidecar was written")
    sys.exit(1)
ov = s.get("partitions", {}).get("patient_overlap", {})
if s.get("split_level") != "group" or not ov or any(v != 0 for v in ov.values()):
    print(f"  outer {s.get('outer_fold')}: NOT patient-disjoint (overlap={ov})")
    sys.exit(1)
# A relabelled manifest is a valid control only if its partitions equal the
# template's: same studies, same patients, same split, row for row.
tpl = s.get("partitions_from")
if tpl:
    tpath = tpl if os.path.isabs(tpl) else os.path.join(repo, tpl)
    if hashlib.sha256(open(tpath, "rb").read()).hexdigest() != s.get("partitions_from_sha256"):
        print(f"  outer {s['outer_fold']}: template {tpl} changed since relabelling"); sys.exit(1)
    key = lambda path: [(r["stem"], r["group_id"], r["split"]) for r in csv.DictReader(open(path))]
    if key(man) != key(tpath):
        print(f"  outer {s['outer_fold']}: partitions differ from {tpl}"); sys.exit(1)
p = s["partitions"]
print(f"  outer {s['outer_fold']}: TRAIN {p['train']['n_studies']} / "
      f"VAL {p['val']['n_studies']} / TEST {p['test']['n_studies']} studies, "
      "patient-disjoint" + (", partitions identical to the BP template" if tpl else ""))
PYCHK
  then fail=1; fi
done
[ "$fail" -eq 0 ] && echo "ok" || { echo; echo "preflight failed"; exit 1; }

echo
echo "== MIMIC adaptation, nested selection =="
echo "target  : $TARGET, seed $SEED"
echo "outputs : $OUT"
echo "arms    : ${ARMS[*]}"
echo "started : $(date -Is)"
echo

for arm in "${ARMS[@]}"; do
  p2="$(resolve_p2 "$arm")/best_finetune.pt"
  echo "── $arm"
  for fold in "${FOLDS[@]}"; do
    out="$OUT/$arm/fold$fold"
    log="$LOGDIR/${arm}_fold${fold}.log"
    manifest="$NESTED_DIR/outer${fold}.csv"

    # A fold is finished if its final weights are on disk or its provenance file
    # records them. The second condition is needed because
    # slim_finetune_checkpoints.py --drop_final deletes final_finetune.pt, and a
    # slimmed run would otherwise be retrained. Provenance is first written at
    # the start of training, so only the end-of-run final_checkpoint entry counts.
    if [ -z "$(find "$out/checkpoints" -name 'final_finetune.pt' 2>/dev/null | head -1)" ] &&
       [ -z "$(grep -l '"final_checkpoint"' "$out"/checkpoints/*/run_provenance.json 2>/dev/null | head -1)" ]; then
      cmd=("$PY" "$REPO/scripts/train_finetune_curve_mil.py"
           --config "$CONFIG"
           --set "run.out_dir=$out"
           --set "run.pretrained_encoder_ckpt=${p2#$REPO/}"
           --set "data.manifest=$manifest"
           ${SEED_SET[@]+"${SEED_SET[@]}"}
           --set "wandb.group=tmi-mimic-adapt-nested"
           --set "wandb.name=${arm}_${TARGET}_nested${SEED_SET[@]+_seed$SEED}_fold${fold}"
           --wandb_tag "$arm" --wandb_tag "mimic_adapt_nested")
      echo "[$(date -Is)] START $arm/fold$fold train  -> $log"
      if [ "$DRY" = "1" ]; then printf '        %q' "${cmd[@]}"; echo; else
        start=$(date +%s); ( cd "$REPO" && "${cmd[@]}" ) >"$log" 2>&1; rc=$?
        mins=$(( ($(date +%s)-start)/60 ))
        if [ $rc -eq 0 ]; then echo "[$(date -Is)] DONE  $arm/fold$fold train  ${mins}m"
        else
          echo "[$(date -Is)] FAIL  $arm/fold$fold train  rc=$rc — last lines:"
          tail -n 15 "$log" | sed 's/^/        /'; continue
        fi
      fi
    else
      echo "[$(date -Is)] SKIP  $arm/fold$fold train — already finished"
    fi

    # Score the TEST partition, which was used for neither the weights nor the
    # epoch selection.
    # eval_curve_mil.py routes a TEST split through assert_untouched_by_selection,
    # so it checks the records against TRAIN and VAL, and against both at
    # patient level, before it writes anything.
    eout="$OUT/$arm/fold${fold}_test"
    elog="$LOGDIR/${arm}_fold${fold}_eval.log"
    if [ -f "$eout/metrics.json" ]; then
      echo "[$(date -Is)] SKIP  $arm/fold$fold eval — already evaluated"; continue
    fi
    ckdir="$(find "$out/checkpoints" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -1)"
    if [ "$DRY" != "1" ] && [ -z "$ckdir" ]; then
      echo "[$(date -Is)] FAIL  $arm/fold$fold eval — no checkpoint directory"; continue
    fi
    ecmd=("$PY" "$REPO/scripts/eval_curve_mil.py"
          --ckpt "$ckdir/best_finetune.pt" --norms "$ckdir/norms.pt"
          --npz_dir "$REPO/data/MIMIC-IV-ECHO-Ext-LVVolumes-A4C-ROI/npz"
          --manifest "$REPO/$manifest"
          --split TEST --require_patient_isolation
          --out_dir "$eout" --batch_size 8 --num_workers 6
          --window entropy --entropy_position_stride 16 --entropy_top_k 3)
    echo "[$(date -Is)] START $arm/fold$fold eval   -> $elog"
    if [ "$DRY" = "1" ]; then printf '        %q' "${ecmd[@]}"; echo; continue; fi
    ( cd "$REPO" && "${ecmd[@]}" ) >"$elog" 2>&1 \
      && echo "[$(date -Is)] DONE  $arm/fold$fold eval" \
      || { echo "[$(date -Is)] FAIL  $arm/fold$fold eval — last lines:";
           tail -n 15 "$elog" | sed 's/^/        /'; }
  done
  echo
done

echo "finished: $(date -Is)"
echo
echo "Pool the held-out predictions across all five folds per arm:"
echo "  python scripts/summarise_nested_adaptation.py --root $OUT"
