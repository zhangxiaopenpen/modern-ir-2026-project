#!/usr/bin/env bash
# Unified entry point: verify data -> build index (if absent) -> run -> finalize metadata -> check -> evaluate.
# Usage: bash run.sh [--split dev|test|train] [--output DIR] [--label LABEL]
# Env:   PYTHON (default python3), IR_BASELINE_CONFIG (default configs/baseline.json)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
SPLIT=dev; OUT=""; LABEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2;;
    --output) OUT="$2"; shift 2;;
    --label) LABEL="$2"; shift 2;;
    -h|--help) sed -n 2,5p "$0"; exit 0;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
done
case "$SPLIT" in dev|test|train) ;; *) echo "--split must be dev, test or train" >&2; exit 2;; esac
[ -n "$OUT" ] || OUT="output/${SPLIT}_$(date +%Y%m%d_%H%M%S)"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "Refusing to reuse non-empty output directory: $OUT" >&2; exit 2
fi
CFG="${IR_BASELINE_CONFIG:-configs/baseline.json}"
[ -n "$LABEL" ] || LABEL="$($PYTHON -c "import json,sys;print(json.load(open(sys.argv[1]))['method_label'])" "$CFG")"
LOGS="${OUT}_logs"; mkdir -p "$LOGS"
step() { echo "==> $1"; }

step "1/6 verify data";   $PYTHON verify_data.py --full 2>&1 | tee "$LOGS/01_verify_data.log"
step "2/6 build index";   $PYTHON scripts/build_index.py --config "$CFG" 2>&1 | tee "$LOGS/02_build_index.log"
step "3/6 run $SPLIT";    $PYTHON run.py --split "$SPLIT" --agent agent.solution --method-type retrieval \
                            --method-label "$LABEL" --output "$OUT" 2>&1 | tee "$LOGS/03_run.log"
step "4/6 finalize meta"; $PYTHON scripts/finalize_run.py --run-dir "$OUT" --config "$CFG" 2>&1 | tee "$LOGS/04_finalize.log"
step "5/6 check results"; $PYTHON check_results.py --split "$SPLIT" --run-dir "$OUT" --submission 2>&1 | tee "$LOGS/05_check.log"
if [ "$SPLIT" = "test" ]; then
  echo "==> 6/6 skipped: test labels are teacher-only; submit $OUT"
else
  step "6/6 evaluate + report data"
  $PYTHON evaluate.py --split "$SPLIT" --run-dir "$OUT" 2>&1 | tee "$LOGS/06_evaluate.log"
  $PYTHON scripts/make_report_data.py --split "$SPLIT" --run-dir "$OUT" 2>&1 | tee -a "$LOGS/06_evaluate.log"
fi
echo "DONE: results in $OUT  (logs in $LOGS)"
