#!/usr/bin/env bash
# Lower bound for SC-002: the course keyword demo evaluated on the full dev split (not a coursework submission).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
OUT="${1:-output/dev_demo}"
$PYTHON run.py --split dev --agent examples.keyword_agent --method-label keyword-demo --output "$OUT"
$PYTHON evaluate.py --split dev --run-dir "$OUT" | grep -E '"(gold_hit_at_[0-9]+|evidence_recall_at_10|mean_elapsed_seconds)"'
