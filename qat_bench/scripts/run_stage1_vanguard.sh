#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

PY="${PY:-python3}"
ROOT="$REPO_ROOT/qat_bench"
LOG_DIR="$ROOT/artifacts/logs"
RES_DIR="$ROOT/artifacts/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/stage1_vanguard_${TS}.log"
ln -sfn "$LOG_FILE" "$LOG_DIR/stage1_vanguard_latest.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================================="
echo " QAT-Bench Stage 1 Vanguard (W3 INT3-Asym, 3 Methods, 1000 steps)"
echo " Started : $(date '+%Y-%m-%d %H:%M:%S')"
echo " Log     : $LOG_FILE"
echo "================================================================="

run_if_missing() {
  local run_id="$1"
  shift
  local out_json="$RES_DIR/${run_id}.json"
  if [[ -f "$out_json" ]]; then
    echo ""
    echo "[SKIP] $run_id already exists -> $out_json"
    return 0
  fi
  echo ""
  echo "-----------------------------------------------------------------"
  echo "[START] $run_id at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "-----------------------------------------------------------------"
  caffeinate -dimsu "$PY" "$ROOT/scripts/run_exp.py" --run-id "$run_id" --log-interval 10 "$@"
  echo "[DONE]  $run_id at $(date '+%Y-%m-%d %H:%M:%S')"
}

run_if_missing Exp-1w3 --method efficientqat --wbits 3 --grid INT3-Asym
run_if_missing Exp-2w3-asym --method lr_qat --wbits 3 --grid INT3-Asym
run_if_missing Exp-3w3-asym-gen --method bitdistiller --wbits 3 --grid INT3-Asym --track gen --eval-c4-at-step 500

echo ""
echo "[SUMMARIZE] Generating summary.md, summary.csv, and plots..."
"$PY" "$ROOT/scripts/summarize.py" --results-dir "$RES_DIR"

echo ""
echo "================================================================="
echo " Stage 1 Vanguard Completed at $(date '+%Y-%m-%d %H:%M:%S')"
echo " Results : $RES_DIR"
echo " Log     : $LOG_FILE"
echo "================================================================="
