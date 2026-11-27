#!/usr/bin/env bash
set -euo pipefail

BACKBONE="${BACKBONE:-meta-llama/Llama-3.2-1B}"
VANGUARD_ONLY=false
INCLUDE_NF3_RAW=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backbone)
      BACKBONE="${2:?Missing value for --backbone}"
      shift 2
      ;;
    --vanguard-only)
      VANGUARD_ONLY=true
      shift
      ;;
    --include-nf3-raw)
      INCLUDE_NF3_RAW=true
      shift
      ;;
    -h|--help)
      echo "Usage: bash run_all_10_cuda.sh [--backbone <hf_model_id>] [--vanguard-only] [--include-nf3-raw]"
      echo "  default          : Run all 10 QAT experiments sequentially + summarize.py"
      echo "  --backbone       : Target HF model (default: meta-llama/Llama-3.2-1B)"
      echo "  --vanguard-only  : Run only the 3 Stage-1 Vanguard W3 INT3-Asym runs"
      echo "  --include-nf3-raw: Also run optional 11th run Exp-3w3-nf3-raw"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ROOT="$REPO_ROOT/qat_bench"
export HF_HOME="${HF_HOME:-$REPO_ROOT/hf_cache}"
export PYTHONPATH="$REPO_ROOT"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
PY="${PY:-python3}"

LOG_DIR="$ROOT/artifacts/logs"
RES_DIR="$ROOT/artifacts/results"
mkdir -p "$LOG_DIR" "$RES_DIR"

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/cuda_bench_${TS}.log"
ln -sfn "$LOG_FILE" "$LOG_DIR/cuda_bench_latest.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "================================================================="
echo " QAT-Bench CUDA Runner"
echo " Backbone        : $BACKBONE"
echo " Vanguard only   : $VANGUARD_ONLY"
echo " Include NF3-raw : $INCLUDE_NF3_RAW"
echo " Started         : $(date '+%Y-%m-%d %H:%M:%S')"
echo " Log             : $LOG_FILE"
echo "================================================================="

run_if_missing() {
  local run_id="$1"
  shift
  local out_json="$RES_DIR/${run_id}.json"
  if [[ -f "$out_json" ]]; then
    local existing_bb
    existing_bb="$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1])).get('backbone', ''))" "$out_json")"
    if [[ "$existing_bb" == "$BACKBONE" ]]; then
      echo ""
      echo "[SKIP] $run_id ($BACKBONE) already exists -> $out_json"
      return 0
    fi
    echo "[ERROR] $out_json belongs to backbone '$existing_bb', not '$BACKBONE'. Clean or move $RES_DIR before switching backbones." >&2
    exit 1
  fi
  echo ""
  echo "-----------------------------------------------------------------"
  echo "[START] $run_id ($BACKBONE) at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "-----------------------------------------------------------------"
  "$PY" "$ROOT/cuda/run_exp_cuda.py" --run-id "$run_id" --backbone "$BACKBONE" --log-interval 10 "$@"
  echo "[DONE]  $run_id at $(date '+%Y-%m-%d %H:%M:%S')"
}

# Stage 1 Vanguard (W3 INT3-Asym across all 3 methods)
run_if_missing Exp-1w3 --method efficientqat --wbits 3 --grid INT3-Asym
run_if_missing Exp-2w3-asym --method lr_qat --wbits 3 --grid INT3-Asym
run_if_missing Exp-3w3-asym-gen --method bitdistiller --wbits 3 --grid INT3-Asym --track gen --eval-c4-at-step 500

if [[ "$VANGUARD_ONLY" == "false" ]]; then
  # Remaining W3 runs
  run_if_missing Exp-2w3-sym --method lr_qat --wbits 3 --grid INT3-Sym
  run_if_missing Exp-3w3-asym-raw --method bitdistiller --wbits 3 --grid INT3-Asym --track raw
  run_if_missing Exp-3w3-nf3-gen --method bitdistiller --wbits 3 --grid NF3-Asym --track gen

  # W2 runs
  run_if_missing Exp-1w2 --method efficientqat --wbits 2 --grid INT2-Asym
  run_if_missing Exp-2w2 --method lr_qat --wbits 2 --grid INT2-Asym
  run_if_missing Exp-3w2-gen --method bitdistiller --wbits 2 --grid INT2-Asym --track gen
  run_if_missing Exp-3w2-raw --method bitdistiller --wbits 2 --grid INT2-Asym --track raw

  if [[ "$INCLUDE_NF3_RAW" == "true" ]]; then
    run_if_missing Exp-3w3-nf3-raw --method bitdistiller --wbits 3 --grid NF3-Asym --track raw
  fi
fi

echo ""
echo "[SUMMARIZE] Generating summary.md, summary.csv, and plots..."
"$PY" "$ROOT/scripts/summarize.py" --results-dir "$RES_DIR"

echo ""
echo "================================================================="
echo " CUDA Benchmark Completed at $(date '+%Y-%m-%d %H:%M:%S')"
echo " Results : $RES_DIR"
echo " Log     : $LOG_FILE"
echo "================================================================="
