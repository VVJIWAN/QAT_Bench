#!/usr/bin/env bash
set -euo pipefail

BACKBONE="${BACKBONE:-meta-llama/Llama-3.2-1B}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backbone)
      BACKBONE="${2:?Missing value for --backbone}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash setup_vast_cuda.sh [--backbone <hf_model_id>]"
      echo "  default backbone: meta-llama/Llama-3.2-1B"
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

mkdir -p "$HF_HOME" "$ROOT/artifacts/logs" "$ROOT/artifacts/results"

echo "================================================================="
echo " Vast.ai CUDA Setup & Verification for qat_bench"
echo " BACKBONE  : $BACKBONE"
echo " REPO_ROOT : $REPO_ROOT"
echo " HF_HOME   : $HF_HOME"
echo "================================================================="

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "[ERROR] nvidia-smi not found. Are you on a GPU instance?" >&2
  exit 1
fi

echo ""
echo "[1/4] Checking PyTorch CUDA & BF16 kernel support..."
"$PY" -c '
import sys, torch
if not torch.cuda.is_available():
    print("[ERROR] torch.cuda.is_available() == False", file=sys.stderr)
    sys.exit(1)
p = torch.cuda.get_device_properties(0)
cap = f"sm_{p.major}{p.minor}"
print(f"torch={torch.__version__} cuda={torch.version.cuda} gpu={p.name} cap={cap} vram={p.total_memory/(1024**3):.2f} GiB")
if p.major >= 12 and p.minor >= 0:
    major_t, minor_t = (int(x) for x in torch.__version__.split(".")[:2])
    if (major_t, minor_t) < (2, 7):
        print("[WARN] RTX 5090 (sm_120) typically requires PyTorch >= 2.7 + CUDA 12.8.", file=sys.stderr)
x = torch.randn(4, 128, 256, device="cuda", dtype=torch.bfloat16)
w = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
y = torch.nn.functional.linear(x, w)
torch.cuda.synchronize()
print("CUDA BF16 matmul smoke test: PASS", y.shape, y.dtype)
'

echo ""
echo "[2/4] Installing Python dependencies (keeping pre-installed CUDA torch intact)..."
"$PY" -m pip install -q \
  "transformers==4.46.3" \
  "datasets==3.6.0" \
  "accelerate==1.5.2" \
  "huggingface-hub==0.36.2" \
  "tokenizers==0.20.3" \
  "safetensors>=0.4.5" \
  "sentencepiece>=0.2.0" \
  "protobuf>=4.25.0" \
  "zstandard>=0.22.0" \
  "scipy>=1.11.0" \
  "psutil>=5.9.0" \
  "pyyaml>=6.0" \
  "matplotlib>=3.8.0" \
  "pytest>=8.0.0" \
  "tqdm>=4.66.0"

if [[ "$BACKBONE" == meta-llama/* && -z "${HF_TOKEN:-}" ]]; then
  echo ""
  echo "[WARN] HF_TOKEN is not set. $BACKBONE is gated; export HF_TOKEN=hf_... before downloading."
fi

echo ""
echo "[3/4] Running unit tests..."
"$PY" -m pytest -v "$ROOT/cuda/test_cuda_wrapper.py"
if [[ -d "$REPO_ROOT/EfficientQAT" && -d "$REPO_ROOT/lr-qat" && -d "$REPO_ROOT/BitDistiller" ]]; then
  "$PY" -m pytest -v "$ROOT/tests/test_equivalence.py"
else
  echo "[INFO] Upstream reference repos not present; skipping Category A repo comparison tests."
fi

echo ""
echo "[4/4] Preparing SlimPajama/WikiText-2/C4 shards & Exp-0 BF16 baseline on CUDA..."
"$PY" "$ROOT/scripts/prepare_data.py" --backbone "$BACKBONE" --device cuda

echo ""
echo "Setup complete! Next run:"
echo "  BACKBONE=\"$BACKBONE\" bash $ROOT/cuda/run_all_10_cuda.sh"
