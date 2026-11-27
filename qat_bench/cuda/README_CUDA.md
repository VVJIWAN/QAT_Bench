# Vast.ai RTX 5090 (CUDA) 실행 가이드

기존 Mac MPS용 코드(`core/`, `methods/`, `scripts/`)는 **한 줄도 수정하지 않고** `qat_bench/cuda/` 래퍼만 추가하여 Vast.ai RTX 5090(32 GB)에서 그대로 실행할 수 있도록 구성했습니다.

---

## 1. Vast.ai 인스턴스 선택 체크리스트
- **GPU**: `RTX 5090 (32 GB VRAM)` × 1장
- **템플릿 이미지**: **CUDA 12.8 이상 + PyTorch 2.7 이상** (`sm_120` 아키텍처 필수; 구버전 CUDA 12.1/12.4 이미지는 5090 커널 오류 발생)
- **디스크**: `40~50 GB` 이상 권장

---

## 2. Mac에서 코드 패키징 (`artifacts/` 제외!)
Mac에서 생성한 데이터/로그/결과가 섞이지 않도록 `artifacts/`를 빼고 압축해 업로드합니다:

```bash
cd /path/to/QAT_Bench
tar --exclude='qat_bench/artifacts' --exclude='**/__pycache__' --exclude='**/.pytest_cache' \
  -czf /tmp/qat_bench_cuda.tar.gz qat_bench
```

Vast.ai 서버에 업로드 후 압축 해제 (예: `/workspace`):

```bash
cd /workspace
tar -xzf qat_bench_cuda.tar.gz
```

---

## 3. Vast.ai 서버에서 실행 (딱 2단계)

먼저 gated 모델(`meta-llama/Llama-3.2-1B`) 다운로드용 HF 토큰을 지정합니다:

```bash
export HF_TOKEN="hf_여기에_본인_토큰"
```

### ① 환경 점검 · 의존성 설치 · 데이터/Exp-0 준비 (~2분)
```bash
bash /workspace/qat_bench/cuda/setup_vast_cuda.sh
```
- 기존 CUDA PyTorch를 덮어쓰지 않고 `transformers==4.46.3` 등 필요한 패키지만 설치합니다.
- CUDA BF16 연산 확인, `test_cuda_wrapper.py` 통과, `SlimPajama/WikiText-2/C4` 샤드 생성 및 CUDA `Exp-0` 기준선 PPL 측정까지 자동 완료합니다.

### ② 본 실험 일괄 실행
- **전체 10개 런 풀 매트릭스 (~3.5 ~ 5.5시간 예상)**:
```bash
bash /workspace/qat_bench/cuda/run_all_10_cuda.sh
```
- **선발대 3개 런만 먼저 (~1 ~ 1.5시간 예상)**:
```bash
bash /workspace/qat_bench/cuda/run_all_10_cuda.sh --vanguard-only
```
- 각 런 완료 시 `qat_bench/artifacts/results/<run_id>.json`에 **VRAM peak(`peak_vram_alloc_gb`, `peak_vram_reserved_gb`)·호스트 RAM·시간·PPL**이 자동 기록되며, 이미 끝난 런은 자동 `[SKIP]`되므로 중단 후 재실행해도 이어집니다.

---

## 4. 결과 다운로드
실행 완료 후 `/workspace/qat_bench/artifacts/results/` 안의 `*.json`, `summary.md`, `summary.csv`, `*.png`를 내려받으시면 됩니다.

> **주의**: Mac M6 측정치와 RTX 5090 측정치는 하드웨어가 다르므로, 시간·메모리 비교표에는 반드시 동일 하드웨어 결과만 사용하세요.
