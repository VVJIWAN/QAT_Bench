# QAT-Bench: Controlled Comparison of Low-Bit LLM QAT Methods

**EfficientQAT · LR-QAT · BitDistiller** 세 가지 저비트 LLM Quantization-Aware Training(QAT) 기법을 **동일한 데이터·토큰 예산·양자화 격자·하드웨어(NVIDIA RTX 5090 32 GB)** 조건에서 정량 비교하는 벤치마크 코드 및 실측 결과 저장소입니다.

---

## 1. 실험 통제 설계 (Controlled Protocol)

원 논문들은 데이터 규모, 양자화 격자(`INT3-Sym` 대 `NF3-Asym`), 학습 범위 및 인프라가 서로 달라 원문 표만으로 직접 비교할 수 없습니다. 본 벤치마크는 다음 변인을 엄격히 통제합니다.

- **백본 모델**: `meta-llama/Llama-3.2-1B` (`10 runs + Exp-0`), `Qwen/Qwen2.5-1.5B` (`11 runs + Exp-0`)
- **양자화 & 학습 예산**: `group_size=128`, `seqlen=512`, `micro_batch_size=4`, `grad_accum_steps=4` (`eff_batch=16`), `seed=42`, 총 **`8.192M tokens` (`1,000 steps`)**
  - EfficientQAT는 Stage 1 (`2,048 × 512 × 2 ep = 2.097M`) + Stage 2 (`750 steps × 8,192 = 6.144M`) = **`8.241M tokens`** (`+0.6%`)
- **데이터 및 평가셋**:
  - 학습: `DKYoon/SlimPajama-6B` 셔플 스트리밍 샤드 (`calib 128`, `val 128`, `train 16,000`)
  - 평가: `WikiText-2 Test` (`eval_seqlen=2048`) 및 `C4 Val` (`256 × 2048`, 별도 평가셋 / Held-out — 학습 코퍼스에도 C4 도메인이 ~28.7% 포함되므로 순수 OOD가 아닌 분리 평가셋으로 해석)
- **학습률 정책**: 각 논문 공식 대표 LR 고정 (별도 튜닝 배제)
- **공정성 기준 구현 (단일 GPU 순수 PyTorch)**:
  - 세 기법의 본래 메모리·연산 비용을 왜곡 없이 비교하기 위해 DeepSpeed CPU Offload, 8-bit 옵티마이저, Triton 비트 패킹 커널 등 인프라 최적화는 배제하고 단일 GPU 순수 PyTorch FP32 `AdamW(foreach=False)`로 통일했습니다.
  - 메모리 절감을 위한 Chunked CE/CAKLD 및 전 구간 핵심 수식은 원본 구현과 `<1e-5` (FP32) / `<1e-3` (BF16) 수준 등가성을 단위 테스트(`qat_bench/tests/test_equivalence.py`)로 검증했습니다.

---

## 2. 실측 결과 요약 (`NVIDIA GeForce RTX 5090 32 GB`, Linux 환경 스왑 미계측)

> **측정 각주**
> - **EfficientQAT Peak VRAM** (`4.80 GiB` Llama / `6.14 GiB` Qwen)은 `step=0` 진단 평가(`_MinMaxEvalWrapper`)가 포함된 전체 실행 피크입니다. 사전 스모크에서 측정한 순수 Stage 1/2 학습 VRAM 피크는 Llama 기준 `~2.3 GiB`입니다(Qwen 순수 학습 피크 미측정).
> - **BitDistiller 전처리/총시간(`*`)**은 동일 격자·트랙 연속 실행 시 캐시된 AutoClip 또는 `gen_4k.pt`를 재사용한 실측값입니다. 초회 단독 실행 시 AutoClip(`Llama 4.8m`, `Qwen ~10.0m`) 및 Teacher 생성(`Llama 6.7m`, `Qwen ~20.4m`) 시간이 추가됩니다.
> - 두 백본 모두 동일 RTX 5090 GPU에서 실행되었으나, CPU 호스트 환경(Llama `Ryzen 7 7800X3D`, Qwen 공유 `Xeon Platinum`) 차이 및 Qwen 호스트 내부 `±15%` 런타임 지터가 존재하므로, 실제 경과 시간(wall-clock time)을 직접 비교할 때 유의해야 합니다.

### 2.1 `meta-llama/Llama-3.2-1B` (`Exp-0 BF16: WT2 9.7577 / C4 12.7720`)

#### W3 (3-bit)
| 구분 | 실험 ID | 기법 (격자 / 트랙) | Step 0 | 최종 WT2 (↓) | 최종 C4 Val (↓) | 본학습 / 총시간 | Peak VRAM (alloc/res) | Host RAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 동일 격자 | `Exp-1w3` | EfficientQAT (`INT3-Asym`) | 34.95 | **12.486** | **16.089** | 7.9m / **12.4m** | **4.80 / 5.07 GiB** | 12.40 GiB |
| 동일 격자 | `Exp-3w3-asym-raw` | BitDistiller (`INT3-Asym`, raw) | 22.49 | **12.583** | **16.147** | 25.6m / 25.6m\* | 18.38 / 19.12 GiB | 7.94 GiB |
| 동일 격자 | `Exp-3w3-asym-gen` | BitDistiller (`INT3-Asym`, gen) | 22.49 | 13.101 | 16.518 | 25.5m / 32.2m\* | 18.38 / 19.16 GiB | 8.32 GiB |
| 동일 격자 | `Exp-2w3-asym` | LR-QAT (`INT3-Asym`) | 25.59 | 13.287 | 17.245 | 13.8m / 14.4m | 5.72 / 6.51 GiB | **3.51 GiB** |
| 고유 격자 | `Exp-3w3-nf3-gen` | BitDistiller (`NF3-Asym`, gen) | **15.96** | **12.438** | **15.899** | 43.8m / 49.0m\* | 19.28 / 19.98 GiB | 15.33 GiB |
| 고유 격자 | `Exp-2w3-sym` | LR-QAT (`INT3-Sym`) | 51.40 | 14.022 | 18.078 | 13.3m / 13.4m | 5.69 / 6.44 GiB | **3.36 GiB** |

#### W2 (2-bit, `INT2-Asym`)
| 순위 | 실험 ID | 기법 (트랙) | Step 0 | 최종 WT2 (↓) | 최종 C4 Val (↓) | 본학습 / 총시간 | Peak VRAM (alloc/res) | Host RAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `Exp-3w2-raw` | BitDistiller (`raw`) | **2,486** | **24.304** | **27.433** | 25.6m / 25.6m\* | 18.38 / 19.19 GiB | 7.93 GiB |
| 2 | `Exp-2w2` | LR-QAT | 27,077 | **28.113** | 31.654 | 13.8m / 14.1m | 5.72 / 6.52 GiB | **3.50 GiB** |
| 3 | `Exp-3w2-gen` | BitDistiller (`gen`) | **2,486** | 28.433 | **30.708** | 25.6m / 30.4m\* | 18.38 / 19.12 GiB | 15.22 GiB |
| 4 | `Exp-1w2` | EfficientQAT | 151,765 | 35.005 | 36.682 | 7.9m / **12.4m** | **4.80 / 5.07 GiB** | 12.39 GiB |

---

### 2.2 `Qwen/Qwen2.5-1.5B` (`Exp-0 BF16: WT2 9.2708 / C4 13.0489`)

#### W3 (3-bit) — 대칭 6건 + 추가 절제 1건 (`Exp-3w3-nf3-raw`)
| 구분 | 실험 ID | 기법 (격자 / 트랙) | Step 0 | 최종 WT2 (↓) | 최종 C4 Val (↓) | 본학습 / 총시간 | Peak VRAM (alloc/res) | Host RAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 동일 격자 | `Exp-1w3` | EfficientQAT (`INT3-Asym`) | 22.21 | **10.996** | 15.025 | 16.8m / **29.4m** | **6.14 / 6.60 GiB** | 10.87 GiB |
| 동일 격자 | `Exp-3w3-asym-raw` | BitDistiller (`INT3-Asym`, raw) | 14.84 | **11.051** | **14.996** | 48.3m / 48.4m\* | 23.88 / 25.46 GiB | 9.71 GiB |
| 동일 격자 | `Exp-3w3-asym-gen` | BitDistiller (`INT3-Asym`, gen) | 14.84 | 11.248 | 15.217 | 55.6m / 76.1m\* | 23.88 / 25.44 GiB | 10.11 GiB |
| 동일 격자 | `Exp-2w3-asym` | LR-QAT (`INT3-Asym`) | 18.27 | 11.724 | 15.797 | 32.6m / 33.6m | 8.66 / 9.88 GiB | **4.15 GiB** |
| 고유 격자 | `Exp-3w3-nf3-gen` | BitDistiller (`NF3-Asym`, gen) | **12.83** | 10.897 | 14.805 | 62.6m / 74.0m\* | 24.51 / 26.07 GiB | 15.51 GiB |
| 고유 격자 | `Exp-2w3-sym` | LR-QAT (`INT3-Sym`) | 25.54 | 12.393 | 16.438 | 33.4m / 33.5m | 8.62 / 9.83 GiB | **4.04 GiB** |
| 추가 절제 | `Exp-3w3-nf3-raw` | BitDistiller (`NF3-Asym`, raw) | **12.83** | **10.722** | **14.651** | 67.4m / 67.5m\* | 24.51 / 26.08 GiB | 9.71 GiB |

#### W2 (2-bit, `INT2-Asym`)
| 순위 | 실험 ID | 기법 (트랙) | Step 0 | 최종 WT2 (↓) | 최종 C4 Val (↓) | 본학습 / 총시간 | Peak VRAM (alloc/res) | Host RAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `Exp-3w2-raw` | BitDistiller (`raw`) | **1,349** | **19.290** | **23.140** | 51.7m / 51.7m\* | 23.88 / 25.53 GiB | 9.71 GiB |
| 2 | `Exp-3w2-gen` | BitDistiller (`gen`) | **1,349** | 21.603 | 25.429 | 50.4m / 61.4m\* | 23.88 / 25.53 GiB | 15.48 GiB |
| 3 | `Exp-2w2` | LR-QAT | 11,163 | **21.756** | 25.824 | 37.5m / 38.0m | 8.66 / 9.86 GiB | **4.20 GiB** |
| 4 | `Exp-1w2` | EfficientQAT | 1,046,041 | 27.821 | 30.589 | 17.2m / **29.9m** | **6.14 / 6.60 GiB** | 10.87 GiB |

---

## 3. 이종 백본 교차 검증 핵심 결론

1. **W3 동일 격자 vs 고유 격자**: 두 모델 모두 `INT3-Asym` 통제 조건에서는 EfficientQAT와 BitDistiller-raw가 ~0.06~0.10 PPL 이내의 사실상 동급 성능을 보이며, 학습 시간·VRAM 효율은 EfficientQAT가 가장 우수합니다. 반면 `NF3-Asym` 적용 시 BitDistiller가 W3 최저 PPL을 기록합니다.
2. **W2 극한 압축에서의 순위 역전**: W3에서 4위였던 LR-QAT가 W2에서는 두 백본 모두 EfficientQAT를 크게 추월합니다(Llama `-6.892`, Qwen `-6.064`). EfficientQAT Stage 2는 정수 가중치·영점을 동결하고 스케일만 조정하는 반면, LR-QAT는 저랭크 어댑터가 반올림·클리핑을 거쳐 양자화 격자 자체를 이동시킬 수 있는 구조와 일치합니다. W2 최고 정확도는 두 모델 모두 BitDistiller-raw가 달성했습니다.
3. **소형 모델(1B~1.5B)에서의 `raw` 대 `gen` 일관성**: 두 백본 모두 소형 교사 모델의 자체 생성 데이터(`gen_4k`, unique 4-gram `0.618` / `0.635`)보다 고다양성 원문(`raw`, 16k×1ep) 기반 CAKLD 증류가 W3·W2·NF3 전 구간에서 더 낮은 PPL을 달성했습니다. Qwen 추가 절제(`Exp-3w3-nf3-raw`)에서 `10.722 / 14.651`로 `NF3-gen`(`10.897 / 14.805`)까지 앞섰습니다.
4. **메모리 스케일링**: BitDistiller는 Qwen 1.5B에서 `24.51 GiB alloc / 26.08 GiB reserved`를 기록해 단일 24 GB GPU 한계를 실증적으로 확인했으며, LR-QAT는 `8.66 GiB VRAM / 4.20 GiB Host RAM`으로 안정적 균형을 보였습니다.

---

## 4. 저장소 구조 및 실행 방법

```text
QAT_Bench/
├── LICENSE
├── README.md
├── requirements.txt
└── qat_bench/
    ├── configs/                  # common.yaml 및 기법별 하이퍼파라미터
    ├── core/                     # 데이터 샤드, Chunked CE, 평가, 모니터, 공통 학습 루프
    ├── methods/                  # efficientqat / lr_qat / bitdistiller 어댑터
    ├── scripts/                  # prepare_data.py, run_exp.py, summarize.py
    ├── cuda/                     # RTX 5090 CUDA 래퍼 및 일괄 실행 스크립트
    ├── tests/                    # 원 구현 등가성 및 CUDA 래퍼 단위 테스트
    └── artifacts/
        ├── results_cuda_rtx5090/           # Llama-3.2-1B (10 runs + Exp-0 + 요약/그래프)
        └── results_cuda_rtx5090_qwen1.5b/  # Qwen2.5-1.5B (11 runs + Exp-0 + 요약/그래프)
```

### 설치 및 실행 (CUDA 예시)
```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1) 데이터 샤드 생성 및 BF16 Exp-0 기준선 측정
#    (Llama-3.2-1B 같은 gated 모델은 export HF_TOKEN=... 필요)
bash qat_bench/cuda/setup_vast_cuda.sh --backbone Qwen/Qwen2.5-1.5B

# 2) 전체 실험 일괄 실행
bash qat_bench/cuda/run_all_10_cuda.sh --backbone Qwen/Qwen2.5-1.5B --include-nf3-raw

# 3) 단위 테스트
pytest -v qat_bench/cuda/test_cuda_wrapper.py
```

---

## 5. 참고 문헌 및 출처 (Upstream References)

본 벤치마크는 아래 세 원 논문의 알고리즘을 동일 변인 통제 프레임워크 내에 통합 재구현했습니다. 각 원본 저장소의 라이선스 및 기여를 존중합니다.

- **EfficientQAT** (MIT License): Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models* ([ChenMnZ/EfficientQAT](https://github.com/ChenMnZ/EfficientQAT))
- **LR-QAT** (Qualcomm BSD-3-Clause-Clear License): Bondarenko et al., *Low-Rank Quantization-Aware Training for LLMs* ([Qualcomm-AI-research/lr-qat](https://github.com/Qualcomm-AI-research/lr-qat))
- **BitDistiller** (MIT License): Du et al., *BitDistiller: Unleashing the Potential of Sub-4-Bit LLMs via Self-Distillation* ([DD-Du/BitDistiller](https://github.com/DD-Du/BitDistiller))
