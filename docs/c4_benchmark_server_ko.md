# 다른 GPU 서버에서 C4 기반 방법별 비교 실행

이 실행 경로는 **기존 C4 문서로 생성한 결과**에서 AUROC, TPR@FPR 1%, Llama 3.1-8B perplexity를 집계한다. 임의 예제 prompt나 무작위 작은 모델의 결과를 성능 수치로 사용하지 않는다.

사용자 요청에 따라 개발 환경에서는 설치·모델 로딩·테스트·벤치마크를 실행하지 않았다. 아래 새 스크립트는 실행 서버에서 처음 확인해야 하는 상태다. 이전에 통과한 기존 core 테스트가 이 벤치마크 스크립트를 검증한 것은 아니다.

## 1. 비교 범위

| 실행 모델 | 방법 | 설명 |
|---|---|---|
| Qwen2.5-3B | `target` | 워터마크 없는 단독 생성; null 및 품질 기준 |
| Qwen2.5-3B | `textseal` | 레포의 TextSeal 논문 방식 이식 구현; 두 키 routing |
| Qwen2.5-3B | `target_gumbel` | draft 없는 현재 single-key 기준선 |
| Qwen2.5-3B + draft 1.5B | `speculative` | 워터마크 없는 speculative 기준선 |
| Qwen2.5-3B + draft 1.5B | `speculative_gumbel` | 현재 제안 구현 |
| Qwen2.5-1.5B | `target`, `textseal`, `target_gumbel` | 작은 모델 단독 비교; draft 로드 안 함 |

`target`과 `speculative`는 워터마크 없는 생성이므로 결과표의 AUROC/TPR은 비워 둔다. 해당 행도 PPL과 생성 통계는 제공한다. 워터마크 방법들은 같은 크기의 `target` null에 대해 각 방법의 검출기를 적용해 비교한다.

single-key `target_gumbel`은 실제 사용한 B 키의 `score_b`로 평가하고, `speculative_gumbel`은 기존 A/B `combined_score`로 평가한다. 각 점수에 동일한 규칙의 별도 calibration을 적용한다. B 키만 쓴 기준선에 불필요한 A 키 점수를 섞어 성능을 떨어뜨리지 않는다.

**논문 방법 비교와 논문 결과 재현은 구분한다.** 여기서 TextSeal은 `watermark/textseal/textseal.py`를 호출한 `MarkLLM TextSeal port`다. 원 저자의 공식 실행기를 그대로 실행한 것은 아니다. 원 TextSeal 논문은 ELI5, 다른 생성 모델 및 검출 설정을 사용하므로 이 C4/Qwen2.5 비교 수치를 논문 표의 직접 재현이라고 쓰지 않는다. 공식 구현은 [facebookresearch/textseal](https://github.com/facebookresearch/textseal), 방법 설명은 [TextSeal 논문](https://arxiv.org/html/2605.12456v1)을 참고한다.

이 실행 경로의 통제 조건은 다음과 같다.

- 실제 소스: 레포 `dataset/c4/processed_c4.json`, 현재 10,222행. 공식 validation split이라고 가정하지 않는다.
- 저장된 `prompt`를 그대로 이어 쓰는 작업. `natural_text` 정답 부분은 생성 입력에 넣지 않는다.
- base 모델 두 크기를 사용한다. Instruct 모델로 바꾸면 별도 output으로 다시 비교하고 작업 설정 차이를 표기한다.
- 정규화된 정확히 같은 prompt를 제거하고, seed=2027로 무작위 분할한다. 문서 의미의 근접 중복 제거까지 수행한 것은 아니다.
- calibration 1,000 prompt + test 1,000 prompt. 원본과 split 파일의 SHA256을 저장한다.
- temperature=0.8, top-p=0.9, 최대 생성 256토큰, watermark context=4, draft block=4.
- EOS를 유지한다. 256토큰 미만 생성물을 길이 256 결과처럼 처리하지 않는다.
- TextSeal key-A routing 확률=0.5. 현재 이식 구현의 기본 검출 방식(v2 중복 제외, target 모델의 entropy weighting)을 사용한다.
- 키/키 쌍은 방법별 고정 연구 키. 각 prompt에 하나의 문서를 생성하고 seed 반복을 독립 문서처럼 추가하지 않는다.

현재 TextSeal 검출기는 continuation의 처음 `ngram+1`개 이후를, keyed 검출기는 처음 `context_width`개 이후를 채점한다. 이 차이, 난수 backend, 반복 문맥 처리, 검출 점수 정규화의 차이는 기존 구현을 보존하며 문서에 명시한다. 검출력은 서로 다른 raw score를 직접 비교하지 않고 각 detector의 AUROC/오탐률 기준으로 비교한다.

## 2. 실행 서버 준비

수정한 파일까지 서버의 같은 레포에 복사하거나 커밋 후 가져온다. **현재 변경을 커밋·push하지 않았다면 기존 원격 main에서 `git pull`만 해서는 새 스크립트가 생기지 않는다.**

실행 서버에서:

```bash
cd /path/to/MarkLLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CUDA 12.1 wheel을 사용할 수 있는 드라이버인 경우의 예시.
# 서버 환경에 맞는 PyTorch wheel로 설치한다.
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-benchmark.txt

export HF_HOME=/path/to/writable/huggingface-cache
# 위 경로는 실제 쓰기 가능한 디스크 경로로 바꾼다.
huggingface-cli login
```

PPL용 `meta-llama/Llama-3.1-8B`는 Hugging Face 계정에서 모델 접근 권한을 받아야 한다. [모델 페이지](https://huggingface.co/meta-llama/Llama-3.1-8B)

BF16이 지원되지 않는 GPU에서는 아래 wrapper에 `BENCH_DTYPE=float16`을 전달한다. 생성과 PPL은 별도 프로세스라 두 Qwen과 Llama를 동시에 올리지 않는다. 그래도 Llama 8B 가중치와 실행 여유 메모리가 들어갈 GPU가 필요하다. GPU 메모리가 부족하면 PPL을 더 큰 GPU 서버에서 같은 생성 결과로 실행한다. 다른 평가 모델로 조용히 대체하지 않는다.

## 3. 본 실험 전체 명령

설치 후 GPU 서버의 레포 root에서:

```bash
bash scripts/run_c4_benchmark.sh
```

이 명령은 다음을 차례로 수행한다.

1. 기존 C4에서 calibration/test를 분리하고 고정.
2. 3B의 다섯 방법 생성.
3. 1.5B의 세 방법 생성.
4. Qwen 생성 프로세스 종료 후 Llama 3.1-8B로 test 출력의 PPL 계산.
5. 방법별 검출 지표와 PPL을 하나의 비교표로 집계.

기본 설정에서는 calibration null 2,000개와 test 출력 8,000개, 총 10,000개를 생성한다. 실행 시간은 이 개발 환경에서 측정하지 않았으므로 예상 시간을 제시하지 않는다.

두 GPU에 target/draft를 나누려면:

```bash
BENCH_DEVICE=cuda:0 BENCH_DRAFT_DEVICE=cuda:1 \
  bash scripts/run_c4_benchmark.sh
```

출력 위치나 개수를 바꾸려면:

```bash
BENCH_ROOT=outputs/c4_run2 \
BENCH_CALIBRATION_SIZE=1000 BENCH_TEST_SIZE=1000 \
  bash scripts/run_c4_benchmark.sh
```

서버에서 먼저 소규모 실행을 하고 싶다면 **같은 C4**로 별도 폴더에서 실행한다. 이는 동작 확인용이며 본 실험 결과로 사용하지 않는다.

```bash
BENCH_ROOT=outputs/c4_pilot \
BENCH_CALIBRATION_SIZE=100 BENCH_TEST_SIZE=20 \
  bash scripts/run_c4_benchmark.sh
```

1% 임계값의 order statistic을 만들 수 있는 최소한의 표본과 신뢰할 수 있는 1% 꼬리 검증은 다르다. 본 실험도 FP 개수와 신뢰구간을 함께 봐야 한다.

## 4. 단계별 실행

아래는 wrapper 대신 각 단계를 독립적으로 실행하는 명령이다.

### 데이터 고정

```bash
python -m examples.prepare_watermark_benchmark \
  --source dataset/c4/processed_c4.json \
  --calibration-size 1000 --test-size 1000 --seed 2027 \
  --output outputs/c4_benchmark/data
```

이미 만든 데이터 폴더에는 다시 준비 명령을 실행하지 않는다. frozen split을 모든 방법에 재사용한다. wrapper는 manifest가 있으면 이 단계를 건너뛴다. 분할 크기를 바꾸려면 새 `BENCH_ROOT`를 사용한다.

### 3B 단독 및 3B+1.5B 생성

```bash
python -m examples.run_watermark_benchmark \
  --data outputs/c4_benchmark/data --output outputs/c4_benchmark/qwen3b \
  --target-model Qwen/Qwen2.5-3B --draft-model Qwen/Qwen2.5-1.5B \
  --methods target textseal target_gumbel speculative speculative_gumbel \
  --target-device cuda:0 --dtype bfloat16 \
  --max-new-tokens 256 --score-lengths 128 256 \
  --temperature 0.8 --top-p 0.9 --context-width 4 --block-size 4 --seed 42
```

calibration에서는 `target` null만 생성한다. test에서 지정한 모든 방법을 생성한다. null에도 해당 방법의 검출기를 적용하여 점수를 저장한다.

### 1.5B 단독 생성

```bash
python -m examples.run_watermark_benchmark \
  --data outputs/c4_benchmark/data --output outputs/c4_benchmark/qwen1p5b \
  --target-model Qwen/Qwen2.5-1.5B \
  --methods target textseal target_gumbel \
  --target-device cuda:0 --dtype bfloat16 \
  --max-new-tokens 256 --score-lengths 128 256 \
  --temperature 0.8 --top-p 0.9 --context-width 4 --block-size 4 --seed 42
```

`--methods`에 speculative 모드가 없으므로 draft 모델을 로드하지 않는다. 비교 설정·코드·환경 버전이 바뀌면 기존 폴더에 이어 쓰지 않고 오류로 중단한다. 같은 조건의 명령은 완료된 문서 파일을 건너뛴다. 모델 revision은 실행 시 기록되며, 장기 재현에는 `--target-revision`/`--draft-revision`에 정확한 commit을 지정한다. 로컬 모델 폴더를 쓰면 내용 자체를 별도로 고정해야 한다.

### Llama PPL

```bash
python -m examples.score_watermark_ppl \
  --runs outputs/c4_benchmark/qwen3b outputs/c4_benchmark/qwen1p5b \
  --judge-model meta-llama/Llama-3.1-8B \
  --device cuda:0 --dtype bfloat16 --length full
```

생성 token IDs를 Llama에 직접 넣지 않는다. special token을 제외한 저장 텍스트를 Llama tokenizer로 재인코딩하고 BOS 하나를 앞에 붙인다. continuation 토큰만 채점한다. sliding window의 기본 크기는 1024, stride는 512이며 각 토큰의 NLL을 한 번만 합산한다.

corpus PPL = `exp(모든 문서의 NLL 합 / 채점한 모든 Llama 토큰 수)`다. 문서별 PPL의 산술평균이 아니다. 빈 출력은 별도 개수로 보고한다. PPL은 문장 유창성의 보조 지표이며 답변 사실성 평가를 대체하지 않는다.

### 비교표 생성

```bash
python -m examples.summarize_watermark_benchmark \
  --runs outputs/c4_benchmark/qwen3b outputs/c4_benchmark/qwen1p5b \
  --length full --alpha 0.01 \
  --output outputs/c4_benchmark/comparison_full
```

생성이나 PPL 파일이 누락되면 완성된 결과처럼 집계하지 않고 중단한다. Llama 접근/OOM 문제로 먼저 검출 결과만 보고 싶다면 집계 명령에 `--skip-ppl`을 붙인다. 이 경우 PPL은 비어 있으며 세 지표가 모두 완료되었다고 해석하면 안 된다.

## 5. 결과 읽는 법

```text
outputs/c4_benchmark/
  data/manifest.json                 # 원본 hash와 분할 정보
  data/calibration.jsonl
  data/test.jsonl
  qwen3b/manifest.json                # 생성 조건과 코드 hash
  qwen3b/runtime.json                 # 실행 환경과 모델 revision
  qwen3b/records/calibration/*.json   # null만
  qwen3b/records/test/*.json          # 방법별 생성 IDs/텍스트/검출 점수
  qwen3b/quality_full/*.json          # 문서별 Llama NLL/PPL
  qwen1p5b/...                        # 같은 구조
  comparison_full/summary.csv        # 표/논문용 수치
  comparison_full/summary.json       # 임계값, 신뢰구간, 집계 조건 포함
  comparison_full/summary.md         # 바로 읽을 수 있는 비교표
```

| 열 | 의미 |
|---|---|
| `auroc` | test WM/null 점수의 AUROC |
| `roc_tpr_at_fpr` | test ROC에서 FPR≤0.01인 실제 지점 중 최대 TPR; tie 사이 보간 없음 |
| `calibrated_tpr` | 별도 calibration 임계값을 고정한 뒤 test WM에서 측정한 TPR |
| `heldout_fpr` | 같은 임계값에서 test null의 실제 오탐률 |
| `corpus_ppl` | Llama 3.1-8B corpus perplexity |
| `wm_n`, `null_n`, `calibration_n` | 각 검출 지표에 실제로 쓰인 문서 수 |
| `false_positives` | test null에서 발생한 실제 FP 개수 |
| `heldout_fpr_ci95` | 이항 Wilson 95% 구간; 문맥/데이터 의존성까지 모델링하지 않음 |
| `accepted_per_proposed` | 전체 제안 중 실제 수용 토큰 비율 |
| `accepted_per_tested` | 실제 수용 검사를 받은 토큰 중 수용 비율 |
| `generation_tokens_per_second` | 생성 토큰 합 / 생성 시간 합; 검출·PPL 시간 제외 |

TPR@FPR 1%와 calibration 기반 TPR은 다른 수치다. test ROC의 operating point는 비교용이고, 실제 임계값 운용을 보여주려면 `calibrated_tpr`와 `heldout_fpr`를 함께 보고한다. calibration 임계값은 `ceil((n+1)*(1-alpha))`번째 null score이며 strict `>`로 판정한다. 조건부 보장은 모집단 일치/교환가능성에 의존하며 데이터만 있다고 자동 보장되지 않는다.

## 6. 길이를 통제한 추가 비교

전체 출력 결과는 EOS 길이 차이를 포함한다. 추가로 128 생성 토큰에 도달한 출력들의 앞부분만 비교할 수 있다.

```bash
python -m examples.score_watermark_ppl \
  --runs outputs/c4_benchmark/qwen3b outputs/c4_benchmark/qwen1p5b \
  --judge-model meta-llama/Llama-3.1-8B \
  --device cuda:0 --dtype bfloat16 --length 128

python -m examples.summarize_watermark_benchmark \
  --runs outputs/c4_benchmark/qwen3b outputs/c4_benchmark/qwen1p5b \
  --length 128 --alpha 0.01 \
  --output outputs/c4_benchmark/comparison_128
```

짧은 출력은 제외되고 `length_available`에 도달 개수가 기록된다. 클래스/방법별로 길이 조건을 만족하는 문서 집합이 달라질 수 있으므로 이 표는 길이 도달 조건부 결과다. 도달률을 함께 제시하고 유리한 길이만 골라 보고하지 않는다. 128토큰 calibration을 새로 수행하며 full-length 임계값을 재사용하지 않는다. 길이 256도 동일한 방식으로 실행할 수 있다.

## 7. 원 논문과 비교했다고 쓸 수 있는 범위

보고서에는 다음처럼 쓴다.

> 동일한 C4 prompt split과 Qwen2.5 생성 조건에서 MarkLLM에 이식된 TextSeal 방식과 SpeculativeGumbel을 비교하였다. TextSeal은 두 키 routing과 해당 이식 구현의 global detector를 사용하였다. 이는 원 논문의 ELI5/모델 설정 및 공식 코드 실행 결과를 완전히 재현한 실험은 아니다.

정확한 원 논문 재현이 필요하면 공식 코드의 특정 commit, 논문 dataset split/추출 규칙, 생성·proxy 모델, window, routing 확률 및 detector 설정을 별도로 고정해야 한다. 현재 실행기는 C4 기반 통제 비교를 완성하는 범위이며 ELI5를 사용했다고 표기하지 않는다. 학습 데이터 중복/오염까지 이 실험으로 배제했다고 주장하지 않는다.
