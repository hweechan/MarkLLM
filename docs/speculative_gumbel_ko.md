# SpeculativeGumbel 실험 구현

## 범위와 실행 환경

별도 `watermark/speculative_gumbel/` 모듈과 `examples/speculative_gumbel.py`를 제공한다.
KGW/BranchKGW 또는 기존 EXPGumbel/TextSeal은 변경하지 않는다. batch=1, decoder-only
causal LM, 같은 tokenizer ID 체계, DynamicCache 또는 GPT-2 legacy tuple cache를 지원한다.
설치된 PyTorch 2.5.1+cu121 / Transformers 4.46.3에서 오프라인 검증했다.
임의 버전/모델의 cache API 호환성을 주장하지 않는다. Static/sliding cache는 지원하지 않는다.
Qwen2.5 기본 모델은 실제 다운로드/실행하지 않았다.

## 선행 절차와 수정 이유

- [Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html):
  단일 draft 경로, 순차 확률 수용, 첫 거절의 잔여 분포, 전부 수용 후 bonus.
- [SynthID-Text, Nature 2024](https://www.nature.com/articles/s41586-024-08025-4):
  반복 문맥의 난수 재사용이 비왜곡 보장에 영향을 주고, 반복 문맥 masking이 필요함을 참고했다.
- [TextSeal 원본](https://github.com/facebookresearch/textseal) 및 저장소
  `watermark/textseal/textseal.py`, `NOTICE`를 검토했다. Apache-2.0 구현의
  13-bit 출력/선형 weighted-context 해시는 이 실험의 이상적 독립 난수와 동일시할 수 없다.
  코드 복사/수정 없이 새 backend를 작성했다. 기존 저작권/NOTICE는 그대로 유지한다.

A/B를 분리하는 것만으로 충분하지 않다. 이미 관측한 A(context)를 재사용하면
조건부 proposal 분포가 q라는 전제가 깨진다. 특히 **거절 뒤 버린 speculative suffix도
난수 조회 이력에 남는다**. 구현은 A/B별 조회 문맥 집합을 유지하고 첫 조회에만 keyed
Gumbel을 적용한다. 이후 같은 도메인의 같은 문맥에는 일반 categorical RNG를 사용한다.
짧은 초기 문맥도 일반 RNG를 사용한다. 조회 집합은 cache rollback 때 되돌리지 않는다.
검출은 이 숨겨진 조회 이력을 알 수 없으므로 실제 watermark 적용 토큰 수를 주장하지 않는다.

## 수학적 보장의 정확한 범위

온도와 nucleus 처리를 마친 정규화 분포를 p, q라 한다. 새로운 독립 A 벡터에서
`argmax(log(q) - log(-log(U_A)))`는 q를 따른다. 수용 RNG는 A/B와 독립이다.
각 토큰 y의 수용 기여는 `min(p(y), q(y))`, 거절 후 기여는
`max(p(y)-q(y), 0)`이므로 합은 p(y)이다. 전부 수용한 뒤 bonus도 p를 따른다.
이것은 logits bias의 유무에 근거한 주장이 아니다.

**이상적 모델:** 각 (도메인, 문맥, 어휘 ID)의 U가 독립 연속 Uniform이며, 일반 RNG와
수용 RNG도 독립이라고 가정한다. 미조회 벡터만 사용하고, 재조회는 독립 ordinary RNG로
대체하면 adaptive query 이력에도 조건부 q/B 분포가 맞는다. 위 identity와 조건부 확률의
곱으로 한 출력의 전체 autoregressive 시퀀스 분포가 target과 같다. EOS/길이 제한은
그 target 과정에 동일한 stopping rule을 적용한 분포이다. 폐기된 조회까지 burn해야
이 논증이 성립한다. 단순히 검출 시 반복을 제외하는 것만으로는 부족하다.

**실제 구현:** HMAC-SHA256으로 master key에서 A/B를 분리하고 문맥마다 256-bit subkey를
얻는다. [RFC 8439](https://datatracker.ietf.org/doc/rfc8439/) ChaCha20 block stream에서
각 vocabulary ID에 서로 겹치지 않는 두 32-bit word를 배정하고 52-bit midpoint U로 변환한다.
고정 zero nonce는 서로 다른 문맥/domain subkey 아래에서 사용한다. 구현은 RFC block test
vector와 CPU scalar/tensor 경로의 동일성을 검사한다. HMAC/ChaCha를 pseudorandom function으로
보는 표준 계산적 가정에 의존하며, 이상적 연속 난수의 정보이론적 보장과 같지는 않다.
유한 key/정밀도, PRNG, Gumbel argmax tie, 처리된 logits 오차도 존재한다.
따라서 실제 코드의 무조건적인 exact distribution 주장은 하지 않는다. 이 직접 구현은
별도 보안 감사를 받지 않았다. 빈도 테스트는 큰 구현 오류를 찾는 검사이며 증명이 아니다.

**키 재사용:** 고정 키 조건부로 keyed Gumbel은 결정적이다. 랜덤 키/랜덤 함수에 대한 평균과
고정 키 조건부 분포를 혼동하면 안 된다. burn 집합은 각 출력마다 새로 만든다.
동일 키를 여러 출력에 재사용하면 각 출력의 이상적 주변분포 보장과 달리 출력들 사이의
joint independence/target product distribution은 보장하지 않는다. 독립 출력 실험은
독립 master key를 사용한다. 같은 key에서 generation seed만 바꾼 결과를 독립 watermark
반복으로 집계하지 않는다. target_gumbel은 반복/짧은 문맥 fallback이 없으면 seed와 무관하다.

## PRF 재현성과 비용

문맥은 정확한 마지막 `context_width` token IDs이며 tokenizer/text 재인코딩을 거치지 않는다.
master key는 UTF-8 문자열, domain/version, 문맥 ID의 unsigned 8-byte little-endian 인코딩,
ChaCha의 little-endian key words 및 32-bit modular arithmetic, 52-bit midpoint 변환이
재현성 계약이다. CPU scalar와 tensor 구현을 RFC test vector 및 block 비교로 검증한다.
CUDA가 있을 때 CPU/CUDA U의 동일값 테스트도 수행한다. 다른 backend는 검증하지 않았다.
Gumbel 로그의 장치별 rounding은 동점 근처에서 선택을 바꿀 수 있다.
detector는 선택된 ID가 속한 ChaCha block만 CPU에서 계산한다.

생성은 모델 장치에서 O(V) stream을 만들며 V² 테이블이나 CPU 전체 어휘 벡터 전송은 없다.
GPU로 옮기는 것은 문맥별 8개 key word뿐이다. CUDA에서는 torch.compile로 ChaCha tensor
연산을 결합하며 첫 warmup에 compile 비용이 발생한다. `--warmup 0`은 compile을 생성 시간에
포함할 수 있으므로 속도 비교에 사용하지 않는다. CUDA compile 경로의 실제 실행/속도는
이 CPU 환경에서 검증하지 못했다. 기존 TextSeal/EXPGumbel 키와 호환되지 않는다.

## 샘플링과 cache

K=4는 길이 4의 단일 경로이다. p/q 모두 float64 temperature scaling 후 stable descending
nucleus truncation, softmax를 적용한다. q는 실제 proposal에 사용한 tensor 그대로 저장한다.
CLI는 padded model vocabulary에서 tokenizer ID 범위만 사용한다. 따라서 명시한 target
분포는 **tokenizer vocabulary에 제한된**, temperature/top-p 처리 분포이다.
반복 penalty나 HF generation-config의 다른 sampler processor는 적용하지 않는다.

확정 prefix를 최초 한 번 prefill한다. 각 wrapper는 cache가 전체 입력 prefix를 포함하고
next_logits가 그 다음 토큰을 예측하는 invariant를 유지한다. target에 K개를 한 번 append하고,
p[0]은 이전 next_logits, p[j>0]는 새 logits[j-1], bonus는 logits[K-1]에서 얻는다.
첫 거절 j에서는 두 cache를 prefix+j로 crop하고 replacement를 append한다. 전부 수용하면
bonus를 append한다. correction/bonus 반영에는 추가 target forward가 하나 필요하다.
따라서 최적화된 pending-token 구현보다 느릴 수 있으나 전체 prompt 재계산은 하지 않는다.
GPU 간에는 q를 target 장치로 옮긴다. 모델은 eval(), 생성은 inference_mode()이다.

q(x)=0인 proposal은 오류다. p(x)=0이면 거절한다. 잔여 질량은 float64 positive-part로
계산하고 0/비유한 질량은 예외로 처리한다. 임의 p fallback은 없다. draft는 첫 EOS에서
제안을 멈추며, EOS가 거절되면 replacement를 따른다. 남은 예산까지만 proposal하고
예산이 없으면 bonus를 생성하지 않는다. 종료 뒤 추가 출력은 없다.

## 검출과 calibration

`detect_token_ids(generated_ids, prompt_ids, Options(...))` 또는 runner의 동명 메서드를 사용한다.
prompt는 문맥에만 포함한다. prompt가 없으면 최초 context_width개를 채점하지 않는다.
관측 출력에서 처음 나타난 문맥만 채점한다. `-log(1-U_A)`, `-log(1-U_B)`의 토큰 점수와
각 평균, 두 평균의 단순 평균 combined_score, 유효 수, 반복/초기 문맥 제외 수를 반환한다.
A/B 중 실제 경로가 무엇인지 가정하지 않는다. burn된 숨은 proposal 문맥은 알 수 없으므로
watermark evidence가 약해질 수 있다. 경로 선택에 따른 evidence 분포도 별도 검증이 필요하다.

기본 `is_watermarked=None`, `p_value=None`이다. KGW z=4, Gamma 근사 또는 이론 p-value를
붙이지 않았다. `calibrate()`는 독립 null document score의 split-conformal order statistic을
사용한다. `ceil((n+1)(1-alpha))`번째 순서통계량을 **초과**할 때 판정한다. rank가 n보다
크면 데이터 부족 오류다. 보장은 calibration/test null 점수의 exchangeability에 의존한다.
낮은 FPR을 실증 검증했다는 의미가 아니다. 별도 held-out null 평가에서 FP/전체 수와
이항 신뢰구간을 보고해야 한다. 0 FP라고 FPR=0을 주장하면 안 된다.

길이, 모델, 언어, prompt 분포, key 정책, width가 맞는 calibration을 사용해야 한다.
CLI는 PRF version/width만 자동 검증하며 나머지 모집단 일치는 실험자의 책임이다.
고정 길이별 점수는 제공하지만 전체 길이 threshold를 짧은 길이에 재사용하지 않는다.
키가 다른 null 점수를 독립 문서인 것처럼 복제하지 않는다. CLI null 기준선은 seed별 한 번만
실행하며 여러 key에 중복 출력하지 않는다.

## 실행

저장소 root에서 실행한다. 이 환경에서는 `python` shim이 깨져 있어 `.venv/bin/python`을 쓴다.
서버의 기존 환경을 사용할 때는 Python 경로만 바꾼다. 재현 환경은 torch 2.5.1,
transformers 4.46.3 및 해당 HF tokenizer 의존성이 설치되어 있어야 한다.
`HF_HOME`은 쓰기 가능한 실제 서버 경로로 지정한다. 아래 실제 모델 명령은 다운로드를
유발할 수 있으며 이번 작업에서는 자동 실행하지 않았다.

오프라인 테스트와 짧은 smoke:

```bash
HF_HOME=/tmp/markllm-hf .venv/bin/python -m unittest discover -s tests -p 'test_speculative_gumbel.py' -v
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --tiny --compare --max-new-tokens 12 --output results/spec-smoke.json
```

서버 실제 모델 smoke 및 기본 실험:

```bash
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --device cuda:0 --dtype bfloat16 --prompt 'Explain why the sky is blue.' \
  --prompt-format chat --max-new-tokens 16 --warmup 1 --compare \
  --output results/qwen-smoke.json

HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --target-model Qwen/Qwen2.5-3B-Instruct --draft-model Qwen/Qwen2.5-1.5B-Instruct \
  --device cuda:0 --draft-device cuda:0 --dtype bfloat16 \
  --prompt 'Explain the difference between weather and climate.' --prompt-format chat \
  --block-size 4 --max-new-tokens 256 --temperature 0.8 --top-p 0.95 \
  --seed 42 --master-key experiment-001 --context-width 4 --compare \
  --warmup 1 --fixed-lengths 32 64 128 256 --output results/qwen-compare.json
```

여러 prompt/독립 key 비교 (JSON 예제 파일 생성 포함):

```bash
mkdir -p results
cat > results/prompts.json <<'JSON'
["Explain photosynthesis.", "Describe how a compiler works.", "Write a short story about a lighthouse."]
JSON
cat > results/keys.json <<'JSON'
["independent-key-001", "independent-key-002", "independent-key-003", "independent-key-004"]
JSON
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --prompt-file results/prompts.json --keys-file results/keys.json --compare \
  --device cuda:0 --dtype bfloat16 --block-size 4 --max-new-tokens 256 \
  --temperature 0.8 --top-p 0.95 --seed 42 --context-width 4 --warmup 1 \
  --output results/multi-key-comparison.json
```

이 작은 예제는 FPR 평가용 데이터가 아니다. 실제 연구에서는 키를 난수로 독립 생성하고
더 많은 prompt, keys 및 독립 null calibration/evaluation split을 사용한다.
`--seeds 41 42 43`은 일반 RNG variation이며 key 독립성의 대체 수단이 아니다.
`--prompt-format raw`, `--target-revision COMMIT`, `--draft-revision COMMIT`도 지원한다.

독립 null split을 준비한 뒤 calibration과 별도 evaluation:

```bash
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --mode target --prompt-file calibration-prompts.json --max-new-tokens 256 \
  --master-key experiment-001 --output results/null-calibration.json
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --calibrate-from results/null-calibration.json --alpha 0.01 \
  --context-width 4 --output results/threshold.json
HF_HOME=/tmp/markllm-hf .venv/bin/python -m examples.speculative_gumbel \
  --compare --prompt-file heldout-prompts.json --max-new-tokens 256 \
  --master-key experiment-001 --calibration results/threshold.json \
  --output results/heldout.json
```

alpha=.01에는 적어도 99개 nonempty null scores가 있어야 유한 threshold를 만들 수 있다.
이는 낮은 FPR의 충분한 검증 표본 수라는 뜻이 아니다. calibration/evaluation 파일의 중복과
독립성은 호출자가 관리한다. master key는 재현을 위해 JSON options에 저장되므로 연구용
결과를 공개할 때 키 취급 정책을 정한다.

## 결과 해석

네 mode는 동일 prompt IDs, target, temperature/top-p, budget을 사용한다.
`target` 대 `speculative`는 비워터마크 가속 비교이다. `target_gumbel`은 B 단일 키,
`speculative_gumbel`은 A proposal/B residual·bonus라 검출력 조건이 동일하지 않다.
이 차이를 순수 가속 효과로 해석하지 않는다.

- `generation_seconds`, `tokens_per_second`: 로딩·warmup·검출 제외, prefill 포함.
  CUDA는 시작/끝에서 동기화한다. Python token decisions/검증에는 불가피한 scalar 동기화가
  있으므로 최적화된 GPU kernel 성능을 주장하지 않는다. 각 mode/prompt에 warmup을 실행한다.
- `detection_seconds`: prompt 포함/미포함 및 요청된 고정 길이 검출 전체 시간.
- `proposed_tokens`, `verified_tokens`: 생성한 후보 수와 target forward로 logits를 계산한 후보 수.
  `acceptance_tests`: 실제 앞에서부터 수용 여부를 검사한 수; 첫 거절 뒤 suffix는 제외.
  `acceptance_rate=accepted_tokens/acceptance_tests`이다.
- `rejected_tokens`, `discarded_tokens`: 거절 위치 자체와 그 뒤 폐기 suffix를 별도로 기록.
  `residual_tokens`, `bonus_tokens`, target/draft forward calls, `mean_committed_per_block`,
  `keyed_fallbacks`도 확인한다. `--trace`로 개별 블록/cache 길이를 기록할 수 있다.
- `detection`, `detection_without_prompt`, `fixed_length_detection`: 점수와 유효 표본 수를 같이 본다.
  EOS로 짧아진 경우 fixed length는 unavailable이다. 미calibration 결과로 TPR/FPR을 주장하지 않는다.
- `versions`, `models`의 requested/resolved revision, 실제 device/dtype, options를 보관한다.
  같은 seed라도 두 sampling 알고리즘의 token sequence가 같을 필요는 없다.

오프라인 검사는 샘플러/캐시/재현성/CLI를 검증할 뿐 실제 모델의 검출력, 생성 품질 또는
GPU 속도 향상을 입증하지 않는다. ChaCha device kernel의 실제 CUDA 검증/성능 평가,
실제 모델에서 충분한 독립 key/null 데이터 평가가 남은 연구 과제다.

## 이번 오프라인 검증 결과

2026-12-08 환경: PyTorch 2.5.1+cu121, Transformers 4.46.3, CUDA available=False.
최종 unittest 16개 통과(15.134초). 모델 다운로드 없이 무작위 초기화 GPT-2/Qwen2와
Markov toy 모델을 사용했다. 실제 블록 루프에서 p=q 및 p≠q의 3-token joint frequencies,
별도 5,000-key Gumbel/sequence 검사, zero-q와 잔여 분포, 첫/중간 거절 및 bonus,
EOS/예산, logits alignment, rollback 뒤 전체 문맥 oracle 일치, RFC ChaCha test vector,
scalar/tensor 일치와 compile graph 추적, detector, calibration, JSON CLI를 포함한다.
CUDA 실행 분기는 이번 환경에서 실행되지 않았다. 빈도 오차 허용치는 고정 seed와 함께
테스트 코드에 명시했다. CLI의 네 mode JSON 생성 및 threshold 저장/별도 호출 적용도 통과했다.
