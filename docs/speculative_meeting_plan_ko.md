# 회의 안건에 따른 SpeculativeGumbel 수정·평가 설계

작성일: 2026-12-27. 현재 작업 트리의 코드를 검토한 설계안이다. 이 문서 작성 과정에서 생성·검출 구현은 변경하지 않았다. 사용자가 말한 “거리”는 우선 같은 문맥에서 draft/target의 다음 토큰 분포 차이로 해석한다. “Llama 3.18B”는 평가 모델 `meta-llama/Llama-3.1-8B`로 해석한다.

## 1. 현재 코드에 대한 답변

### inference 없이 sampling이 가능한가?

같은 prefix에 대한 next-token logits가 이미 있으면 그 다음 **한 토큰**은 모델 forward 없이 뽑을 수 있다. `core.py`의 `probabilities()`와 `Randomness.sample()`이 이 역할을 한다. 그러나 선택한 토큰 다음의 분포를 얻으려면 일반적인 autoregressive 모델에서는 다시 forward가 필요하다.

speculative에서는 draft가 후보 토큰을 만들고 target이 후보 경로를 한 번에 teacher forcing하여 여러 위치의 logits를 계산한다. 이 logits는 해당 후보 prefix에 조건부이다. 중간 후보가 거절되어 replacement가 들어가면 이후 후보 경로의 logits를 그대로 사용할 수 없다. 현재 `crop()` 후 replacement를 `append()`하는 이유다.

따라서 sampler만 바꾼다고 target inference가 없어지지는 않는다. 이미 계산한 logits를 사용한 sampler 비용과 전체 생성 비용은 별도로 측정해야 한다.

### `self.draft`, prompt, 후보의 의미

`watermark/speculative_gumbel/core.py`의 현재 구조:

- `self.draft`: 생성된 문자열이 아니라 작은 Hugging Face causal LM 모델 객체.
- `draft = CachedModel(self.draft)`: 이 생성 호출에 사용할 모델·KV cache wrapper.
- `history`: prompt IDs + 이미 확정된 생성 IDs.
- `candidates`: 이번 블록에서 새로 제안한 토큰 IDs만 저장.
- `generated`: 최종 확정 continuation만 저장. prompt는 포함하지 않음.

초기 `target.append(history)`, `draft.append(history)`는 각 모델에 prompt를 한 번 prefill한다. 이후 draft에는 새 토큰만 append한다. 회의에서 언급한 209~211행은 현재 통계와 `history/generated/traces` 초기화 부분이다.

```text
prompt IDs ── target prefill ── target cache
          └── draft prefill  ── draft cache

draft: 새 후보 [x1, x2, x3, x4]
target: 후보 경로를 일괄 평가 → 순서대로 수용 확인
첫 거절: 확정 prefix까지 두 cache를 되돌리고 replacement 반영
```

### special token 중복 여부

CLI는 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)`를 prompt마다 한 번 호출하고, core는 이후 tokenize/chat-template를 호출하지 않는다. 현재 경로에는 블록마다 BOS나 assistant 시작 토큰을 다시 삽입하는 동작이 없다.

다만 모델이 special token을 직접 샘플링하는 것은 별개의 문제다. 현재 eos 목록의 토큰은 종료시키지만 모든 special token을 금지하지는 않는다. `skip_special_tokens=True`로 출력한 문자열만 보면 실제 생성 여부가 가려진다.

추가할 검증:

1. 실제 tokenizer에서 raw/chat prompt IDs와 special token 위치 기록.
2. 여러 블록과 거절을 강제하여 prompt prefill이 모델당 한 번인지 확인.
3. 생성된 special token의 ID·위치·종료 여부 기록.
4. 모델 generation config의 모든 종료 ID 반영 확인.

special token 금지 규칙을 추가한다면 일반/워터마크/target/draft 모두 같은 규칙을 적용하고, 금지 후 정규화된 실제 proposal 확률을 q로 사용한다.

### context는 4인가?

서로 다른 세 길이를 구분해야 한다.

| 설정 | 현재 의미 | 기본값 |
|---|---|---|
| 모델 context | prompt + 이전 확정 토큰 + 현재 후보 prefix | 실행에 따라 증가 |
| `context_width` | 워터마크 난수에 사용하는 최근 token IDs 수 | 4 |
| `block_size` | 한 번에 제안할 최대 draft 토큰 수 | 4 |

TextSeal 논문 본문의 기본 watermark window는 3이다. 레포 `config/TextSeal.json`의 `ngram`은 1이다. 이것을 그대로 비교하면 방법뿐 아니라 window도 바뀐다. 우선 모든 방법을 width=4로 맞추고, width=3을 별도 ablation으로 실행한다. 논문 설정 재현은 그 논문 설정으로 별도 표기한다. [TextSeal §4.1](https://arxiv.org/html/2605.12456v1)

### RNG가 고정되는가?

`o = self.options`는 설정 참조이며 RNG를 동결하지 않는다. 생성 호출마다 `Randomness(o)`를 새로 만든다.

- ordinary RNG: 같은 장치에서 생성기를 재사용하고 추출할 때마다 상태가 진행됨.
- acceptance RNG: 별도 생성기를 쓰며 `uniform()`마다 상태가 진행됨.
- keyed noise: 같은 key/domain/최근 문맥이면 같음. 전체 prefix가 달라도 최근 width개가 같으면 같은 keyed noise임.
- 동일 domain 문맥을 다시 조회하면 ordinary sampling으로 fallback.
- 거절 후 버린 speculative suffix의 조회 기록도 유지함.
- 새 `generate()` 호출은 같은 seed에서 시작하므로 같은 조건의 재현은 의도된 동작임.

현재 ordinary RNG가 장치별로 같은 seed로 초기화된다. 모델 배치에 따른 RNG stream 구성 차이를 줄이려면 proposal/correction/routing 등 용도별 stream을 명시하고 서로 다른 seed를 부여하는 설계를 권한다. 기존 버전과 출력이 달라질 수 있으므로 RNG 정책 버전을 기록해야 한다.

## 2. “거리”와 acceptance를 함께 측정

같은 문맥 h에서 temperature/top-p 처리까지 마친 정규화 분포를 p(target), q(draft)라 하자.

\[
\operatorname{TV}(p,q)=\frac12\sum_v|p(v)-q(v)|,
\qquad
\mathbb E_{x\sim q}[\min(1,p(x)/q(x))]=1-\operatorname{TV}(p,q).
\]

표준 acceptance에서는 두 분포가 멀수록 기대 수용률이 낮다. “멀어야 한다”를 결론으로 정하지 말고 실제 거리를 측정해야 한다. 위 관계는 실제 proposal 법칙이 q인 경우에 적용되며 고정 key에 대한 독립 반복 보장으로 해석하지 않는다.

`diagnostics=True`인 경우 verification에서 이미 계산한 p/q로 다음을 저장한다. 추가 모델 forward는 필요 없지만 어휘 전체 reduction과 저장 비용은 발생한다.

- TV, Jensen–Shannon divergence, 분포 entropy, top-1 일치 여부.
- 후보 토큰의 p(x), q(x), acceptance probability, 실제 수용 여부.
- 블록 내 위치, 처음 거절된 위치, 후보 길이, 남겨진 suffix 길이.
- 수용 확인이 실제로 수행된 위치와 첫 거절 이후 평가만 된 위치를 구분.

top-p가 만드는 0 확률 때문에 KL은 무한대가 될 수 있다. 임의 epsilon으로 숨기기보다 TV/JS를 주 지표로 사용한다. verification 경로의 거리는 그 경로에 대한 통계다. 독립적인 모델 차이를 비교하려면 공통으로 저장한 prefix 집합에서도 teacher forcing으로 p/q를 측정한다.

acceptance 관련 집계는 다음을 함께 제공한다.

| 지표 | 정의 |
|---|---|
| 검사 기준 수용률 | accepted / acceptance_tests; 현재 제공 |
| 전체 제안 활용률 | accepted / proposed |
| 낭비율 | (rejected + discarded suffix) / proposed |
| 블록당 확정 토큰 | accepted + correction + bonus를 포함한 평균 |
| 처리량 | 전체 generated tokens / 전체 generation seconds |

현재 `discarded_tokens`에는 거절된 토큰 자체가 포함되지 않으므로 `rejected_tokens`를 더해야 전체 낭비량이다. 수용률만 높아도 전체 속도가 빠르다고 할 수 없다.

## 3. acceptance 완화: 수식과 구현 선택

### 기준선: 현재 exact rejection

\[
a(x)=\min(1,p(x)/q(x)),\qquad
r(x)=\frac{[p(x)-q(x)]_+}{\sum_v[p(v)-q(v)]_+}.
\]

q에서 제안하고 수용하면 그 토큰, 거절하면 r에서 추출한다. 수용 기여와 보정 기여의 합이 p가 된다. 현재 코드의 기준선은 그대로 보존한다. 이는 이상적 난수 등 문서의 가정 아래에서의 주장이다.

### 선행 연구에 있는 완화: lenience

Leviathan 논문의 Appendix A.5는 `0 < l <= 1`에 대해 비교에서 q를 lq로 줄이는 방식을 다룬다.

\[
a_l(x)=\min(1,p(x)/(lq(x))).
\]

l을 줄이면 더 많이 수용하지만 target 분포 보존은 포기한다. 단순히 이 한 줄만 고치고 기존 설명을 유지하면 안 된다. residual과 실제 출력 분포, bonus 정책까지 명시해야 한다. “acceptance에 weight를 주기” 자체를 새 기여로 주장하기 전에 이 선행 연구와 비교해야 한다. [Leviathan et al., Appendix A.5](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)

### 제안하는 첫 완화 실험: 명시적인 혼합 목표분포

다음은 이 레포에 적용할 설계 제안이며, 새로운 선행 연구 기여가 입증되었다는 의미는 아니다.

\[
p_\lambda=(1-\lambda)p+\lambda q,\quad 0\le\lambda\le1,
\]
\[
a_\lambda(x)=\min(1,p_\lambda(x)/q(x))
=\lambda+(1-\lambda)\min(1,p(x)/q(x)).
\]

장점은 무엇을 바꾸는지 명시적이라는 점이다.

\[
\mathbb E[a_\lambda]=1-(1-\lambda)\operatorname{TV}(p,q),\qquad
\operatorname{TV}(p,p_\lambda)=\lambda\operatorname{TV}(p,q).
\]

lambda가 커질수록 같은 문맥에서 수용률은 증가하고 목표분포가 draft 쪽으로 이동한다. 이 TV 등식은 **한 문맥의 다음 토큰 분포**에 대한 것이며 전체 생성문 분포의 동일한 bound가 아니다.

lambda<1에서 rejection residual은 정규화 후 기존 `[p-q]+`와 같다. 단, 모든 후보를 수용한 뒤 bonus도 p_lambda에서 뽑아야 전체 알고리즘이 명시한 혼합 목표를 따른다. 이때 bonus 위치의 q는 draft cache의 `next_logits`에서 얻을 수 있다. lambda=1에서는 거절 경로가 없으므로 residual을 호출하지 않는다.

실험값: lambda = 0, 0.05, 0.1, 0.2. 처음부터 크게 완화하지 않는다. 이 모드는 결과와 CLI에 `approximate_mixture`로 명시하고 target 보존 기준선과 구분한다.

### 간단한 관련 연구 조사

| 방향 | 관련 연구 | 이 레포에 주는 의미 |
|---|---|---|
| 확률 수용 + residual | Leviathan et al. (2023) | 현재 기준선 유지 |
| q에 lenience 계수 | 같은 논문 Appendix A.5 | 완화 acceptance의 직접 선행 연구 |
| entropy 기반 typical acceptance | Medusa §2.3.1 | 그럴듯한 후보 수용; 동일 분포 보장과 구별 |
| 후보 길이 적응 | SpecDec++ | 수용 규칙을 유지하면서 버릴 suffix 비용을 줄이는 방향 |

Medusa는 별도 head/tree 구조도 포함하므로 acceptance 식만 가져오면 전체 Medusa 재현은 아니다. SpecDec++는 학습된 acceptance prediction head를 사용하므로 단순 confidence heuristic을 그 논문 재현으로 부르지 않는다. [Medusa](https://arxiv.org/html/2401.10774v3), [SpecDec++](https://arxiv.org/abs/2405.19715)

우선 exact baseline과 혼합 목표 완화를 비교하고, 이후 block size 조절을 별도로 실험한다. sampler와 block length를 동시에 바꾸면 개선 원인을 분리하기 어렵다.

## 4. TextSeal 논문과 현재 구현의 차이 기록

여기서 비교 논문은 기존 코드·문서가 참조하는 TextSeal v1이다. 다른 논문을 의도했다면 기준을 바꿔야 한다.

| 항목 | TextSeal과 비교한 현재 상태 | 수정/기록할 내용 |
|---|---|---|
| draft 없는 생성 | `target_gumbel`은 B 키만 사용 | 논문형 두 키 랜덤 routing 기준선 별도 추가 |
| speculative 키 배정 | proposal A, correction/bonus B | 역할 기반 배정 명시 |
| context window | 현재 4 | 논문 기본 3 및 레포 TextSeal 기본 1과 구분 |
| 반복 문맥 | domain별 조회 이력, 폐기 suffix도 유지 | 반복 정책을 실험 조건으로 기록 |
| 난수 backend | 별도 버전 구현 | 원 TextSeal 키/출력과 호환되지 않음을 기록 |
| 검출 | A/B 평균, 별도 calibration | 논문의 entropy 가중·Gamma 근사와 분리 |
| 모델/데이터 | Qwen2.5 3B/1.5B 계획 | 논문의 전체 실험 재현이 아닌 모델 축소 비교 |

논문은 일반 생성에서 키를 무작위 선택하고, speculative에서는 draft/보정 역할로 키를 배정한다. 따라서 현 `target_gumbel`을 “논문처럼 draft 없이 실행”이라고 부르면 부정확하다. [TextSeal §3](https://arxiv.org/html/2605.12456v1)

추가할 `target_dual_gumbel`은 동일 backend에서 독립 routing RNG로 A/B를 선택하게 한다. alpha=0.5부터 시작하고, alpha가 A 또는 B 확률인지 API·문서에서 통일한다. 이 모드는 난수·검출 backend 차이를 통제한 구성요소 비교다. 레포 `watermark/textseal/`을 통한 원 방식 비교도 별도 실행하되 설정 차이를 표기한다.

## 5. 비교 실험 행렬

“3B, 1.5B 그냥”은 두 크기 각각을 단독 생성 모델로 사용하는 것으로 설계한다. 1.5B 단독 실행에서도 CLI 인자 이름은 `--target-model`이다.

| 실험 | 생성 모델 | draft | sampler | 목적 |
|---|---|---|---|---|
| A | Qwen2.5 1.5B | 없음 | 일반 | 작은 모델 null/품질 기준 |
| B | Qwen2.5 1.5B | 없음 | single-key / dual-key / TextSeal | draft 없는 WM 비교 |
| C | Qwen2.5 3B | 없음 | 일반 | 큰 모델 null/품질/속도 기준 |
| D | Qwen2.5 3B | 없음 | single-key / dual-key / TextSeal | 큰 모델 WM 기준 |
| E | Qwen2.5 3B | 1.5B | 일반 exact speculative | speculative 자체 비용 |
| F | Qwen2.5 3B | 1.5B | keyed exact speculative | 현재 방법 |
| G | Qwen2.5 3B | 1.5B | mixture relaxed, WM on/off | 완화의 검출·품질·효율 변화 |

Instruct/base는 섞지 않는다. 우선 현재 기본값과 맞는 Instruct로 통일한다. 공통 prompt, sampling 설정, EOS 규칙, 최대 길이를 사용한다. 각 방법에 적합한 검출기로 해당 positive와 matched null을 모두 채점한다. 1.5B positive에 3B null만 붙이지 않는다.

기본 실험 후 width={3,4}, block_size={1,2,4,8}, mixture lambda를 한 축씩 변경한다. 같은 prompt/key에서 seed만 바꾼 keyed 결과를 독립 문서처럼 세지 않는다. 고정 key 배포 조건과 독립 key 평균 조건은 별도 분석한다.

## 6. 세 가지 주 지표와 산출물

### AUROC

held-out WM/null 문서별 검출 점수로 계산한다. 큰 점수가 WM을 뜻하도록 방향을 통일한다. token들을 독립 문서로 세지 않는다. 문서 길이별 AUROC도 별도로 보고한다.

### TPR@FPR 1%

두 수치를 명확히 구별한다.

1. held-out ROC에서 FPR<=1%인 구간의 TPR: `roc_tpr_at_fpr_0.01`로 보고하고 tie/보간 정책 고정.
2. 별도 null calibration에서 1%를 목표로 임계값을 정한 뒤 held-out에서 측정한 TPR 및 실제 FPR: `calibrated_tpr`, `heldout_fpr`로 보고.

둘은 유한 데이터에서 같지 않다. calibration/test를 prompt 단위로 분리하고 개발용 파라미터 선택 데이터도 따로 둔다. 동일 null 출력을 여러 키로 채점해 표본 수를 부풀리지 않는다. 길이별 threshold를 별도로 보정하고, 기법·모델·문맥 폭·key 정책이 일치하는지 검사한다.

현재 `core.calibrate()`는 재사용할 수 있다. 기존 `DynamicThresholdSuccessRateCalculator`는 받은 점수로 임계값을 선택하고 같은 점수를 평가하므로 이를 별도 calibration 검증으로 해석하지 않는다.

예비 실험은 수십 prompt로 동작을 확인한다. 본 실험은 예를 들어 calibration null 1,000개, 별도 test null/WM 각 1,000개로 시작하되 1% 꼬리 추정의 불확실성을 함께 보고한다. FP 수/전체 수와 이항 신뢰구간, prompt 단위 bootstrap을 제공한다. 특정 표본 수만으로 FPR이 정확히 1%라고 보장하지 않는다.

### Llama 3.1-8B perplexity

평가 모델은 생성 모델과 별도 프로세스로 로드한다. `meta-llama/Llama-3.1-8B`와 Instruct variant 중 무엇을 썼는지 revision과 함께 고정한다. 기본 설계는 base checkpoint다.

- Qwen token IDs를 Llama에 직접 넣지 않는다. 저장된 continuation 텍스트를 Llama tokenizer로 다시 인코딩한다.
- 첫 비교는 continuation-only PPL로 통일하고, BOS를 넣고 continuation 토큰만 scoring하는 정책을 명시한다.
- 필요하면 prompt-conditioned PPL을 별도 열로 추가한다. prompt 부분은 loss에서 제외하고 경계 토큰화 규칙을 고정한다.
- 길이 제한을 넘으면 sliding-window로 각 평가 토큰을 한 번씩 채점한다.
- 빈 출력/채점 불가능 출력은 누락 사유와 개수를 보고한다.
- corpus PPL은 `exp(전체 NLL 합 / 전체 채점 토큰 수)`로 계산한다. 문서별 PPL 산술평균과 구분한다.

PPL만으로 답변 정확도나 유용성까지 입증하지는 않는다. 주 지표는 요청한 세 가지로 유지하고 반복률·길이·acceptance·처리량을 보조 진단으로 붙인다.

결과 파일:

```text
results/<experiment>/
  manifest.json          # 코드 버전, 모델 revision, 설정, 데이터 split
  generations.jsonl      # prompt/output IDs, 텍스트, key 식별자, 생성 통계
  detection.jsonl        # 문서별 점수, 길이, detector 버전
  calibration.json       # 별도 데이터로 얻은 임계값과 조건
  quality.jsonl          # 평가 토큰 수, NLL 합, PPL, 평가 모델
  summary.csv            # 세 주 지표 + FPR/표본 수/효율
  figures/               # ROC, WM/null 점수 분포, TV–수용률, 품질–처리량
```

정량 비교표:

| 방법/모델 | AUROC | ROC TPR@1% | calibrated TPR / 실제 FPR | PPL | accepted/proposed | tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 각 비교군 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

검출 분리가 “거리”의 의도였다면 WM/null 점수 분포와 ROC가 주 그림이다. 문장 간 의미 거리라면 별도 embedding 지표 정의가 필요하다.

## 7. 파일별 수정 계획과 완료 기준

| 파일 | 수정 내용 | 확인할 동작 |
|---|---|---|
| `watermark/speculative_gumbel/core.py` | optional diagnostics, RNG stream 정책, dual-key target 모드, mixture acceptance/bonus | lambda=0 회귀, lambda=1 경계, 작은 분포 빈도, cache 정합성 |
| `examples/speculative_gumbel.py` | 모드 목록 선택, 문서별 즉시 저장/재개, special token 진단, 설정 metadata | 중단 재개 중복 방지, no-draft일 때 draft 미로드 |
| `evaluation/speculative_metrics.py` (신규) | AUROC, ROC TPR, calibration/held-out 평가, CI, 결과 CSV | ties, 상수 점수, 빈 표본, split 중복 차단 |
| `examples/evaluate_speculative.py` (신규) | 저장 출력의 검출 집계 및 Llama PPL | 모델/tokenizer·mask·NLL 집계 정확성 |
| `tests/test_speculative_gumbel.py` | prompt/template/RNG/mixture 경계 검사 | 외부 다운로드 없는 toy 검증 |
| `docs/speculative_gumbel_ko.md` | 모드별 보장·논문 차이·실행법 | approximate 결과를 exact로 표기하지 않음 |

권장 순서:

1. prompt·RNG·special token 진단과 평가 파이프라인.
2. 1.5B/3B no-draft 일반/single/dual-key 기준선.
3. exact speculative와 비교하고 p/q 거리·acceptance 병목 확인.
4. mixture 완화 sweep과 block-size sweep을 각각 수행.
5. 결과를 보고 dynamic block length나 batch/cache 최적화 검토.

## 8. 지금 실행 가능한 명령과 환경 확인 결과

아래는 **현재 존재하는 CLI 옵션만** 사용한다. `prompts_eval.json`은 사전에 준비한 공통 prompt 문자열 목록이다. 이 명령은 생성/검출 원시 결과를 저장하며 AUROC/PPL 자동 집계 기능은 아직 없다.

```bash
# draft 없는 3B 일반 생성
python -m examples.speculative_gumbel \
  --target-model Qwen/Qwen2.5-3B-Instruct --mode target \
  --prompt-file prompts_eval.json --context-width 4 \
  --max-new-tokens 256 --fixed-lengths 64 128 256 \
  --warmup 1 --output results/3b_target.json

# draft 없는 3B single-key WM: 논문형 dual-key baseline과 구분
python -m examples.speculative_gumbel \
  --target-model Qwen/Qwen2.5-3B-Instruct --mode target_gumbel \
  --prompt-file prompts_eval.json --context-width 4 \
  --max-new-tokens 256 --fixed-lengths 64 128 256 \
  --warmup 1 --output results/3b_single_key.json

# 1.5B 단독 비교: 위 두 명령의 target-model을
# Qwen/Qwen2.5-1.5B-Instruct로 바꾸고 output 이름도 변경

# 3B target + 1.5B draft, 현행 네 모드 비교
python -m examples.speculative_gumbel \
  --target-model Qwen/Qwen2.5-3B-Instruct \
  --draft-model Qwen/Qwen2.5-1.5B-Instruct \
  --compare --prompt-file prompts_eval.json \
  --context-width 4 --block-size 4 --max-new-tokens 256 \
  --fixed-lengths 64 128 256 --warmup 1 \
  --output results/3b_1p5b_compare.json
```

현재 환경 확인:

- `nvidia-smi`: command not found.
- `torch.cuda.is_available()`: False.
- 설치 버전: PyTorch 2.5.1+cu121, Transformers 4.46.3.
- 기존 `tests/test_speculative_gumbel.py`: CPU 테스트 16개, 7.950초, 전부 통과.
- 3B/1.5B 실제 pretrained 모델 생성, Llama 3.1-8B PPL, GPU compile/속도: 실행하지 못함.

서버에서 GPU와 모델 접근을 확인한 뒤 작은 실제 모델 smoke run → 전체 생성 → 생성 프로세스 종료 → Llama 평가 순서로 실행한다. 이 환경의 tiny CPU 테스트 통과를 실제 검출력·품질·가속 결과로 제시하지 않는다.
