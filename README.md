# mini GPT — 다음 토큰 예측 모델부터 영화 리뷰 분류까지

PyTorch의 기본 모듈만으로 작은 GPT 계열 LLM을 8일 동안 밑바닥부터 구현한 프로젝트입니다. 크래프톤 정글 Week 15 과제(원본: [krafton-jungle/gpt-lab-v2](https://github.com/krafton-jungle/gpt-lab-v2))를 3명이 한 팀으로 진행했습니다. 과제 원본 안내(실행 방법, 규모별 설정, 완료 기준)는 [README_original.md](README_original.md)에 있습니다.

프로젝트는 두 단계로 이루어집니다.

1. **베이스 모델 만들기.** 글자를 BPE 토큰으로 나누고, 앞의 토큰들을 보고 **다음 토큰 하나를 맞히는** GPT 모델을 직접 구현해 NSMC 영화 리뷰 텍스트로 사전 학습합니다. 학습한 모델은 문장을 한 토큰씩 이어서 생성합니다.
2. **파인튜닝으로 영화 리뷰 분류하기.** 사전 학습한 베이스 모델의 마지막 출력층(`out_head`)을 2칸짜리 분류 층으로 바꾸고 일부 층만 다시 학습해, 영화 리뷰를 **긍정/부정**으로 분류합니다.

목표는 자연스러운 문장 생성이나 높은 정확도가 아니라, 토큰이 모델을 지나 loss와 예측이 되기까지의 전 과정을 코드와 실험으로 이해하는 것입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

## 목차

1. [전체 개념 흐름](#전체-개념-흐름)
2. [Day별 구현](#day별-구현)
3. [함수 연결 다이어그램](#함수-연결-다이어그램)
4. [어텐션: 왜 나왔고, 무엇을 얻고, 무엇을 내줬나 (개인 학습)](#어텐션-왜-나왔고-무엇을-얻고-무엇을-내줬나-개인-학습)
5. [직접 막혔던 것: 모델 얼리기 (freeze)](#직접-막혔던-것-모델-얼리기-freeze)
6. [팀 협업 방식](#팀-협업-방식)
7. [팀 회고](#팀-회고)

---

## 전체 개념 흐름

한 문장("이 영화 정말 재밌")이 모델을 지나며 다음 토큰이 되고, 같은 모델이 영화 리뷰 분류기로 바뀌는 과정입니다.

![베이스 모델 1~3단계](images/diagram-concept-1.png)

![베이스 모델 4~6단계](images/diagram-concept-2.png)

![파인튜닝 1~3단계](images/diagram-concept-3.png)

![파인튜닝 4~5단계](images/diagram-concept-4.png)

## Day별 구현

| Day | 주제 | 구현한 것 | 파일 |
| ---: | --- | --- | --- |
| 1 | LLM·GPT 큰 그림 | 코드 없음. 교재 1장을 읽고 "다음 토큰 예측"이 LLM의 핵심이라는 개념 정리 | `study/` |
| 2 | byte-level BPE | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 | `src/bpe.py` |
| 3 | Next-token Dataset | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 | `src/dataset.py` |
| 4 | Single-head Attention | `scaled_dot_product_attention` | `src/attention_practice.py` |
| 5 | Causal Multi-Head Attention | `MultiHeadAttention.forward` | `src/attention.py` |
| 6 | Transformer 블록 | `LayerNorm.forward`, `FeedForward`의 `self.layers`, `TransformerBlock.forward` | `src/model.py` |
| 7 | GPT 모델·학습·생성 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | `src/model.py`, `src/train.py` |
| 8 | 분류 파인튜닝 | `prepare_for_classification`, `last_token_logits` | `src/finetune.py` |

토크나이저의 특수 토큰·encode·decode, `create_dataloader_v1`, 각 모듈의 생성자, 학습 루프(`train_model_simple`), 감성 데이터셋과 `train_classifier_simple`은 과제에서 제공되었습니다. 위 표는 직접 채운 부분입니다. 구현 중 AI를 어떻게 썼는지는 [REPORT.md](REPORT.md)의 "참고와 AI 사용"에 기록했습니다.

### Day 1. LLM과 GPT의 큰 그림
코드 없이 교재 1장을 읽었습니다. GPT는 "지금까지의 글을 보고 다음 조각 하나를 맞히고, 맞힌 조각을 입력에 붙여 다시 맞히는 일을 반복하는 모델"이라는 한 줄을 기준으로 이후 모든 Day를 연결했습니다.

### Day 2. BPE 토크나이저
글을 UTF-8 바이트(0~255)로 쪼갠 뒤, 가장 자주 붙어 나오는 인접 쌍을 새 토큰으로 합치는 일을 vocab 크기가 찰 때까지 반복합니다.
- `get_pair_counts`: `zip(ids, ids[1:])`로 인접 쌍의 빈도를 셉니다.
- `merge_pair`: 왼쪽부터 훑으며 쌍을 새 ID 하나로 바꿉니다. `[5, 5, 5]`에서 `(5, 5)`를 합치면 `[99, 5]`가 되도록 겹쳐서 치환하지 않습니다.
- `train`: 빈도가 같으면 ID가 작은 쌍을 고르는 규칙(`key=(count, -a, -b)`)을 지켜야 제공된 vocabulary 파일과 결과가 같습니다.

### Day 3. Next-token Dataset
GPT의 정답(target)은 입력(input)을 한 칸 뒤로 민 것입니다. 슬라이딩 윈도로 `(input, target)` 쌍을 만듭니다.
- 시작 위치는 `0, stride, 2*stride, ...`이고, target에 한 칸이 더 필요하므로 `i + 1 + max_length`가 토큰 수를 넘으면 멈춥니다.

### Day 4. Scaled Dot-Product Attention
head 하나에서 attention 계산 자체를 연습합니다. `Q·Kᵀ` → mask(미래 칸을 `-inf`) → `sqrt(D)`로 나눔 → softmax → `V`의 가중합 순서입니다. 마지막 두 축(T, D)만 쓰도록 만들어서 Day 5에서 head 축이 붙어도 같은 함수를 그대로 씁니다.

### Day 5. Causal Multi-Head Attention
`W_query/W_key/W_value`로 만든 Q, K, V를 `(B, T, d_out)` → `(B, H, T, D)`로 head별로 나누고, Day 4 함수를 한 번 호출해 모든 head를 동시에 계산한 뒤, `transpose → contiguous → view`로 다시 합쳐 `out_proj`를 통과시킵니다. 미래 토큰을 바꿔도 과거 출력이 변하지 않음을 실험으로 확인했습니다.

### Day 6. LayerNorm · FeedForward · TransformerBlock
- `LayerNorm`: 마지막 차원의 평균과 분산(`unbiased=False`)으로 정규화하고 `scale`, `shift`를 적용합니다.
- `FeedForward`: `Linear(C → 4C) → GELU → Linear(4C → C)`.
- `TransformerBlock`: pre-LN 구조입니다. `norm1 → attention → dropout → + shortcut`, `norm2 → FeedForward → dropout → + shortcut`.

### Day 7. GPTModel · loss · 생성
- `GPTModel.forward`: `tok_emb + pos_emb → dropout → TransformerBlock × N → final_norm → out_head`로 `(B, T, vocab)` logits를 만듭니다. 위치 인덱스는 입력과 같은 device에 만들어야 합니다(mps에서 직접 오류를 재현해 확인).
- `calc_loss_batch`: logits `(B, T, V)`와 target `(B, T)`를 펴서 cross entropy를 계산합니다.
- `generate_text_simple`: 마지막 위치 logits에서 가장 높은 토큰을 골라 이어 붙이는 greedy 생성입니다.
- Smoke → Light → Basic 순서로 규모를 키워 사전 학습했습니다.

### Day 8. 감성 분류 파인튜닝
- `prepare_for_classification`: 모든 파라미터를 동결하고 `out_head`를 `Linear(emb_dim → 2)`로 교체한 뒤, 마지막 TransformerBlock과 `final_norm`만 다시 학습 가능하게 합니다.
- `last_token_logits`: 문장 오른쪽에 `<pad>`가 붙어 있으므로 교재의 `[:, -1, :]`가 아니라 **샘플마다 마지막 non-pad 위치**의 logits를 읽습니다. causal 모델에서 문장 전체를 본 위치는 마지막 유효 토큰뿐이기 때문입니다.

---

## 함수 연결 다이어그램

굵은 색 테두리가 직접 구현한 함수, 점선 테두리가 과제에서 제공된 함수입니다. 화살표는 "이 함수가 저 함수에 쓰인다 / 이 출력이 저 입력으로 들어간다"는 뜻입니다.

### Day 2~8 함수가 이어지는 전체 흐름

![Day 2~8 함수 연결도](images/diagram-overview.png)

### 토큰이 모델을 지나는 동안 tensor 모양의 변화

![tensor shape 흐름](images/diagram-shapes.png)

### TransformerBlock 한 층의 안쪽

![TransformerBlock 한 층](images/transformer-block.png)

pre-LN 구조로, 정규화를 먼저 하고 계산 결과를 입력에 더합니다(shortcut). 토큰끼리 정보를 주고받는 곳은 Attention뿐이고, FeedForward는 토큰마다 따로 계산합니다.

---

## 어텐션: 왜 나왔고, 무엇을 얻고, 무엇을 내줬나 (개인 학습)

이번 주에 직접 구현한 `MultiHeadAttention`을 기준으로, 어텐션이 등장한 이유와 문맥을 읽는 방법, 그 대가를 정리했습니다.

```text
RNN의 한계  ->  어텐션이 해결  ->  어텐션의 비용
```

### 1. RNN의 한계를 어텐션이 어떻게 풀었나

RNN은 단어를 앞에서부터 하나씩 읽으며, 지금까지 읽은 내용을 **고정 크기 벡터 하나(hidden state)** 에 덮어써 다음 칸으로 넘깁니다. 여기서 한계가 두 가지 생깁니다.

| RNN의 한계 | 원인 | 어텐션의 해결 |
| --- | --- | --- |
| 먼 정보가 흐려진다 | 100칸 앞의 단어는 100번의 변환을 거쳐야 지금 위치에 도착한다 | 모든 위치를 **직접** 본다. 거리가 얼마든 한 번에 닿는다 (경로 길이 O(n) → O(1)) |
| 병렬 계산이 안 된다 | t번째를 계산하려면 t−1번째 결과가 있어야 한다 | 모든 위치의 점수를 **행렬곱 한 번**에 계산해 GPU를 한꺼번에 쓴다 |

어텐션은 2014년에 RNN 번역 모델에 덧붙이는 부품으로 처음 나왔습니다. 2017년 「Attention Is All You Need」는 RNN을 빼고 어텐션만으로 모델을 만들었고, 이 프로젝트의 GPT는 그 구조의 디코더 부분입니다.

![RNN과 어텐션이 먼 토큰의 정보를 얻는 길](images/attention-1-rnn-vs-attention.png)

### 2. RNN과 어텐션은 문맥을 어떻게 다르게 읽나

두 방식은 **앞 문맥을 들고 있는 형태**가 다릅니다.

```text
RNN     h_t = f(h_{t-1}, x_t)                           같은 함수 f로 벡터 h 하나를 매 칸 고쳐 쓴다
어텐션  out_t = Σ_{i≤t} softmax(q_t · k_i / √D) · v_i   토큰마다 K, V를 따로 두고, 지금 위치의 Q로 골라 가져온다
```

| | RNN | 어텐션 |
| --- | --- | --- |
| 문맥을 들고 있는 형태 | 함수 f가 갱신하는 **벡터 h 하나** | 앞 토큰마다 **K, V가 각각** 남아 있음 |
| 앞 토큰 정보를 꺼내는 법 | 따로 꺼낼 수 없다. h에 섞여 남은 만큼만 쓴다 | 내 Q를 모든 K와 비교해 점수만큼 V를 가져온다 |
| 무엇을 가져올지 정하는 것 | 정해진 함수 f (모든 칸에서 같은 가중치로 섞는다) | 지금 위치의 Q (위치마다 다르게 고른다) |

그래서 어텐션이 앞 문맥을 더 잘 읽습니다. 앞 토큰의 정보가 덮어써지지 않고 K, V로 그대로 남아 있고, 지금 필요한 토큰을 Q로 직접 골라 가져오기 때문입니다.

고르는 방법은 아래 4단계입니다. 각 토큰이 Q(찾는 정보), K(가진 정보의 표지), V(건네줄 내용)를 만들고, **Q·K 점수 → `sqrt(D)`로 나누기 → 미래 칸 가리기 → softmax 비율로 V 섞기** 순서로 계산합니다.

![어텐션 계산 4단계](images/attention-2-steps.png)

직접 확인해 보니 미래 토큰을 바꿔도 과거 위치의 출력은 그대로였고 (Day 5), 블록 안에서 위치끼리 정보를 섞는 곳은 어텐션뿐이었습니다 (Day 6).

### 3. 어텐션의 대가

모든 위치를 직접 보는 대가가 있습니다. 직접 만든 모델에서도 그대로 보입니다.

- **길이에 따라 비용이 빠르게 늘어난다.** 모든 위치를 서로 비교하므로 길이가 10배가 되면 점수 계산은 100배(n²)가 됩니다. Basic 설정(128토큰, head 6개)이면 층 하나에 점수 칸이 6 × 128 × 128 = 98,304개입니다.
- **정해진 길이보다 앞은 볼 수 없다.** 위치 임베딩 `pos_emb`가 `context_length`(Basic은 128) 크기의 표라서, `generate_text_simple`은 `idx[:, -context_size:]`로 뒤쪽 128토큰만 잘라 넣습니다. 그보다 앞의 토큰은 어텐션이 아예 보지 못합니다.
- **생성할 때 같은 계산을 반복한다.** `generate_text_simple`은 토큰 하나를 만들 때마다 앞 문장 전체를 다시 계산합니다. 100개를 생성하면 1 + 2 + … + 100 = 5,050개 위치를 계산하지만, 새로 필요한 것은 100개뿐입니다. 실제 LLM은 과거 토큰의 K, V를 저장해 두고 재사용(KV cache)해서 계산을 아끼는 대신, 긴 문맥일수록 메모리를 많이 씁니다.

**한 줄 요약:** 어텐션은 "모든 과거를 직접 본다"로 RNN의 두 한계를 풀었고, 그 대가로 길이에 따라 비용이 빠르게 늘어납니다.

참고: [Bahdanau et al., 2014](https://arxiv.org/abs/1409.0473) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

---

## 직접 막혔던 것: 모델 얼리기 (freeze)

Day 8에서 사전 학습한 모델을 분류기로 바꾸려면, 대부분의 가중치는 **얼리고**(학습 중에 바뀌지 않게) 마지막 블록과 새 출력층만 학습시켜야 했습니다. 여기서 막혔습니다.

![freeze가 안 됐을 때](images/freeze-1-fail.png)

1. **처음 시도.** 모델 전체를 한 번에 얼리면 된다고 생각하고 `model.requires_grad = False`를 썼습니다. 오류 없이 실행됐습니다.
2. **찍어 보기.** 정말 얼었는지 학습 가능한 텐서 수를 찍어 보니 `31 / 31` 그대로였습니다. 하나도 안 얼었습니다.
3. **알게 된 것.** AI에게 물어보며 확인해 보니, 문법을 몰랐던 것도 있지만 이해 자체가 틀려 있었습니다. `requires_grad`는 **모델이 아니라 모델 안의 텐서(parameter)마다** 붙어 있는 스위치입니다. 모델에 같은 이름을 대입하면 모델에 쓰이지 않는 속성이 하나 새로 생길 뿐이라 오류도 나지 않습니다.

   모델을 직접 찍어 보면 GPTModel은 Embedding, Linear, LayerNorm 같은 층이 겹겹이 들어 있는 상자이고, 실제 숫자(텐서)는 그 안쪽 층들이 들고 있습니다.

   ![print(model) 출력](images/freeze-print-model.png)

   마지막 블록의 텐서를 하나씩 찍어 보면, 텐서마다 끝에 `requires_grad=True`가 따로 붙어 있습니다. 모델 전체에는 이런 텐서가 31개 있습니다.

   ![텐서마다 붙어 있는 requires_grad](images/freeze-print-params.png)

![freeze가 됐을 때](images/freeze-2-success.png)

4. **해결.** 텐서마다 하나씩 끄거나(`for p in model.parameters(): p.requires_grad = False`), 끝에 `_`가 붙은 메서드로 한 번에 끄는 방법(`model.requires_grad_(False)`)도 있었습니다. 둘 다 찍어 보니 `0 / 31`이었습니다.

최종 `prepare_for_classification`은 전부 끈 뒤 마지막 TransformerBlock, `final_norm`, 새 `out_head`만 다시 켭니다. Smoke 모델 기준으로 학습 가능한 텐서는 17 / 32개, 숫자로는 50,050 / 121,090개입니다.

---

## 팀 협업 방식

3명(`jiho`, `kunho`, `sohee`)이 8일 동안 같은 리듬으로 진행했습니다.

### 하루의 흐름

1. **교재 먼저 읽기.** 그날의 TODO를 쓰기 전에 해당 범위의 교재 『밑바닥부터 만들면서 배우는 LLM』를 먼저 읽고, 과제 문서의 Day 절에서 교재와 다른 점을 확인했습니다.
2. **각자 구현.** 각자 자기 브랜치(`jiho`, `kunho`, `sohee`)에서 그날의 TODO 함수를 직접 구현했습니다. 막히면 작은 tensor로 shape를 찍어 보고, 그래도 막히면 `HINTS.md`를 1단계부터 열었습니다.
3. **`selfcheck`로 확인.** `python tools/selfcheck.py --day N`으로 그날 범위의 테스트를 통과시켰습니다. 테스트가 실패하면 오류 메시지를 읽고 원인을 [REPORT.md](REPORT.md) 오류 표에 남겼습니다.
4. **저녁 코어 타임.** 저녁에 모여 그날 공부한 개념을 서로 공유하고, 팀원별 진행도를 확인했습니다.
5. **PR로 서로의 코드 읽기.** 각자 Day별 PR을 올리고, 서로의 구현을 읽으며 같은 함수를 어떻게 다르게 풀었는지 비교했습니다.
6. **통합 PR.** 세 사람의 구현 중 좋은 부분을 모아 `codex/dayN-*-team` 브랜치로 통합 PR을 만들어 `main`에 합쳤습니다.
7. **퀴즈 게임으로 점검.** 매일 저녁 코어 타임에 직접 만든 LLM GPT 퀴즈 게임을 함께 하며 그날 개념을 얼마나 이해했는지 확인했습니다. 자세한 내용은 [팀 회고](#팀-회고)에 있습니다.

### Day별 PR

각자 올린 Day별 PR은 서로 읽은 뒤 닫고, 통합 PR만 `main`에 병합했습니다.

| Day | 통합 PR | 병합된 구현 |
| ---: | --- | --- |
| 2 | [#40](https://github.com/picky232/Week15-GPT/pull/40) | BPE 빈도 집계·쌍 치환·학습 루프 |
| 3 | [#44](https://github.com/picky232/Week15-GPT/pull/44) | GPTDatasetV1 슬라이딩 윈도 |
| 4 | [#49](https://github.com/picky232/Week15-GPT/pull/49) | scaled dot-product attention |
| 5·6 | [#56](https://github.com/picky232/Week15-GPT/pull/56) | MultiHeadAttention, LayerNorm, FeedForward, TransformerBlock |
| 7·8 | [#60](https://github.com/picky232/Week15-GPT/pull/60) | GPTModel, 생성, loss, 감성 분류 |

---

## 팀 회고

### 퀴즈 게임으로 매일 저녁 학습을 확인했습니다

우리 팀의 가장 큰 특징은 **LLM GPT 퀴즈 게임**을 직접 만들어서, 매일 저녁 코어 타임마다 팀원과 함께 해 본 것입니다. 코드가 테스트를 통과했다고 해서 개념을 이해했다는 보장은 없습니다. 그래서 그날 구현한 개념을 질문으로 바꾸고, 게임으로 풀면서 "오늘 배운 것을 정말 설명할 수 있는가"를 확인했습니다.

- 매일 저녁 코어 타임에 팀원이 함께 퀴즈 게임을 했습니다.
- 그날 구현한 Day의 개념을 다룬 문제로 학습 정도를 확인했습니다.

### 이해한 개념

### 어려웠던 점

### 남은 질문

### 다음에 다시 한다면
