# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

문장을 그대로 넣을 수는 없어서 먼저 UTF-8 byte로 바꾸고, BPE로 자주 붙어 나오는 byte끼리 합쳐서 token ID 줄을 만든다. 이 줄을 일정 길이로 잘라 input을 만들고, 한 칸 뒤로 민 것을 target으로 쓴다. 그러면 자리마다 "여기까지 보고 다음 token 맞히기" 문제가 생긴다.

모델 안에서는 token embedding과 position embedding을 더해서 (B, T, C) 벡터를 만든다. 이걸 TransformerBlock 여러 개에 통과시키는데, 블록 안에서 attention은 앞쪽 token들 정보를 섞어 오고 FeedForward는 token마다 따로 변환한다. 마지막에 final_norm을 거쳐 out_head가 자리마다 vocab 크기만큼의 점수(logits)를 낸다.

학습할 때는 이 점수와 target으로 cross entropy를 구하고, 생성할 때는 마지막 자리 점수에서 제일 큰 token을 골라 뒤에 붙이는 걸 반복한다. 분류는 out_head만 2칸짜리로 바꾸고, pad를 뺀 마지막 진짜 token 자리의 점수로 긍정/부정을 고른다.

Transformer Explainer 관찰:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

get_pair_counts는 처음엔 dict로 직접 셌는데 Counter(zip(ids, ids[1:]))로 줄였다. merge_pair는 pair를 찾으면 두 칸을 건너뛰어야 하는데, 안 그러면 [5, 5, 5]가 겹쳐서 합쳐진다. 정답은 [99, 5].

train에서 헷갈렸던 건 개수가 같은 pair가 여러 개일 때였다. (count, -p[0], -p[1])로 비교해서 ID가 작은 쪽을 고르게 했고, 제일 많은 pair가 1번밖에 안 나오면 멈춘다. 그리고 merges에 기록만 하고 끝내면 안 되고 ids에도 바로 merge_pair를 적용해야 다음 반복에서 합쳐진 token끼리 다시 짝을 지을 수 있다. 손으로 계산한 'aaabdaaabac'의 merge 순서랑 결과가 같은 것도 확인했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

target이 input보다 한 칸 더 필요해서 i + 1 + max_length가 전체 길이를 넘으면 멈추게 했다. 첫 batch에서 input[1:]과 target[:-1]이 같은 걸로 한 칸 차이를 확인했다. 창 경계에서 한글 3byte가 잘리면 decode 결과 끝에 �가 보이는데, 이건 오류가 아니라 글자가 중간에 잘린 것이다.

embedding 쪽은 같은 token이라도 자리가 다르면 tok + pos 벡터가 달라지는 걸 봤다. 위치 정보가 position embedding으로 들어간다는 걸 이걸로 이해했다.

### 2.3 Attention (single-head, causal multi-head)

Day 4 함수를 Day 5에서 (B, H, T, D) 그대로 넣어 쓰려고 축을 전부 -1, -2로 지정했다. mask는 softmax 전에 -inf로 채워야 행 합이 1로 유지된다. sqrt(D)로 나누는 건 D=64 예제에서 직접 비교해 봤는데, 안 나누면 확률이 한 칸에 0.87로 몰렸다.

multi-head에서는 view(B, T, H, D) 다음에 transpose(1, 2)를 해야 한다. 바로 (B, H, T, D)로 view 하면 shape는 맞는데 token이랑 head가 섞인다. 다시 합칠 때는 transpose 때문에 메모리가 연속이 아니라서 contiguous() 후에 view 했다. 노트북에서 contiguous 없이 view 해서 오류 나는 것도 확인했다. mask buffer는 context_length 크기라 [:T, :T]로 잘라서 썼다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 batch가 아니라 마지막 축 기준으로 평균, 분산을 구하고 unbiased=False로 해서 nn.LayerNorm이랑 값을 맞췄다. FeedForward는 위치 0만 바꿨을 때 나머지 위치 출력이 그대로였고 MHA는 바뀌었다. token끼리 정보를 섞는 건 attention 쪽이다.

GPTModel에서는 위치 번호를 torch.arange(seq_len, device=in_idx.device)로 만들었다. device를 안 주면 mps에서 "Passed CPU tensor to MPS op" 오류가 난다.

calc_loss_batch에서 제일 헷갈린 건 target 모양이었다. logits는 flatten(0, 1)로 (B·T, V), target은 flatten()으로 (B·T,)로 펼친다. 처음엔 target도 (B·T, 1)이어야 한다고 생각했는데, cross_entropy는 행마다 정답 칸 번호 하나만 받아서 (N,)이 맞다. (N, 1)로 넣으면 multi-target 오류가 난다.

generate_text_simple은 뒤쪽 context_size개만 잘라서 넣고, 마지막 자리 logits에서 argmax(keepdim=True)로 (B, 1)을 만들어 cat 했다. 여기서 dim=-1을 dim=-11로 잘못 써서 한 번 막혔다(5장).

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

전부 requires_grad=False로 얼린 다음에 out_head를 Linear(C, 2)로 바꿨다. 새로 만든 Linear는 기본이 학습 가능이라 따로 풀 필요가 없고, 순서를 반대로 하면 새 head까지 얼어버린다. 그다음 마지막 TransformerBlock이랑 final_norm만 다시 풀었다.

last_token_logits는 행마다 pad가 아닌 개수에서 1을 빼서 마지막 진짜 token 위치를 구한다. [[4, 6, 0, 0]]이면 1. 전부 pad인 행이 -1이 되지 않게 clamp(min=0)을 붙였다. 교재처럼 [:, -1, :]를 쓰면 pad 자리를 읽어서 pad 길이에 따라 결과가 바뀐다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed
- 초기 loss와 `ln(vocab_size)` 비교: 5.834 vs 5.704 (Smoke, V=300). 학습 전엔 300칸 확률이 거의 고르게 퍼져서 정답 확률이 1/300 정도라 ln 300 근처가 나온다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): mask를 켜면 대각선 위쪽이 전부 0이고, 끄면 0번 행도 뒤쪽 위치에 weight가 퍼진다. 위치 5~7만 바꿨을 때 위치 0~4 출력은 그대로였다.
- tiny-batch overfit: 초기 loss 5.850 -> 최종 loss 0.0030 (200 step). 50 step 만에 0.01대로 떨어져서 embedding부터 loss까지 연결은 된 걸로 봤다. 외운 거라 생성 품질까지 확인되는 건 아니다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch 완료 | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 5 epoch 완료 | 7.094 -> 5.458 | 7.063 -> 5.633 |
| Basic | 3000 | 128 | | | 미실행 | | |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 Mac(Apple Silicon) mps, torch 2.15.0. Smoke는 노트북에서 돌렸고, Light와 감성 분류는 노트북과 같은 설정으로 Claude Code가 스크립트로 다시 돌린 결과다(6장). Light 학습은 16초 걸렸다.
- loss curve: (이미지 첨부)

![Smoke loss](images/loss_smoke.png)

![Light loss](images/loss_light_rerun.png)

Light는 처음 100 step 정도에 7.1에서 6.3까지 빨리 내려가고, 300 step까지 잠깐 멈췄다가 다시 내려갔다. val도 같이 내려가서 아직 과적합은 아닌 것 같다.
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Light, "이 영화는", greedy 40 token. 1 epoch 후엔 "이는이는이는..."만 반복했고, 5 epoch 후엔 "이 영화는거지고 이영화 / 내가 있이 없는 90년전에 � / 도 아름다면 ㅇ�이 있이 아깝 / 정말�이다." 정도가 나왔다. '정말', '아깝' 같은 리뷰 단어는 나오는데 문장은 안 된다. Smoke는 merge가 40개뿐이라 거의 다 �로 깨졌다.
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): Smoke backbone은 리뷰 2,000/500개, max_length 32, 2 epoch. Light backbone은 4,000/800개, max_length 64, 3 epoch. 둘 다 batch 16, lr 5e-4.
- 감성 분류 loss, 관찰 정확도, 예측 예시: Smoke는 val loss 0.732 -> 0.699, val 정확도 49.69%로 거의 찍는 수준이었다. Light는 val loss 0.812 -> 0.690, val 정확도 56.56% -> 59.69%. train 정확도는 77.50%까지 올라가서 val과 차이가 벌어지기 시작했다. 정확도는 eval_iter=5라 val 320개로만 잰 값이다.

  Light 예측 예시: "블랙 코미디가 싫어요." 정답 부정 / 예측 부정, "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!" 정답 긍정 / 예측 긍정, "개재미없다. 감독의 연출력의 한계" 정답 부정 / 예측 긍정(틀림).

  같은 문장에 pad를 2개, 8개 붙였을 때 last_token_logits 결과는 같았고 [:, -1, :]는 달랐다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (selfcheck의 테스트 2 errors, shape trace 실패) | `python tools/selfcheck.py --day 7 --trace` | tensor 이전 단계. `which python` = `/opt/anaconda3/bin/python`(conda base)이고 base에는 torch가 없음 | 과제 패키지는 `gpt-lab` 환경에만 설치되어 있는데 base 환경으로 실행함 | `conda activate gpt-lab` 후 같은 명령 실행 → shape trace `(2, 8)` → `(2, 8, 300)` 정상 출력 |
| `IndexError: Dimension out of range (expected to be in range of [-2, 1], but got -11)` (`generate_text_simple` 테스트 4개 + `test_temperature_zero_is_greedy` 실패) | `pytest tests/test_model.py -q` | 마지막 위치 logits가 `(B, V)`라 축이 2개뿐인데 `argmax(probas, dim=-11, keepdim=True)`로 없는 축을 지정 | `dim=-1`에 1을 하나 더 쓴 오타 | `dim=-1`로 수정 → `TestGenerateTextSimple` 통과 |
| `AttributeError: 'NoneType' object has no attribute 'dim'` (`TestCalcLossBatch` 3개, `test_can_memorize_one_batch` 실패) | `pytest tests/test_train.py -q -x` | `calc_loss_batch`가 tensor 대신 `None`을 반환. 테스트가 loss tensor에 `.dim()`을 호출하다 실패 | `raise NotImplementedError`만 주석 처리하고 계산과 `return`이 없었음 | `cross_entropy(logits.flatten(0, 1), target.flatten())`를 반환하도록 구현 → `selfcheck --day 7` 28 passed |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI (Claude Code) | Day 7 테스트 실패 원인 확인 | `GPTModel.forward`, `generate_text_simple` 직접 구현 후 selfcheck 실행 | 원인 3가지 확인: 기본 `python`이 conda base라 torch 없음 → `conda activate gpt-lab`, `argmax(dim=-11)` 오타 직접 수정, `calc_loss_batch` 본문 없음(`None` 반환). 수정 후 generate 테스트 통과 |
| HINTS.md Day 7 3단계 + AI (Claude Code) | `calc_loss_batch` 구현. **코드는 AI가 작성**했고 그 코드를 보며 이해함 | `raise`만 주석 처리한 상태(본문 없음), HINTS 3단계 의사코드 확인 | `python tools/selfcheck.py --day 7` 28 passed. 작은 tensor(N=6, V=5)로 정답 칸 확률을 직접 골라 `-log` 평균 낸 값 2.1909 = `F.cross_entropy` 결과 2.1909 확인. target을 `(6, 1)`로 넣으면 `multi-target not supported` 오류가 나는 것 확인 |
| AI (Claude Code) | position index를 `in_idx.device`에 만드는 이유 | 직접 `torch.arange(seq_len, device=in_idx.device)`로 구현 | mps에서 device 없이 만든 `arange`(cpu)로 mps 가중치를 조회해 `RuntimeError: Passed CPU tensor to MPS op` 재현, `device=in_idx.device`면 정상 |
| AI (Claude Code) | 학습 전 생성 결과에 `�`가 나오는 이유, 영어 prompt가 교재처럼 안 나오는 이유 | 학습 전 모델로 "이 영화는" 생성 | token별 byte를 출력해 UTF-8 시작·이어지는 byte 조합이 깨지는 위치 확인(15개 중 7곳). Smoke vocab 구성(1byte 256 + merge 40 + 특수 4) 확인, "Every effort moves you"가 token 22개로 쪼개짐 확인 |
| AI (Claude Code) | Day 8 `prepare_for_classification`, `last_token_logits` 코드 | 감성 분류, requires_grad 개념을 먼저 물어보고 공부함. 구현은 직접 시도하지 않고 코드를 받아서 직접 입력함 | `selfcheck --day 8` 11 passed. `[[4, 6, 0, 0]]`에서 last가 1인 걸 손으로 확인 |
| AI (Claude Code) | REPORT 1~4장 초안, Light 학습·감성 분류 실행 | Smoke 학습과 검증 셀은 노트북에서 직접 실행 | 노트북 셀 47, 49, 50과 같은 설정으로 돌린 로그를 보고 숫자를 옮김. `selfcheck --all` 84 passed |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
