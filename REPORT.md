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

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed in 2.42s
- 초기 loss와 `ln(vocab_size)` 비교: 5.879 vs 5.704
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): 안바뀜 causal mask로 미래를 가리기 떄문에 과거에 토큰 예측결과는 변하지 않음
- tiny-batch overfit: 초기 loss 5.8503 -> 최종 loss 0.0041 (150 step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 160 | 5 epoch | 7.094 -> 5.458 | 7.063 -> 5.633 |
| Basic | 3000 | 128 |  | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):로컬 CPU
- loss curve: (이미지 첨부)
![alt text](image.png)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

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

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
