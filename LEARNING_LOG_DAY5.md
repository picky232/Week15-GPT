# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 5 - 2026-12-05

### 오늘 직접 구현한 것

- `MultiHeadAttention.forward()` 구현
- Q, K, V를 계산하고 여러 head로 나누기
- Day 4의 `scaled_dot_product_attention()`에 causal mask와 dropout 전달
- head별 결과를 다시 합치고 `out_proj` 적용

### 오늘 특히 헷갈렸던 개념

- `view()`로 차원을 나누는 것과 `transpose()`로 축을 바꾸는 것의 차이
- head를 나눌 때 `(B, T, H, D)`를 거쳐 `(B, H, T, D)`로 바꾸는 이유
- head를 합칠 때 `view()` 전에 `contiguous()`를 붙이는 이유
- 미리 만든 mask를 입력의 토큰 수만큼 잘라 쓰는 이유

### 막힌 지점과 해결 과정

- 증상: 초안에는 `queries.view(...)`만 작성되어 있었고, 그 앞에서 `queries`, `b`, `num_tokens`를 구하는 코드가 빠져 있었다.
- 시도 1: `x.shape`에서 배치 크기와 토큰 수를 구하고, `W_query`, `W_key`, `W_value`로 Q, K, V를 먼저 계산하도록 채웠다. 그다음 feature를 head별로 나누고 축을 바꿨다.
- 시도 2: mask를 입력 길이에 맞춰 자른 뒤 Day 4 함수에 dropout과 함께 넘겼다. 계산 결과는 축을 되돌리고 `contiguous().view(...)`로 합쳤다.
- 해결 또는 다음 확인 항목: `python tools/selfcheck.py --day 5`에서 테스트 12개가 통과했다. head 분리, 미래 토큰을 바꿨을 때 앞쪽 출력 유지, dropout 적용, 각 projection의 gradient 전달을 확인했다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 제공 코드의 주석 | QKV 계산부터 head 분리, attention, head 결합, `out_proj`까지의 순서와 shape | 구현을 1~6번 단계와 대조하고 DAY5 테스트 통과 확인 |
| Day 4 구현 코드 | head를 나눈 텐서에도 기존 attention 함수를 그대로 쓰는 방법 | `scaled_dot_product_attention()`을 재사용하고 head 분리·scaling 테스트 통과 확인 |

### 코드 없이 답할 질문 3개

1. Day 4의 attention 함수를 head마다 반복 호출하지 않아도 되는 이유는?
   - 함수가 마지막 두 축인 `(T, D)`를 기준으로 계산하기 때문이다. 앞에 배치와 head 축이 있어도 각 head의 attention을 한 번에 계산한다.

2. Q, K, V를 여러 head로 나눴다가 다시 합치는 이유는?
   - head마다 나뉜 feature로 attention을 따로 계산해 서로 다른 관계를 학습한다. 그 결과를 합쳐 `out_proj`로 섞는다.

3. `transpose()` 후 `view()` 전에 `contiguous()`가 필요한 이유는?
   - `transpose()`는 축과 stride를 바꾸지만 메모리의 값 배치를 그대로 둔다. 이 상태에서 head와 feature 축을 합치면 `view()`가 실패할 수 있어, 메모리를 연속된 형태로 만든 뒤 합친다.
