# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 4 - 2026-12-04

### 오늘 직접 구현한 것

- `scaled_dot_product_attention()` 구현
- Query와 Key의 내적을 통한 Attention Score 계산
- Scaling과 Softmax를 통한 Attention Weight 계산
- Causal Mask 및 Dropout 적용
- Value의 가중합을 통한 Context Vector 계산

### 오늘 특히 헷갈렸던 개념

- Q, K, V 벡터와 학습 가능한 가중치 행렬의 차이
- Attention Score 행렬에서 행과 열이 의미하는 것
- 2차원 행렬과 3차원 텐서의 전치 연산 차이
- Causal Mask 적용 이후에도 Scaling을 동일하게 수행해야 하는 이유
- Dropout 적용 전후의 Attention Weight를 구분해야 하는 이유

### 막힌 지점과 해결 과정

**1. 다차원 텐서의 행렬 곱셈**

- 증상: Query와 Key의 내적을 계산할 때 전치할 축을 지정하는 데 어려움이 있었다.
- 내가 세운 가설: 2차원 행렬과 마찬가지로 `.T`를 사용하면 될 것이라고 생각했다.
- 시도 1: `keys.T` 사용
- 시도 2: `keys.transpose(-2, -1)` 사용
- 해결: `.T`는 전체 차원의 순서를 뒤집으므로, 배치 차원을 유지하기 위해 마지막 두 축만 전치하도록 수정했다.

**2. Causal Mask 적용 후 Scaling**

- 증상: 마스킹된 점수를 기존 Attention Score로 나누도록 작성했다.
- 원인: 마스킹과 Scaling의 역할을 혼동했다.
- 해결: 마스크 유무와 관계없이 Key 벡터 차원의 제곱근으로 나누어야 한다는 것을 이해하고 수정했다.

**3. Dropout 적용 및 반환값 처리**

- 시도 1: 반환하는 Attention Weight에 직접 Dropout을 적용했다.
- 시도 2: 기존 `attn_weights` 변수에 Dropout 결과를 덮어썼다.
- 해결 방향: 과제의 반환 조건에 따라 Context Vector 계산에만 Dropout이 적용된 가중치를 사용하고, 기존 Attention Weight는 유지해야 한다는 것을 이해했다.

### 참고 기록

| 출처 | 무엇을 참고했는가 | 내 코드에서 검증한 방법 또는 확인 항목 |
| --- | --- | --- |
| 교재 | QKV, Scaled Dot-Product Attention, Causal Mask, Dropout의 동작 원리 | 교재의 계산 순서와 구현 코드 비교 |
| AI | `torch.randn(1, 4, 4)`의 의미와 다차원 텐서의 내적 방법 | `transpose(-2, -1)`을 사용하도록 수정 |
| AI | 마스킹 이후 Scaling에서 발생할 수 있는 NaN의 원인 | 분모를 `keys.shape[-1]**0.5`로 수정 |
| AI | Dropout 적용 위치와 반환값의 차이 | Context Vector 계산과 Attention Weight 반환을 분리하는 방법 확인 |

### 코드 없이 답할 질문 3개

1. attention score의 (i, j)는 무엇을 뜻하는가?
    - i번째 토큰의 Query와 j번째 토큰의 Key 사이의 관련성을 나타내는 점수
2. score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?
    - 벡터의 차원이 커질수록 내적 점수의 크기가 너무 커질 수도 있다
    - 그 결과 Softmax 결과가 극단적으로 치우치고 Gradient 결과는 작아진다
3. causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?
    - 대각선은 현재 토큰 자신에 대한 Attention Score이기 때문이다. 
    - 다음 토큰을 예측할 때 과거 토큰뿐만 아니라 현재 토큰의 정보도 참고할 수 있어야 한다.