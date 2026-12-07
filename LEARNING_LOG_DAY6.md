# 학습 로그

## Day 6 - 2026-12-07

### 오늘 직접 구현한 것

- `LayerNorm.forward()`
- `FeedForward`의 Linear, GELU 층 구성
- `TransformerBlock.forward()`
- 교재를 참고하여 구현은 빠르게 완료했으며, 개념 이해에 집중했다.

### 오늘 특히 헷갈렸던 개념

- LayerNorm에서 `dim=-1`, `keepdim=True`의 의미
- Multi-Head Attention과 FeedForward의 역할 차이
- Shortcut Connection이 기울기 소실을 완화하는 원리

### 막힌 지점과 해결 과정

**1. LayerNorm**

- 처음에는 `dim=-1`이 각 열의 평균을 계산하는 것이라고 생각했다.
- 작은 행렬을 통해 계산 방향과 shape 변화를 비교했다.
- 각 토큰의 임베딩 벡터 내부에서 평균과 분산을 계산하며, `keepdim=True`는 브로드캐스팅을 위해 차원을 유지하는 것임을 이해했다.

**2. FeedForward**

- 처음에는 Multi-Head Attention을 대체하는 모듈이라고 생각했다.
- Transformer Block의 전체 구조를 살펴보며 두 모듈의 역할을 비교했다.
- Attention은 다른 토큰의 정보를 가져오고, FeedForward는 각 토큰의 정보를 독립적으로 가공하는 역할임을 이해했다.

**3. Shortcut Connection**

- 처음에는 기존 신경망의 연산을 건너뛰는 방식이라고 생각했다.
- 교재 그림의 우회 경로와 벡터 덧셈 예시를 통해 동작 방식을 이해했다.
- 기존 연산을 생략하는 것이 아니라 입력을 연산 결과에 더하는 방식이며, 역전파 시 그레이디언트가 전달되는 경로를 추가하여 기울기 소실을 완화한다는 것을 알게 되었다.

### 코드 없이 답할 질문 3개

1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
- 각 토큰의 마지막 차원에 속하는 값들의 평균과 분산을 계산한다.
- 다음 신경망 층이 지나치게 크거나 작은 값에 영향을 받지 않도록 입력값의 분포를 정규화한다.
2. attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?
- Attention이다. Attention은 다른 토큰의 정보를 참고하여서 문맥 벡터를 만든다. 
- 하지만 FeedForward는 각 토큰의 벡터를 독립적으로 변환한다.
3. shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?
- 원소별 덧셈을 수행해야 하기 때문이다.