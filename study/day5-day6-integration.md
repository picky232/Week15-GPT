# Day 5·6 통합 기록

2026-12-07 기준 `main`의 `49b3d71` 위에 PR #47, #54, #52, #53을 merge commit으로 연결했다. 원본 커밋을 squash하거나 다시 작성하지 않아 각 작성자의 Day 5·6 커밋 해시와 작성 정보가 유지된다.

## 보존한 커밋

| 작성자 | Day 5 | Day 6 |
| --- | --- | --- |
| stereokkh | [`d0d0a43`](https://github.com/picky232/Week15-GPT/commit/d0d0a4338b581dbfeb40652c3e0716c9f2674ec2) | [`5234288`](https://github.com/picky232/Week15-GPT/commit/5234288d7188bb17bc7ee201389a9a6280442213) |
| picky232 | [`c1f4c8f`](https://github.com/picky232/Week15-GPT/commit/c1f4c8f247ee834c23f26bb9ac7c00c09b53a62c) | [`fd9e7cc`](https://github.com/picky232/Week15-GPT/commit/fd9e7cc02f4ec4e79457de5a4aa5023eccfe9f9f) |
| soheesgit | [`132e3d7`](https://github.com/picky232/Week15-GPT/commit/132e3d79b4a9d472035ee89fa5cfc57b85bb486a) | [`4170110`](https://github.com/picky232/Week15-GPT/commit/41701106bfee44a6b2b1836c92b1b839d6e97b3c) |

여섯 구현 커밋과 네 PR의 head 모두 `git merge-base --is-ancestor <sha> HEAD`로 확인했다. #53의 Day 5·6 로그, #52의 노트북 실행 결과와 Manim 영상·소스 변경도 보존했다.

## 남긴 구현

- Day 5는 #53의 단계별 구현을 사용한다. mask를 입력 길이만큼 자른 뒤 bool로 변환하므로 짧은 입력에서 전체 context 크기의 mask를 변환하지 않는다.
- Day 6는 #53의 LayerNorm·FeedForward·TransformerBlock 구현을 사용한다. LayerNorm은 정규화한 뒤 scale·shift를 적용하며, #54도 같은 연산 순서를 사용한다. 실행되지 않는 `raise NotImplementedError`와 완료된 부분의 TODO를 정리했다.
- Day 4 attention helper와 Day 3 Dataset은 현재 `main` 구현을 유지한다. #47·#54에 포함된 예전 helper는 dropout이 전달되면 `attn_weights @ values`를 두 번 계산하지만, `main`은 가중합을 한 번만 계산한다.
- Day 7 PR #55와 로컬에서 작성 중인 Day 7 코드는 통합하지 않는다.

## 수치와 실행 시간 비교

측정 환경은 arm64 CPU, PyTorch 2.15.0, Python 3.14.7, float32, CPU thread 1개다. dropout을 0으로 두고 eval/inference 모드에서 측정했다.

같은 seed로 만든 가중치와 입력을 사용했다. Smoke·Light·Basic·짧은 입력 네 경우에서 출력, attention weight, causal mask를 끈 출력, 입력과 파라미터의 gradient를 비교했다. 모든 구현이 `rtol=1e-5`, `atol=1e-6` 범위에서 일치했다. #47에는 Day 6가 없으므로 LayerNorm·Block 비교에서는 제외했다.

각 칸은 0.2초 이상의 측정을 5라운드 수행한 뒤 구한 중앙값이며 단위는 µs다. 라운드마다 후보 실행 순서를 바꿨다. Day 5·6 코드 자체를 비교하는 아래 표에는 모든 후보에 같은 `main`의 Day 4 helper를 연결했다.

### MultiHeadAttention

| 입력 | #47 | #52 | #53 | #54 |
| --- | ---: | ---: | ---: | ---: |
| smoke | 80.0 | 86.5 | 80.2 | 79.1 |
| light | 334.3 | 334.6 | 333.3 | 334.2 |
| basic | 3623.9 | 3559.1 | 3608.0 | 3395.4 |
| short_context | 41.0 | 40.9 | 40.2 | 40.6 |

### TransformerBlock

| 입력 | #52 | #53 | #54 |
| --- | ---: | ---: | ---: |
| smoke | 331.5 | 326.5 | 330.5 |
| light | 1862.6 | 1884.1 | 1897.7 |
| basic | 13467.1 | 13498.8 | 13513.8 |
| short_context | 147.1 | 143.5 | 146.2 |

공통 helper를 사용한 Block 측정에서 후보 간 중앙값 차이는 각 입력에서 최대 2.5%였다. 입력 크기마다 가장 빠른 후보가 달라 모든 상황에서 가장 빠른 구현이라고 단정하지 않는다. 이 범위에서는 성능 차이보다 불필요한 mask 변환을 줄이고 연산 순서가 명확한 구현을 선택했다.

이 비교는 CPU 실행 시간과 수치 일치 여부를 확인한 것이다. 학습 정확도, 전체 모델 학습 속도, GPU 성능의 우열을 확인한 결과는 아니다.

원본 helper까지 포함한 결과는 [day5-day6-benchmark.json](day5-day6-benchmark.json), 공통 helper를 사용한 전체 수치와 라운드별 측정은 [day5-day6-benchmark-shared-helper.json](day5-day6-benchmark-shared-helper.json)에 있다.

재현 명령:

```bash
python tools/benchmark_day56.py \
  --candidate pr53=d06c1fa \
  --candidate pr52=fd9e7cc \
  --candidate pr54=5234288 \
  --candidate pr47=d0d0a43 \
  --attention-helper-ref 49b3d71 \
  --output /tmp/day5-day6-benchmark.json
```

## 테스트

| 대상 | 기존 테스트 결과 |
| --- | ---: |
| pr47 | 46개 통과 |
| pr52 | 59개 통과 |
| pr53 | 59개 통과 |
| pr54 | 59개 통과 |
| integration | 59개 통과 |

Day 2~5의 BPE·Dataset·single-head attention·multi-head attention 테스트와 Day 6의 LayerNorm·FeedForward·TransformerBlock 테스트를 사용했다. 원본 후보는 현재 main의 동일한 테스트로 확인했고, 통합본도 같은 범위를 통과했다.

```bash
python -m pytest tests/test_bpe.py tests/test_dataset.py \
  tests/test_attention_practice.py tests/test_attention.py \
  tests/test_model.py::TestLayerNorm \
  tests/test_model.py::TestFeedForward \
  tests/test_model.py::TestTransformerBlock -q
```

원본 출력은 [day5-day6-test-results.json](day5-day6-test-results.json)에 보관했다.
