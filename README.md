# 손글씨 숫자 분류와 기울기 누적

같은 이미지 32장으로 한 번 학습한 결과를 8장씩 기울기를 누적해 재현할 수 있는지 확인한다. `experiment.py`로 A의 첫 갱신, A·B·C 전체 비교, 발표용 4장 조건을 각각 실행한다. 학습과 평가는 CPU에서 실행한다.

## 실행 환경

Python 3.12 환경에서 이 폴더를 열고 필요한 패키지(PyTorch CPU, scikit-learn, NumPy)를 설치한다. 이미지 데이터는 `scikit-learn`의 `load_digits()`에 포함되어 있다.

```text
python -m venv .venv
```

Windows PowerShell에서는 다음 명령으로 설치한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS 및 Linux에서는 `.venv/bin/python -m pip install -r requirements.txt`를 사용한다. macOS에서 `+cpu` 빌드를 찾을 수 없으면 `.venv/bin/python -m pip install torch==2.7.1 scikit-learn==1.7.0 numpy==2.5.4`를 실행한다. 아래 명령의 `python`은 이 가상 환경의 Python을 뜻한다.

## 1. 데이터 준비부터 A의 첫 갱신까지

```text
python experiment.py --mode a-first32 --output-dir a_first32
```

1. `prepare_data()`에서 `load_digits()`의 8×8 이미지 1,797장을 `float32`로 바꾸고, 픽셀을 16으로 나누어 0~1 범위로 맞춘다. 이미지 한 장을 길이 64인 벡터로 펼친다. 정답은 0~9의 `int64` 정수로 둔다.
2. `train_test_split(..., train_size=1280, stratify=labels, random_state=42)`로 학습 1,280장과 테스트 517장을 만든다. 분할 결과의 학습 순서를 그대로 유지한다. `capture_initial_state()`는 시드 42로 `Linear(64, 32) → ReLU → Linear(32, 10)` 모델을 만들고 모든 초기 가중치와 편향을 복사한다.
3. `run_a_first32()`가 학습 데이터의 `[:32]`만 `train()`에 전달한다. 모델을 초기 상태로 복원하고 `zero_grad()`로 기울기를 초기화한다. 32장의 출력 점수와 정답을 `CrossEntropyLoss(reduction="mean")`에 넣고 `backward()`를 한 번 호출한다. `SGD(lr=0.1, momentum=0.0)`의 `step()`을 한 번 호출해 가중치를 갱신한다.
4. 첫 갱신 직후 `model[0].weight.detach().clone()`으로 첫 번째 선형층의 가중치만 별도 복사한다. `W_A.pt`는 이 `(32, 64)` 텐서이고, `initial_state.pt`는 실험을 다시 시작할 때 복원할 전체 초기 모델이다. 두 파일은 `a_first32/`에 저장된다. 콘솔에서 `optimizer steps = 1`, `W_A shape = (32, 64)`와 초기 가중치 대비 최대 변화량을 확인할 수 있다.

## 2. A·B·C를 5에포크씩 실행

```text
python experiment.py --mode all --output-dir results
```

프로그램은 실행 전 C가 A에 가장 가까울 것이라는 가설을 출력한다. 각 실험은 같은 초기 상태로 돌아가고, 같은 학습 순서와 평가 데이터를 사용한다.

| 실험 | 한 번의 순전파 | 가중치 갱신 | 5에포크 예상 갱신 횟수 |
| --- | ---: | --- | ---: |
| A | 32장 | 배치마다 한 번 | 200 |
| B | 8장 | 배치마다 한 번 | 800 |
| C | 8장 | 4개 배치의 기울기를 모은 뒤 한 번 | 200 |

C는 첫 8장 전에 `zero_grad()`를 한 번 호출하고, 8장씩 계산한 평균 손실을 각각 4로 나누어 `backward()`를 호출한다. `step()`은 네 번째 역전파 후에 실행한다. 첫 32장 직후 `(W_A - W).abs().max()`를 과학적 표기법으로 출력한다. 5에포크 뒤에는 갱신 횟수, 테스트 정답 수, 정확도를 출력하고 `results/results.json`에 저장한다. 이 단계에서 `results/`에도 `W_A.pt`와 `initial_state.pt`가 생성된다.

## 3. 발표용 4장 조건 재현

```text
python experiment.py --mode demo --micro-batch-size 4 --baseline-dir results --output-dir results
```

발표에서 실행 전에 4장 묶음 8개를 누적하고, 각 평균 손실을 8로 나누며, 가중치는 한 번만 갱신한다고 예측한다. 명령은 저장된 초기 모델을 복원하고 첫 32장만 처리한다. 갱신 횟수와 `W_A` 대비 가중치 최대 차이를 출력하고 `results/demo.json`에 저장한다.

## 기록된 실행 결과

| 실험 | 첫 32장 뒤 `W_A`와의 최대 차이 | 총 갱신 | 테스트 정답 수 | 정확도 |
| --- | ---: | ---: | ---: | ---: |
| A | `0.00000000e+00` | 200 | 457/517 | 88.39% |
| B | `1.15216449e-02` | 800 | 493/517 | 95.36% |
| C | `7.45058060e-09` | 200 | 457/517 | 88.39% |

4장 조건에서는 첫 32장으로 한 번 갱신했고 최대 차이는 `7.45058060e-09`였다. 8장 제한에서 A의 갱신을 재현하려는 목적에는 C가 적합하다. 이 실행에서 B의 테스트 정확도가 가장 높았으며, 갱신 횟수는 A와 C의 네 배였다.

## 제출용 GitHub 링크 확인

본인 GitHub 저장소에 이 폴더의 내용을 올린 뒤, 보고서 첫 쪽에 본인 프로필 URL과 실제 최종 커밋 URL을 기입한다. 비공개 저장소는 담당 교수가 열람할 수 있도록 권한을 설정한다.
