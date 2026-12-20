# 공장 작업자 행동 인식

MediaPipe 3D 자세와 손목 주변 영상 조각으로 5가지 작업 동작을 영상 단위로 분류한다. 기준 모델은 제공된 MLP다. 최종 모델은 뼈대 LSTM이 먼저 분류한 뒤, 걷기 계열 두 클래스에 한해 손 조각 CNN의 확률을 결합한다.

## 1. 환경 준비

**Python 3.10 (64비트)**과 패키지 설치에 필요한 인터넷 연결을 준비한다. GitHub에서 받은 ZIP을 풀고 `README.md`가 있는 폴더에서 아래 명령을 실행한다. Windows CPU에서 검증했다.

```powershell
python u0_prepare_environment.py
```

Windows에서 여러 Python 버전을 사용한다면 `py -3.10 u0_prepare_environment.py`로 3.10을 선택한다. macOS/Linux에서는 `python3.10 u0_prepare_environment.py`를 사용한다.

설치 스크립트는 프로젝트의 `.venv`를 만들고, 그 환경에서 `python -m pip install -r requirements.txt`와 `python -m pip check`를 실행한다. 수동으로 설치할 때도 같은 `requirements.txt`를 사용한다. GPU와 Unity는 아래 재현 과정의 필수 조건이 아니다.

이후 명령의 `python`이 이 가상환경을 사용하도록 현재 터미널에서 활성화한다.

| 터미널 | 활성화 명령 |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows 명령 프롬프트 | `.\.venv\Scripts\activate.bat` |
| macOS/Linux | `source .venv/bin/activate` |

PowerShell에서 활성화 스크립트 실행이 차단되면, 아래 명령의 `python`을 `.\.venv\Scripts\python.exe`로 바꿔 실행한다.

## 2. 데모와 테스트 평가

### 단일 클립과 브라우저 데모

```bash
python scripts/u6_predict.py --input WalkingWithDrill_g04_c02
```

[http://localhost:8080](http://localhost:8080)에서 3D 뼈대를 확인한다. 터미널에서 정답, 예측 라벨, 확신도, MLP와의 비교를 확인할 수 있다. 이 예시의 정답은 `WalkingWithDrill`이고 최종 모델은 `Walking`으로 분류한다. `--no_viser`를 붙이면 결과만 출력한다. 종료는 `Ctrl+C`다.

### 저장된 모델로 테스트 140개 평가

```bash
python scripts/u6_predict.py --split test --seed 42 --no_viser
```

시드 42의 예상 정확도는 MLP **0.907**, 뼈대 LSTM **0.957**, 2단계 **0.971**이다. 영상별 정답과 예측은 `results/predictions/`에 CSV로 저장된다.

## 3. 학습 재현

제공 코드 기준 재실행 순서는 **`p1_2 → p2 → p3 → p4`**다. 이 프로젝트에서는 포함된 키포인트를 입력으로 **`u2 → u3 → u6`** 순서로 실행한다. `u2`가 전처리와 특징 계산, 데이터셋 생성을 맡고, `u3`이 학습과 평가, `u6`이 예측과 시각화를 맡는다. `u0_prepare_environment.py`는 환경 설치 단계다.

### 기준 MLP와 최종 LSTM을 다시 학습

```bash
python scripts/u2_create_dataset.py --tag e0_given --features given
python scripts/u3_train.py --data e0_given --model mlp --seeds 42 43 44 --run e0_given_mlp --fresh
python scripts/u2_create_dataset.py --tag kc0_compact_sum --features compact --extra sum --sampling resample
python scripts/u3_train.py --data kc0_compact_sum --model lstm --standardize 1 --optimizer adamw --seeds 42 43 44 --run kc0_compact_sum_lstm_std --fresh
```

`--fresh`는 기존 가중치와 관계없이 새로 학습한다. 위 명령은 동일한 실행 이름의 체크포인트와 결과를 갱신한다. 학습 데이터셋은 `data/dataset_hri30/`, 체크포인트는 `checkpoints/`, 요약·혼동행렬·오답 CSV는 `results/<실행 이름>/`에 생성된다. 기준 모델은 제공 코드의 `p2` 시퀀스 생성과 `p3`의 `ActionMLP`를 재사용한다.

### 2단계 결과 재현

```bash
python scripts/u4_run_experiments.py --only kc0_compact_sum_lstm_std --cv --redo
python scripts/u12_two_stage.py
```

첫 명령은 그룹 교차검증용 LSTM을 학습한다. 둘째 명령은 테스트 3개 시드와 교차검증 5개 폴드를 평가한다. 저장소에 포함한 `data/hand_prob/`의 CNN 출력값을 사용하며, 결과는 `results/hand/two_stage.md`와 `results/hand/two_stage.json`에 생성된다. CNN 자체를 다시 학습하는 방법은 아래에 있다.

### 직접 촬영한 5개 클립 평가

```bash
python scripts/u14_my_videos.py
```

저장된 키포인트와 손 조각 확률로 예측한다. 결과는 `results/my_videos/my_videos.md`에서 확인한다.

## 4. 결과 요약

| 방식 | 입력 및 모델 | HRI30 테스트 정확도 | 그룹 교차검증 정확도 |
| --- | --- | ---: | ---: |
| 기준 MLP | 1초 윈도우, 30×99 좌표 | 0.895 ± 0.033 | 0.886 ± 0.071 |
| 뼈대 LSTM | 영상 전체 30×22, LSTM(64) + 선형층 | 0.948 ± 0.013 | 0.906 ± 0.046 |
| 최종 2단계 | 뼈대 LSTM + 32×32 손 조각 CNN | **0.974 ± 0.003** | **0.960 ± 0.033** |

테스트는 영상 140개에 대한 시드 42·43·44의 평균과 표준편차다. 교차검증은 별도 테스트 그룹을 제외한 영상 350개의 5개 폴드를 사용했다. 최종 모델은 `WalkingWithDrill → Walking` 오답을 LSTM의 16건에서 6건으로 줄였다(세 시드 합계). 모델 설정 선택에 HRI30 테스트 결과를 참고했으므로, 성능 해석에 교차검증 결과도 함께 사용한다.

다른 사람·장소·카메라에서 직접 촬영한 5개 클립의 별도 평가에서는 MLP 6/15, LSTM 7/15, 최종 2단계 9/15였다(5클립 × 3시드). 동작별 오류, 실험 근거와 실패 분석은 [업그레이드 기록](UPGRADE_LOG.md), [2단계 평가](results/hand/two_stage.md), [혼동행렬](results/report/cm_11_two_stage.png)에서 확인할 수 있다.

## 데이터와 저장소 구성

[HRI30 공개 데이터셋](https://zenodo.org/records/5833411)에서 `Walking`, `WalkingWithDrill`, `PickUpDrill`, `UsingTheDrill`, `MoveForwardWhileDrilling` 5개 클래스를 사용했다. 각 클래스는 98개 클립이며, 학습 g05–g12(280개), 검증 g13–g14(70개), 테스트 g01–g04(140개)로 촬영 그룹을 분리했다. HRI30에서 테스트까지 확보한 이유와 직접 촬영 평가의 조건은 [데이터 준비 및 평가 기록](UPGRADE_LOG.md)에 있다.

| 경로 | 내용 |
| --- | --- |
| `data/hri30_manifest.csv` | 클래스 라벨, 그룹, 학습·검증·테스트 분할 |
| `data/raw_keypoints/`, `data/test_keypoints/` | HRI30에서 추출한 키포인트 |
| `data/my_keypoints/`, `data/hand_prob/` | 직접 촬영 5개의 키포인트와 2단계 평가용 CNN 출력 |
| `checkpoints/` | 기준 MLP·최종 LSTM 3개 시드 및 손 조각 CNN 5개 폴드의 가중치 |
| `scripts/`, `utils/`, `results/` | 학습·평가·데모 코드, 뷰어, 실험 결과와 그림 |
| `unity/` | 선택 사항인 Unity 시각화용 추가 코드·씬·CSV |

원본 영상과 데모 MP4는 저장소에 포함하지 않는다. 제출용 MP4는 E-class용 산출물이다. 포함된 키포인트만으로 위의 학습·테스트 평가·브라우저 데모를 실행할 수 있다.

### 원본 영상에서 다시 시작하는 경우

HRI30 원본 ZIP을 별도로 받은 경우 다음 순서로 키포인트와 손 조각 CNN을 다시 만들 수 있다. 추출 후 §3의 LSTM 학습과 2단계 평가를 실행한다.

```bash
python scripts/u0_prepare_hri30.py --zip "HRI30.zip"
python scripts/u1_extract_keypoints.py --workers 4
python scripts/u10_hand_patches.py
python scripts/u11_hand_cnn.py
```

원본 영상 위에 예측을 그린 데모는 `python scripts/u8_make_demo.py --per_group 1`로 만들 수 있다. 로컬 출력 경로는 `data/output/demo.mp4`다. 추가 실험 목록은 `python scripts/u4_run_experiments.py --list`로 확인할 수 있다.
