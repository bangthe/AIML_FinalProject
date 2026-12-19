# 공장 작업자 행동 인식 (MediaPipe 3D 키포인트 + PyTorch)

영상에서 MediaPipe Pose 로 3D 키포인트를 뽑고, 그 키포인트만으로 작업자의 동작 5가지를 분류한다.
제공된 기본 코드(`p1`~`p4`)는 그대로 두고, 업그레이드한 코드는 `u`로 시작하는 새 파일로 추가했다.

- 데이터: [HRI30](https://zenodo.org/records/5833411) (CC BY 4.0) 중 5개 동작, 동작당 98클립
- 클래스: `Walking`, `WalkingWithDrill`, `PickUpDrill`, `UsingTheDrill`, `MoveForwardWhileDrilling`
- 분할: **그룹 단위** — train g05~g12 (280개) / val g13~g14 (70개) / test g01~g04 (140개, 학습에 쓰지 않음)
- 디폴트 코드에서 출발해 과정에서 만난 문제마다 무엇을 추가·조정했고 결과가 어땠는지(그대로였거나 나빠진 것 포함), 거기서 배운 점: [UPGRADE_LOG.md](UPGRADE_LOG.md)

## 결과 요약

| | 입력 | 모델 | 파라미터 | 교차검증 영상 정확도 | test 영상 정확도 (시드 3개) |
|---|---|---|---|---|---|
| 디폴트 코드 | 원본 좌표 30×99, 1초 윈도우 (제공된 `p2` 방식 그대로) | 제공된 `ActionMLP` | 388,869 | 0.886 ± 0.071 | 0.895 ± 0.033 |
| 최종 | 각도·거리 특징 20 + 영상 요약 2 = 30×22, 영상 전체, 표준화 | LSTM(64) + Linear | 22,853 | 0.906 ± 0.046 | 0.948 ± 0.013 |
| 최종 + 손 조각 CNN (2단계) | 위와 같음 + 손 주변 영상 조각 32×32 | 위의 LSTM, 걷는 두 클래스일 때만 손 조각 CNN 과 평균 | 22,853 + 23,873 | **0.960 ± 0.033** | **0.974 ± 0.003** |

- 교차검증: test 를 뺀 그룹 10개를 2개씩 5묶음으로 나눠 번갈아 검증 (검증 영상 350개).
- 디폴트 코드의 test 오답은 두 쌍에 몰려 있었다: `WalkingWithDrill → Walking` 27개, `UsingTheDrill → MoveForwardWhileDrilling` 13개 (3시드 합).
  최종 모델에서는 뒤쪽이 13 → 1, 앞쪽이 27 → 16 으로 줄었다.
- 남은 `WalkingWithDrill → Walking` 은 드릴을 팔을 내린 채 들고 걷는 클립이다.
  키포인트에는 드릴이 없어서 팔 자세로는 구분할 수 없다 (UPGRADE_LOG 파트 3, 파트 10).
- 그래서 손목 주변의 영상을 잘라 "손에 물체를 들고 있는가"를 보는 작은 CNN 을 더했다 (UPGRADE_LOG 파트 11). LSTM 은 그대로 두고, 그 답이 걷는 두 클래스 중 하나일 때만
  CNN 의 값과 평균 낸다. `WalkingWithDrill → Walking` 이 test 16 → 6, 교차검증 21 → 10 으로 줄었다.
  27 → 16 으로 줄어든 것은 "그냥 걷는 영상이 더 멀리 걷는다"는 이 데이터셋의 촬영 방식에 기댄 것이다 (파트 8).
- 설정을 고를 때 test 결과를 봤으므로 test 점수는 낙관적인 값이다. 교차검증 값을 같이 봐야 한다 (UPGRADE_LOG "남은 일 / 한계").

클래스별 (test 140개 × 시드 3개, 최종 2단계):

| 클래스 | precision | recall | F1 |
|---|---|---|---|
| Walking | 0.933 | 1.000 | 0.966 |
| WalkingWithDrill | 0.963 | 0.917 | 0.939 |
| PickUpDrill | 1.000 | 0.964 | 0.982 |
| UsingTheDrill | 1.000 | 0.988 | 0.994 |
| MoveForwardWhileDrilling | 0.977 | 1.000 | 0.988 |

**HRI30 밖의 영상** (UPGRADE_LOG 파트 14): 다른 사람·장소·카메라에서, 드릴 대신 손 선풍기를 들고 클래스마다 1개씩 직접 찍은 영상 5개를 학습에 쓰지 않고 예측만 했다.
시드 3개 × 영상 5개 = 15번 중 디폴트 코드 6번, 뼈대 LSTM 만 7번, 최종(2단계) 9번 맞았다. `MoveForwardWhileDrilling` 은 세 시드 모두, `UsingTheDrill` 은 두 시드에서 틀린다.
선풍기를 두 손으로 얼굴 높이에 든 팔 자세가 HRI30 에서 드릴을 쓰는 자세와 달랐던 것이 주된 원인이다(팔 값만 학습 평균으로 바꿔 넣으면 정답이 된다). 0.974 는 HRI30 안에서의 숫자다.

## 설치

Python 3.10 (3.10.x 에서 확인). GPU 는 필요 없다.

```bash
git clone https://github.com/bangthe/AIML_FinalProject.git
cd AIML_FinalProject
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

모든 명령은 저장소의 맨 위 폴더(`README.md` 가 있는 곳)에서 실행한다. CPU 로 모두 실행했다 (최종 모델 학습은 시드 하나에 약 2초).

## 바로 해 보기 (내려받은 상태 그대로, 영상 없이)

저장소에는 키포인트와 학습된 모델이 들어 있어서 아래 네 줄은 다른 준비 없이 실행된다.

```bash
# 학습 명령: 키포인트 -> 데이터셋 -> 최종 모델 학습 + test 평가 (시드 3개, 합쳐서 1분 안쪽)
python scripts/u2_create_dataset.py --tag kc0_compact_sum --features compact --extra sum --sampling resample
python scripts/u3_train.py --data kc0_compact_sum --model lstm --standardize 1 --optimizer adamw --seeds 42 43 44 --run kc0_compact_sum_lstm_std

# 데모: test 영상 하나를 예측하고 3D 뼈대로 재생 (브라우저에서 http://localhost:8080, Ctrl+C 로 끝냄)
python scripts/u6_predict.py --input WalkingWithDrill_g02_c04

# test 140개 전부 예측 -> results/predictions/*.csv (저장된 모델로, 학습 없이)
python scripts/u6_predict.py --split test
```

재실행 순서는 제공된 코드의 `p1 → p1_2 → p2 → p3 → p4` 에 대응해 `u0 → u1 → u2 → u3 → u6` 이다 (`u0`, `u1` 은 원본 영상이 있어야 하므로 저장소만으로는 `u2` 부터).

## 실행 순서

저장소에는 원본 영상과 데모 영상을 올리지 않는다 (`.gitignore`). 키포인트(`data/raw_keypoints`, `data/test_keypoints`)가 들어 있으므로 3번부터 실행할 수 있고,
최종 모델과 디폴트 모델의 체크포인트(`checkpoints/`)도 들어 있어서 학습 없이 바로 예측(`u6_predict.py`)을 해 볼 수 있다.

```bash
# 1. HRI30.zip 에서 필요한 클래스의 영상만 꺼내고 분할표(data/hri30_manifest.csv)를 만든다
python scripts/u0_prepare_hri30.py --zip "<HRI30.zip 경로>"

# 2. 영상 -> 3D 키포인트 (4프로세스로 약 54분)
python scripts/u1_extract_keypoints.py --workers 4

# 3. 키포인트 -> 학습용 데이터셋 (최종 설정)
python scripts/u2_create_dataset.py --tag kc0_compact_sum --features compact --extra sum --sampling resample

# 4. 학습 + test 평가 (시드 3개)
python scripts/u3_train.py --data kc0_compact_sum --model lstm --standardize 1 --optimizer adamw --seeds 42 43 44 --run kc0_compact_sum_lstm_std

# 디폴트 코드 (제공된 p2 의 시퀀스 만들기 + 제공된 p3 의 ActionMLP 를 그대로 불러 씀)
python scripts/u2_create_dataset.py --tag e0_given --features given
python scripts/u3_train.py --data e0_given --model mlp --seeds 42 43 44 --run e0_given_mlp
```

예측 (제공된 `p4` 의 업그레이드). 최종 모델과 디폴트 코드 모델의 예측을 나란히 출력하고, Unity 용 CSV(`data/output/`)를 저장한 뒤 viser 로 재생한다.

```bash
python scripts/u6_predict.py                                    # 예시 test 영상 하나 (브라우저에서 http://localhost:8080)
python scripts/u6_predict.py --input WalkingWithDrill_g02_c04   # 클립 이름이나 키포인트 npz 경로 (이 클립은 실패 사례)
python scripts/u6_predict.py --video my_video.mp4 --label UsingTheDrill   # 직접 찍은 영상: 키포인트 추출부터
python scripts/u6_predict.py --split test                       # test 140개 전부 -> results/predictions/*.csv
```

`--split test` 로 얻는 정확도는 학습 때 저장된 값과 같아야 한다 (시드 42: 최종 0.957, 디폴트 0.907).
모델은 배운 5개 동작 중 하나를 반드시 고르므로, 다른 동작이 찍힌 영상에서는 예측에 의미가 없다 (UPGRADE_LOG "예측").

데모 영상과 보고서용 그림:

```bash
python scripts/u8_make_demo.py --my --per_group 1 --unity_frames data/output/unity_frames --out demo_final.mp4
                                               # 제출한 데모(131초): 직접 찍은 영상 5개 + test 영상 20개(클래스·그룹마다 1개, 25개 중 23개 정답) + Unity 시각화 24초
                                               # --unity_frames 는 Unity 메뉴 Tools > Action Demo > Record Demo Frames 가 저장한 화면이다. 빼면 앞의 두 부분만 만든다
python scripts/u8_make_demo.py                 # test 영상 40개(클래스·그룹마다 2개)에 뼈대와 예측 라벨을 그려 data/output/demo.mp4 로
python scripts/u8_make_demo.py --video my_video.mp4 --label UsingTheDrill   # 직접 찍은 영상으로
python scripts/u7_report_figures.py            # 바꾼 것별 전후 혼동행렬, 결과 표, 학습 곡선 -> results/report/
```

`u8` 은 원본 영상(`data/raw_videos`, `--my` 는 `data/my_videos` 도)이 있어야 한다. 영상을 고르지 않고 규칙대로 뽑으며, 화면에는 뼈대, 예측 라벨과 확신도, 정답, 누적 정답 수가 나온다. `u7` 은 저장된 결과(`results/`)만 읽는다.

문서에 나오는 모든 실험은 이름으로 다시 돌릴 수 있다.

```bash
python scripts/u4_run_experiments.py --list                      # 실험 목록
python scripts/u4_run_experiments.py --only "kc0_compact_sum_lstm_std"        # test 평가 (시드 3개)
python scripts/u4_run_experiments.py --only "kc0_compact_sum_lstm_std" --cv   # 그룹 교차검증
# 저장소에는 결과 요약(results/)이 들어 있어서 끝난 실험은 건너뛴다. 처음부터 다시 학습하려면 --redo 를 붙인다
python scripts/u5_diagnose.py --run e1_raw_mlp                   # 오답 원인 진단 수치와 그림
python scripts/u5_diagnose.py --occlusion e1_raw_mlp m_raw_lstm  # 모델이 무엇을 보고 판단하는지
```

저장소에는 최종·디폴트 모델의 체크포인트만 있다. `u5_diagnose.py` 처럼 다른 실험의 모델을 읽는 명령은 그 실험을 먼저 다시 학습해야 한다 (각각 1분 안쪽):

```bash
python scripts/u4_run_experiments.py --only "e1_raw_mlp" --redo          # --run e1_raw_mlp 에 필요
python scripts/u4_run_experiments.py --only "e1_raw_mlp" --cv --redo     # --occlusion 에 필요 (m_raw_lstm 도 같은 방법으로)
python scripts/u4_run_experiments.py --only "m_raw_lstm" --cv --redo
```

### 재현 점검 (2026-12-19)

이 저장소에 올린 파일만 빈 폴더에 복사하고, 새 가상환경(Python 3.10.22)에 위의 설치 두 줄만 실행한 뒤 확인했다 (Windows 11, CPU).

| 명령 | 결과 | 문서 값 |
|---|---|---|
| `u2` → `u3` (최종 모델 다시 학습, 시드 3개) | test 0.948 ± 0.013 | 0.948 ± 0.013 |
| `u2` → `u3` (디폴트 코드 다시 학습) | test 0.895 ± 0.033 | 0.895 ± 0.033 |
| `u6_predict.py --split test` (저장된 모델) | 뼈대만 0.957, 2단계 0.971, 디폴트 0.907 | 같음 |
| `u4 --cv --redo` → `u12_two_stage.py` | test 0.974 ± 0.003, 교차검증 0.960 ± 0.033 | 같음 |
| `u6_predict.py --input …`, viser 뷰어 2개 | 예측 출력, `http://localhost:8080` 열림 | - |
| `u14_my_videos.py`, `u9_speed_test.py`, `u7_report_figures.py`, `u5_diagnose.py` | 실행됨 (영상 없이, 올려 둔 키포인트로) | - |

원본 영상이 있어야 하는 `u0`, `u1`, `u8`, `u10`, `u11` 은 이 점검에 넣지 못했다 (영상이 없으면 어떤 파일이 없는지 알리고 멈춘다).

3D 포즈 확인 (viser):

```bash
python utils/viser_clip_viewer.py     # 브라우저에서 http://localhost:8080
python utils/viser_predict_viewer.py  # 예측 결과 뷰어: 영상을 골라 가며 두 모델의 예측, 원본 영상, 모델 입력을 같이 본다
python utils/viser_predict_viewer.py --clip WalkingWithDrill_g04_c02   # 처음에 열 영상
```

손 조각 CNN 과 2단계 예측 (`UPGRADE_LOG.md` 파트 11). 뼈대에는 드릴이 없어서, 손 주변 영상을 잘라 "손에 물체를 들고 있는가"를 CNN 으로 본다.
원본 영상(`data/raw_videos/`)이 필요하다. 학습해 둔 CNN 5개(`checkpoints/hand_cnn_k*.pth`)와 영상별 값(`data/hand_prob/`)은 저장소에 들어 있어서, 예측과 평가만 할 때는 앞의 두 줄을 건너뛰어도 된다.

```bash
python scripts/u10_hand_patches.py    # 영상 490개에서 두 손 주변을 32x32 로 잘라 data/hand_patches/ 에 (약 5분)
python scripts/u11_hand_cnn.py        # CNN 5개 학습(그룹 5묶음), 영상별 값 저장 -> results/hand/hand_cnn.md (CPU 약 5분)
python scripts/u12_two_stage.py       # 뼈대 LSTM + 손 조각 CNN 의 test·교차검증 평가 (훈련 없음) -> results/hand/two_stage.md
```

`u12_two_stage.py` 는 교차검증으로 학습한 뼈대 모델(`checkpoints/cv/`, 저장소에는 올리지 않음)이 필요하다. 내려받은 상태에서는 먼저
`python scripts/u4_run_experiments.py --only "kc0_compact_sum_lstm_std" --cv --redo` 를 실행한다 (약 1분).

`u6_predict.py`, `u8_make_demo.py`, viser 뷰어의 예측은 이 2단계까지 한 결과다 (LSTM 의 답이 걷는 두 클래스 중 하나일 때만 손 조각 값과 평균).
오래 걸리면 `u11_hand_cnn.py --folds 0,1` 처럼 묶음을 나눠 실행할 수 있다.

영상 속도 실험 (훈련 없이 예측만, 약 1분):

```bash
python scripts/u9_speed_test.py       # 0.5 ~ 3배속에서 두 모델의 test 정확도 -> results/speed_test.md
python scripts/u14_my_videos.py       # 직접 찍은 영상(data/my_videos/<클래스 이름>_<이름>.mp4) 테스트 -> results/my_videos/my_videos.md (파트 14)
                                      # 영상은 저장소에 없다. 없으면 올려 둔 키포인트(data/my_keypoints/)로 같은 결과를 낸다
python scripts/u13_tune.py --stage lr # 뼈대 LSTM 의 학습 설정 탐색 (시드 3개 x 5묶음). --stage 는 lr / hidden / dropout / wd / batch / data(입력 길이)
                                      # -> results/tune/tune.md, tune.png (UPGRADE_LOG.md 파트 13). 교차검증 데이터 파일이 없으면 알아서 만든다
```

Unity 시각화 (`AI_ML_Unity_Final/UnityProject`, Unity 6000.6.0f1 로 확인):

```bash
python scripts/u6_predict.py --input WalkingWithDrill_g04_c02 --no_viser   # data/output/ 에 CSV 와 .json (예측 결과) 저장
```

1. Unity 에서 `Assets/Upgrade/Scenes/ActionDemo.unity` 를 열고 Play. `data/output/` 의 클립이 차례로 재생되고 예측 라벨이 화면에 나온다.
   (← → 클립, Space 일시정지, R 처음부터, S 입력 뼈대, M 이동, T 카메라 기울기 보정, G 발바닥을 바닥에 맞추기)
2. 캐릭터 바꾸기 (Mixamo)
   - Mixamo 에서 캐릭터를 고르고 Download: **Format = FBX for Unity (.fbx)**, **Pose = T-pose** (애니메이션 없이 캐릭터만. 애니메이션을 고른 상태라면 Skin = With Skin).
   - 받은 `.fbx` 를 Project 창의 `Assets` 아래에 끌어다 놓고, 씬을 연 상태에서 그 파일을 **클릭해 선택**한 뒤 메뉴 `Tools > Action Demo > Use Selected Model As Character`.
     (리그를 Humanoid 로 바꾸고, 텍스처를 꺼내고, 씬의 캐릭터를 바꿔 재생기에 연결한다. "NormalMap settings" 창이 뜨면 Fix now)
   - Play. 씬을 저장(Ctrl+S)하면 다음에도 그 캐릭터로 열린다. 조건은 사람 형태의 뼈대(Humanoid)이고 T-포즈일 것 하나다.
   - 다른 영상을 재생하려면 위의 `u6_predict.py --input <클립 이름> --no_viser` 를 실행한다. Unity 프로젝트만 따로 옮길 때는
     `Tools > Action Demo > Copy Prediction Files Into Project` 로 `Assets/StreamingAssets/ActionCSV` 에 복사해 둔다(지금 직접 찍은 영상 5개가 들어 있다. HRI30 클립 9개는 `ActionCSV_HRI30` 에 있고, 폴더 이름을 바꾸거나 `csvFolder` 를 `data/output/hri30` 으로 지정하면 재생된다).
3. 씬을 처음부터 다시 만들려면 `Tools > Action Demo > Create Demo Scene`.
4. 재생 화면을 데모 영상에 넣으려면 `Tools > Action Demo > Record Demo Frames`. 클립을 한 번씩 재생하면서 화면을 `data/output/unity_frames/` 에 그림으로 저장한다 (`u8_make_demo.py --unity_frames` 가 읽는다).

Unity 프로젝트 전체(제공된 에셋 포함)는 저장소에 올리지 않았다. 추가한 스크립트·씬과 재생용 CSV 만 `unity/` 에 있다: `unity/Assets/Upgrade/` 를 제공된 Unity 프로젝트의 `Assets/Upgrade/` 로, `unity/Assets/StreamingAssets/` 를 `Assets/StreamingAssets/` 로 복사하면 된다.

제공된 Unity 스크립트는 수정하지 않았고, 추가한 것은 `Assets/Upgrade/` 에 있다 (`Scripts/UActionPlayer.cs`, `Scripts/UDemoRecorder.cs`, `Editor/UActionDemoMenu.cs`, `Editor/UDemoRecordMenu.cs`). 자세한 내용은 `UPGRADE_LOG.md` 파트 12.3.
화면의 `1) skeleton only (LSTM)` 은 뼈대만 본 1단계의 답, `2) hand crop (CNN)` 은 손 조각에서 본 "들고 있을 확률"이다 (파트 11).

## 파일 구성

| 파일 | 역할 | 대응하는 제공 코드 |
|---|---|---|
| `scripts/u0_prepare_hri30.py` | 클래스 선정, 영상 꺼내기, 그룹 단위 분할표 | - |
| `scripts/u1_extract_keypoints.py` | MediaPipe 3D 키포인트 추출 | `p1_create_raw_keypoints.py` |
| `scripts/u2_create_dataset.py` | 전처리, 특징, 샘플링 → 데이터셋 | `p2_create_dataset.py` |
| `scripts/u3_train.py` | 학습, 평가(혼동행렬, precision/recall/F1), 오답 목록 | `p3_train_mlp.py` |
| `scripts/u4_run_experiments.py` | 실험 목록, 교차검증 | - |
| `scripts/u5_diagnose.py` | 실패 원인 진단 | - |
| `scripts/u6_predict.py` | 새 영상 예측, 디폴트 모델과 비교, Unity CSV·예측 정보(.json), viser | `p4_predict.py` |
| `scripts/u7_report_figures.py` | 바꾼 것별 전후 혼동행렬, 결과 표, 학습 곡선 | - |
| `scripts/u8_make_demo.py` | 원본 영상 위에 뼈대와 예측 라벨을 그린 데모 영상 | - |
| `scripts/u9_speed_test.py` | 영상 속도(0.5 ~ 3배속)를 바꿨을 때의 예측 비교 | - |
| `scripts/u10_hand_patches.py` | 영상에서 두 손 주변 조각(32×32) 자르기 | - |
| `scripts/u11_hand_cnn.py` | 손 조각 CNN 학습, 영상별 "들고 있을 확률" 저장, 2단계 결합 함수 | - |
| `scripts/u12_two_stage.py` | 뼈대 LSTM + 손 조각 CNN 2단계 예측의 평가 | - |
| `scripts/u14_my_videos.py` | 직접 찍은 영상으로 테스트, 틀린 이유 진단 | - |
| `scripts/u13_tune.py` | 뼈대 LSTM 의 학습 설정 탐색 (시드 3개 × 그룹 교차검증) | - |
| `scripts/u_common.py` | 불러오기, 특징 계산, 모델 정의 | - |
| `utils/viser_clip_viewer.py` | 3D 포즈 뷰어 | `utils/viser_test.py` |
| `utils/viser_predict_viewer.py` | 예측 결과 3D 뷰어 (두 모델 비교, 원본 영상, 모델 입력) | `p4_predict.py` 의 viser 부분 |

결과물:

- `results/comparison.md` — 전체 실험의 test 비교표
- `results/cv_comparison.md` — 전체 실험의 교차검증 비교표
- `results/<실험>/` — `summary.json`, `curves.png`, `confusion_test.png`, `test_predictions.csv`, `errors.csv`
- `results/report/` — 바꾼 것별 전후 혼동행렬(`cm_<파트 번호>_<실험>.png`, 교차검증은 `_cv`), 결과 표(`steps.md`), 학습 곡선, 데모 영상 캡처
- `results/diagnosis/` — 진단 그림
- `results/predictions/` — test 영상별 예측표 (최종 모델과 디폴트 모델의 예측·확신도)
- `data/output/` — 예측한 영상의 Unity 용 CSV 와 예측 정보(.json), 데모 영상 (저장소에는 올리지 않음)
- `results/hand/` — 손 조각 확인 그림, CNN 의 그룹별 값(`hand_cnn.md`, `hand_prob.png`), 2단계 평가(`two_stage.md`)
- `results/speed_test.md`, `results/report/speed_test.png` — 영상 속도 실험
- `UPGRADE_LOG_v1_archive.md`, `UPGRADE_LOG_v2_archive.md` — 정리하기 전의 전체 시행착오 기록 (v2 에는 viser·Unity 시각화의 세부 시행착오 포함)
