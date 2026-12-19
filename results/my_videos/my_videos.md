직접 찍은 영상 5개 (사람·장소·카메라·손에 든 물건 모두 HRI30 과 다름). 시드 [42, 43, 44].

| 영상 (정답) | 프레임 (포즈 검출) | 디폴트 코드 | 뼈대 LSTM 만 | 손 조각 값 | 최종 (2단계) |
|---|---|---|---|---|---|
| MoveForwardWhileDrilling | 123 (123) | X PickUpDrill 0.57 / X PickUpDrill 0.57 / X PickUpDrill 0.57 | X Walking 0.77 / X Walking 0.92 / X Walking 0.33 | 0.56 | X Walking 0.59 / X Walking 0.67 / X WalkingWithDrill 0.30 |
| PickUpDrill | 99 (99) | O PickUpDrill 1.00 / O PickUpDrill 0.96 / O PickUpDrill 0.87 | O PickUpDrill 0.92 / O PickUpDrill 0.98 / O PickUpDrill 0.73 | 0.94 | O PickUpDrill 0.92 / O PickUpDrill 0.98 / O PickUpDrill 0.73 |
| UsingTheDrill | 113 (113) | X Walking 1.00 / X Walking 1.00 / X Walking 1.00 | O UsingTheDrill 0.54 / X PickUpDrill 0.75 / X PickUpDrill 0.43 | 0.80 | O UsingTheDrill 0.54 / X PickUpDrill 0.75 / X PickUpDrill 0.43 |
| Walking | 115 (115) | O Walking 0.75 / O Walking 0.72 / O Walking 0.81 | O Walking 0.49 / O Walking 0.54 / O Walking 0.61 | 0.32 | O Walking 0.55 / O Walking 0.56 / O Walking 0.60 |
| WalkingWithDrill | 109 (107) | X Walking 0.80 / X Walking 0.79 / X Walking 0.90 | X Walking 0.68 / X Walking 0.87 / X Walking 0.58 | 0.84 | O WalkingWithDrill 0.53 / X Walking 0.51 / O WalkingWithDrill 0.51 |

맞힌 수 (시드별, 5개 중): 디폴트 코드 [2, 2, 2], 뼈대 LSTM 만 [3, 2, 2], 최종 [4, 2, 3]

학습 때 본 값에서 가장 멀리 벗어난 입력 특징 (같은 클래스의 HRI30 학습 영상 70개 기준, 표준편차 단위):

- MoveForwardWhileDrilling: 골반 이동 속도 x -29.6, 이동 요약 +22.0, 손-코 거리(좌) -7.3, 팔꿈치 각도(좌) -4.4  | 특징 전체로 볼 때 가장 가까운 클래스: WalkingWithDrill (Walking 4.0, WalkingWithDrill 2.0, PickUpDrill 4.3, UsingTheDrill 6.2, MoveForwardWhileDrilling 4.0)
- PickUpDrill: 손목 높이(좌) +4.5, 손-코 거리(좌) -4.4, 손-골반 거리(좌) +2.9, 양손 사이 거리 -2.7  | 특징 전체로 볼 때 가장 가까운 클래스: PickUpDrill (Walking 2.9, WalkingWithDrill 1.7, PickUpDrill 1.5, UsingTheDrill 1.9, MoveForwardWhileDrilling 2.0)
- UsingTheDrill: 손-코 거리(좌) -8.9, 팔꿈치 각도(좌) -4.5, 어깨 각도(우) -4.4, 손-골반 거리(우) -4.4  | 특징 전체로 볼 때 가장 가까운 클래스: WalkingWithDrill (Walking 3.5, WalkingWithDrill 2.1, PickUpDrill 2.5, UsingTheDrill 2.4, MoveForwardWhileDrilling 2.4)
- Walking: 발목 사이 거리 -3.7, 무릎 각도(우) +2.8, 손-골반 거리(좌) -2.2, 어깨 각도(좌) -1.9  | 특징 전체로 볼 때 가장 가까운 클래스: WalkingWithDrill (Walking 1.0, WalkingWithDrill 0.9, PickUpDrill 2.4, UsingTheDrill 5.0, MoveForwardWhileDrilling 3.4)
- WalkingWithDrill: 몸통 기울기 +3.0, 발목 높이 차 -2.3, 무릎 각도(우) +2.1, 발목 사이 거리 -1.7  | 특징 전체로 볼 때 가장 가까운 클래스: WalkingWithDrill (Walking 1.1, WalkingWithDrill 1.1, PickUpDrill 2.3, UsingTheDrill 5.1, MoveForwardWhileDrilling 3.6)
