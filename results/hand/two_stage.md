뼈대 LSTM 과 손 조각 CNN 을 2단계로 합친 예측. test = 영상 140개 x 시드 3개, 교차검증 = 5묶음(검증 영상 350개).

| 방법 | test 정확도 | 교차검증 | test 오답 수 (3시드 합) | WalkWithDrill→Walking (test / 교차검증) | Walking→WalkWithDrill (test / 교차검증) | test recall (Walking / WalkWithDrill / PickUpDrill / UsingDrill / MoveForward) |
|---|---|---|---|---|---|---|
| 뼈대 LSTM 만 (지금까지의 최종 모델) | 0.948 ± 0.013 | 0.906 ± 0.046 | 22 | 16 / 21 | 1 / 8 | 0.99 / 0.80 / 0.96 / 0.99 / 1.00 |
| 2단계, 평균: + 손 조각 CNN (걷는 두 클래스로 학습) ← 채택 | 0.974 ± 0.003 | 0.960 ± 0.033 | 11 | 6 / 10 | 0 / 0 | 1.00 / 0.92 / 0.96 / 0.99 / 1.00 |
| 2단계, CNN 값만으로 결정: 같은 CNN | 0.974 ± 0.003 | 0.937 ± 0.053 | 11 | 6 / 14 | 0 / 4 | 1.00 / 0.92 / 0.96 / 0.99 / 1.00 |
| 2단계, 평균: + 손 조각 CNN (4개 클래스로 학습) | 0.974 ± 0.003 | 0.943 ± 0.036 | 11 | 6 / 15 | 0 / 1 | 1.00 / 0.92 / 0.96 / 0.99 / 1.00 |
| 2단계, CNN 값만으로 결정: 4개 클래스로 학습한 CNN | 0.988 ± 0.003 | 0.903 ± 0.068 | 5 | 0 / 16 | 0 / 14 | 1.00 / 0.99 / 0.96 / 0.99 / 1.00 |

시드별 test: lstm [0.957, 0.957, 0.929], two_walk [0.971, 0.971, 0.979]
묶음별 교차검증: lstm [0.91, 0.96, 0.83, 0.94, 0.89], two_walk [1.0, 0.99, 0.97, 0.91, 0.93]

채택한 2단계 방식에서 남은 오답 (n = 틀린 횟수. test 는 시드 3개 중):

- [cv] MoveForwardWhileDrilling_g09_c02: MoveForwardWhileDrilling -> UsingTheDrill (1)
- [cv] PickUpDrill_g12_c01: PickUpDrill -> WalkingWithDrill (1)
- [cv] PickUpDrill_g14_c02: PickUpDrill -> WalkingWithDrill (1)
- [cv] WalkingWithDrill_g07_c01: WalkingWithDrill -> MoveForwardWhileDrilling (1)
- [cv] WalkingWithDrill_g10_c05: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g11_c03: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g11_c07: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g12_c01: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g12_c04: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g12_c05: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g13_c02: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g13_c07: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g14_c04: WalkingWithDrill -> Walking (1)
- [cv] WalkingWithDrill_g14_c05: WalkingWithDrill -> Walking (1)
- [test] PickUpDrill_g03_c01: PickUpDrill -> WalkingWithDrill (2)
- [test] PickUpDrill_g03_c05: PickUpDrill -> WalkingWithDrill (1)
- [test] UsingTheDrill_g03_c07: UsingTheDrill -> MoveForwardWhileDrilling (1)
- [test] WalkingWithDrill_g02_c01: WalkingWithDrill -> MoveForwardWhileDrilling (1)
- [test] WalkingWithDrill_g04_c02: WalkingWithDrill -> Walking (3)
- [test] WalkingWithDrill_g04_c04: WalkingWithDrill -> Walking (3)
