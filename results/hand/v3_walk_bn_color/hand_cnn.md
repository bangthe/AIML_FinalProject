손 조각 CNN 이 낸 '들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 영상 평균). 모든 값은 그 영상의 그룹을 보지 않은 CNN 이 낸 것.

| 구분 | 클래스 | 영상 수 | 평균 | 최소 | 최대 | 0.5 이상인 영상 |
|---|---|---|---|---|---|---|
| test (g01~g04) | Walking | 28 | 0.22 | 0.01 | 0.45 | 0 |
| test (g01~g04) | WalkingWithDrill | 28 | 0.81 | 0.47 | 1.00 | 26 |
| test (g01~g04) | PickUpDrill | 28 | 0.90 | 0.62 | 0.98 | 28 |
| test (g01~g04) | UsingTheDrill | 28 | 0.73 | 0.19 | 0.99 | 23 |
| test (g01~g04) | MoveForwardWhileDrilling | 28 | 0.80 | 0.20 | 1.00 | 21 |
| 학습·검증 그룹 (g05~g14) | Walking | 70 | 0.18 | 0.00 | 0.63 | 4 |
| 학습·검증 그룹 (g05~g14) | WalkingWithDrill | 70 | 0.71 | 0.15 | 1.00 | 56 |
| 학습·검증 그룹 (g05~g14) | PickUpDrill | 70 | 0.89 | 0.64 | 1.00 | 70 |
| 학습·검증 그룹 (g05~g14) | UsingTheDrill | 70 | 0.70 | 0.06 | 1.00 | 48 |
| 학습·검증 그룹 (g05~g14) | MoveForwardWhileDrilling | 70 | 0.81 | 0.09 | 1.00 | 58 |

- test (g01~g04): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.964 (56개), 들고 있음/아님 4개 클래스 전체로는 0.875 (112개)
- 학습·검증 그룹 (g05~g14): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.871 (140개), 들고 있음/아님 4개 클래스 전체로는 0.814 (280개)

기준 0.5 로 틀리는 영상:
- MoveForwardWhileDrilling_g01_c01 (test): 0.37
- MoveForwardWhileDrilling_g01_c02 (test): 0.49
- MoveForwardWhileDrilling_g01_c03 (test): 0.43
- MoveForwardWhileDrilling_g01_c04 (test): 0.20
- MoveForwardWhileDrilling_g01_c05 (test): 0.43
- MoveForwardWhileDrilling_g01_c06 (test): 0.46
- MoveForwardWhileDrilling_g01_c07 (test): 0.49
- MoveForwardWhileDrilling_g08_c01 (train): 0.49
- MoveForwardWhileDrilling_g08_c06 (train): 0.38
- MoveForwardWhileDrilling_g08_c07 (train): 0.39
- MoveForwardWhileDrilling_g11_c01 (train): 0.10
- MoveForwardWhileDrilling_g11_c02 (train): 0.32
- MoveForwardWhileDrilling_g11_c03 (train): 0.21
- MoveForwardWhileDrilling_g11_c04 (train): 0.20
- MoveForwardWhileDrilling_g11_c05 (train): 0.40
- MoveForwardWhileDrilling_g11_c06 (train): 0.27
- MoveForwardWhileDrilling_g13_c04 (val): 0.29
- MoveForwardWhileDrilling_g13_c06 (val): 0.28
- MoveForwardWhileDrilling_g13_c07 (val): 0.09
- UsingTheDrill_g01_c01 (test): 0.19
- UsingTheDrill_g01_c03 (test): 0.44
- UsingTheDrill_g01_c04 (test): 0.38
- UsingTheDrill_g01_c05 (test): 0.27
- UsingTheDrill_g01_c07 (test): 0.46
- UsingTheDrill_g08_c01 (train): 0.17
- UsingTheDrill_g08_c02 (train): 0.22
- UsingTheDrill_g08_c03 (train): 0.06
- UsingTheDrill_g08_c04 (train): 0.48
- UsingTheDrill_g08_c05 (train): 0.36
- UsingTheDrill_g08_c06 (train): 0.35
- UsingTheDrill_g08_c07 (train): 0.30
- UsingTheDrill_g11_c01 (train): 0.20
- UsingTheDrill_g11_c02 (train): 0.45
- UsingTheDrill_g11_c03 (train): 0.18
- UsingTheDrill_g11_c04 (train): 0.12
- UsingTheDrill_g11_c05 (train): 0.29
- UsingTheDrill_g11_c06 (train): 0.22
- UsingTheDrill_g12_c01 (train): 0.16
- UsingTheDrill_g12_c02 (train): 0.40
- UsingTheDrill_g12_c03 (train): 0.19
- UsingTheDrill_g12_c04 (train): 0.32
- UsingTheDrill_g12_c05 (train): 0.34
- UsingTheDrill_g12_c06 (train): 0.23
- UsingTheDrill_g12_c07 (train): 0.44
- UsingTheDrill_g13_c04 (val): 0.44
- UsingTheDrill_g13_c07 (val): 0.32
- Walking_g09_c02 (train): 0.53
- Walking_g09_c04 (train): 0.63
- Walking_g09_c06 (train): 0.60
- Walking_g10_c05 (train): 0.52
- WalkingWithDrill_g01_c01 (test): 0.49
- WalkingWithDrill_g01_c02 (test): 0.47
- WalkingWithDrill_g08_c01 (train): 0.43
- WalkingWithDrill_g08_c02 (train): 0.42
- WalkingWithDrill_g08_c05 (train): 0.43
- WalkingWithDrill_g11_c03 (train): 0.17
- WalkingWithDrill_g11_c06 (train): 0.44
- WalkingWithDrill_g11_c07 (train): 0.15
- WalkingWithDrill_g12_c01 (train): 0.21
- WalkingWithDrill_g12_c02 (train): 0.33
- WalkingWithDrill_g12_c03 (train): 0.19
- WalkingWithDrill_g12_c04 (train): 0.26
- WalkingWithDrill_g12_c05 (train): 0.20
- WalkingWithDrill_g12_c06 (train): 0.19
- WalkingWithDrill_g12_c07 (train): 0.23
- WalkingWithDrill_g14_c06 (val): 0.48
