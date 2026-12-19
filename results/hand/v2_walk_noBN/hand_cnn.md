손 조각 CNN 이 낸 '들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 영상 평균). 모든 값은 그 영상의 그룹을 보지 않은 CNN 이 낸 것.

| 구분 | 클래스 | 영상 수 | 평균 | 최소 | 최대 | 0.5 이상인 영상 |
|---|---|---|---|---|---|---|
| test (g01~g04) | Walking | 28 | 0.30 | 0.12 | 0.39 | 0 |
| test (g01~g04) | WalkingWithDrill | 28 | 0.63 | 0.20 | 0.94 | 18 |
| test (g01~g04) | PickUpDrill | 28 | 0.81 | 0.63 | 0.89 | 28 |
| test (g01~g04) | UsingTheDrill | 28 | 0.36 | 0.10 | 0.89 | 8 |
| test (g01~g04) | MoveForwardWhileDrilling | 28 | 0.38 | 0.08 | 0.92 | 7 |
| 학습·검증 그룹 (g05~g14) | Walking | 70 | 0.29 | 0.02 | 0.57 | 5 |
| 학습·검증 그룹 (g05~g14) | WalkingWithDrill | 70 | 0.56 | 0.14 | 0.98 | 43 |
| 학습·검증 그룹 (g05~g14) | PickUpDrill | 70 | 0.79 | 0.46 | 0.95 | 68 |
| 학습·검증 그룹 (g05~g14) | UsingTheDrill | 70 | 0.63 | 0.30 | 0.96 | 40 |
| 학습·검증 그룹 (g05~g14) | MoveForwardWhileDrilling | 70 | 0.60 | 0.15 | 0.99 | 44 |

- test (g01~g04): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.821 (56개), 들고 있음/아님 4개 클래스 전체로는 0.545 (112개)
- 학습·검증 그룹 (g05~g14): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.771 (140개), 들고 있음/아님 4개 클래스 전체로는 0.686 (280개)

기준 0.5 로 틀리는 영상:
- MoveForwardWhileDrilling_g01_c01 (test): 0.12
- MoveForwardWhileDrilling_g01_c02 (test): 0.13
- MoveForwardWhileDrilling_g01_c03 (test): 0.10
- MoveForwardWhileDrilling_g01_c04 (test): 0.08
- MoveForwardWhileDrilling_g01_c05 (test): 0.09
- MoveForwardWhileDrilling_g01_c06 (test): 0.12
- MoveForwardWhileDrilling_g01_c07 (test): 0.13
- MoveForwardWhileDrilling_g02_c01 (test): 0.23
- MoveForwardWhileDrilling_g02_c02 (test): 0.23
- MoveForwardWhileDrilling_g02_c03 (test): 0.26
- MoveForwardWhileDrilling_g02_c04 (test): 0.26
- MoveForwardWhileDrilling_g02_c05 (test): 0.24
- MoveForwardWhileDrilling_g02_c06 (test): 0.22
- MoveForwardWhileDrilling_g02_c07 (test): 0.25
- MoveForwardWhileDrilling_g04_c01 (test): 0.25
- MoveForwardWhileDrilling_g04_c02 (test): 0.21
- MoveForwardWhileDrilling_g04_c03 (test): 0.36
- MoveForwardWhileDrilling_g04_c04 (test): 0.26
- MoveForwardWhileDrilling_g04_c05 (test): 0.26
- MoveForwardWhileDrilling_g04_c06 (test): 0.34
- MoveForwardWhileDrilling_g04_c07 (test): 0.30
- MoveForwardWhileDrilling_g10_c01 (train): 0.38
- MoveForwardWhileDrilling_g10_c02 (train): 0.22
- MoveForwardWhileDrilling_g10_c03 (train): 0.32
- MoveForwardWhileDrilling_g10_c04 (train): 0.27
- MoveForwardWhileDrilling_g10_c05 (train): 0.28
- MoveForwardWhileDrilling_g10_c06 (train): 0.30
- MoveForwardWhileDrilling_g10_c07 (train): 0.41
- MoveForwardWhileDrilling_g11_c01 (train): 0.20
- MoveForwardWhileDrilling_g11_c02 (train): 0.29
- MoveForwardWhileDrilling_g11_c03 (train): 0.28
- MoveForwardWhileDrilling_g11_c04 (train): 0.16
- MoveForwardWhileDrilling_g11_c05 (train): 0.27
- MoveForwardWhileDrilling_g11_c06 (train): 0.24
- MoveForwardWhileDrilling_g11_c07 (train): 0.44
- MoveForwardWhileDrilling_g12_c01 (train): 0.36
- MoveForwardWhileDrilling_g12_c02 (train): 0.30
- MoveForwardWhileDrilling_g12_c03 (train): 0.31
- MoveForwardWhileDrilling_g12_c04 (train): 0.34
- MoveForwardWhileDrilling_g12_c05 (train): 0.28
- MoveForwardWhileDrilling_g12_c06 (train): 0.25
- MoveForwardWhileDrilling_g12_c07 (train): 0.28
- MoveForwardWhileDrilling_g13_c03 (val): 0.50
- MoveForwardWhileDrilling_g13_c04 (val): 0.24
- MoveForwardWhileDrilling_g13_c05 (val): 0.20
- MoveForwardWhileDrilling_g13_c06 (val): 0.15
- MoveForwardWhileDrilling_g13_c07 (val): 0.15
- UsingTheDrill_g01_c01 (test): 0.11
- UsingTheDrill_g01_c02 (test): 0.14
- UsingTheDrill_g01_c03 (test): 0.16
- UsingTheDrill_g01_c04 (test): 0.11
- UsingTheDrill_g01_c05 (test): 0.10
- UsingTheDrill_g01_c06 (test): 0.14
- UsingTheDrill_g01_c07 (test): 0.14
- UsingTheDrill_g02_c01 (test): 0.17
- UsingTheDrill_g02_c02 (test): 0.15
- UsingTheDrill_g02_c03 (test): 0.22
- UsingTheDrill_g02_c04 (test): 0.26
- UsingTheDrill_g02_c05 (test): 0.18
- UsingTheDrill_g02_c06 (test): 0.18
- UsingTheDrill_g02_c07 (test): 0.20
- UsingTheDrill_g04_c01 (test): 0.37
- UsingTheDrill_g04_c02 (test): 0.24
- UsingTheDrill_g04_c04 (test): 0.25
- UsingTheDrill_g04_c05 (test): 0.42
- UsingTheDrill_g04_c06 (test): 0.26
- UsingTheDrill_g04_c07 (test): 0.32
- UsingTheDrill_g08_c01 (train): 0.46
- UsingTheDrill_g08_c02 (train): 0.48
- UsingTheDrill_g08_c03 (train): 0.36
- UsingTheDrill_g10_c01 (train): 0.36
- UsingTheDrill_g10_c02 (train): 0.42
- UsingTheDrill_g10_c03 (train): 0.32
- UsingTheDrill_g10_c04 (train): 0.36
- UsingTheDrill_g10_c05 (train): 0.38
- UsingTheDrill_g10_c06 (train): 0.40
- UsingTheDrill_g10_c07 (train): 0.44
- UsingTheDrill_g11_c01 (train): 0.38
- UsingTheDrill_g11_c02 (train): 0.45
- UsingTheDrill_g11_c03 (train): 0.31
- UsingTheDrill_g11_c04 (train): 0.33
- UsingTheDrill_g11_c05 (train): 0.35
- UsingTheDrill_g11_c06 (train): 0.36
- UsingTheDrill_g11_c07 (train): 0.48
- UsingTheDrill_g12_c01 (train): 0.30
- UsingTheDrill_g12_c02 (train): 0.47
- UsingTheDrill_g12_c03 (train): 0.32
- UsingTheDrill_g12_c04 (train): 0.33
- UsingTheDrill_g12_c05 (train): 0.46
- UsingTheDrill_g12_c06 (train): 0.30
- UsingTheDrill_g12_c07 (train): 0.36
- UsingTheDrill_g13_c03 (val): 0.48
- UsingTheDrill_g13_c04 (val): 0.36
- UsingTheDrill_g13_c06 (val): 0.44
- UsingTheDrill_g13_c07 (val): 0.34
- UsingTheDrill_g14_c01 (val): 0.46
- UsingTheDrill_g14_c03 (val): 0.46
- Walking_g10_c03 (train): 0.53
- Walking_g10_c04 (train): 0.57
- Walking_g10_c05 (train): 0.52
- Walking_g10_c06 (train): 0.51
- Walking_g10_c07 (train): 0.51
- WalkingWithDrill_g01_c01 (test): 0.27
- WalkingWithDrill_g01_c02 (test): 0.20
- WalkingWithDrill_g01_c03 (test): 0.45
- WalkingWithDrill_g01_c04 (test): 0.36
- WalkingWithDrill_g01_c05 (test): 0.45
- WalkingWithDrill_g01_c06 (test): 0.38
- WalkingWithDrill_g01_c07 (test): 0.48
- WalkingWithDrill_g02_c01 (test): 0.44
- WalkingWithDrill_g02_c02 (test): 0.47
- WalkingWithDrill_g02_c04 (test): 0.48
- WalkingWithDrill_g06_c01 (train): 0.36
- WalkingWithDrill_g06_c02 (train): 0.25
- WalkingWithDrill_g06_c03 (train): 0.28
- WalkingWithDrill_g06_c04 (train): 0.16
- WalkingWithDrill_g06_c06 (train): 0.14
- WalkingWithDrill_g08_c01 (train): 0.39
- WalkingWithDrill_g08_c02 (train): 0.35
- WalkingWithDrill_g08_c05 (train): 0.45
- WalkingWithDrill_g08_c06 (train): 0.48
- WalkingWithDrill_g09_c01 (train): 0.35
- WalkingWithDrill_g09_c03 (train): 0.31
- WalkingWithDrill_g09_c05 (train): 0.49
- WalkingWithDrill_g09_c07 (train): 0.40
- WalkingWithDrill_g11_c03 (train): 0.35
- WalkingWithDrill_g11_c07 (train): 0.33
- WalkingWithDrill_g12_c01 (train): 0.33
- WalkingWithDrill_g12_c02 (train): 0.49
- WalkingWithDrill_g12_c03 (train): 0.39
- WalkingWithDrill_g12_c04 (train): 0.33
- WalkingWithDrill_g12_c05 (train): 0.34
- WalkingWithDrill_g12_c06 (train): 0.38
- WalkingWithDrill_g12_c07 (train): 0.40
- WalkingWithDrill_g13_c02 (val): 0.48
- WalkingWithDrill_g14_c02 (val): 0.22
- WalkingWithDrill_g14_c04 (val): 0.19
- WalkingWithDrill_g14_c05 (val): 0.15
- WalkingWithDrill_g14_c06 (val): 0.20
