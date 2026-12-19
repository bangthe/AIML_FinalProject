손 조각 CNN 이 낸 '들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 영상 평균). 모든 값은 그 영상의 그룹을 보지 않은 CNN 이 낸 것.

| 구분 | 클래스 | 영상 수 | 평균 | 최소 | 최대 | 0.5 이상인 영상 |
|---|---|---|---|---|---|---|
| test (g01~g04) | Walking | 28 | 0.46 | 0.21 | 0.58 | 15 |
| test (g01~g04) | WalkingWithDrill | 28 | 0.83 | 0.54 | 0.96 | 28 |
| test (g01~g04) | PickUpDrill | 28 | 0.81 | 0.68 | 0.88 | 28 |
| test (g01~g04) | UsingTheDrill | 28 | 0.97 | 0.94 | 0.98 | 28 |
| test (g01~g04) | MoveForwardWhileDrilling | 28 | 0.98 | 0.95 | 0.99 | 28 |
| 학습·검증 그룹 (g05~g14) | Walking | 70 | 0.43 | 0.18 | 0.77 | 25 |
| 학습·검증 그룹 (g05~g14) | WalkingWithDrill | 70 | 0.63 | 0.26 | 0.99 | 47 |
| 학습·검증 그룹 (g05~g14) | PickUpDrill | 70 | 0.80 | 0.59 | 0.96 | 70 |
| 학습·검증 그룹 (g05~g14) | UsingTheDrill | 70 | 0.90 | 0.45 | 1.00 | 69 |
| 학습·검증 그룹 (g05~g14) | MoveForwardWhileDrilling | 70 | 0.98 | 0.92 | 1.00 | 70 |

- test (g01~g04): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.732 (56개), 들고 있음/아님 4개 클래스 전체로는 0.866 (112개)
- 학습·검증 그룹 (g05~g14): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.657 (140개), 들고 있음/아님 4개 클래스 전체로는 0.825 (280개)

기준 0.5 로 틀리는 영상:
- UsingTheDrill_g12_c03 (train): 0.45
- Walking_g01_c01 (test): 0.54
- Walking_g01_c02 (test): 0.57
- Walking_g01_c03 (test): 0.52
- Walking_g01_c04 (test): 0.53
- Walking_g01_c05 (test): 0.55
- Walking_g01_c06 (test): 0.53
- Walking_g01_c07 (test): 0.53
- Walking_g02_c01 (test): 0.55
- Walking_g02_c02 (test): 0.57
- Walking_g02_c03 (test): 0.58
- Walking_g02_c04 (test): 0.56
- Walking_g02_c05 (test): 0.55
- Walking_g02_c06 (test): 0.58
- Walking_g02_c07 (test): 0.55
- Walking_g04_c07 (test): 0.51
- Walking_g05_c01 (train): 0.61
- Walking_g05_c02 (train): 0.59
- Walking_g05_c03 (train): 0.53
- Walking_g05_c04 (train): 0.52
- Walking_g05_c05 (train): 0.58
- Walking_g05_c06 (train): 0.55
- Walking_g05_c07 (train): 0.55
- Walking_g06_c06 (train): 0.66
- Walking_g07_c04 (train): 0.58
- Walking_g07_c05 (train): 0.58
- Walking_g08_c01 (train): 0.50
- Walking_g10_c01 (train): 0.56
- Walking_g10_c02 (train): 0.55
- Walking_g10_c03 (train): 0.61
- Walking_g10_c04 (train): 0.61
- Walking_g10_c05 (train): 0.59
- Walking_g10_c06 (train): 0.57
- Walking_g10_c07 (train): 0.57
- Walking_g13_c01 (val): 0.77
- Walking_g13_c02 (val): 0.77
- Walking_g13_c03 (val): 0.76
- Walking_g13_c04 (val): 0.75
- Walking_g13_c05 (val): 0.74
- Walking_g13_c06 (val): 0.73
- Walking_g13_c07 (val): 0.74
- WalkingWithDrill_g06_c02 (train): 0.33
- WalkingWithDrill_g06_c03 (train): 0.29
- WalkingWithDrill_g06_c04 (train): 0.28
- WalkingWithDrill_g06_c06 (train): 0.26
- WalkingWithDrill_g09_c01 (train): 0.49
- WalkingWithDrill_g11_c01 (train): 0.30
- WalkingWithDrill_g11_c02 (train): 0.31
- WalkingWithDrill_g11_c03 (train): 0.32
- WalkingWithDrill_g11_c04 (train): 0.30
- WalkingWithDrill_g11_c05 (train): 0.33
- WalkingWithDrill_g11_c06 (train): 0.31
- WalkingWithDrill_g11_c07 (train): 0.28
- WalkingWithDrill_g12_c01 (train): 0.29
- WalkingWithDrill_g12_c02 (train): 0.34
- WalkingWithDrill_g12_c03 (train): 0.29
- WalkingWithDrill_g12_c04 (train): 0.29
- WalkingWithDrill_g12_c05 (train): 0.29
- WalkingWithDrill_g12_c06 (train): 0.27
- WalkingWithDrill_g12_c07 (train): 0.31
- WalkingWithDrill_g14_c02 (val): 0.33
- WalkingWithDrill_g14_c04 (val): 0.31
- WalkingWithDrill_g14_c05 (val): 0.31
- WalkingWithDrill_g14_c06 (val): 0.43
