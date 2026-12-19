손 조각 CNN 이 낸 '들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 영상 평균). 모든 값은 그 영상의 그룹을 보지 않은 CNN 이 낸 것.

| 구분 | 클래스 | 영상 수 | 평균 | 최소 | 최대 | 0.5 이상인 영상 |
|---|---|---|---|---|---|---|
| test (g01~g04) | Walking | 28 | 0.20 | 0.02 | 0.40 | 0 |
| test (g01~g04) | WalkingWithDrill | 28 | 0.91 | 0.56 | 1.00 | 28 |
| test (g01~g04) | PickUpDrill | 28 | 0.89 | 0.63 | 0.97 | 28 |
| test (g01~g04) | UsingTheDrill | 28 | 1.00 | 0.99 | 1.00 | 28 |
| test (g01~g04) | MoveForwardWhileDrilling | 28 | 1.00 | 1.00 | 1.00 | 28 |
| 학습·검증 그룹 (g05~g14) | Walking | 70 | 0.24 | 0.00 | 0.83 | 14 |
| 학습·검증 그룹 (g05~g14) | WalkingWithDrill | 70 | 0.68 | 0.02 | 1.00 | 54 |
| 학습·검증 그룹 (g05~g14) | PickUpDrill | 70 | 0.87 | 0.40 | 1.00 | 69 |
| 학습·검증 그룹 (g05~g14) | UsingTheDrill | 70 | 0.92 | 0.34 | 1.00 | 68 |
| 학습·검증 그룹 (g05~g14) | MoveForwardWhileDrilling | 70 | 1.00 | 0.91 | 1.00 | 70 |

- test (g01~g04): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 1.000 (56개), 들고 있음/아님 4개 클래스 전체로는 1.000 (112개)
- 학습·검증 그룹 (g05~g14): 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 0.786 (140개), 들고 있음/아님 4개 클래스 전체로는 0.886 (280개)

기준 0.5 로 틀리는 영상:
- UsingTheDrill_g12_c03 (train): 0.34
- UsingTheDrill_g14_c01 (val): 0.50
- Walking_g05_c01 (train): 0.73
- Walking_g05_c02 (train): 0.78
- Walking_g05_c03 (train): 0.59
- Walking_g05_c04 (train): 0.71
- Walking_g05_c05 (train): 0.83
- Walking_g05_c06 (train): 0.73
- Walking_g05_c07 (train): 0.76
- Walking_g06_c06 (train): 0.56
- Walking_g09_c01 (train): 0.53
- Walking_g09_c02 (train): 0.53
- Walking_g09_c04 (train): 0.70
- Walking_g09_c05 (train): 0.51
- Walking_g09_c06 (train): 0.61
- Walking_g09_c07 (train): 0.53
- WalkingWithDrill_g08_c02 (train): 0.44
- WalkingWithDrill_g11_c01 (train): 0.09
- WalkingWithDrill_g11_c02 (train): 0.17
- WalkingWithDrill_g11_c03 (train): 0.07
- WalkingWithDrill_g11_c04 (train): 0.06
- WalkingWithDrill_g11_c05 (train): 0.17
- WalkingWithDrill_g11_c06 (train): 0.04
- WalkingWithDrill_g11_c07 (train): 0.02
- WalkingWithDrill_g12_c01 (train): 0.03
- WalkingWithDrill_g12_c02 (train): 0.12
- WalkingWithDrill_g12_c03 (train): 0.13
- WalkingWithDrill_g12_c04 (train): 0.07
- WalkingWithDrill_g12_c05 (train): 0.10
- WalkingWithDrill_g12_c06 (train): 0.07
- WalkingWithDrill_g12_c07 (train): 0.11
- WalkingWithDrill_g14_c06 (val): 0.47
