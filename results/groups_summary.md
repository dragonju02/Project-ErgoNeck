# 사진 묶음 요약 (scripts/find_groups.py)

## 묶음별 사진 수

```
split  train  valid  test
group                    
G1       899     95   133
G2       240     65    40
G3       246     25    11
G4       203     20    10
G5       155      0    41
G6        15      0     0
```

## 출처 × 시점

```
view                   front  side
source                            
forward_head               0   514
other                     45   112
posture_correction_v4   1527     0
```

## 묶음 × 출처

```
source  forward_head  other  posture_correction_v4
group                                             
G1                 0      0                   1127
G2                 0      0                    345
G3               282      0                      0
G4               232      0                      1
G5                 0    157                     39
G6                 0      0                     15
```

## 검증·시험 사진 중 학습에 거의 같은 사진이 있는 수 (썸네일 상관 기준)

- valid 205장: 0.98 이상 119장, 0.95 이상 140장, 0.90 이상 169장
- test 235장: 0.98 이상 61장, 0.95 이상 97장, 0.90 이상 138장
