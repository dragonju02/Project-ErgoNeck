# data

사진은 없고, 사진에서 뽑은 관절 좌표와 계산값(CSV)만 있습니다.

## 파일

| 파일 | 행 수 | 내용 |
|---|---:|---|
| `raw/fn.csv`, `raw/ft.csv` | 823, 416 | 학습 원본: 정면 정상 / 정면 거북목 |
| `raw/ln.csv`, `raw/lt.csv` | 109, 124 | 학습 원본: 왼쪽을 보는 옆모습 정상 / 거북목 |
| `raw/rn.csv`, `raw/rt.csv` | 144, 142 | 학습 원본: 오른쪽을 보는 옆모습 정상 / 거북목 |
| `augmented/augmented_*.csv` | 각 3,000 | 위 원본 + 지터로 늘린 행. 보고한 모델은 이 파일로 학습했습니다. |
| `valid.csv` | 205 | 검증 (정상 122, 거북목 83 / 정면 160, 옆모습 45) |
| `test.csv` | 235 | 시험 (정상 128, 거북목 107 / 정면 173, 옆모습 62) |
| `groups.csv` | 2,198 | 사진마다 사람·촬영 묶음 번호(G1~G6)와 출처. `scripts/find_groups.py`로 만들었습니다. |

검증·시험 사진 중 파일 이름에 `front`가 없는 사진은 이름에 방향이 없습니다. 관절 좌표로 보면 두 어깨가 거의 겹치므로 옆모습으로 분류했습니다.

## 열

- `Nose_x` … `Chin_y`: 코를 원점으로 한 픽셀 좌표입니다. 사진은 320×320(비율 유지, 검은 여백)이고 y는 아래로 갈수록 커집니다. OpenPose가 찾지 못한 점은 -1입니다.
- `rightEarShoulderXDiff`, `leftEarShoulderXDiff`: 귀와 같은 쪽 어깨의 가로 거리입니다.
- `rightNeckShoulderYDiff`, `leftNeckShoulderYDiff`: 목과 어깨의 세로 거리입니다.
- `rightEarToShoulderLineYDiff`, `leftEarToShoulderLineYDiff`: 귀와 양 어깨 높이 평균의 세로 거리입니다. 저장만 하고 모델에는 쓰지 않습니다.
- `NeckNoseDist`, `NeckNoseHorizontalAngle`: 코–목 거리, 그리고 코–목 선과 가로축이 이루는 각도입니다.
- `ChinNeckDist`: 턱–목 세로 거리입니다. 두 귀를 다 찾았으면 귀 사이 거리로 나눕니다.
- `EarDistance`: 두 귀의 가로 거리입니다.
- `EarShoulderAngle`: 귀–어깨 선이 가로축과 이루는 각도이고, 양쪽 중 작은 값입니다. 2025년 발표 자료와 원본 CSV에서는 `CVA`라고 불렀습니다. 하지만 실제 CVA(머리척추각, 귀와 7번 목뼈를 잇는 선의 각도)가 아니라 사진 속 귀–어깨 선의 기울기입니다.
- `label`: `normal` / `turtle`입니다.
- `image`: 원래 사진 파일 이름입니다.

계산식은 `ergoneck/features.py`에 있습니다. `tests/test_features.py`로 관절 좌표 CSV 14개(`groups.csv` 제외)의 계산값이 같은 식으로 다시 나오는지 확인합니다(차이 0.00002 이하, 반올림 차이).

## 2025년 원본 CSV에서 바꾼 점

- 행 번호 열(`Index`)을 지웠습니다.
- `CVA` 열 이름을 `EarShoulderAngle`로 바꿨습니다. 값은 그대로입니다.
- 파일 이름을 바꿨습니다: `vaild320.csv` → `valid.csv`, `test320.csv` → `test.csv`.

## 사진 출처

| 출처 | 사진 수 | 시점 |
|---|---:|---|
| [posture_correction_v4](https://universe.roboflow.com/posturecorrection/posture_correction_v4) (Roboflow Universe, CC BY 4.0) | 1,527 | 모두 정면 |
| [Forward Head](https://universe.roboflow.com/aging-support/forward-head) (Roboflow Universe, CC BY 4.0) | 514 | 모두 옆모습 |
| 팀이 웹캠으로 직접 찍은 사진 | 157 | 정면 45, 옆모습 112 |

사진마다 출처는 `groups.csv`의 `source` 열에 있습니다. 내려받은 원본 사진과 썸네일 상관(0.98 이상)으로 찾았습니다(`scripts/find_groups.py --sources`). 두 공개 데이터 어디에도 없는 사진, 곧 팀이 찍은 사진은 `other`입니다. 정답 라벨은 사진을 모을 때 붙인 분류입니다. 의학적 진단이 아닙니다.

## 주의: 같은 사람의 사진이 학습과 시험에 함께 있음

사진 대부분은 몇 명의 웹캠 영상에서 잘라 낸 프레임입니다. 2025년에는 사진 단위로 학습·검증·시험을 나눴기 때문에, 시험 사진의 사람은 모두 학습에도 나옵니다(`groups.csv`의 G1~G5가 학습과 시험 양쪽에 있습니다). 처음 보는 사람에 대한 정확도는 `scripts/group_cv.py`로 따로 쟀습니다.
