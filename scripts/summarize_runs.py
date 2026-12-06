"""Summarize the seed runs (runs/seed_*/) and the deployed model -> results/cnn_seeds.md / .csv

Needs results/deployed_preds.csv (scripts/evaluate.py) and runs/seed_*/preds_*.csv (scripts/train.py).
Thresholds are chosen on the validation photos only (rules in ergoneck/metrics.py), then applied to test.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.metrics import RULES, score  # noqa: E402

RULE_NAMES = {'0.5': '0.5 (기본, 2025년 방식)', 'youden': 'Youden J 최대', 'fa5': '오경보율 5% 이하에서 가장 낮은 값'}


def analyse(preds):
    va = preds[preds['split'] == 'valid']
    te = preds[preds['split'] == 'test']
    out = {'valid': score(va['y'], va['p_turtle'], 0.5)}
    for rule, pick in RULES.items():
        thr = pick(va['y'].to_numpy(), va['p_turtle'].to_numpy())
        out[rule] = score(te['y'], te['p_turtle'], thr)
        for view in ('front', 'side'):
            t = te[te['view'] == view]
            out[f'{rule}_{view}'] = score(t['y'], t['p_turtle'], thr)
    return out


def pct(x):
    return f'{100 * x:.1f}%'


def ms(values, as_pct=False, digits=1):
    v = np.asarray(values, dtype=float)
    if as_pct:
        return f'{100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f}%'
    return f'{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}'


def main():
    deployed = analyse(pd.read_csv(ROOT / 'results' / 'deployed_preds.csv'))
    seeds = []
    for d in sorted((ROOT / 'runs').glob('seed_*'), key=lambda p: int(p.name.split('_')[1])):
        m = d / 'metrics.json'
        if not m.exists():
            continue
        meta = json.loads(m.read_text(encoding='utf-8'))
        seeds.append({'seed': meta['seed'], 'best_epoch': meta['best_epoch'], 'resumed': meta['resumed_from_epoch'],
                      'best': analyse(pd.read_csv(d / 'preds_best.csv')),
                      'last': analyse(pd.read_csv(d / 'preds_last.csv'))})
    if not seeds:
        sys.exit('no finished runs in runs/')
    n = len(seeds)

    # ---- csv with every number ----
    rows = []
    for name, res, epoch in [('deployed_2025-05-06', deployed, 49)] + \
            [(f"seed_{s['seed']}_{w}", s[w], s['best_epoch'] if w == 'best' else 100) for s in seeds for w in ('best', 'last')]:
        for key, sc in res.items():
            rows.append({'model': name, 'epoch': epoch, 'part': key, **sc})
    pd.DataFrame(rows).to_csv(ROOT / 'results' / 'cnn_seeds.csv', index=False)

    L = []
    L.append(f'# CNN 결과: 같은 방법으로 {n}번 학습 + 2025년 배포 모델\n')
    L.append('시험 사진 235장(정상 128장, 거북목 107장). 오경보 = 정상 자세를 거북목으로 판정한 수, '
             '놓침 = 거북목을 정상으로 판정한 수, 재현율 = 거북목 중 맞게 잡아낸 비율.\n')
    L.append(f'학습 방법은 모두 같고(scripts/train.py) 무작위 시작값(seed)만 다르다. 각 회차에서 검증 손실이 가장 낮은 epoch의 모델을 쓴다.\n')

    L.append('## 1. 회차별 결과 (판정 기준 0.5)\n')
    L.append('| 모델 | 고른 epoch | 검증 정확도 | 시험 정확도 | 맞힘 | 오경보 | 놓침 | 재현율 |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s in seeds:
        b, v = s['best']['0.5'], s['best']['valid']
        L.append(f"| seed {s['seed']} | {s['best_epoch']} | {pct(v['accuracy'])} | {pct(b['accuracy'])} | "
                 f"{b['correct']}/{b['n']} | {b['false_alarms']} | {b['misses']} | {b['recall']:.3f} |")
    bb = [s['best']['0.5'] for s in seeds]
    vv = [s['best']['valid'] for s in seeds]
    L.append(f"| **{n}회 평균 ± 표준편차** | | {ms([v['accuracy'] for v in vv], True)} | "
             f"**{ms([b['accuracy'] for b in bb], True)}** | | {ms([b['false_alarms'] for b in bb])} | "
             f"{ms([b['misses'] for b in bb])} | {ms([b['recall'] for b in bb], digits=3)} |")
    d, dv = deployed['0.5'], deployed['valid']
    L.append(f"| 2025-05-06 배포 모델 | 49 | {pct(dv['accuracy'])} | {pct(d['accuracy'])} | {d['correct']}/{d['n']} | "
             f"{d['false_alarms']} | {d['misses']} | {d['recall']:.3f} |")
    accs = [b['accuracy'] for b in bb]
    L.append(f"\n{n}회 중 시험 정확도 최저 {pct(min(accs))}, 최고 {pct(max(accs))}.")
    resumed = [s['seed'] for s in seeds if s['resumed']]
    if resumed:
        L.append(f"(seed {resumed}는 중간에 끊겨 이어서 학습했다.)")

    L.append('\n## 2. 마지막 epoch 모델을 썼다면 (2025년 학습 코드의 저장 순서 문제)\n')
    L.append('2025년 학습 코드는 학습이 끝난 뒤 마지막 epoch 모델을 최고 모델 파일 위에 다시 저장했다. '
             '같은 회차에서 마지막 epoch(100) 모델을 쓰면 아래와 같다.\n')
    ll = [s['last']['0.5'] for s in seeds]
    L.append('| 저장한 모델 | 시험 정확도 | 오경보 | 놓침 |')
    L.append('|---|---:|---:|---:|')
    L.append(f"| 검증 손실 최저 epoch (고친 방식) | {ms([b['accuracy'] for b in bb], True)} | {ms([b['false_alarms'] for b in bb])} | {ms([b['misses'] for b in bb])} |")
    L.append(f"| 마지막 epoch | {ms([x['accuracy'] for x in ll], True)} | {ms([x['false_alarms'] for x in ll])} | {ms([x['misses'] for x in ll])} |")

    L.append('\n## 3. 시점별 결과 (판정 기준 0.5)\n')
    L.append('정면 = 파일 이름이 front로 시작하는 사진. 옆모습 = 나머지 사진(검증·시험 사진 중 일부는 이름에 방향이 없지만, '
             '관절 좌표로 보면 두 어깨가 거의 겹쳐 옆모습이다).\n')
    L.append('| 모델 | 정면 173장 정확도 | 정면 오경보 | 정면 놓침 | 옆모습 62장 정확도 | 옆모습 오경보 | 옆모습 놓침 |')
    L.append('|---|---:|---:|---:|---:|---:|---:|')
    for label, res_list in [('2025-05-06 배포 모델', [deployed]), (f'{n}회 평균 ± 표준편차', [s['best'] for s in seeds])]:
        f = [r['0.5_front'] for r in res_list]
        sd = [r['0.5_side'] for r in res_list]
        if len(res_list) == 1:
            f, sd = f[0], sd[0]
            L.append(f"| {label} | {pct(f['accuracy'])} | {f['false_alarms']} | {f['misses']} | {pct(sd['accuracy'])} | {sd['false_alarms']} | {sd['misses']} |")
        else:
            L.append(f"| {label} | {ms([x['accuracy'] for x in f], True)} | {ms([x['false_alarms'] for x in f])} | {ms([x['misses'] for x in f])} | "
                     f"{ms([x['accuracy'] for x in sd], True)} | {ms([x['false_alarms'] for x in sd])} | {ms([x['misses'] for x in sd])} |")

    L.append('\n## 4. 판정 기준값 조정 (검증 사진으로 고르고 시험 사진에 적용)\n')
    L.append('규칙은 시험 결과를 보기 전에 코드(ergoneck/metrics.py)로 정했다.\n')
    L.append('- Youden J 최대: 검증에서 (재현율 + 특이도 − 1)이 가장 큰 기준값. 같은 값이 여럿이면 0.5에 가장 가까운 것.')
    L.append('- 오경보율 5% 이하: 검증에서 정상 사진의 5% 이하만 잘못 경고하는 범위에서 가장 낮은 기준값(거북목을 최대한 잡는 쪽).\n')
    L.append('| 규칙 | 모델 | 고른 기준값 | 시험 정확도 | 오경보 | 놓침 | 재현율 |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for rule in RULES:
        d = deployed[rule]
        L.append(f"| {RULE_NAMES[rule]} | 배포 모델 | {d['threshold']:.2f} | {pct(d['accuracy'])} | {d['false_alarms']} | {d['misses']} | {d['recall']:.3f} |")
        r = [s['best'][rule] for s in seeds]
        thr = [x['threshold'] for x in r]
        L.append(f"| {RULE_NAMES[rule]} | {n}회 평균 | {min(thr):.2f}~{max(thr):.2f} | {ms([x['accuracy'] for x in r], True)} | "
                 f"{ms([x['false_alarms'] for x in r])} | {ms([x['misses'] for x in r])} | {ms([x['recall'] for x in r], digits=3)} |")

    L.append('\n### 참고: 배포 모델의 기준값별 시험 결과 (기준값 선택에는 쓰지 않음)\n')
    te = pd.read_csv(ROOT / 'results' / 'deployed_preds.csv')
    te = te[te['split'] == 'test']
    L.append('| 기준값 | 정확도 | 오경보 | 놓침 |')
    L.append('|---:|---:|---:|---:|')
    for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s = score(te['y'], te['p_turtle'], t)
        L.append(f"| {t:.2f} | {pct(s['accuracy'])} | {s['false_alarms']} | {s['misses']} |")

    text = '\n'.join(L) + '\n'
    (ROOT / 'results' / 'cnn_seeds.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
