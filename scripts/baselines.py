"""Simple models on the same 23 numbers, for comparison with the CNN -> results/baselines.md / .csv

Logistic regression, random forest (400 trees) and gradient boosting (HistGradientBoosting),
each trained on the 1,758 original rows and on the 18,000 jittered rows the CNN used.
Random forest and gradient boosting are run with seeds 0-4; logistic regression has no
randomness, so it runs once. Threshold 0.5, scored on the same 235 test photos.

    python scripts/baselines.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.data import load_eval, load_train, xy  # noqa: E402
from ergoneck.metrics import score  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
MODELS = {
    '로지스틱 회귀': (lambda seed: LogisticRegression(max_iter=5000), [0]),
    '랜덤 포레스트': (lambda seed: RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=2), SEEDS),
    '그래디언트 부스팅': (lambda seed: HistGradientBoostingClassifier(random_state=seed), SEEDS),
}


def main():
    valid, test = load_eval('valid'), load_eval('test')
    rows = []
    for train_name, augmented in (('원본 1,758행', False), ('지터 18,000행', True)):
        X_tr, y_tr = xy(load_train(augmented=augmented))
        scaler = StandardScaler().fit(X_tr)
        for model_name, (make, seeds) in MODELS.items():
            for seed in seeds:
                clf = make(seed).fit(scaler.transform(X_tr), y_tr)
                row = {'model': model_name, 'train': train_name, 'seed': seed}
                for split, df in (('valid', valid), ('test', test)):
                    X, y = xy(df)
                    p = clf.predict_proba(scaler.transform(X))[:, 1]
                    s = score(y, p, 0.5)
                    row.update({f'{split}_{k}': v for k, v in s.items()})
                    if split == 'test':
                        for view in ('front', 'side'):
                            k = (df['view'] == view).to_numpy()
                            row[f'test_{view}_misses'] = score(y[k], p[k], 0.5)['misses']
                            row[f'test_{view}_false_alarms'] = score(y[k], p[k], 0.5)['false_alarms']
                rows.append(row)
                print(f"{model_name} [{train_name}] seed {seed}: test {row['test_accuracy']:.4f} "
                      f"(false alarms {row['test_false_alarms']}, misses {row['test_misses']})", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / 'results' / 'baselines.csv', index=False)

    def ms(v, pct=False):
        v = np.asarray(v, dtype=float)
        if len(v) == 1:
            return f'{100 * v[0]:.1f}%' if pct else f'{v[0]:.0f}'
        return f'{100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f}%' if pct else f'{v.mean():.1f} ± {v.std(ddof=1):.1f}'

    L = ['# 단순 모델 비교 (같은 23개 값, 시험 사진 235장, 기준 0.5)\n',
         '랜덤 포레스트·그래디언트 부스팅은 seed 0~4 다섯 번의 평균 ± 표준편차, 로지스틱 회귀는 무작위성이 없어 한 번.\n',
         '| 모델 | 학습 데이터 | 검증 정확도 | 시험 정확도 | 오경보 | 놓침 | 정면 놓침 | 옆모습 놓침 |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for (model_name, train_name), g in df.groupby(['model', 'train'], sort=False):
        L.append(f"| {model_name} | {train_name} | {ms(g['valid_accuracy'], True)} | {ms(g['test_accuracy'], True)} | "
                 f"{ms(g['test_false_alarms'])} | {ms(g['test_misses'])} | {ms(g['test_front_misses'])} | {ms(g['test_side_misses'])} |")
    text = '\n'.join(L) + '\n'
    (ROOT / 'results' / 'baselines.md').write_text(text, encoding='utf-8')
    print('\n' + text)


if __name__ == '__main__':
    main()
