"""Accuracy on people the model has never seen (leave-one-group-out) vs. a frame-level split.

The 2025 split put frames of the same people (mostly the same videos) in train, validation
and test, so the 2025 test score measures new frames of known people. Here all 2,198 photos
(the 2025 train + validation + test photos) are pooled and split two ways:

  group : 6 folds, one per group in data/groups.csv (scripts/find_groups.py); the test fold
          holds every photo of one person / session group, so it is never seen in training.
  random: 6 folds made at random photo by photo (stratified by view x posture), like the 2025
          split; frames of one video land on both sides.

In each fold, with the final 2025 recipe:
  valid = 10% of the non-test photos (per view x posture), used only to pick the epoch
  train = the rest, jittered to 3,000 rows per view x posture (6 x 3,000 = 18,000 rows)
  -> StandardScaler, the same CNN, Adam 2e-4, batch 8, 100 epochs, best validation-loss epoch.
A random forest and a logistic regression get the same folds (trained on the same original
photos, without jitter). Threshold 0.5 everywhere.

    python scripts/group_cv.py             # 12 CNN trainings, 6 at a time (~12 min on 8 CPU cores)
    python scripts/group_cv.py --summary   # rebuild results/group_cv.md from saved predictions
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.data import DATA_DIR, TRAIN_PARTS, read_csv, xy  # noqa: E402
from ergoneck.features import augment  # noqa: E402
from ergoneck.metrics import score  # noqa: E402

OUT = ROOT / 'runs' / 'cv'
N_RANDOM = 6


def load_pool():
    """All 2,198 original photos with group, 6-way category (view x posture) and fold columns."""
    parts = [read_csv(DATA_DIR / 'raw' / f'{p}.csv').assign(split='train') for p in TRAIN_PARTS]
    parts += [read_csv(DATA_DIR / f'{s}.csv').assign(split=s) for s in ('valid', 'test')]
    pool = pd.concat(parts, ignore_index=True)
    groups = pd.read_csv(DATA_DIR / 'groups.csv')
    pool = pool.merge(groups[['split', 'image', 'group']], on=['split', 'image'], how='left', validate='one_to_one')
    assert pool['group'].notna().all()
    # left / right for side photos without a direction in the file name: in every training photo
    # the neck is right of the nose (x > 0) when the person faces left, and left of it when facing right
    prefix = pool['image'].str.split('_').str[0]
    side_dir = np.where(pool['Neck_x'] > 0, 'left', 'right')
    pool['view3'] = np.where(prefix.isin(['front', 'left', 'right']), prefix, side_dir)
    pool['cat'] = pool['view3'] + '_' + pool['label']
    from sklearn.model_selection import StratifiedKFold
    pool['random_fold'] = ''
    for k, (_, idx) in enumerate(StratifiedKFold(N_RANDOM, shuffle=True, random_state=0).split(pool, pool['cat'])):
        pool.loc[pool.index[idx], 'random_fold'] = f'R{k + 1}'
    pool['group_fold'] = pool['group']
    return pool


def split_fold(pool, scheme, fold, seed):
    test = pool[pool[f'{scheme}_fold'] == fold]
    rest = pool[pool[f'{scheme}_fold'] != fold]
    rng = np.random.default_rng(seed)
    is_val = np.zeros(len(rest), bool)
    for _, idx in rest.groupby('cat').indices.items():
        k = max(1, int(round(0.1 * len(idx))))
        is_val[rng.choice(idx, size=k, replace=False)] = True
    return rest[~is_val], rest[is_val], test


def worker(scheme, fold, seed, threads, epochs):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler

    from ergoneck.model import build_cnn, predict_turtle_prob

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(threads)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    out = OUT / f'{scheme}_{fold}'
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool()
    train_orig, valid, test = split_fold(pool, scheme, fold, seed)
    train = pd.concat([augment(g, total_rows=3000, seed=seed * 100 + i)
                       for i, (_, g) in enumerate(sorted(train_orig.groupby('cat'), key=lambda kv: kv[0]))],
                      ignore_index=True)
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(valid)
    scaler = StandardScaler().fit(X_tr)

    def cnn_input(X):
        Xs = scaler.transform(X)
        return Xs.reshape(len(Xs), Xs.shape[1], 1)

    model = build_cnn(X_tr.shape[1])
    ckpt = tf.keras.callbacks.ModelCheckpoint(str(out / 'best.keras'), monitor='val_loss', save_best_only=True)
    t0 = time.time()
    hist = model.fit(cnn_input(X_tr), y_tr, validation_data=(cnn_input(X_va), y_va), epochs=epochs,
                     batch_size=8, callbacks=[ckpt], verbose=2)
    best = tf.keras.models.load_model(out / 'best.keras')
    X_te, y_te = xy(test)
    preds = test[['split', 'image', 'group', 'view', 'cat']].copy()
    preds['y'] = y_te
    preds['p_turtle'] = predict_turtle_prob(best, scaler, X_te)
    preds.to_csv(out / 'preds.csv', index=False)
    val_loss = hist.history['val_loss']
    meta = {'scheme': scheme, 'fold': fold, 'seed': seed, 'train_photos': len(train_orig), 'train_rows': len(train),
            'valid_photos': len(valid), 'test_photos': len(test), 'best_epoch': int(np.argmin(val_loss)) + 1,
            'minutes': round((time.time() - t0) / 60, 1), 'test': score(y_te, preds['p_turtle'], 0.5)}
    (out / 'metrics.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print(f"{scheme} {fold}: test {meta['test']['correct']}/{meta['test']['n']} = {meta['test']['accuracy']:.3f}", flush=True)


def launch(seed, jobs, threads, epochs):
    pool = load_pool()
    folds = [('group', g) for g in sorted(pool['group_fold'].unique())] + \
            [('random', r) for r in sorted(pool['random_fold'].unique())]
    todo = [f for f in folds if not (OUT / f'{f[0]}_{f[1]}' / 'preds.csv').exists()]
    flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
    running = {}
    t0 = time.time()
    while todo or running:
        while todo and len(running) < jobs:
            scheme, fold = todo.pop(0)
            d = OUT / f'{scheme}_{fold}'
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / 'train.log', 'w', encoding='utf-8')
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', scheme, fold, '--seed', str(seed),
                   '--threads', str(threads), '--epochs', str(epochs)]
            running[(scheme, fold)] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags), log)
            print(f'started {scheme} {fold}', flush=True)
        time.sleep(5)
        for key, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[key]
                print(f'{key[0]} {key[1]} ended (code {proc.returncode}) at {(time.time() - t0) / 60:.1f} min', flush=True)


def simple_models(pool):
    """Random forest and logistic regression on the same folds (original photos, no jitter)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = []
    for scheme in ('group', 'random'):
        for fold in sorted(pool[f'{scheme}_fold'].unique()):
            train_orig, _, test = split_fold(pool, scheme, fold, seed=0)
            X_tr, y_tr = xy(train_orig)
            X_te, _ = xy(test)
            sc = StandardScaler().fit(X_tr)
            for name, clf in (('랜덤 포레스트', RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=2)),
                              ('로지스틱 회귀', LogisticRegression(max_iter=5000))):
                clf.fit(sc.transform(X_tr), y_tr)
                p = clf.predict_proba(sc.transform(X_te))[:, 1]
                rows.append(test[['split', 'image', 'group', 'view', 'cat']].assign(y=test['y'].to_numpy(), p_turtle=p, model=name, scheme=scheme, fold=fold))
    return pd.concat(rows, ignore_index=True)


def summarize():
    pool = load_pool()
    cnn = []
    for d in sorted(OUT.glob('*_*')):
        if (d / 'preds.csv').exists():
            scheme, fold = d.name.split('_', 1)
            cnn.append(pd.read_csv(d / 'preds.csv').assign(model='1D CNN', scheme=scheme, fold=fold))
    allp = pd.concat(cnn + [simple_models(pool)], ignore_index=True)
    allp.to_csv(ROOT / 'results' / 'group_cv_preds.csv', index=False)

    def pct(x):
        return f'{100 * x:.1f}%'

    L = ['# 처음 보는 사람에 대한 정확도 (그룹 분할) vs 사진 단위 무작위 분할\n',
         '2025년의 학습·검증·시험 사진 2,198장을 모두 모아 두 가지로 나눴다. 방법은 scripts/group_cv.py 참고.\n',
         '- 그룹 분할: 같은 사람·같은 촬영 묶음(data/groups.csv, 6개)은 한쪽에만 들어간다. 시험 묶음의 사람은 학습에 한 장도 없다.',
         '- 무작위 분할: 사진 한 장씩 무작위로 6조각. 같은 영상의 이웃 프레임이 학습과 시험에 함께 들어간다(2025년 분할과 같은 방식).\n',
         '모든 사진이 정확히 한 번씩 시험에 쓰인다. CNN은 2025년 최종 방법 그대로(seed 0, 조각마다 1번), 기준값 0.5.\n',
         '## 1. 전체 2,198장\n',
         '| 모델 | 나누는 방법 | 정확도 | 오경보 | 놓침 | 재현율 |',
         '|---|---|---:|---:|---:|---:|']
    for model in ('1D CNN', '랜덤 포레스트', '로지스틱 회귀'):
        for scheme, sname in (('random', '사진 단위 무작위'), ('group', '사람 단위 (처음 보는 사람)')):
            t = allp[(allp.model == model) & (allp.scheme == scheme)]
            if len(t):
                s = score(t['y'], t['p_turtle'])
                L.append(f"| {model} | {sname} | {pct(s['accuracy'])} | {s['false_alarms']} | {s['misses']} | {s['recall']:.3f} |")
    t = allp[(allp.model == '1D CNN') & (allp.scheme == 'group')]
    s = score(t['y'], t['p_turtle'], 0.15)
    L.append(f"| 1D CNN, 기준값 0.15 | 사람 단위 (처음 보는 사람) | {pct(s['accuracy'])} | {s['false_alarms']} | {s['misses']} | {s['recall']:.3f} |")
    L.append('\n기준값 0.15는 앱 모델에 2025년 검증 사진으로 고른 값(results/cnn_seeds.md 4절)을 그대로 쓴 참고 줄이다. '
             '이 표의 시험 결과를 보고 고른 값이 아니다.')
    L += ['\n## 2. 그룹별 (사람 단위 분할에서 그 그룹이 시험일 때)\n',
          '| 그룹 | 사진 수 | 정면/옆모습 | 거북목 | CNN 정확도 | CNN 오경보 | CNN 놓침 | 랜덤 포레스트 정확도 |',
          '|---|---:|---|---:|---:|---:|---:|---:|']
    g = allp[allp.scheme == 'group']
    for grp in sorted(g['group'].unique(), key=lambda s: int(s[1:])):
        c = g[(g.model == '1D CNN') & (g.group == grp)]
        r = g[(g.model == '랜덤 포레스트') & (g.group == grp)]
        if not len(c):
            continue
        sc, sr = score(c['y'], c['p_turtle']), score(r['y'], r['p_turtle'])
        views = c['view'].value_counts()
        L.append(f"| {grp} | {len(c)} | {views.get('front', 0)}/{views.get('side', 0)} | {int(c['y'].sum())} | "
                 f"{pct(sc['accuracy'])} | {sc['false_alarms']} | {sc['misses']} | {pct(sr['accuracy'])} |")
    accs = [score(g[(g.model == '1D CNN') & (g.group == grp)]['y'], g[(g.model == '1D CNN') & (g.group == grp)]['p_turtle'])['accuracy']
            for grp in g['group'].unique() if len(g[(g.model == '1D CNN') & (g.group == grp)])]
    L.append(f"\n그룹 {len(accs)}개 정확도의 단순 평균(큰 그룹에 끌려가지 않는 값): CNN {pct(np.mean(accs))}")
    L += ['\n## 3. 시점별 (CNN)\n', '| 나누는 방법 | 정면 정확도 | 옆모습 정확도 |', '|---|---:|---:|']
    for scheme, sname in (('random', '사진 단위 무작위'), ('group', '사람 단위')):
        t = allp[(allp.model == '1D CNN') & (allp.scheme == scheme)]
        f, s = t[t.view == 'front'], t[t.view == 'side']
        L.append(f"| {sname} | {pct(score(f['y'], f['p_turtle'])['accuracy'])} ({len(f)}장) | {pct(score(s['y'], s['p_turtle'])['accuracy'])} ({len(s)}장) |")
    text = '\n'.join(L) + '\n'
    (ROOT / 'results' / 'group_cv.md').write_text(text, encoding='utf-8')
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worker', nargs=2, metavar=('SCHEME', 'FOLD'), help=argparse.SUPPRESS)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=100)
    args = ap.parse_args()
    if args.worker:
        worker(args.worker[0], args.worker[1], args.seed, args.threads, args.epochs)
        return
    if not args.summary:
        launch(args.seed, args.jobs, args.threads, args.epochs)
    summarize()


if __name__ == '__main__':
    main()
