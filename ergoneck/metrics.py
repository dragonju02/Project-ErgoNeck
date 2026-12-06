"""Scores and the two threshold rules.

A photo is called 'turtle neck' when p(turtle) > threshold. At 0.5 this is the same as the
argmax the 2025 code used.

Both threshold rules look at the validation photos only; the test photos are never used
to pick a threshold.
  * youden: the threshold with the largest (recall + specificity - 1) on validation.
            If several thresholds tie, the one closest to 0.5 (change as little as possible).
  * fa5:    the lowest threshold whose false-alarm rate on validation stays at or below 5%
            (catch as many turtle necks as possible while keeping false alarms rare).
"""
import numpy as np

GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def score(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())   # false alarm: normal posture called turtle neck
    fn = int(((pred == 0) & (y == 1)).sum())   # miss: turtle neck called normal
    n = len(y)
    return {
        'n': n,
        'correct': tp + tn,
        'accuracy': (tp + tn) / n if n else float('nan'),
        'false_alarms': fp,
        'misses': fn,
        'recall': tp / (tp + fn) if tp + fn else float('nan'),          # share of turtle necks caught
        'specificity': tn / (tn + fp) if tn + fp else float('nan'),     # share of normal postures left alone
        'threshold': float(thr),
    }


def youden_threshold(y, p, grid=GRID):
    j = np.array([score(y, p, t)['recall'] + score(y, p, t)['specificity'] - 1 for t in grid])
    best = np.flatnonzero(np.isclose(j, j.max()))
    return float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]])


def fa_budget_threshold(y, p, max_fa_rate=0.05, grid=GRID):
    ok = [t for t in grid if 1 - score(y, p, t)['specificity'] <= max_fa_rate + 1e-12]
    return float(min(ok)) if ok else 0.5


RULES = {
    '0.5': lambda y, p: 0.5,
    'youden': youden_threshold,
    'fa5': fa_budget_threshold,
}
