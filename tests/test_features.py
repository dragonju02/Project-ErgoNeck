"""Check that ergoneck/features.py gives back the derived values stored in every keypoint CSV in data/
(raw/, augmented/, valid.csv, test.csv; data/groups.csv has no keypoints and is not checked).

    python tests/test_features.py        (or: python -m pytest tests)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.features import DERIVED_COLUMNS, add_features  # noqa: E402


def csv_files():
    data = ROOT / 'data'
    files = sorted(data.glob('raw/*.csv')) + sorted(data.glob('augmented/*.csv')) + [data / 'valid.csv', data / 'test.csv']
    assert len(files) == 14, f'expected 14 keypoint CSVs, found {len(files)}'
    return files


def compare(path):
    df = pd.read_csv(path).fillna(-1)
    again = add_features(df)
    worst = {}
    for col in DERIVED_COLUMNS:
        worst[col] = float(np.max(np.abs(again[col].to_numpy(dtype=float) - df[col].to_numpy(dtype=float))))
    return len(df), worst


def test_features_match_csv():
    for path in csv_files():
        n, worst = compare(path)
        bad = {c: w for c, w in worst.items() if w > 1e-4}
        assert not bad, f'{path.name}: {bad}'


if __name__ == '__main__':
    ok = True
    for path in csv_files():
        n, worst = compare(path)
        col, w = max(worst.items(), key=lambda kv: kv[1])
        status = 'ok' if w <= 1e-4 else 'DIFFERENT'
        ok &= status == 'ok'
        print(f'{status:9s} {str(path.relative_to(ROOT)):40s} rows={n:5d}  largest difference {w:.2e} ({col})')
    sys.exit(0 if ok else 1)
