"""Jitter augmentation: grow each of the 6 training CSVs (view x posture) to 3,000 rows.

    python scripts/augment.py --seed 0           # writes runs/augmented_seed0/augmented_*.csv

Each new row is a copy of a random original row with every found coordinate (except the
nose) multiplied by its own factor in [0.95, 1.05]; the derived values are then recomputed.

data/augmented/ holds the files the reported models were trained on. They were made in 2025
with the same method but without a fixed seed, so running this again gives similar, not
identical, rows; by default the output goes to runs/ so those files are not overwritten.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.data import TRAIN_PARTS  # noqa: E402
from ergoneck.features import CSV_COLUMNS, augment  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rows', type=int, default=3000, help='rows per file after augmentation')
    ap.add_argument('--out', type=Path, help='output folder (default runs/augmented_seed<seed>)')
    args = ap.parse_args()
    out = args.out or ROOT / 'runs' / f'augmented_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    for i, part in enumerate(TRAIN_PARTS):
        df = pd.read_csv(ROOT / 'data' / 'raw' / f'{part}.csv')
        big = augment(df, total_rows=args.rows, seed=args.seed * 100 + i)[CSV_COLUMNS]
        big.to_csv(out / f'augmented_{part}.csv', index=False)
        print(f'{part}: {len(df)} original rows -> {len(big)} rows')
    print(f'written to {out}')


if __name__ == '__main__':
    main()
