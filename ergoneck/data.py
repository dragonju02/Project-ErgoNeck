"""Load the keypoint CSVs and build the 23-number input that every model in this repo uses."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'

# 7 points (nose, neck, both shoulders, both ears, chin), x and y, relative to the nose.
COORDS = ['Nose_x', 'Neck_x', 'RShoulder_x', 'LShoulder_x', 'REar_x', 'LEar_x', 'Chin_x',
          'Nose_y', 'Neck_y', 'RShoulder_y', 'LShoulder_y', 'REar_y', 'LEar_y', 'Chin_y']
# 9 values computed from the points (see ergoneck/features.py).
DERIVED = ['rightEarShoulderXDiff', 'leftEarShoulderXDiff',
           'rightNeckShoulderYDiff', 'leftNeckShoulderYDiff',
           'NeckNoseDist', 'NeckNoseHorizontalAngle', 'ChinNeckDist', 'EarDistance',
           'EarShoulderAngle']
FEATURES = COORDS + DERIVED  # same order as the 2025 training script
assert len(FEATURES) == 23

TRAIN_PARTS = ['fn', 'ft', 'ln', 'lt', 'rn', 'rt']  # front/left/right x normal/turtle


def read_csv(path):
    """Read one keypoint CSV. Adds y (1 = turtle neck) and view ('front' or 'side')."""
    df = pd.read_csv(path)
    # Older copies of the CSVs have a row counter and call the angle 'CVA'.
    df = df.drop(columns=['Index'], errors='ignore').rename(columns={'CVA': 'EarShoulderAngle'})
    df = df.fillna(0)  # as in the 2025 script; a joint that was not found is already stored as -1
    df['y'] = df['label'].astype(str).str.lower().str.contains('turtle').astype(int)
    df['view'] = np.where(df['image'].astype(str).str.lower().str.startswith('front'), 'front', 'side')
    return df


def load_train(augmented=True, data_dir=DATA_DIR):
    """Training rows: 18,000 jittered rows (default) or the 1,758 original rows."""
    if augmented:
        paths = [data_dir / 'augmented' / f'augmented_{p}.csv' for p in TRAIN_PARTS]
    else:
        paths = [data_dir / 'raw' / f'{p}.csv' for p in TRAIN_PARTS]
    return pd.concat([read_csv(p) for p in paths], ignore_index=True)


def load_eval(split, data_dir=DATA_DIR):
    """'valid' (205 photos) or 'test' (235 photos)."""
    return read_csv(data_dir / f'{split}.csv')


def xy(df):
    return df[FEATURES].to_numpy(dtype=float), df['y'].to_numpy(dtype=int)


def looks_like_side_view(df):
    """Geometry check for the view: in side photos the two shoulders almost overlap.

    The valid/test photos without 'front' in the name have no direction in the name at all,
    so this is how we confirm they are side views (shoulder width < neck-nose distance).
    """
    width = (df['RShoulder_x'] - df['LShoulder_x']).abs()
    return (width < df['NeckNoseDist']).to_numpy()
