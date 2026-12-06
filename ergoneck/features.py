"""From 7 body points to the numbers in the CSVs, and the jitter augmentation.

The points come from OpenPose BODY_25 plus its face model (for the chin):
    nose = body 0, neck = body 1, right shoulder = body 2, left shoulder = body 5,
    right ear = body 17, left ear = body 18, chin = face 8.
Coordinates are pixel offsets from the nose in a photo letterboxed to 320x320
(y grows downward). A point OpenPose did not find is stored as -1 for both x and y.

The formulas are the ones in the 2025 code (data_aug_0426.py); tests/test_features.py checks
that they give back the values stored in every CSV in data/.
"""
import numpy as np
import pandas as pd

BODY_INDEX = {'Nose': 0, 'Neck': 1, 'RShoulder': 2, 'LShoulder': 5, 'REar': 17, 'LEar': 18}
FACE_INDEX = {'Chin': 8}
POINTS = ['Nose', 'Neck', 'RShoulder', 'LShoulder', 'REar', 'LEar', 'Chin']
COORD_COLUMNS = [f'{p}_x' for p in POINTS] + [f'{p}_y' for p in POINTS]
JITTER_COLUMNS = [f'{p}_{a}' for a in ('x', 'y') for p in POINTS if p != 'Nose']  # the nose stays at (0, 0)
DERIVED_COLUMNS = ['rightEarShoulderXDiff', 'leftEarShoulderXDiff',
                   'rightNeckShoulderYDiff', 'leftNeckShoulderYDiff',
                   'rightEarToShoulderLineYDiff', 'leftEarToShoulderLineYDiff',
                   'NeckNoseDist', 'NeckNoseHorizontalAngle', 'ChinNeckDist', 'EarDistance',
                   'EarShoulderAngle']
CSV_COLUMNS = COORD_COLUMNS + DERIVED_COLUMNS + ['label', 'image']


def _found(df, point):
    return ((df[f'{point}_x'] != -1) & (df[f'{point}_y'] != -1)).to_numpy()


def add_features(df):
    """Recompute every derived column from the *_x / *_y columns. Missing values are -1."""
    out = df.copy()
    neck, rsh, lsh, rear, lear, chin = (_found(df, p) for p in ('Neck', 'RShoulder', 'LShoulder', 'REar', 'LEar', 'Chin'))
    g = {c: df[c].to_numpy(dtype=float) for c in COORD_COLUMNS}

    def put(column, mask, values):
        col = np.full(len(df), -1.0)
        col[mask] = np.asarray(values, dtype=float)[mask]
        out[column] = col

    with np.errstate(divide='ignore', invalid='ignore'):
        ear_distance = np.abs(g['LEar_x'] - g['REar_x'])
        put('EarDistance', rear & lear, ear_distance)
        put('rightEarShoulderXDiff', rear & rsh, np.abs(g['REar_x'] - g['RShoulder_x']))
        put('leftEarShoulderXDiff', lear & lsh, np.abs(g['LEar_x'] - g['LShoulder_x']))
        put('rightNeckShoulderYDiff', neck & rsh, np.abs(g['Neck_y'] - g['RShoulder_y']))
        put('leftNeckShoulderYDiff', neck & lsh, np.abs(g['Neck_y'] - g['LShoulder_y']))

        # distance and angle of the nose-to-neck line (the nose is the origin)
        put('NeckNoseDist', neck, np.round(np.hypot(g['Neck_x'], g['Neck_y']), 6))
        angle = np.abs(np.degrees(np.arctan2(-g['Neck_y'], -g['Neck_x'])))
        put('NeckNoseHorizontalAngle', neck, np.round(np.where(angle >= 110, 180 - angle, angle), 6))

        # vertical chin-neck gap, divided by the ear distance when both ears were found
        chin_neck = np.abs(g['Chin_y'] - g['Neck_y'])
        both_ears = rear & lear & (ear_distance > 0)
        put('ChinNeckDist', chin & neck, np.round(np.where(both_ears, chin_neck / ear_distance, chin_neck), 6))

        # Ear-shoulder line angle against the horizontal, the smaller of the two sides.
        # The 2025 slides called this 'CVA'; it is NOT the clinical craniovertebral angle
        # (that one needs the C7 vertebra, which a webcam photo does not show).
        right = np.round(180 - np.degrees(np.arctan2(g['RShoulder_y'] - g['REar_y'], g['RShoulder_x'] - g['REar_x'])), 6)
        left = np.round(np.degrees(np.arctan2(g['LShoulder_y'] - g['LEar_y'], g['LShoulder_x'] - g['LEar_x'])), 6)
        has_r, has_l = rear & rsh, lear & lsh
        angle = np.where(has_r & has_l, np.minimum(right, left), np.where(has_r, right, left))
        put('EarShoulderAngle', has_r | has_l, angle)

        # vertical gap between each ear and the shoulder line (stored, not used by the models)
        shoulder_y = (g['RShoulder_y'] + g['LShoulder_y']) / 2
        put('rightEarToShoulderLineYDiff', rear & rsh & lsh, np.round(np.abs(g['REar_y'] - shoulder_y), 6))
        put('leftEarToShoulderLineYDiff', lear & rsh & lsh, np.round(np.abs(g['LEar_y'] - shoulder_y), 6))
    return out


def jitter(df, rng, scale=0.05):
    """Multiply every found coordinate (except the nose) by its own random factor in [0.95, 1.05]."""
    out = df.copy()
    for col in JITTER_COLUMNS:
        factor = rng.uniform(1 - scale, 1 + scale, size=len(out))
        keep = out[col].to_numpy() != -1
        values = out[col].to_numpy(dtype=float)
        values[keep] = values[keep] * factor[keep]
        out[col] = values
    return add_features(out)


def augment(df, total_rows=3000, seed=0):
    """Original rows first, then jittered copies of randomly picked originals up to total_rows."""
    rng = np.random.default_rng(seed)
    need = max(0, total_rows - len(df))
    picks = df.iloc[rng.integers(0, len(df), size=need)].reset_index(drop=True)
    return pd.concat([df, jitter(picks, rng)], ignore_index=True)


def keypoints_to_row(body, face, image_name):
    """One OpenPose result -> one CSV row (before add_features).

    body: (25, 3) array for the first detected person, face: (70, 3) array or None.
    A point at (0, 0) means OpenPose did not find it.
    """
    pts = {}
    for name, idx in BODY_INDEX.items():
        pts[name] = body[idx] if body is not None and idx < len(body) else None
    pts['Chin'] = face[FACE_INDEX['Chin']] if face is not None and len(face) > FACE_INDEX['Chin'] else None

    def found(p):
        return p is not None and not np.any(np.isnan(p[:2])) and not (p[0] == 0 and p[1] == 0)

    nose = pts['Nose']
    row = {}
    for name in POINTS:
        p = pts[name]
        if name == 'Nose':
            row['Nose_x'], row['Nose_y'] = 0.0, 0.0
        elif found(nose) and found(p):
            row[f'{name}_x'], row[f'{name}_y'] = float(p[0] - nose[0]), float(p[1] - nose[1])
        else:
            row[f'{name}_x'], row[f'{name}_y'] = -1.0, -1.0
    low = image_name.lower()
    row['label'] = 'turtle' if 'turtle' in low else 'normal' if 'normal' in low else 'unknown'
    row['image'] = image_name
    return row
