"""Photos -> keypoint CSV with OpenPose (the first step of the pipeline; needs an OpenPose build).

    python scripts/extract_keypoints.py --images path/to/photos --out my_photos.csv \
        --openpose-python path/to/openpose/build/python/openpose/Release \
        --openpose-models path/to/openpose/models

For each photo: letterbox to 320x320 (keep the aspect ratio, pad with black), run OpenPose
BODY_25 with the face model, keep nose / neck / shoulders / ears (first person found) and
the chin (face point 8), store them as offsets from the nose, then compute the derived
values (ergoneck/features.py). The label is read from the file name ('turtle' or 'normal').

In 2025 the letterboxed photos were first saved as JPEG files and OpenPose was run on those
files; this script does both steps in memory. The photos themselves are not in this
repository, and this script was not re-run when the repository was put together.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ergoneck.features import CSV_COLUMNS, add_features, keypoints_to_row  # noqa: E402


def letterbox(image, size=320):
    import cv2
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x0, y0 = (size - new_w) // 2, (size - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--openpose-python', type=Path, required=True, help='folder that contains pyopenpose')
    ap.add_argument('--openpose-models', type=Path, required=True)
    ap.add_argument('--size', type=int, default=320)
    args = ap.parse_args()

    import cv2
    sys.path.append(str(args.openpose_python))
    import pyopenpose as op

    wrapper = op.WrapperPython()
    wrapper.configure({'model_folder': str(args.openpose_models), 'model_pose': 'BODY_25',
                       'hand': False, 'face': True})
    wrapper.start()

    rows = []
    photos = sorted(p for p in args.images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    for i, path in enumerate(photos, 1):
        image = cv2.imread(str(path))
        if image is None:
            print(f'cannot read {path.name}')
            continue
        datum = op.Datum()
        datum.cvInputData = letterbox(image, args.size)
        datums = op.VectorDatum()  # same calls as the 2025 code
        datums.append(datum)
        wrapper.emplaceAndPop(datums)
        body = datum.poseKeypoints[0] if datum.poseKeypoints is not None and len(datum.poseKeypoints) else None
        face = datum.faceKeypoints[0] if datum.faceKeypoints is not None and len(datum.faceKeypoints) else None
        rows.append(keypoints_to_row(body, face, path.name))
        if i % 50 == 0:
            print(f'{i}/{len(photos)}')
    df = add_features(pd.DataFrame(rows))[CSV_COLUMNS]
    df.to_csv(args.out, index=False)
    print(f'{len(df)} rows -> {args.out}')


if __name__ == '__main__':
    main()
