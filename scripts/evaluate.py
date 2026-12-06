"""Score a saved model on the validation and test photos.

    python scripts/evaluate.py                         # the model in models/ (the one the app used)
    python scripts/evaluate.py --model runs/seed_0/best.keras --scaler runs/seed_0/scaler.pkl --name seed_0

Writes results/<name>_preds.csv (p(turtle) per photo) and prints accuracy, false alarms
and misses for each split and view at threshold 0.5.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, default=ROOT / 'models' / 'cnn_posture_model.keras')
    ap.add_argument('--scaler', type=Path, default=ROOT / 'models' / 'posture_scaler.pkl')
    ap.add_argument('--name', default='deployed')
    args = ap.parse_args()

    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import joblib
    import tensorflow as tf

    from ergoneck.metrics import score
    from ergoneck.predict import prediction_table

    model = tf.keras.models.load_model(args.model)
    scaler = joblib.load(args.scaler)
    table = prediction_table(model, scaler)
    out = ROOT / 'results' / f'{args.name}_preds.csv'
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False)

    for split in ('valid', 'test'):
        for view in ('all', 'front', 'side'):
            t = table[table['split'] == split]
            if view != 'all':
                t = t[t['view'] == view]
            s = score(t['y'], t['p_turtle'], 0.5)
            print(f"{split:5s} {view:5s} n={s['n']:3d}  correct {s['correct']:3d}  acc {s['accuracy']:.4f}  "
                  f"false alarms {s['false_alarms']:2d}  misses {s['misses']:2d}  recall {s['recall']:.3f}")
    print(f'predictions -> {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
