"""Train the final ErgoNeck CNN once, for one random seed.

Same recipe as the 2025 training script (cnnn0426_nosight.py):
  23 features, StandardScaler fitted on the 18,000 jittered training rows, the 1D CNN in
  ergoneck/model.py, Adam lr 0.0002, batch 8, 100 epochs, the best epoch picked by
  validation loss.

One fix: after training, the 2025 script saved the last-epoch model over the best
checkpoint (model.save after fit), so the saved file depended on how the run ended.
Here the best-validation model (best.keras) and the last-epoch model (last.keras) are kept
apart, and both are scored.

Progress is written after every epoch; running the same command again continues an
interrupted run (noted as 'resumed_from_epoch' in metrics.json).

    python scripts/train.py --seed 0            # -> runs/seed_0/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', type=Path, help='output folder (default runs/seed_<seed>)')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--threads', type=int, default=2, help='CPU threads for this run')
    args = ap.parse_args()
    out = args.out or ROOT / 'runs' / f'seed_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import joblib
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler

    from ergoneck.data import load_train, load_eval, xy
    from ergoneck.metrics import score
    from ergoneck.model import build_cnn
    from ergoneck.predict import prediction_table

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(args.threads)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()

    X_tr, y_tr = xy(load_train(augmented=True))
    X_va, y_va = xy(load_eval('valid'))
    scaler = StandardScaler().fit(X_tr)
    joblib.dump(scaler, out / 'scaler.pkl')

    def cnn_input(X):
        Xs = scaler.transform(X)
        return Xs.reshape(len(Xs), Xs.shape[1], 1)

    state_path = out / 'state.json'
    hist_path = out / 'history.csv'
    if state_path.exists() and (out / 'last.keras').exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        model = tf.keras.models.load_model(out / 'last.keras')
        state.setdefault('resumed_from_epoch', []).append(state['epochs_done'])
        if hist_path.exists():  # keep only the epochs that belong to the saved model
            h = pd.read_csv(hist_path)
            h[h['epoch'] <= state['epochs_done']].to_csv(hist_path, index=False)
        print(f"resuming seed {args.seed} after epoch {state['epochs_done']}", flush=True)
    else:
        model = build_cnn(X_tr.shape[1])
        state = {'seed': args.seed, 'epochs_done': 0, 'best_val_loss': float('inf'), 'best_epoch': None,
                 'resumed_from_epoch': []}
        if hist_path.exists():
            hist_path.unlink()

    def save_atomic(m, name):
        tmp = out / f'{name}.tmp.keras'
        m.save(tmp)
        os.replace(tmp, out / f'{name}.keras')

    class EveryEpoch(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            logs = dict(logs or {})
            done = epoch + 1
            if logs['val_loss'] < state['best_val_loss']:   # same rule as ModelCheckpoint(save_best_only)
                state['best_val_loss'] = float(logs['val_loss'])
                state['best_epoch'] = done
                save_atomic(self.model, 'best')
            save_atomic(self.model, 'last')
            row = pd.DataFrame([{'epoch': done, 'seconds': round(time.time() - self.t0, 1),
                                 **{k: float(v) for k, v in logs.items()}}])
            row.to_csv(hist_path, mode='a', header=not hist_path.exists(), index=False)
            state['epochs_done'] = done
            tmp = out / 'state.tmp.json'
            tmp.write_text(json.dumps(state, indent=1), encoding='utf-8')
            os.replace(tmp, state_path)

    t_start = time.time()
    if state['epochs_done'] < args.epochs:
        model.fit(cnn_input(X_tr), y_tr, validation_data=(cnn_input(X_va), y_va),
                  initial_epoch=state['epochs_done'], epochs=args.epochs, batch_size=args.batch_size,
                  callbacks=[EveryEpoch()], verbose=2)

    results = {'seed': args.seed, 'epochs': args.epochs, 'best_epoch': state['best_epoch'],
               'best_val_loss': state['best_val_loss'], 'resumed_from_epoch': state['resumed_from_epoch'],
               'train_minutes_this_call': round((time.time() - t_start) / 60, 1)}
    for which in ('best', 'last'):
        m = tf.keras.models.load_model(out / f'{which}.keras')
        table = prediction_table(m, scaler)
        table.to_csv(out / f'preds_{which}.csv', index=False)
        for split in ('valid', 'test'):
            t = table[table['split'] == split]
            results[f'{which}_{split}'] = score(t['y'], t['p_turtle'], 0.5)
    (out / 'metrics.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    bt = results['best_test']
    print(f"seed {args.seed}: best epoch {state['best_epoch']}, test {bt['correct']}/{bt['n']} "
          f"= {bt['accuracy']:.4f} (false alarms {bt['false_alarms']}, misses {bt['misses']})", flush=True)


if __name__ == '__main__':
    main()
