"""Turn a trained model into a table of p(turtle) for every validation and test photo."""
import pandas as pd

from .data import load_eval, xy
from .model import predict_turtle_prob


def prediction_table(model, scaler):
    parts = []
    for split in ('valid', 'test'):
        df = load_eval(split)
        X, _ = xy(df)
        parts.append(pd.DataFrame({
            'split': split,
            'image': df['image'],
            'view': df['view'],
            'y': df['y'],
            'p_turtle': predict_turtle_prob(model, scaler, X),
        }))
    return pd.concat(parts, ignore_index=True)
