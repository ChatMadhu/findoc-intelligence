"""Local research inference. Only load trusted, locally generated joblib files."""
import sys
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
from .data_pipeline import sha, read_json
from .feature_engineering import build_features, INPUT_COLS, PAYMENT_COLS


def log_odds(p):
    q = np.clip(np.asarray(p), 1e-6, 1-1e-6)
    return np.log(q / (1-q)).reshape(-1, 1)


def load_bundle(directory, manifest_path):
    m = read_json(directory / 'metadata.json')
    path = directory / 'model.joblib'
    if sha(path) != m['model_sha256'] or sha(manifest_path) != m['gold_manifest_sha256']:
        raise ValueError('Artifact lineage mismatch')
    if sys.version.split()[0] != m['python']:
        raise ValueError('Python version mismatch')
    for package, expected in m['versions'].items():
        if version(package) != expected:
            raise ValueError(f'Package version mismatch: {package}')
    b = joblib.load(path)
    if list(b['features']) != m['features'] or b['threshold'] != m['threshold'] or not 0 <= b['threshold'] <= 1 or (b['calibrator'] is not None) != m['calibrated']:
        raise ValueError('Bundle metadata mismatch')
    return b


def predict_features(bundle, frame):
    if frame.empty or not frame.columns.is_unique or list(frame.columns) != list(bundle['features']):
        raise ValueError('Invalid feature schema or empty batch')
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError('Non-numeric feature')
    if not np.isfinite(frame.to_numpy(dtype=float)).all() or (frame.LIMIT_BAL <= 0).any() or (frame[PAYMENT_COLS] < 0).any().any():
        raise ValueError('Invalid financial inputs')
    p = bundle['model'].predict_proba(frame)[:,1]
    if bundle['calibrator'] is not None:
        p = bundle['calibrator'].predict_proba(log_odds(p))[:,1]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid probability')
    return p


def predict_raw(bundle, frame):
    if frame.empty or not frame.columns.is_unique or set(frame.columns) != set(INPUT_COLS):
        raise ValueError('Invalid raw input schema')
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError('Non-numeric raw input')
    return predict_features(bundle, build_features(frame)[bundle['features']])
