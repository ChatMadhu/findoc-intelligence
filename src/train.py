"""Reproduce the selected research model without retuning or reading test labels."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve
from xgboost import XGBClassifier
from .config import load_config, project_paths, validate_config
from .data_pipeline import load_manifest, load_table, sha
from .predict import log_odds, load_bundle, predict_features, predict_raw
from .evaluate import metrics, quality_gate
from .feature_engineering import INPUT_COLS


def select_threshold(y, p, minimum):
    precision, recall, thresholds = precision_recall_curve(y, p)
    feasible = [(float(a), float(b), float(c)) for a,b,c in zip(precision,recall,thresholds) if b >= minimum]
    if not feasible:
        raise ValueError('No feasible threshold')
    return max(feasible)[2]


def train(config):
    paths = project_paths(config)
    gold, out = paths['gold'], paths['model']
    if out.exists():
        raise FileExistsError(f'{out} already exists; choose a new version')
    manifest = load_manifest(config, gold)
    cols, target = manifest['features'], manifest['target']
    train_df = load_table(gold, manifest, 'train')
    val = load_table(gold, manifest, 'validation')
    X, y = train_df[cols], train_df[target]
    V, z = val[cols], val[target]
    for frame, labels in ((X,y),(V,z)):
        if not np.isfinite(frame.to_numpy(dtype=float)).all() or set(labels.unique()) != {0,1}:
            raise ValueError('Invalid training or validation data')
    t, m = config['training'], config['model']
    groups = X.groupby(manifest['baseline_features'], sort=False, dropna=False).ngroup()
    ratio = float((y == 0).sum() / (y == 1).sum()) if m['weighted'] else 1.0
    def build():
        return XGBClassifier(random_state=t['seed'], n_jobs=t['n_jobs'], scale_pos_weight=ratio, **m['params'])
    oof = np.full(len(X), np.nan)
    cv = StratifiedGroupKFold(n_splits=t['cv_folds'], shuffle=True, random_state=t['seed'])
    for fit, pred in cv.split(X,y,groups):
        model = build().fit(X.iloc[fit], y.iloc[fit])
        oof[pred] = model.predict_proba(X.iloc[pred])[:,1]
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete OOF predictions')
    calibrator = LogisticRegression(random_state=t['seed']).fit(log_odds(oof), y)
    model = build().fit(X,y)
    raw = model.predict_proba(V)[:,1]
    calibrated = calibrator.predict_proba(log_odds(raw))[:,1]
    use = brier_score_loss(z,calibrated) < brier_score_loss(z,raw)
    p = calibrated if use else raw
    cutoff = select_threshold(z,p,t['min_recall'])
    result = metrics(z,p,cutoff)
    bundle = dict(model=model,calibrator=calibrator if use else None,features=cols,threshold=cutoff)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'candidate'; stage.mkdir()
        joblib.dump(bundle,stage/'model.joblib')
        meta = dict(model_version=m['version'],candidate='xgboost_expanded_weighted_tuned' if m['weighted'] else 'xgboost_expanded_plain',model_type=m['type'],params=m['params'],weighted=m['weighted'],features=cols,threshold=cutoff,calibrated=bool(use),source_sha256=config['dataset']['source_sha256'],gold_manifest_sha256=sha(gold/'manifest.json'),model_sha256=sha(stage/'model.joblib'),validation_metrics=result,versions={k:version(k) for k in ['numpy','pandas','scikit-learn','xgboost','lightgbm','joblib','optuna','mlflow']},python=sys.version.split()[0],seed=t['seed'])
        (stage/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
        loaded = load_bundle(stage,gold/'manifest.json')
        np.testing.assert_allclose(predict_features(loaded,V),p,rtol=1e-6,atol=1e-8)
        np.testing.assert_allclose(predict_raw(loaded,val[INPUT_COLS]),p,rtol=1e-6,atol=1e-8)
        # Full robustness audit is not yet available for this new artifact: fail closed.
        gate = quality_gate(result,float(z.mean()),False,config)
        report = dict(metrics=result,gate=gate,gate_passed=all(gate.values()),audit_status='pending new artifact robustness audit')
        (stage/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        import mlflow
        mlflow.set_tracking_uri('sqlite:///'+paths['tracking_db'].as_posix())
        mlflow.set_experiment(config['tracking']['experiment'])
        with mlflow.start_run(run_name='modular_'+m['version']):
            mlflow.log_params({**m['params'],'model_version':m['version'],'threshold':cutoff,'weighted':m['weighted']})
            mlflow.log_metrics({'val_'+k:v for k,v in result.items()})
            mlflow.log_artifacts(str(stage))
        stage.rename(out)
    print(json.dumps(report,indent=2)); print(f'Artifacts: {out}')
    return 0 if report['gate_passed'] else 2


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',required=True)
    args=parser.parse_args()
    config=load_config(); config['model']['version']=args.version
    validate_config(config)
    return train(config)

if __name__=='__main__':
    raise SystemExit(main())
