"""Local artifact-specific input contract audit; research use only."""
import argparse
import json
import numpy as np
import pandas as pd
from .config import load_config, project_paths
from .data_pipeline import load_manifest, load_table, sha
from .feature_engineering import INPUT_COLS, BILL_COLS
from .predict import load_bundle, predict_raw, predict_features
from .evaluate import metrics, quality_gate


def robustness(bundle, raw):
    results = {}
    def reject(name, frame):
        try:
            predict_raw(bundle, frame)
        except ValueError:
            results[name] = True
        else:
            results[name] = False
    reject('missing_column', raw.drop(columns=INPUT_COLS[0]))
    reject('extra_column', raw.assign(extra=1))
    reject('duplicate_column', pd.concat([raw, raw.iloc[:, :1]], axis=1))
    reject('empty_batch', raw.iloc[:0])
    for name, col, value in [('missing_value','PAY_0',np.nan),('infinite_value','BILL_AMT1',np.inf),('zero_limit','LIMIT_BAL',0),('negative_payment','PAY_AMT1',-1),('non_numeric','PAY_0','bad')]:
        bad = raw.copy(); bad[col] = value
        reject(name, bad)
    for name, col, value in [('low_limit','LIMIT_BAL',10000),('high_limit','LIMIT_BAL',1000000),('high_utilization',BILL_COLS[0],1000000)]:
        sample = raw.copy(); sample[col] = value
        p = predict_raw(bundle, sample)
        results[name] = bool(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    return results


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--version', required=True)
    args = parser.parse_args(); c = load_config(); c['model']['version'] = args.version
    paths = project_paths(c); gold, model = paths['gold'], paths['model']
    manifest = load_manifest(c, gold); bundle = load_bundle(model, gold/'manifest.json')
    val = load_table(gold, manifest, 'validation'); raw = val[INPUT_COLS]
    p = predict_raw(bundle, raw)
    np.testing.assert_allclose(p, predict_features(bundle, val[bundle['features']]), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(p[:1], predict_raw(bundle, raw.iloc[:1]), rtol=1e-6, atol=1e-8)
    checks = robustness(bundle, raw.iloc[:16])
    result = metrics(val[manifest['target']], p, bundle['threshold'])
    gate = quality_gate(result, float(val[manifest['target']].mean()), all(checks.values()), c)
    report = dict(model_sha256=sha(model/'model.joblib'), gold_manifest_sha256=sha(gold/'manifest.json'), robustness_passed=all(checks.values()), checks=checks, metrics=result, gate=gate, gate_passed=all(gate.values()))
    out = model/'validation_v1'; out.mkdir(exist_ok=True)
    path = out/'audit_report.json'
    with path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2)); return 0 if report['gate_passed'] else 2

if __name__ == '__main__':
    raise SystemExit(main())
