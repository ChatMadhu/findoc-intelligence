"""Replay validation metrics without changing the frozen model or test set."""
import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from .config import load_config, project_paths
from .data_pipeline import load_manifest, load_table, read_json, sha
from .predict import load_bundle, predict_features, predict_raw
from .feature_engineering import INPUT_COLS


def metrics(y,p,threshold):
    pred = p >= threshold
    return dict(ap=float(average_precision_score(y,p)), roc_auc=float(roc_auc_score(y,p)), precision=float(precision_score(y,pred,zero_division=0)), recall=float(recall_score(y,pred,zero_division=0)), f1=float(f1_score(y,pred,zero_division=0)), brier=float(brier_score_loss(y,p)))


def quality_gate(m, prevalence, contract_passed, config):
    keys = ('roc_auc','recall','ap','brier')
    if not 0 < prevalence < 1 or any(k not in m or not np.isfinite(m[k]) or not 0 <= m[k] <= 1 for k in keys):
        return {'valid_metrics': False}
    g = config['quality_gate']
    return dict(roc_auc=bool(m['roc_auc'] >= g['min_roc_auc']), recall=bool(m['recall'] >= g['min_recall']), ap_above_baseline=bool(m['ap'] > prevalence), brier_below_baseline=bool(m['brier'] < prevalence*(1-prevalence)), input_contract=bool(contract_passed))


def main():
    c=load_config(); p=project_paths(c); m=load_manifest(c,p['gold'])
    b=load_bundle(p['model'],p['gold']/'manifest.json')
    val=load_table(p['gold'],m,'validation'); X=val[b['features']]; y=val[m['target']]
    prob=predict_features(b,X)
    np.testing.assert_allclose(prob,predict_raw(b,val[INPUT_COLS]),rtol=1e-6,atol=1e-8)
    result=metrics(y,prob,b['threshold'])
    meta=read_json(p['model']/'metadata.json')
    for k,v in result.items():
        np.testing.assert_allclose(v,meta['validation_metrics'][k],rtol=1e-6,atol=1e-8)
    audit=read_json(p['model']/'validation_v1'/'audit_report.json')
    contract=(audit['model_sha256']==sha(p['model']/'model.joblib') and audit['gold_manifest_sha256']==sha(p['gold']/'manifest.json') and audit['robustness_passed'] is True)
    gate=quality_gate(result,float(y.mean()),contract,c)
    print(json.dumps({'metrics':result,'gate':gate,'gate_passed':all(gate.values())},indent=2))
    return 0 if all(gate.values()) else 2


if __name__=='__main__':
    raise SystemExit(main())
