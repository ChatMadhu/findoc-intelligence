import numpy as np
import pandas as pd
import pytest
from src.config import load_config
from src.evaluate import quality_gate
from src.predict import predict_raw, log_odds
from src.feature_engineering import INPUT_COLS, build_features

class Model:
    def predict_proba(self, X):
        return np.tile([.8,.2], (len(X),1))

@pytest.fixture
def raw():
    return pd.DataFrame([{**dict.fromkeys(INPUT_COLS,0),'LIMIT_BAL':1000}])

def test_raw_prediction(raw):
    b=dict(model=Model(),calibrator=None,features=list(build_features(raw)),threshold=.3)
    np.testing.assert_allclose(predict_raw(b,raw),[.2])
    with pytest.raises(ValueError):
        predict_raw(b,raw.assign(AGE=30))

def test_log_odds():
    assert np.isfinite(log_odds([0,1])).all()

@pytest.mark.parametrize('auc,contract,expected',[(.81,True,True),(.78,True,False),(.81,False,False)])
def test_gate(auc,contract,expected):
    m=dict(roc_auc=auc,recall=.72,ap=.5,brier=.13)
    assert all(quality_gate(m,.22,contract,load_config()).values()) == expected

def test_missing_metrics():
    assert not all(quality_gate({},.22,True,load_config()).values())
