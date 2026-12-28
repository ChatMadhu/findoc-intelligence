import numpy as np
import pandas as pd
import pytest
from src.feature_engineering import build_features, INPUT_COLS, BILL_COLS, PAYMENT_COLS, STATUS_COLS

@pytest.fixture
def sample():
    frame = pd.DataFrame([{c: 0 for c in INPUT_COLS}])
    frame['LIMIT_BAL'] = 1000
    frame[BILL_COLS] = [[600, 500, 400, 300, 200, 100]]
    frame[PAYMENT_COLS] = 100
    frame[STATUS_COLS] = [[2, 1, 0, -1, -2, 0]]
    return frame

def test_features(sample):
    result = build_features(sample)
    assert result.shape == (1, 36)
    f = result.iloc[0]
    assert f.utilization_latest == pytest.approx(.6)
    assert f.bill_slope == pytest.approx(100)
    assert f.payment_to_positive_bills == pytest.approx(600/2100)
    assert f.delayed_months == 2
    assert f.max_positive_delay == 2

def test_no_positive_bills(sample):
    sample[BILL_COLS] = -100
    f = build_features(sample).iloc[0]
    assert f.no_positive_bills == 1
    assert f.payment_to_positive_bills == 0

@pytest.mark.parametrize('column,value', [('LIMIT_BAL',0),('PAY_AMT1',-1),('BILL_AMT1',np.inf),('PAY_0',np.nan)])
def test_invalid_values(sample,column,value):
    sample[column] = value
    with pytest.raises(ValueError):
        build_features(sample)

def test_missing_column(sample):
    with pytest.raises(ValueError):
        build_features(sample.drop(columns='PAY_0'))

def test_duplicate_column(sample):
    with pytest.raises(ValueError):
        build_features(pd.concat([sample,sample[['PAY_0']]],axis=1))

def test_batch_parity(sample):
    batch = pd.concat([sample,sample],ignore_index=True)
    pd.testing.assert_frame_equal(build_features(batch).iloc[:1],build_features(sample),check_exact=False,rtol=1e-10,atol=1e-10)
