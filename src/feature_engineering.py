"""Version v1 financial feature transformations from notebook 02."""
import numpy as np
import pandas as pd

STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
INPUT_COLS = ["LIMIT_BAL", *STATUS_COLS, *BILL_COLS, *PAYMENT_COLS]

def trend(values: np.ndarray) -> np.ndarray:
    x = np.arange(values.shape[1], dtype=float)
    x -= x.mean()
    return values @ x / (x @ x)

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.columns.is_unique or not set(INPUT_COLS).issubset(frame.columns):
        raise ValueError("missing or duplicate financial inputs")
    out = frame[INPUT_COLS].astype(float).copy()
    if not np.isfinite(out.to_numpy()).all() or (out.LIMIT_BAL <= 0).any() or (out[PAYMENT_COLS] < 0).any().any():
        raise ValueError("invalid financial inputs")
    status = out[STATUS_COLS]
    bills = out[BILL_COLS]
    payments = out[PAYMENT_COLS]
    limit = out.LIMIT_BAL
    positive_bills = bills.clip(lower=0).sum(axis=1)
    out["utilization_latest"] = bills.iloc[:, 0] / limit
    out["utilization_mean"] = bills.mean(axis=1) / limit
    out["utilization_max"] = bills.max(axis=1) / limit
    out["bill_mean"] = bills.mean(axis=1)
    out["bill_std"] = bills.std(axis=1, ddof=0)
    out["bill_slope"] = trend(bills.to_numpy()[:, ::-1])
    out["payment_mean"] = payments.mean(axis=1)
    out["payment_std"] = payments.std(axis=1, ddof=0)
    out["payment_slope"] = trend(payments.to_numpy()[:, ::-1])
    out["payment_to_positive_bills"] = payments.sum(axis=1).div(positive_bills.where(positive_bills > 0)).fillna(0)
    out["no_positive_bills"] = (positive_bills == 0).astype(int)
    out["delayed_months"] = (status > 0).sum(axis=1)
    out["max_positive_delay"] = status.clip(lower=0).max(axis=1)
    out["recent_delay"] = (status.iloc[:, 0] > 0).astype(int)
    out["negative_bill_months"] = (bills < 0).sum(axis=1)
    out["over_limit_months"] = bills.gt(limit, axis=0).sum(axis=1)
    out["zero_payment_months"] = (payments == 0).sum(axis=1)
    return out
