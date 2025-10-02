from typing import Dict
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def r2(y_true, y_pred) -> float:
    return float(r2_score(y_true, y_pred))


def all_metrics(y_true, y_pred) -> Dict[str, float]:
    return {"RMSE": rmse(y_true, y_pred), "MAPE": mape(y_true, y_pred), "R2": r2(y_true, y_pred)}
