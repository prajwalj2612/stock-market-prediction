from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from utils.features import make_lag_features
from evaluation.metrics import all_metrics


def train_random_forest(df: pd.DataFrame, target: str = "Close", n_lags: int = 5,
                        test_size: float = 0.2, random_state: int = 42,
                        n_estimators: int = 300, max_depth: int | None = None) -> Dict[str, Any]:
    feat_df = make_lag_features(df, target=target, n_lags=n_lags)

    n = len(feat_df)
    n_test = max(1, int(n * test_size))
    train = feat_df.iloc[:-n_test]
    test = feat_df.iloc[-n_test:]

    X_train = train.drop(columns=[target, "orig_index"]).values
    y_train = train[target].values
    X_test = test.drop(columns=[target, "orig_index"]).values
    y_test = test[target].values

    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                  random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = all_metrics(y_test, y_pred)

    test_index = test["orig_index"].values
    return {
        "model": model,
        "y_test": y_test,
        "y_pred": y_pred,
        "metrics": metrics,
        "test_index": test_index,
        "feature_cols": list(train.drop(columns=[target]).columns),
    }
