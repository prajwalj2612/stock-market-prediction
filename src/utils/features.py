from typing import Tuple
import numpy as np
import pandas as pd


def make_lag_features(df: pd.DataFrame, target: str = "Close", n_lags: int = 5) -> pd.DataFrame:
    df = df.copy()
    # Ensure numeric target for technicals
    df[target] = pd.to_numeric(df[target], errors="coerce")
    # Keep original index to align predictions back to raw df
    df["orig_index"] = df.index
    # Use simple technical features and lags of target
    df["Return"] = df[target].pct_change().fillna(0.0)
    df["MA_5"] = df[target].rolling(5).mean().bfill()
    df["MA_10"] = df[target].rolling(10).mean().bfill()
    for i in range(1, n_lags + 1):
        df[f"{target}_lag_{i}"] = df[target].shift(i)
    df = df.dropna().reset_index(drop=True)

    # Only keep numeric feature columns (drops non-numeric like 'Symbol')
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in [target, "orig_index"]]
    feat_df = df[[target, "orig_index"] + feature_cols]
    return feat_df


def make_sequences(series_2d: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    # series_2d shape: (n, 1) or (n, features)
    X, y = [], []
    for i in range(window_size, len(series_2d)):
        X.append(series_2d[i - window_size:i])
        y.append(series_2d[i])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y
