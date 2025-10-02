import pandas as pd
import numpy as np
from typing import Tuple, List

REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_stock_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    df = _coerce_numeric(df)
    # Forward-fill then back-fill for numeric columns
    num_cols = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
    df[num_cols] = df[num_cols].ffill().bfill()
    df = df.reset_index(drop=True)
    return df


def time_series_split(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    n_test = max(1, int(n * test_size))
    train = df.iloc[:-n_test]
    test = df.iloc[-n_test:]
    return train, test


def ensure_float32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)
