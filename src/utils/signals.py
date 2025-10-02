from typing import Tuple
import numpy as np
import pandas as pd

SIGNAL_BUY = "BUY"
SIGNAL_SELL = "SELL"
SIGNAL_HOLD = "HOLD"


def generate_signals(df: pd.DataFrame, test_index: pd.Index, y_pred: np.ndarray,
                     threshold: float = 0.005) -> pd.Series:
    # threshold is the fractional change required to trigger buy/sell
    closes = df.loc[test_index, "Close"].astype(float).values
    # Compare predicted next value to current close
    pct_change = (y_pred - closes) / np.where(closes == 0, 1e-8, closes)

    sig = []
    for pc in pct_change:
        if pc > threshold:
            sig.append(SIGNAL_BUY)
        elif pc < -threshold:
            sig.append(SIGNAL_SELL)
        else:
            sig.append(SIGNAL_HOLD)
    return pd.Series(sig, index=test_index, name="Signal")
