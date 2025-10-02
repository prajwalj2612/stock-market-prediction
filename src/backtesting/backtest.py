from typing import Dict, Any
import numpy as np
import pandas as pd

SIGNAL_BUY = "BUY"
SIGNAL_SELL = "SELL"
SIGNAL_HOLD = "HOLD"


def simple_backtest(df: pd.DataFrame, test_index: pd.Index, signals: pd.Series,
                    initial_cash: float = 10000.0) -> Dict[str, Any]:
    # Assume we trade on the next day close following a signal on day t
    # Strategy: fully long when BUY, fully in cash when SELL, hold otherwise
    closes = df.loc[test_index, "Close"].values
    positions = np.zeros_like(closes)

    pos = 0  # 0: cash, 1: long
    for i, s in enumerate(signals.values):
        if s == SIGNAL_BUY:
            pos = 1
        elif s == SIGNAL_SELL:
            pos = 0
        positions[i] = pos

    # Compute daily returns from close prices
    rets = np.zeros_like(closes)
    rets[1:] = (closes[1:] - closes[:-1]) / np.where(closes[:-1] == 0, 1e-8, closes[:-1])

    strat_rets = rets * positions
    equity = initial_cash * (1 + strat_rets).cumprod()

    total_return = (equity[-1] / initial_cash) - 1.0
    buy_hold_return = (closes[-1] / closes[0]) - 1.0 if closes[0] != 0 else 0.0

    return {
        "equity_curve": equity,
        "strategy_return": float(total_return),
        "buy_hold_return": float(buy_hold_return),
    }
