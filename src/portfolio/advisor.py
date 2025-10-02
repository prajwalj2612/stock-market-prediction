from typing import Dict, List, Tuple
import numpy as np


def suggest_allocations(expected_returns: Dict[str, float], cash_floor: float = 0.1,
                        max_weight: float = 0.6) -> Dict[str, float]:
    # Convert expected returns to weights proportional to their positive value
    pos = {k: max(0.0, v) for k, v in expected_returns.items()}
    total = sum(pos.values())

    weights = {}
    if total <= 1e-9:
        # No positive expectation; go to cash
        weights = {k: 0.0 for k in expected_returns.keys()}
        weights["CASH"] = 1.0
        return weights

    raw = {k: v / total for k, v in pos.items()}
    # Apply max cap
    capped = {k: min(max_weight, w) for k, w in raw.items()}
    s = sum(capped.values())
    # Distribute remaining to cash with floor
    cash = max(cash_floor, 1.0 - s)
    # Renormalize non-cash to sum to 1 - cash
    non_cash_sum = sum(capped.values())
    if non_cash_sum > 1e-9:
        scaled = {k: (1.0 - cash) * (w / non_cash_sum) for k, w in capped.items()}
    else:
        scaled = {k: 0.0 for k in capped}
    weights = {**scaled, "CASH": cash}
    return weights


def rebalance_alerts(current_weights: Dict[str, float], target_weights: Dict[str, float],
                     threshold: float = 0.05) -> List[str]:
    alerts = []
    keys = set(list(current_weights.keys()) + list(target_weights.keys()))
    for k in keys:
        cw = current_weights.get(k, 0.0)
        tw = target_weights.get(k, 0.0)
        if abs(cw - tw) > threshold:
            direction = "Buy" if tw > cw else "Sell"
            alerts.append(f"{direction} {k}: move from {cw:.1%} to {tw:.1%}")
    return alerts
