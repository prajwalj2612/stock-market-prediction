from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_actual_vs_predicted(df: pd.DataFrame, test_index: pd.Index, y_pred: np.ndarray,
                             signals: Optional[pd.Series] = None, title: str = "Predictions") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Actual Close", mode="lines", line=dict(color="#60a5fa")))

    # Align predicted series to test_index
    pred_dates = df.loc[test_index, "Date"]
    fig.add_trace(go.Scatter(x=pred_dates, y=y_pred, name="Predicted Close", mode="lines", line=dict(color="#10b981", dash="dash")))

    if signals is not None:
        buys = signals[signals == "BUY"].index
        sells = signals[signals == "SELL"].index
        if len(buys) > 0:
            fig.add_trace(go.Scatter(
                x=df.loc[buys, "Date"], y=df.loc[buys, "Close"], mode="markers",
                marker=dict(color="#22c55e", symbol="triangle-up", size=10, line=dict(width=1,color="#064e3b")), name="BUY"
            ))
        if len(sells) > 0:
            fig.add_trace(go.Scatter(
                x=df.loc[sells, "Date"], y=df.loc[sells, "Close"], mode="markers",
                marker=dict(color="#ef4444", symbol="triangle-down", size=10, line=dict(width=1,color="#7f1d1d")), name="SELL"
            ))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.7)",
        font=dict(color="#e2e8f0"),
        xaxis=dict(title="Date", gridcolor="#334155", zerolinecolor="#334155", linecolor="#475569"),
        yaxis=dict(title="Price (₹)", gridcolor="#334155", zerolinecolor="#334155", linecolor="#475569"),
        legend=dict(font=dict(color="#e2e8f0"))
    )
    return fig
