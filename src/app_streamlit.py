import io
import os
from pathlib import Path
import datetime as dt
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import sys
# Ensure this script's directory (src) is on the import path so sibling packages import cleanly
sys.path.append(str(Path(__file__).resolve().parent))

from data.preprocessing import load_stock_csv
from models.traditional import train_random_forest
from models.deep import train_deep, TENSORFLOW_AVAILABLE
from utils.signals import generate_signals
from viz.plots import plot_actual_vs_predicted
from portfolio.advisor import suggest_allocations, rebalance_alerts
from backtesting.backtest import simple_backtest
from evaluation.metrics import all_metrics

st.set_page_config(page_title="AI Stock Predictor", layout="wide")

# --- Styles to emulate the React UI ---
BASE_CSS = """
<style>
/***** Page background and typography *****/
.stApp {
  background: radial-gradient(900px 500px at 20% 8%, rgba(15,23,42,0.6) 0%, rgba(2,6,23,0.0) 60%),
              linear-gradient(135deg, #0f172a 0%, #0b1a3a 45%, #0f172a 100%);
  color: #f8fafc;
}
/* Container widths */
.block-container {max-width: 1200px; padding-top: 1rem;}

/***** Header *****/
.header-box {
  background: rgba(30, 41, 59, 0.5);
  border: 1px solid #334155;
  border-bottom: 1px solid #334155;
  backdrop-filter: blur(8px);
  border-radius: 16px;
  padding: 16px 20px;
}
.header-title {
  font-weight: 800;
  font-size: 24px;
  background: linear-gradient(90deg, #ffffff, #e5e7eb);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.card {
  background: rgba(30, 41, 59, 0.55);
  border: 1px solid #475569;
  border-radius: 16px;
  padding: 20px;
}
.card-gradient-blue {background: linear-gradient(135deg, rgba(37, 99, 235,0.30), rgba(30, 64, 175,0.20)); border-color: rgba(96,165,250,0.5)}
.card-gradient-green {background: linear-gradient(135deg, rgba(16, 185, 129,0.30), rgba(6, 95, 70,0.20)); border-color: rgba(16,185,129,0.5)}
.card-gradient-purple {background: linear-gradient(135deg, rgba(139,92,246,0.30), rgba(91,33,182,0.20)); border-color: rgba(139,92,246,0.5)}
.card-gradient-orange {background: linear-gradient(135deg, rgba(234,88,12,0.30), rgba(190,24,93,0.25)); border-color: rgba(251,146,60,0.5)}
.badge-best {background: rgba(22,163,74,0.25); border: 1px solid rgba(16,185,129,0.5); color:#34d399; padding:6px 8px; border-radius:8px; text-align:center}
.small {color:#e2e8f0}
.text-white{color:#f8fafc !important}
.text-green{color:#22c55e !important}
.text-orange{color:#f97316 !important}
.text-red{color:#ef4444 !important}
.btn-primary {background: linear-gradient(90deg,#16a34a,#22c55e); color:#0b1220; padding:10px 16px; border-radius:10px; border:none}
/* Make all Streamlit buttons green to match palette */
.stButton > button { background: linear-gradient(90deg,#16a34a,#22c55e) !important; color:#0b1220 !important; border:1px solid #166534 !important; }
.btn-primary:disabled {opacity:0.6}
.btn-muted {background:#1f2937; color:#f8fafc; padding:10px 16px; border-radius:10px; border:1px solid #475569}
.select, .text-input {background:#1f2937; color:#f1f5f9; border:1px solid #475569; border-radius:10px; padding:8px}
/* Sidebar styling */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(2,6,23,0.95) 0%, rgba(15,23,42,0.92) 100%);
  border-right: 1px solid #475569;
  backdrop-filter: blur(6px);
}
[data-testid="stSidebar"] * { color: #e5e7eb !important; }
[data-testid="stSidebar"] .stSlider > div > div { color: #e5e7eb; }
</style>
"""
st.markdown(BASE_CSS, unsafe_allow_html=True)

# --- Sidebar data sources ---
st.sidebar.header("Data Sources")
uploaded_files = st.sidebar.file_uploader(
    "Upload CSVs (Date, Open, High, Low, Close, Volume)", type=["csv"], accept_multiple_files=True
)

# Optional: Fetch Indian stocks via Yahoo Finance (e.g., RELIANCE.NS)
st.sidebar.subheader("Fetch Indian Stocks (Yahoo)")
if "fetched" not in st.session_state:
    st.session_state["fetched"] = {}

def fetch_yahoo(tickers: list[str], start: dt.date, end: dt.date, interval: str = "1d") -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = yf.download(t, start=start, end=end, interval=interval, progress=False)
            if df is None or df.empty:
                st.warning(f"No data for {t}")
                continue
            df = df.reset_index()
            # Ensure standard column names
            rename_map = {"Open": "Open", "High": "High", "Low": "Low", "Close": "Close", "Volume": "Volume"}
            if "Date" not in df.columns:
                # yfinance may use 'Datetime' for intraday
                if "Datetime" in df.columns:
                    df = df.rename(columns={"Datetime": "Date"})
                elif "Date" in df.columns:
                    pass
                else:
                    # fallback to index
                    df = df.rename(columns={df.columns[0]: "Date"})
            df = df.rename(columns=rename_map)
            # Keep only required columns
            keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            df = df[keep]
            # Coerce dtypes
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            for c in ["Open", "High", "Low", "Close", "Volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
            df["Symbol"] = t
            data[t] = df
        except Exception as e:
            st.warning(f"Failed to fetch {t}: {e}")
    return data

def load_local_csvs(glob_dir: str = "sample_data/yahoo") -> Dict[str, pd.DataFrame]:
    result: Dict[str, pd.DataFrame] = {}
    p = Path(glob_dir)
    if not p.exists():
        return result
    for f in p.glob("*.csv"):
        try:
            df = load_stock_csv(str(f))
            df["Symbol"] = f.stem
            result[df["Symbol"].iloc[0]] = df
        except Exception as e:
            st.warning(f"Failed to load local {f.name}: {e}")
    return result

# Fetch UI
_default_tickers = "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS"
tickers_input = st.sidebar.text_input("NSE Tickers (comma-separated, e.g., RELIANCE.NS)", _default_tickers)
col_a, col_b = st.sidebar.columns(2)
start_date = col_a.date_input("Start", value=(pd.Timestamp.today() - pd.Timedelta(days=365)).date())
end_date = col_b.date_input("End", value=pd.Timestamp.today().date())
interval = st.sidebar.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)
if st.sidebar.button("Fetch Data"):
    tlist = [t.strip() for t in tickers_input.split(",") if t.strip()]
    fetched = fetch_yahoo(tlist, start=start_date, end=end_date, interval=interval)
    st.session_state["fetched"].update(fetched)
    st.success(f"Fetched: {', '.join(fetched.keys())}")
def load_multiple(files) -> Dict[str, pd.DataFrame]:
    data = {}
    for f in files:
        try:
            df = load_stock_csv(f)
            df["Symbol"] = f.name.replace(".csv", "")
            df = df.reset_index(drop=True)
            data[df["Symbol"].iloc[0]] = df
        except Exception as e:
            st.warning(f"Failed to load {getattr(f, 'name', 'file')}: {e}")
    return data

# Load all sources: local CSVs, uploads, and fetched-in-session
stocks_local = load_local_csvs("sample_data/yahoo")
stocks_uploads = load_multiple(uploaded_files) if uploaded_files else {}
stocks = {**stocks_local, **st.session_state.get("fetched", {}), **stocks_uploads}

if not stocks:
    st.info("Upload CSVs, fetch via Yahoo, or place CSVs in sample_data/yahoo to begin.")
    st.stop()

# --- Sidebar: Model Settings ---
st.sidebar.header("Model Settings")
model_choice = st.sidebar.selectbox(
    "Model", ["Random Forest", "LSTM", "GRU"], index=0,
    disabled=(not TENSORFLOW_AVAILABLE and True)
)
if model_choice in ("LSTM", "GRU") and not TENSORFLOW_AVAILABLE:
    st.sidebar.warning("TensorFlow not installed. Install it to use LSTM/GRU.")

n_lags = st.sidebar.slider("Lags (RF)", min_value=2, max_value=30, value=5)
window_size = st.sidebar.slider("Window Size (LSTM/GRU)", min_value=5, max_value=120, value=30)

test_size = st.sidebar.slider("Test Size", min_value=0.05, max_value=0.4, value=0.2, step=0.05)
threshold = st.sidebar.slider("Signal Threshold (%)", min_value=0.1, max_value=3.0, value=0.5, step=0.1) / 100.0

st.sidebar.subheader("Deep Learning Params")
epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=200, value=10)
batch_size = st.sidebar.number_input("Batch Size", min_value=8, max_value=512, value=32)
units = st.sidebar.number_input("Units", min_value=16, max_value=256, value=64)
compare_all = st.sidebar.checkbox("Compare All Models", value=False)

# --- Header UI ---
st.markdown('<div class="header-box">', unsafe_allow_html=True)
col_h1, col_sel, col_btn = st.columns([3, 2, 1])
with col_h1:
    st.markdown('<div class="header-title">AI Stock Predictor</div>', unsafe_allow_html=True)

symbols = list(stocks.keys())
if "selected_stock" not in st.session_state:
    st.session_state["selected_stock"] = symbols[0]
with col_sel:
    st.selectbox("Select Stock", symbols, key="selected_stock")
with col_btn:
    train_clicked = st.button("Refresh / Train", use_container_width=True, type="primary")
st.markdown('</div>', unsafe_allow_html=True)

# --- Upload card in main area (for visual parity with reference) ---
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    up1, up2 = st.columns([3, 1])
    with up1:
        st.write("Upload Stock Dataset")
        st.file_uploader("CSV (Open, High, Low, Close, Volume)", type=["csv"], accept_multiple_files=True, key="main_uploader")
    with up2:
        train_clicked_main = st.button("Train Model", key="train_main", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Training orchestration ---
# Auto-retrain when sidebar config changes (so left panel feels responsive)

def _make_config() -> dict:
    return {
        "model_choice": model_choice,
        "n_lags": int(n_lags),
        "window_size": int(window_size),
        "test_size": float(test_size),
        "threshold": float(threshold),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "units": int(units),
        "compare_all": bool(compare_all),
        # Change signature when dataset universe changes
        "stocks_sig": [(k, len(v)) for k, v in sorted(stocks.items())],
    }

current_config = _make_config()
prev_config = st.session_state.get("last_config")
config_changed = prev_config != current_config
if config_changed:
    st.session_state["last_config"] = current_config

trigger_train = (
    train_clicked or train_clicked_main or ("results" not in st.session_state) or config_changed
)

# INR currency formatter (Indian numbering system)
def format_inr(num) -> str:
    try:
        x = float(num)
    except Exception:
        return "-"
    sign = '-' if x < 0 else ''
    x = abs(x)
    s = f"{int(x)}"
    if len(s) > 3:
        s = s[-3:]
        rem = str(int(x))[:-3]
        # group remaining into pairs
        pairs = []
        while len(rem) > 2:
            pairs.append(rem[-2:])
            rem = rem[:-2]
        if rem:
            pairs.append(rem)
        s = ','.join(pairs[::-1]) + ',' + s
    frac = f"{x:.2f}".split('.')[1]
    return f"₹{sign}{s}.{frac}"

@st.cache_data(show_spinner=True, ttl=600)
def train_all(stocks: Dict[str, pd.DataFrame], model_choice: str, n_lags: int, window_size: int,
              test_size: float, epochs: int, batch_size: int, units: int, threshold: float,
              compare_all: bool) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for sym, df in stocks.items():
        model_set = [model_choice]
        if compare_all:
            model_set = ["Random Forest"] + (["LSTM", "GRU"] if TENSORFLOW_AVAILABLE else [])
        metrics_list = []
        sel_res = None
        for m in model_set:
            if m == "Random Forest":
                res = train_random_forest(df, n_lags=n_lags, test_size=test_size)
            else:
                res = train_deep(df, model_type=m, window_size=window_size, test_size=test_size,
                                 epochs=int(epochs), batch_size=int(batch_size), units=int(units))
            y_pred = res["y_pred"]; y_test = res["y_test"]; test_index = res["test_index"]; metrics = res["metrics"]
            sig = generate_signals(df, test_index, y_pred, threshold=threshold)
            test_slice = df.loc[test_index]
            last_close = float(test_slice["Close"].iloc[-1]) if len(test_slice) else np.nan
            exp_ret = float((y_pred[-1] - last_close) / (last_close if last_close != 0 else 1e-8)) if len(y_pred) else 0.0
            metrics_list.append({"model": m, **metrics})
            if m == model_choice:
                sel_res = {**res, "signals": sig, "expected_return": exp_ret}
        out[sym] = {"selected": sel_res, "metrics_list": metrics_list}
    return out

if trigger_train:
    try:
        st.session_state["results"] = train_all(
            stocks, model_choice, n_lags, window_size, test_size, int(epochs), int(batch_size), int(units), threshold, compare_all
        )
        st.success("Training complete.")
    except Exception as e:
        st.error(f"Training failed: {e}")

results = st.session_state.get("results", {})
sel_sym = st.session_state["selected_stock"]
sel_df = stocks.get(sel_sym)
sel = results.get(sel_sym, {}).get("selected") if results else None

# --- Tabs like the React reference ---
tab_pred, tab_signals, tab_port, tab_metrics = st.tabs(["Prediction", "Signals", "Portfolio", "Metrics"])

with tab_pred:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Price Prediction Analysis")
    if sel is None:
        st.info("Click Train to generate predictions.")
    else:
        y_pred = sel["y_pred"]; test_index = sel["test_index"]; metrics = sel["metrics"]
        sig = sel["signals"]
        fig = plot_actual_vs_predicted(sel_df, test_index, y_pred, signals=sig, title=f"{sel_sym} - {model_choice}")
        st.plotly_chart(fig, width="stretch")

        # Metric cards
        last_actual = sel_df.loc[test_index]["Close"].iloc[-1] if len(test_index) else None
        last_pred = y_pred[-1] if len(y_pred) else None
        current_price = format_inr(last_actual) if last_actual is not None else "-"
        next_pred = format_inr(last_pred) if last_pred is not None else "-"
        # Confidence proxy from R2
        conf = max(0.0, min(1.0, float(metrics.get("R2", 0.0)))) if metrics else 0.0
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="card card-gradient-blue">', unsafe_allow_html=True)
            st.caption("Current Price")
            st.markdown(f"<h2>{current_price}</h2>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="card card-gradient-green">', unsafe_allow_html=True)
            st.caption("Next Prediction")
            st.markdown(f"<h2>{next_pred}</h2>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="card card-gradient-purple">', unsafe_allow_html=True)
            st.caption("Confidence")
            st.markdown(f"<h2>{int(conf*100)}%</h2>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab_signals:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Trading Signals")
    if sel is None:
        st.info("Train the model to see signals.")
    else:
        sig = sel["signals"]
        df_slice = sel_df.loc[sel["test_index"]]
        for idx, (ts, s) in enumerate(sig.items()):
            row = df_slice.loc[ts]
            badge = {"BUY": "background:rgba(34,197,94,0.2);border:1px solid rgba(34,197,94,0.5);color:#4ade80",
                     "SELL":"background:rgba(239,68,68,0.2);border:1px solid rgba(239,68,68,0.5);color:#f87171",
                     "HOLD":"background:rgba(249,115,22,0.2);border:1px solid rgba(249,115,22,0.5);color:#f97316"}.get(s, "")
            html = (
                f"<div class='card' style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
                f"<div><div style='font-weight:700'>{s}</div><div class='small'>{row['Date'] if 'Date' in row else str(ts)}</div></div>"
                f"<div style='text-align:right'><div style='{badge};padding:6px 10px;border-radius:20px;display:inline-block'>{s}</div>"
                f"<div class='small'>Price: {format_inr(row['Close'])}</div></div>"
                f"</div>"
            )
            st.markdown(html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with tab_port:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Portfolio Allocation")
    if not results:
        st.info("Train to compute portfolio suggestions.")
    else:
        expected_returns = {k: results[k]["selected"]["expected_return"] for k in results if results[k]["selected"] is not None}
        weights = suggest_allocations(expected_returns)
        # Pie chart
        if weights:
            pie_df = pd.DataFrame({"name": list(weights.keys()), "value": list(weights.values())})
            import plotly.express as px
            pie_fig = px.pie(pie_df, names="name", values="value", color_discrete_sequence=px.colors.sequential.Blues)
            st.plotly_chart(pie_fig, width="stretch")
        st.write("Weights:")
        st.dataframe(pd.Series(weights, name="Weight").map(lambda x: f"{x:.1%}").to_frame(), use_container_width=True)
        st.divider()
        st.caption("Rebalance Alerts")
        with st.expander("Input your current weights"):
            current_weights = {}
            for k in list(expected_returns.keys()) + ["CASH"]:
                current_weights[k] = st.number_input(f"Current {k}", min_value=0.0, max_value=1.0, value=0.0, step=0.01, key=f"cw2_{k}")
            alerts = rebalance_alerts(current_weights, weights, threshold=0.05)
            if alerts:
                for a in alerts:
                    st.warning(a)
            else:
                st.info("No rebalance needed.")
    st.markdown('</div>', unsafe_allow_html=True)

with tab_metrics:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Model Performance")
    if not results:
        st.info("Train to see metrics.")
    else:
        # If compare_all, build a combined table for selected symbol
        metrics_list = results.get(sel_sym, {}).get("metrics_list", [])
        if metrics_list:
            mdf = pd.DataFrame(metrics_list)
            import plotly.express as px
            bar_fig = px.bar(mdf.melt(id_vars=["model"], value_vars=["RMSE","MAPE","R2"], var_name="metric"),
                             x="model", y="value", color="metric", barmode="group")
            st.plotly_chart(bar_fig, width="stretch")
            cols = st.columns(len(metrics_list))
            for (i, row) in enumerate(metrics_list):
                with cols[i]:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.write(row["model"]) 
                    st.write({"RMSE": round(row["RMSE"],3), "MAPE": round(row["MAPE"],3), "R2": round(row["R2"],3)})
                    if i == 0:
                        st.markdown('<div class="badge-best">Best Model</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Export ---
st.markdown('<div class="card">', unsafe_allow_html=True)
colE1, colE2 = st.columns([3,1])
with colE1:
    st.subheader("Export")
with colE2:
    if results:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            summary_rows = []
            for sym in results:
                sel = results[sym]["selected"]
                if sel is None:
                    continue
                summary_rows.append({
                    "Symbol": sym,
                    "ExpectedReturn": sel["expected_return"],
                    "RMSE": sel["metrics"]["RMSE"],
                    "MAPE": sel["metrics"]["MAPE"],
                    "R2": sel["metrics"]["R2"],
                })
            if summary_rows:
                pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
        st.download_button("Download Report.xlsx", data=buf.getvalue(), file_name="report.xlsx")
    else:
        st.button("Download Report.xlsx", disabled=True)
st.markdown('</div>', unsafe_allow_html=True)
