# Stock Market Prediction Web App (Streamlit)

A modular, end-to-end stock market prediction application that lets you upload historical CSVs, train ML/DL models (Random Forest, LSTM, GRU), visualize predictions with BUY/SELL/HOLD signals, and get portfolio allocation advice. Includes optional backtesting and Excel export.

## Features
- Data input via CSV (Date, Open, High, Low, Close, Volume)
- Cleaning and preprocessing (missing values, normalization)
- Models: Random Forest (sklearn), LSTM & GRU (TensorFlow/Keras)
- Metrics: RMSE, MAPE, R²
- Visualization: Actual vs. Predicted with signals
- Portfolio Advice: Suggested allocations and rebalance alerts
- Optional: Backtesting, Excel export

## Quickstart (Windows PowerShell)
1. Create and activate a virtual environment
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies (TensorFlow is heavy; install only if you plan to use LSTM/GRU)
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the Streamlit app
   ```powershell
   streamlit run src/app_streamlit.py
   ```

Then open the URL that Streamlit prints (usually http://localhost:8501).

## CSV Format
- Required columns: `Date, Open, High, Low, Close, Volume`
- Date can be any format pandas recognizes. Rows will be sorted by Date.

## Project Structure
```
stock-market-prediction/
├─ requirements.txt
├─ README.md
├─ sample_data/
│  └─ sample_stock.csv
└─ src/
   ├─ app_streamlit.py
   ├─ data/
   │  └─ preprocessing.py
   ├─ evaluation/
   │  └─ metrics.py
   ├─ models/
   │  ├─ traditional.py
   │  └─ deep.py
   ├─ portfolio/
   │  └─ advisor.py
   ├─ backtesting/
   │  └─ backtest.py
   ├─ utils/
   │  ├─ features.py
   │  └─ signals.py
   └─ viz/
      └─ plots.py
```

## Notes
- LSTM/GRU require TensorFlow. If you skip installing TensorFlow, the UI will disable those models.
- Training time depends on dataset size and model settings. Start with few epochs to validate everything works.
- This code is for educational and research purposes and not financial advice.
