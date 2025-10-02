import argparse
from pathlib import Path
import sys
import pandas as pd
import yfinance as yf


def fetch_and_save(tickers, period=None, start=None, end=None, interval="1d", out_dir="sample_data/yahoo"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        try:
            if period:
                df = yf.download(t, period=period, interval=interval, progress=False)
            else:
                df = yf.download(t, start=start, end=end, interval=interval, progress=False)
            if df is None or df.empty:
                print(f"No data for {t}", file=sys.stderr)
                continue
            df = df.reset_index()
            # Normalize column names and keep required ones
            if "Date" not in df.columns and "Datetime" in df.columns:
                df = df.rename(columns={"Datetime": "Date"})
            keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            df = df[keep]
            out_fp = out / f"{t}.csv"
            df.to_csv(out_fp, index=False)
            print(f"Saved {t} -> {out_fp}")
        except Exception as e:
            print(f"Failed {t}: {e}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", required=True, help="List of tickers, e.g., RELIANCE.NS TCS.NS")
    p.add_argument("--period", default=None, help="e.g., 2y, 1y; overrides start/end if set")
    p.add_argument("--start", default=None, help="YYYY-MM-DD")
    p.add_argument("--end", default=None, help="YYYY-MM-DD")
    p.add_argument("--interval", default="1d", help="1d, 1wk, 1mo")
    p.add_argument("--out", default="sample_data/yahoo", help="Output directory for CSVs")
    args = p.parse_args()

    fetch_and_save(args.tickers, period=args.period, start=args.start, end=args.end, interval=args.interval, out_dir=args.out)


if __name__ == "__main__":
    main()
