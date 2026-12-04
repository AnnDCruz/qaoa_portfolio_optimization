
from pathlib import Path

import yfinance as yf
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "JPM",
    "XOM",
    "JNJ",
    "CAT",
    "^GSPC",
]

START_DATE = "2021-11-26"
END_DATE = "2026-11-26"  

print("Downloading historical stock data...")
print(f"Period: {START_DATE} to 2026-11-25")
print(f"Tickers: {TICKERS}")

data = yf.download(
    TICKERS,
    start=START_DATE,
    end=END_DATE,
    interval="1d",
    auto_adjust=True,
    group_by="column",
    progress=True,
    threads=True,
)

if data.empty:
    raise RuntimeError("Download returned no data.")


if isinstance(data.columns, pd.MultiIndex):
    prices = data["Close"].copy()
else:
    prices = data[["Close"]].copy()
    prices.columns = TICKERS


prices = prices.sort_index()
prices = prices.dropna(how="all")

missing = prices.isna().sum()

print("\nDownload summary")
print("----------------")
print("Rows:", len(prices))
print("Date range:", prices.index.min().date(), "to", prices.index.max().date())
print("\nMissing values:")
print(missing)

output_path = RAW_DIR / "stock_prices.csv"
prices.to_csv(output_path)

print(f"\nSaved to: {output_path}")
print("Downloaded columns:", list(prices.columns))
