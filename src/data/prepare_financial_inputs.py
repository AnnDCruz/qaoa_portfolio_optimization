
from pathlib import Path

import numpy as np
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

PRICE_FILE = RAW_DIR / "stock_prices.csv"

TRADING_DAYS = 252
BENCHMARK = "^GSPC"

ASSETS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "JPM",
    "XOM",
]

prices = pd.read_csv(PRICE_FILE, index_col=0, parse_dates=True)
prices = prices.sort_index()

required_columns = ASSETS + [BENCHMARK]
missing_columns = [
    col for col in required_columns if col not in prices.columns
]

if missing_columns:
    raise ValueError(f"Missing price columns: {missing_columns}")

stock_prices = prices[ASSETS].copy()
daily_returns = stock_prices.pct_change().dropna()

# Annualized financial estimates
expected_returns = daily_returns.mean() * TRADING_DAYS
covariance_matrix = daily_returns.cov() * TRADING_DAYS
correlation_matrix = daily_returns.corr()

benchmark_returns = prices[BENCHMARK].pct_change().dropna()
daily_returns.to_csv(PROCESSED_DIR / "daily_returns.csv")

expected_returns.to_csv(
    PROCESSED_DIR / "expected_returns.csv",
    header=["expected_return"],
)

covariance_matrix.to_csv(
    PROCESSED_DIR / "covariance_matrix.csv"
)

correlation_matrix.to_csv(
    PROCESSED_DIR / "correlation_matrix.csv"
)

benchmark_returns.to_csv(
    PROCESSED_DIR / "benchmark_returns.csv",
    header=["market_return"],
)

print("=" * 55)
print("SIX-STOCK FINANCIAL INPUT PREPARATION")
print("=" * 55)

print("\nDaily return observations:", len(daily_returns))
print("Stocks:", list(daily_returns.columns))
print("Annualization factor:", TRADING_DAYS)

print("\nAnnualized expected returns:")
print(expected_returns.round(4))

print("\nAnnualized covariance matrix:")
print(covariance_matrix.round(6))

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

eigenvalues = np.linalg.eigvalsh(covariance_matrix.values)

print("\nValidation:")
print("Missing returns:", daily_returns.isna().sum().sum())
print("Expected returns finite:", np.isfinite(expected_returns).all())
print("Covariance finite:", np.isfinite(covariance_matrix.values).all())
print(
    "Covariance symmetric:",
    np.allclose(covariance_matrix.values, covariance_matrix.values.T),
)
print("Covariance positive semidefinite:", eigenvalues.min() >= -1e-10)
print("Minimum covariance eigenvalue:", eigenvalues.min())

print("\nSaved processed files to:", PROCESSED_DIR)
