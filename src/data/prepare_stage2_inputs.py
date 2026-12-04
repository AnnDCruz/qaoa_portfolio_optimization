"""
Stage 2: turn historical prices into the two inputs of the optimisation,
the expected-return vector and the covariance matrix.

Equations
---------
  daily return    r_t = (P_t - P_{t-1}) / P_{t-1}
  expected return mu_i  = 252 * mean_t(r_{t,i})          (annualised)
  covariance      Sigma = 252 * cov_t(r_t)               (annualised)

"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

PRICE_FILE = PROJECT_ROOT / "data" / "raw" / "stock_prices.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

ASSETS = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM"]
TRADING_DAYS = 252


RISK_AVERSION = 5.0

RETURNS_FILE = OUTPUT_DIR / "stage2_expected_returns.csv"
COVARIANCE_FILE = OUTPUT_DIR / "stage2_covariance_matrix.csv"


def estimate_inputs(prices, assets):
    """Prices (dates x stocks) -> annualised mean returns and covariance."""
    returns = prices[assets].pct_change().dropna()

    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS

    return returns, mu, cov


def load_stage2_inputs():
    """Read the saved Stage 2 inputs: (assets, mu, cov, risk_aversion)."""
    mu_df = pd.read_csv(RETURNS_FILE, index_col=0)
    cov_df = pd.read_csv(COVARIANCE_FILE, index_col=0)

    assets = list(mu_df.index)
    mu = mu_df["expected_return"].to_numpy(dtype=float)
    cov = cov_df.loc[assets, assets].to_numpy(dtype=float)

    return assets, mu, cov, RISK_AVERSION


if __name__ == "__main__":

    prices = pd.read_csv(PRICE_FILE, index_col=0, parse_dates=True)

    missing = [a for a in ASSETS if a not in prices.columns]
    if missing:
        raise ValueError(f"Missing columns in price file: {missing}")

    if prices[ASSETS].isna().any().any():
        raise ValueError("Price data contains missing values.")

    returns, mu, cov = estimate_inputs(prices, ASSETS)

    if not np.allclose(cov, cov.T):
        raise ValueError("Covariance matrix must be symmetric")

    if np.linalg.eigvalsh(cov.to_numpy()).min() < -1e-10:
        raise ValueError("Covariance matrix must be positive semidefinite")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mu.rename("expected_return").to_frame().to_csv(RETURNS_FILE)
    cov.to_csv(COVARIANCE_FILE)

    print("Price file:", PRICE_FILE.name)
    print("Period:", prices.index.min().date(), "to", prices.index.max().date())
    print("Daily return observations:", len(returns))
    print("\nAnnualised expected return and volatility:")
    for a in ASSETS:
        print(f"  {a:5s} return {mu[a]:7.1%}   volatility "
              f"{np.sqrt(cov.loc[a, a]):6.1%}")

    print("\nCorrelation matrix:")
    print(returns.corr().round(2).to_string())

    print("\nRisk aversion (lambda) used from now on:", RISK_AVERSION)
    print("Saved:", RETURNS_FILE.name, "and", COVARIANCE_FILE.name)