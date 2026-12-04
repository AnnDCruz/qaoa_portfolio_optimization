import numpy as np

# =====================================================================
# STAGE 1: SYNTHETIC DATA
# The numbers below are INVENTED on purpose. They are not market data.
# We use the real tickers so that Stage 2 (real data) uses the exact same
# pipeline, but here WE decide the truth, so we can check every step.
#
# The design mirrors how real stocks behave:
#   * AAPL, MSFT, NVDA, AMZN move together a lot (high correlation)
#   * JPM and XOM are only loosely tied to tech (low correlation)
#   * NVDA has the highest return AND the highest volatility
# =====================================================================

assets = ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "XOM"]

sectors = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "AMZN": "Consumer",
    "JPM": "Financials",
    "XOM": "Energy",
}

# Expected annual returns (decimal form)
expected_returns = np.array([
    0.12,   # AAPL
    0.11,   # MSFT
    0.22,   # NVDA
    0.14,   # AMZN
    0.09,   # JPM
    0.10,   # XOM
])

# Annual volatility (standard deviation) of each stock
volatility = np.array([
    0.28,   # AAPL
    0.25,   # MSFT
    0.45,   # NVDA
    0.32,   # AMZN
    0.22,   # JPM
    0.24,   # XOM
])

# Correlation between stocks (-1 to +1). Row/column order = assets above.
correlation_matrix = np.array([
    [1.00, 0.70, 0.60, 0.60, 0.30, 0.15],
    [0.70, 1.00, 0.65, 0.65, 0.30, 0.15],
    [0.60, 0.65, 1.00, 0.55, 0.25, 0.15],
    [0.60, 0.65, 0.55, 1.00, 0.30, 0.20],
    [0.30, 0.30, 0.25, 0.30, 1.00, 0.35],
    [0.15, 0.15, 0.15, 0.20, 0.35, 1.00],
])

# Covariance = volatility_i * volatility_j * correlation_ij
# (the "move together" number from Step 1, built from its two ingredients)
covariance_matrix = np.outer(volatility, volatility) * correlation_matrix

# Portfolio configuration
K = 3                 # number of stocks to hold (equal weight 1/K each)
risk_aversion = 1.0   # lambda in:  lambda * variance - expected return

# ---------------------------------------------------------------------
# Sanity checks: fail early if the inputs are not a valid covariance matrix
# ---------------------------------------------------------------------
n = len(assets)

if expected_returns.shape != (n,) or volatility.shape != (n,):
    raise ValueError("Returns and volatilities need one value per asset")

if covariance_matrix.shape != (n, n):
    raise ValueError("Invalid covariance matrix dimensions")

if not np.allclose(np.diag(correlation_matrix), 1.0):
    raise ValueError("Correlation matrix must have 1.0 on the diagonal")

if not np.allclose(covariance_matrix, covariance_matrix.T):
    raise ValueError("Covariance matrix must be symmetric")

if np.min(np.linalg.eigvalsh(covariance_matrix)) < -1e-10:
    raise ValueError("Covariance matrix must be positive semidefinite")


if __name__ == "__main__":
    print("Synthetic dataset loaded successfully.")
    print("Assets:", assets)
    print("Expected returns:", expected_returns)
    print("Volatility:", volatility)
    print("Covariance matrix:")
    print(np.round(covariance_matrix, 4))