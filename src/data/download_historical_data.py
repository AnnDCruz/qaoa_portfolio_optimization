from pathlib import Path
import pandas as pd
import yfinance as yf


TICKERS = [
    "AAPL",
    "MSFT",
    "JPM",
    "XOM",
    "JNJ",
    "WMT"
]

START_DATE = "2020-12-30"
END_DATE = "2026-01-01"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "historical"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_close(data):
    """
    Extract adjusted closing prices from yfinance output.
    """

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"]

        elif "Close" in data.columns.get_level_values(-1):
            prices = data.xs(
                "Close",
                axis=1,
                level=-1
            )

        else:
            raise ValueError("Could not find Close prices in downloaded data.")

    else:
        if "Close" not in data.columns:
            raise ValueError("Close column not found.")

        prices = data[["Close"]]
        prices.columns = [TICKERS[0]]

    return prices


def main():
    print("Downloading historical stock data...")

    data = yf.download(
        tickers=TICKERS,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=True,
        group_by="column"
    )

    if data.empty:
        raise RuntimeError("No historical data was downloaded.")

    prices = extract_close(data)

    prices.index = pd.to_datetime(prices.index)
    prices.index = prices.index.tz_localize(None)

    prices = prices.sort_index()
    missing_tickers = [
        ticker for ticker in TICKERS
        if ticker not in prices.columns
    ]

    if missing_tickers:
        raise ValueError(
            f"Missing tickers in downloaded data: {missing_tickers}"
        )

    prices = prices[TICKERS]

    prices = prices.dropna(how="any")
    returns = prices.pct_change().dropna()
    prices = prices.loc["2021-01-01":"2025-12-31"]
    returns = returns.loc["2021-01-01":"2025-12-31"]
    prices.to_csv(OUTPUT_DIR / "historical_prices.csv")
    returns.to_csv(OUTPUT_DIR / "historical_returns.csv")

    print("\nDownload completed.")
    print("Tickers:", TICKERS)
    print("Price observations:", len(prices))
    print("Return observations:", len(returns))
    print("First return date:", returns.index.min())
    print("Last return date:", returns.index.max())
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()