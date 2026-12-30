"""Price extraction script for the 10,000 Futures project."""

import pandas as pd
import yfinance as yf
import numpy as np

def download_prices(tickers: list[str], start: str, cutoff: str) -> pd.DataFrame:
    """Downloads daily closes, adjusted for splits and dividends"""

    # # yfinance excludes `end`, so add one day to include the cutoff
    end = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"]

    if prices.empty or prices.isna().all().any():
        raise RuntimeError("No prices were downloaded. Check your tickers and date range.")

    return prices[tickers]


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    """Summarizes potential data problems per ticker, without fixing them"""
    log_returns = np.log(prices / prices.shift(1))

    return pd.DataFrame({
        "missing" : prices.isna().sum(),
        "non_positive" : (prices <= 0).sum(),
        "large_moves" : (log_returns.abs() > 0.20).sum(),
        "min_price" : prices.min(),
        "max_price" : prices.max(),
    })