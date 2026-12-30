"""Price extraction script for the 10,000 Futures project."""

import pandas as pd
import yfinance as yf
import numpy as np
from pathlib import Path

def download_prices(tickers: list[str], start: str, cutoff: str) -> pd.DataFrame:
    """Downloads daily closes, adjusted for splits and dividends"""

    # # yfinance excludes 'end', so add one day to include the cutoff
    end = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"]

    # Drop today's row until the New York session is over, to avoid including incomplete price data
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.normalize().tz_localize(None)

    if now.hour < 17:
        prices = prices.loc[prices.index < today]

    # Check if prices are empty or NaN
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

def load_prices(path: Path, tickers: list[str], start: str, cutoff: str, refresh: bool = False) -> pd.DataFrame:
    """Loads prices from a CSV file if it exists, otherwise downloads them and saves to CSV"""
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)

    prices = download_prices(tickers, start, cutoff)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path) 

    return prices