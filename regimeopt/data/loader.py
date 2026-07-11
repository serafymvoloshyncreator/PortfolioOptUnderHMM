"""Market data loading: weekly log-returns for the asset universe.

Not needed for the hmm/ synthetic validation work; only used once real-data
notebooks (02_regime_detection.ipynb, 03_portfolio_backtest.ipynb) start.
Kept isolated behind this one function so the rest of the codebase never
imports yfinance directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_weekly_log_returns(
    tickers: list[str],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices and return weekly log-returns.

    Rows with any missing ticker (e.g. before an ETF's inception) are
    dropped, so the returned frame is a dense, aligned panel -- required
    since the HMM emission model treats each row as one d-dimensional
    Gaussian observation.
    """
    import yfinance as yf

    prices = yf.download(tickers, start=start, end=end, interval="1wk", auto_adjust=True, progress=False)[
        "Close"
    ]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices[tickers].dropna()

    log_returns = np.log(prices / prices.shift(1)).dropna()
    return log_returns
