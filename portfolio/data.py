"""
data.py
-------
Data fetching and preprocessing for the portfolio optimisation framework.

Responsibilities:
    - Download historical OHLCV price data from Yahoo Finance
    - Clean and validate raw price data (missing values, delistings, thin history)
    - Compute simple and log returns
    - Provide summary diagnostics on the asset universe

Typical usage:
    loader = DataLoader(tickers=["AAPL", "MSFT", "JPM"], start="2018-01-01", end="2024-01-01")
    prices = loader.get_prices()
    returns = loader.get_returns(method="simple")
"""

import logging
import warnings
from typing import List, Optional, Tuple

import numpy as np # handles the matrix math
import pandas as pd # 
import yfinance as yf

# ---------------------------------------------------------------------------
# Module-level logger
# Callers can configure this (e.g. set level to DEBUG) without touching this file
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_HISTORY_DAYS: int = 252          # At least 1 year of trading days required
MAX_MISSING_PCT: float = 0.02        # Drop any asset missing more than 2% of observations
PRICE_COLUMN: str = "Close"          # Adjusted close is used for return computation


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Downloads and cleans historical price data for a given asset universe.

    Parameters
    ----------
    tickers : list of str
        List of Yahoo Finance ticker symbols (e.g. ["AAPL", "MSFT", "SPY"]).
    start : str
        Start date in "YYYY-MM-DD" format.
    end : str
        End date in "YYYY-MM-DD" format.
    price_type : str, optional
        Which price column to use. Default is "Close" (adjusted close via yfinance).

    Attributes
    ----------
    prices_ : pd.DataFrame or None
        Cleaned price DataFrame, set after calling get_prices().
    dropped_tickers_ : list of str
        Tickers removed during cleaning, with reasons logged.
    """

    def __init__(
        self,
        tickers: List[str],
        start: str,
        end: str,
        price_type: str = PRICE_COLUMN,
    ) -> None:
        if not tickers:
            raise ValueError("Ticker list cannot be empty.")
        if start >= end:
            raise ValueError(f"start ({start}) must be before end ({end}).")

        self.tickers = [t.upper().strip() for t in tickers]
        self.start = start
        self.end = end
        self.price_type = price_type

        # Set after data is fetched and cleaned
        self.prices_: Optional[pd.DataFrame] = None
        self.dropped_tickers_: List[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_prices(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Fetch and return a cleaned DataFrame of daily adjusted closing prices.

        Parameters
        ----------
        force_refresh : bool
            If True, re-download even if prices are already cached. Default False.

        Returns
        -------
        pd.DataFrame
            Shape (T, N) — T trading days × N assets, indexed by date.
            All returned columns have passed the quality filters.
        """
        if self.prices_ is not None and not force_refresh:
            logger.info("Returning cached prices. Pass force_refresh=True to re-download.")
            return self.prices_

        logger.info(f"Downloading data for {len(self.tickers)} tickers: {self.start} → {self.end}")
        raw = self._download()
        cleaned = self._clean(raw)
        self.prices_ = cleaned

        logger.info(
            f"Final universe: {len(cleaned.columns)} assets, "
            f"{len(cleaned)} trading days "
            f"({cleaned.index[0].date()} to {cleaned.index[-1].date()})"
        )
        return self.prices_

    def get_returns(
        self,
        method: str = "simple",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Compute asset returns from cleaned price data.

        Parameters
        ----------
        method : str
            "simple"  → arithmetic returns: (P_t / P_{t-1}) - 1
            "log"     → log returns: ln(P_t / P_{t-1})
            Log returns are time-additive and preferred for multi-period modelling.
            Simple returns are preferred for portfolio arithmetic (weights × returns).
        force_refresh : bool
            Passed through to get_prices().

        Returns
        -------
        pd.DataFrame
            Shape (T-1, N) — one fewer row than prices (first row is NaN, dropped).
        """
        prices = self.get_prices(force_refresh=force_refresh)

        if method == "simple":
            returns = prices.pct_change().dropna()
        elif method == "log":
            returns = np.log(prices / prices.shift(1)).dropna()
        else:
            raise ValueError(f"Unknown return method '{method}'. Choose 'simple' or 'log'.")

        logger.info(f"Computed {method} returns: shape {returns.shape}")
        return returns

    def get_universe_summary(self) -> pd.DataFrame:
        """
        Return a diagnostic summary of the cleaned asset universe.

        Useful for quickly checking data quality before running optimisations.

        Returns
        -------
        pd.DataFrame
            Per-asset statistics: date range, number of observations,
            annualised return, annualised volatility, and Sharpe ratio (rf=0).
        """
        if self.prices_ is None:
            raise RuntimeError("Call get_prices() first.")

        returns = self.get_returns(method="simple")

        summary = pd.DataFrame(index=self.prices_.columns)
        summary["start_date"]     = self.prices_.apply(lambda s: s.first_valid_index()).dt.date
        summary["end_date"]       = self.prices_.apply(lambda s: s.last_valid_index()).dt.date
        summary["n_obs"]          = returns.count()
        summary["ann_return"]     = returns.mean() * 252
        summary["ann_volatility"] = returns.std() * np.sqrt(252)
        summary["sharpe_ratio"]   = summary["ann_return"] / summary["ann_volatility"]

        return summary.round(4)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _download(self) -> pd.DataFrame:
        """
        Download raw price data from Yahoo Finance.

        yfinance returns a MultiIndex DataFrame when multiple tickers are
        requested. We extract the relevant price column and flatten it.

        Returns
        -------
        pd.DataFrame
            Raw price DataFrame, shape (T, N), possibly with NaNs.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # suppress yfinance deprecation noise
            raw = yf.download(
                tickers=self.tickers,
                start=self.start,
                end=self.end,
                auto_adjust=True,             # adjusts for splits and dividends
                progress=False,
            )

        if raw.empty:
            raise ValueError(
                "yfinance returned no data. Check your tickers and date range."
            )

        # yfinance returns MultiIndex columns when len(tickers) > 1
        # e.g. ('Close', 'AAPL'), ('Close', 'MSFT'), ...
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw[self.price_type]
        else:
            # Single ticker: flat columns
            prices = raw[[self.price_type]].rename(
                columns={self.price_type: self.tickers[0]}
            )

        logger.info(f"Downloaded raw data: shape {prices.shape}")
        return prices

    def _clean(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Apply data quality filters to the raw price DataFrame.

        Filters applied (in order):
            1. Drop tickers with more than MAX_MISSING_PCT missing values
            2. Drop tickers with fewer than MIN_HISTORY_DAYS of observations
            3. Forward-fill remaining NaNs (e.g. exchange holidays misaligned across markets)
            4. Drop any remaining NaN rows (e.g. at the very start)

        Parameters
        ----------
        prices : pd.DataFrame
            Raw price data from _download().

        Returns
        -------
        pd.DataFrame
            Cleaned price DataFrame with only qualifying assets.
        """
        n_rows = len(prices)
        to_drop = []

        for ticker in prices.columns:
            col = prices[ticker]
            missing_pct = col.isna().mean()
            n_valid = col.notna().sum()

            if missing_pct > MAX_MISSING_PCT:
                logger.warning(
                    f"Dropping {ticker}: {missing_pct:.1%} missing values "
                    f"(threshold: {MAX_MISSING_PCT:.1%})"
                )
                to_drop.append(ticker)
                self.dropped_tickers_.append(ticker)

            elif n_valid < MIN_HISTORY_DAYS:
                logger.warning(
                    f"Dropping {ticker}: only {n_valid} valid observations "
                    f"(minimum required: {MIN_HISTORY_DAYS})"
                )
                to_drop.append(ticker)
                self.dropped_tickers_.append(ticker)

        prices = prices.drop(columns=to_drop)

        if prices.empty:
            raise ValueError(
                "All tickers were dropped during cleaning. "
                "Check your tickers, date range, or loosen the cleaning thresholds."
            )

        # Forward fill small gaps (e.g. staggered market holidays)
        prices = prices.ffill()

        # Drop any leading NaN rows that remain after ffill
        prices = prices.dropna()

        return prices


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def load_returns(
    tickers: List[str],
    start: str,
    end: str,
    method: str = "simple",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One-liner convenience function that returns both prices and returns.

    Parameters
    ----------
    tickers : list of str
    start : str
    end : str
    method : str
        "simple" or "log". Default "simple".

    Returns
    -------
    prices : pd.DataFrame
    returns : pd.DataFrame

    Example
    -------
    >>> prices, returns = load_returns(["AAPL", "MSFT"], "2020-01-01", "2024-01-01")
    """
    loader = DataLoader(tickers=tickers, start=start, end=end)
    prices = loader.get_prices()
    returns = loader.get_returns(method=method)
    return prices, returns


# ---------------------------------------------------------------------------
# Quick smoke test — run this file directly to verify setup
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    TICKERS = ["AAPL", "MSFT", "JPM", "GLD", "TLT", "XOM", "AMZN", "GOOGL"]

    loader = DataLoader(tickers=TICKERS, start="2018-01-01", end="2024-01-01")
    prices = loader.get_prices()
    returns = loader.get_returns(method="simple")

    print("\n--- Price Data (last 5 rows) ---")
    print(prices.tail())

    print("\n--- Returns Data (last 5 rows) ---")
    print(returns.tail())

    print("\n--- Universe Summary ---")
    print(loader.get_universe_summary())

    if loader.dropped_tickers_:
        print(f"\n--- Dropped Tickers ---\n{loader.dropped_tickers_}")