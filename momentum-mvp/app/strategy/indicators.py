"""Causal indicators on wide (date x symbol) panels. Every value at row t uses rows <= t only."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
FFILL_LIMIT = 5  # bridge short gaps (suspensions, missing files) for indicator maths only


def _filled(close: pd.DataFrame) -> pd.DataFrame:
    return close.ffill(limit=FFILL_LIMIT)


def momentum(close: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return from t-(skip+lookback) to t-skip."""
    c = _filled(close)
    return c.shift(skip) / c.shift(skip + lookback) - 1.0


def volatility(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Annualised std of daily returns."""
    r = _filled(close).pct_change(fill_method=None)
    return r.rolling(window, min_periods=int(window * 0.9)).std() * np.sqrt(TRADING_DAYS)


def sma(df: pd.DataFrame | pd.Series, n: int):
    return df.rolling(n, min_periods=n).mean()


def avg_traded_value(traded_value: pd.DataFrame, window: int) -> pd.DataFrame:
    """Missing days count as zero liquidity."""
    return traded_value.fillna(0.0).rolling(window, min_periods=window).mean()


def smoothness(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Share of positive-return days over the window ("frog in the pan")."""
    r = _filled(close).pct_change(fill_method=None)
    pos = (r > 0).astype(float).where(r.notna())
    return pos.rolling(window, min_periods=int(window * 0.9)).mean()
