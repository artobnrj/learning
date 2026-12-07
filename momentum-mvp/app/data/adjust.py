"""Split / bonus adjustment and wide price panels.

Bhavcopy prices are unadjusted. On an ex-date NSE reports PREVCLOSE already
adjusted for the corporate action, so prev_close(t) / close(t-1) gives the
adjustment factor. Every price before the ex-date is multiplied by it.
Ordinary dividends are not adjusted by NSE and are ignored here (small effect).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ADJ_THRESHOLD = 0.01  # ignore rounding noise below 1%


def adjustment_factors(df: pd.DataFrame, threshold: float = ADJ_THRESHOLD) -> pd.Series:
    """Per-row multiplier to apply to raw OHLC so the series is continuous.

    df: long frame for any number of symbols with date, close, prev_close.
    """
    df = df.sort_values(["symbol", "date"])
    last_close = df.groupby("symbol")["close"].shift(1)
    f = (df["prev_close"] / last_close).where(last_close.notna() & df["prev_close"].notna(), 1.0)
    f = f.where((f - 1.0).abs() > threshold, 1.0)
    # multiplier for a row = product of factors of all LATER events of that symbol
    def _mult(g: pd.Series) -> pd.Series:
        rev = g.iloc[::-1].cumprod().iloc[::-1]          # product of factors from this row onwards
        return (rev / g).astype(float)                    # exclude this row's own factor
    mult = f.groupby(df["symbol"]).transform(_mult)
    return mult.reindex(df.index)


def adjust_prices(df: pd.DataFrame, threshold: float = ADJ_THRESHOLD) -> pd.DataFrame:
    out = df.copy()
    mult = adjustment_factors(out, threshold).reindex(out.index)
    for c in ["open", "high", "low", "close", "prev_close"]:
        out[c] = out[c] * mult
    out["volume"] = out["volume"] / mult
    return out


@dataclass
class Panels:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    traded_value: pd.DataFrame
    raw_close: pd.DataFrame  # unadjusted, for price filters (adjusted prices would leak future splits)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)


def build_panels(df: pd.DataFrame, adjust: bool = True) -> Panels:
    """Long price frame -> wide (date x symbol) panels. Duplicate symbol/date rows keep the last."""
    if df.empty:
        empty = pd.DataFrame(dtype=float)
        return Panels(empty, empty, empty, empty, empty, empty)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last")
    raw = df
    if adjust:
        df = adjust_prices(df)

    def wide(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        return frame.pivot(index="date", columns="symbol", values=col).sort_index().astype(float)

    return Panels(wide(df, "open"), wide(df, "high"), wide(df, "low"), wide(df, "close"),
                  wide(df, "traded_value"), wide(raw, "close"))


def align_index(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Index closes aligned to the stock trading calendar (forward-filled, never back-filled)."""
    if series.empty:
        return pd.Series(np.nan, index=dates)
    return series.sort_index().reindex(series.index.union(dates)).ffill().reindex(dates)
