"""Free daily data from Yahoo Finance via yfinance (alternative to NSE bhavcopy).

Prices come back already adjusted for splits AND dividends (auto_adjust=True), so they are
stored with prev_close = previous close: the bhavcopy split detector then sees no events.

Caveats vs bhavcopy:
  * You must supply the ticker list, normally today's Nifty 500 => survivorship bias.
  * Adjusted prices are used for the ₹50 price filter (small look-ahead on later splits).
  * Yahoo has gaps and occasional bad ticks on NSE small caps.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Iterable

import pandas as pd

from .bhavcopy import NORMALIZED_COLS

DEFAULT_INDICES = {"Nifty 50": "^NSEI"}


def read_symbols(path: str) -> list[str]:
    """NSE index CSV (has a 'Symbol' column) or a plain one-symbol-per-line file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.splitlines()[0] if text.strip() else ""
    if "," in first:
        rows = csv.DictReader(io.StringIO(text))
        key = next((k for k in rows.fieldnames or [] if k.strip().lower() == "symbol"), None)
        if key is None:
            raise ValueError("CSV needs a 'Symbol' column")
        syms = [r[key] for r in rows]
    else:
        syms = text.splitlines()
    return sorted({s.strip().upper() for s in syms if s and s.strip()})


def to_yahoo(symbol: str) -> str:
    return symbol if symbol.startswith("^") or "." in symbol else f"{symbol}.NS"


def from_yahoo(ticker: str) -> str:
    return ticker[:-3] if ticker.endswith(".NS") else ticker


def _split_fields(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """yfinance returns (ticker, field) or (field, ticker) column MultiIndexes. Return {ticker: ohlcv frame}."""
    if not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("Expected MultiIndex columns from yfinance.download")
    fields = {"Open", "High", "Low", "Close", "Volume"}
    lvl = 1 if fields & set(raw.columns.get_level_values(1)) else 0
    tick_lvl = 1 - lvl
    out = {}
    for t in raw.columns.get_level_values(tick_lvl).unique():
        sub = raw.xs(t, axis=1, level=tick_lvl)
        out[str(t)] = sub
    return out


def frame_to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """yfinance.download(..., group_by='ticker', auto_adjust=True) -> normalized long price rows."""
    parts = []
    for ticker, sub in _split_fields(raw).items():
        sub = sub.dropna(subset=["Close"])
        sub = sub[sub["Close"] > 0]
        if sub.empty:
            continue
        close = sub["Close"].astype(float)
        parts.append(pd.DataFrame({
            "symbol": from_yahoo(ticker),
            "series": "EQ",
            "date": pd.to_datetime(sub.index).tz_localize(None).strftime("%Y-%m-%d"),
            "open": sub["Open"].astype(float).values,
            "high": sub["High"].astype(float).values,
            "low": sub["Low"].astype(float).values,
            "close": close.values,
            "prev_close": close.shift(1).fillna(close).values,
            "volume": sub["Volume"].astype(float).values,
            "traded_value": (close * sub["Volume"].astype(float)).values,
        }))
    if not parts:
        return pd.DataFrame(columns=NORMALIZED_COLS)
    return pd.concat(parts, ignore_index=True)[NORMALIZED_COLS]


def index_to_long(raw: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """names: {stored name: yahoo ticker}."""
    by_ticker = _split_fields(raw)
    rows = []
    for name, ticker in names.items():
        sub = by_ticker.get(ticker)
        if sub is None:
            continue
        s = sub["Close"].dropna()
        rows.append(pd.DataFrame({"name": name,
                                  "date": pd.to_datetime(s.index).tz_localize(None).strftime("%Y-%m-%d"),
                                  "close": s.astype(float).values}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["name", "date", "close"])


def download(tickers: Iterable[str], start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so tests and the API don't need it

    return yf.download(list(tickers), start=start, end=end, auto_adjust=True, group_by="ticker",
                       threads=True, progress=False)
