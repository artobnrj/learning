from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import StrategyConfig


def make_series(n: int, drift: float = 0.0, vol: float = 0.015, start: float = 100.0,
                seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = drift + vol * rng.standard_normal(n)
    return start * np.cumprod(1 + r)


def to_long(closes: dict[str, np.ndarray], dates: pd.DatetimeIndex,
            traded_value: float = 50e7, gap: float = 0.0) -> pd.DataFrame:
    """Build a bhavcopy-like long frame with consistent OHLC and prev_close (no corporate actions)."""
    rows = []
    for sym, c in closes.items():
        prev = np.concatenate([[c[0]], c[:-1]])
        op = prev * (1 + gap)
        hi = np.maximum(op, c) * 1.005
        lo = np.minimum(op, c) * 0.995
        rows.append(pd.DataFrame({
            "symbol": sym, "series": "EQ", "date": dates.strftime("%Y-%m-%d"),
            "open": op, "high": hi, "low": lo, "close": c, "prev_close": prev,
            "volume": traded_value / c, "traded_value": traded_value,
        }))
    return pd.concat(rows, ignore_index=True)


def bdays(n: int, start: str = "2018-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


@pytest.fixture
def small_cfg() -> StrategyConfig:
    """Short windows so synthetic tests stay fast; costs off unless a test turns them on."""
    return StrategyConfig(
        momentum_lookback=60, momentum_skip=5, vol_window=60, stock_dma=50,
        liquidity_window=20, regime_dma=50, top_n=3, buffer_rank=5,
        buy_cost_pct=0.0, sell_cost_pct=0.0, slippage_pct=0.0, dp_charge_per_sell=0.0,
        stop_loss_pct=0.99, use_regime_filter=False, initial_capital=1_000_000.0,
    )
