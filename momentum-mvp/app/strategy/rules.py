"""Quality-free MVP of the momentum rotation: eligibility, scoring, selection, regime."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from ..data.adjust import Panels
from . import indicators as ind


def compute_scores(p: Panels, cfg: StrategyConfig, universe: list[str] | None = None) -> pd.DataFrame:
    """Score panel (date x symbol). NaN = not eligible that day. Higher score = better."""
    close = p.close
    mom = ind.momentum(close, cfg.momentum_lookback, cfg.momentum_skip)
    vol = ind.volatility(close, cfg.vol_window)
    liq = ind.avg_traded_value(p.traded_value, cfg.liquidity_window)
    above_dma = (close > ind.sma(ind._filled(close), cfg.stock_dma)) if cfg.stock_dma > 0 else close.notna()

    eligible = (
        close.notna()                                   # must trade on the signal day
        & (p.raw_close >= cfg.min_price)                # raw price: no future-split leakage
        & above_dma                                     # stock_dma <= 0 disables this filter
        & (liq >= cfg.min_avg_traded_value)
        & mom.notna() & vol.notna() & (vol > 0)
    )
    if universe:
        allowed = close.columns.isin([s.upper() for s in universe])
        eligible &= pd.DataFrame(np.broadcast_to(allowed, close.shape), index=close.index,
                                 columns=close.columns)

    score = (mom / vol).where(eligible)
    if cfg.use_smoothness:
        smooth = ind.smoothness(close, cfg.momentum_lookback).where(eligible)
        score = score.rank(axis=1, pct=True) + smooth.rank(axis=1, pct=True)
        score = score.where(eligible)
    return score


def regime_series(index_close: pd.Series, dma: int) -> pd.Series:
    """True when the index closes above its DMA. NaN history -> False."""
    return (index_close > ind.sma(index_close, dma)).fillna(False).astype(bool)


@dataclass
class Selection:
    target: list[str]          # final portfolio, keeps first then new adds in rank order
    keep: list[str]
    add: list[str]
    drop: list[str]
    ranks: dict[str, int]


def rank_row(scores_row: pd.Series) -> pd.Series:
    """1-based ranks, ties broken by symbol for determinism."""
    s = scores_row.dropna()
    if s.empty:
        return pd.Series(dtype=int)
    order = sorted(s.index, key=lambda sym: (-s[sym], sym))
    return pd.Series(range(1, len(order) + 1), index=order)


def select(scores_row: pd.Series, holdings: list[str], cfg: StrategyConfig,
           regime_on: bool = True) -> Selection:
    ranks = rank_row(scores_row)
    rank_map = {k: int(v) for k, v in ranks.items()}
    if not regime_on:
        return Selection([], [], [], sorted(holdings), rank_map)
    keep = [h for h in holdings if rank_map.get(h, 10**9) <= cfg.buffer_rank]
    keep = sorted(keep, key=lambda h: rank_map[h])[: cfg.top_n]
    slots = cfg.top_n - len(keep)
    add = [s for s in ranks.index if s not in keep and s not in holdings][: max(slots, 0)]
    drop = sorted(h for h in holdings if h not in keep)
    return Selection(keep + add, keep, add, drop, rank_map)


def weekly_signal_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each ISO week."""
    if len(dates) == 0:
        return dates
    iso = dates.isocalendar()
    key = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    last = pd.Series(dates, index=dates).groupby(key.values).max()
    return pd.DatetimeIndex(sorted(last.values))
