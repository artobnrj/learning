"""Glue between storage, strategy, backtest and the API / scripts."""
from __future__ import annotations

import math

import pandas as pd

from .backtest.engine import Backtester, BacktestResult
from .config import StrategyConfig
from .data import db
from .data.adjust import Panels, align_index, build_panels
from .strategy import rules


def load_inputs(db_path: str, cfg: StrategyConfig, end: str | None = None):
    with db.connect(db_path) as conn:
        prices = db.load_prices(conn, cfg.series, end)
        regime = db.load_index(conn, cfg.regime_index)
        bench = db.load_index(conn, cfg.benchmark_index)
        universe = db.get_universe(conn) or None
    if end:
        regime, bench = regime.loc[:end], bench.loc[:end]
    return build_panels(prices), regime, bench, universe


def run_backtest(db_path: str, cfg: StrategyConfig, start: str | None = None,
                 end: str | None = None) -> BacktestResult:
    panels, regime, bench, universe = load_inputs(db_path, cfg, end)
    if panels.close.empty:
        raise ValueError("No price data. Run a backfill first.")
    return Backtester(panels, cfg, regime, bench, universe).run(start, end)


def scan(panels: Panels, regime_index: pd.Series | None, cfg: StrategyConfig,
         holdings: list[dict], universe: list[str] | None = None,
         capital: float | None = None) -> dict:
    """This week's target portfolio from the latest close in the data."""
    if panels.close.empty:
        raise ValueError("No price data. Run a backfill first.")
    t = panels.dates[-1]
    scores = rules.compute_scores(panels, cfg, universe)
    if cfg.use_regime_filter:
        if regime_index is None or regime_index.dropna().empty:
            raise ValueError(f"No data for regime index '{cfg.regime_index}'")
        regime_s = align_index(regime_index, panels.dates)
        regime_on = bool(rules.regime_series(regime_s, cfg.regime_dma).iloc[-1])
        idx_close = float(regime_s.iloc[-1])
        idx_dma = float(regime_s.rolling(cfg.regime_dma, min_periods=cfg.regime_dma).mean().iloc[-1])
    else:
        regime_on, idx_close, idx_dma = True, None, None

    held = [h["symbol"].upper() for h in holdings]
    sel = rules.select(scores.loc[t], held, cfg, regime_on)
    row = scores.loc[t]
    raw_close = panels.raw_close.loc[t]
    alloc = (capital / cfg.top_n) if capital else None

    def item(sym: str) -> dict:
        px = float(raw_close.get(sym)) if pd.notna(raw_close.get(sym)) else None
        d = dict(symbol=sym, rank=sel.ranks.get(sym),
                 score=None if pd.isna(row.get(sym)) else round(float(row.get(sym)), 3),
                 last_close=px)
        if alloc and px:
            d["suggested_qty"] = math.floor(alloc / px)
        return d

    stops = {}
    for h in holdings:
        if h.get("entry_price"):
            stops[h["symbol"].upper()] = round(h["entry_price"] * (1 - cfg.stop_loss_pct), 2)

    return dict(
        as_of=str(t.date()),
        regime_on=regime_on,
        regime_index=cfg.regime_index,
        regime_close=idx_close,
        regime_dma=idx_dma,
        eligible=len(sel.ranks),
        buy=[item(s) for s in sel.add],
        sell=[item(s) for s in sel.drop],
        hold=[{**item(s), "stop": stops.get(s)} for s in sel.keep],
        target=sel.target,
    )


def scan_from_db(db_path: str, cfg: StrategyConfig, capital: float | None = None) -> dict:
    panels, regime, _, universe = load_inputs(db_path, cfg)
    with db.connect(db_path) as conn:
        holdings = db.get_holdings(conn)
    return scan(panels, regime, cfg, holdings, universe, capital)
