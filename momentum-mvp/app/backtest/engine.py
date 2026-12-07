"""Event loop backtester.

Timing (no look-ahead):
  * Signals are computed on the close of the last trading day of each week.
  * Orders fill at the NEXT trading day's open, with slippage and costs.
  * Hard stops are checked every day on that day's low; a gap below the stop fills at the open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import StrategyConfig
from ..data.adjust import Panels, align_index
from ..strategy import rules


@dataclass
class Position:
    qty: int
    entry_price: float      # fill price incl. slippage, used for the stop
    entry_date: pd.Timestamp
    cost_basis: float       # cash paid incl. costs


@dataclass
class BacktestResult:
    equity: pd.Series
    cash: pd.Series
    n_positions: pd.Series
    trades: pd.DataFrame
    closed_trades: pd.DataFrame
    signals: list[dict]
    benchmark: pd.Series | None
    config: StrategyConfig
    total_costs: float
    total_slippage: float


@dataclass
class _Order:
    symbol: str
    side: str          # "buy" | "sell"
    reason: str        # "rebalance" | "regime" | "stop"
    rank: int | None = None


class Backtester:
    def __init__(self, panels: Panels, cfg: StrategyConfig, regime_index: pd.Series | None = None,
                 benchmark: pd.Series | None = None, universe: list[str] | None = None):
        self.p = panels
        self.cfg = cfg
        self.universe = universe
        dates = panels.dates
        if cfg.use_regime_filter:
            if regime_index is None or regime_index.dropna().empty:
                raise ValueError(f"Regime filter is on but no data for index '{cfg.regime_index}'")
            self.regime = rules.regime_series(align_index(regime_index, dates), cfg.regime_dma)
        else:
            self.regime = pd.Series(True, index=dates)
        self.benchmark = align_index(benchmark, dates) if benchmark is not None and not benchmark.empty else None
        self.scores = rules.compute_scores(panels, cfg, universe)

    # ---- helpers -------------------------------------------------------
    def _last_close(self, sym: str, t: pd.Timestamp) -> float:
        s = self.p.close[sym].loc[:t].dropna()
        return float(s.iloc[-1]) if len(s) else 0.0

    def run(self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None) -> BacktestResult:
        cfg, p = self.cfg, self.p
        dates = p.dates
        if start is None and len(dates) > cfg.min_history:
            start = dates[cfg.min_history]   # skip the indicator warm-up so CAGR isn't diluted by idle cash
        if start is not None:
            dates = dates[dates >= pd.Timestamp(start)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        if len(dates) == 0:
            raise ValueError("No trading dates in the requested range")
        signal_dates = set(rules.weekly_signal_dates(dates))

        cash = float(cfg.initial_capital)
        positions: dict[str, Position] = {}
        pending: list[_Order] = []
        trades: list[dict] = []
        closed: list[dict] = []
        signals: list[dict] = []
        eq_hist, cash_hist, npos_hist = [], [], []
        total_costs = total_slip = 0.0

        opens, highs, lows, closes = p.open, p.high, p.low, p.close

        def sell(sym: str, t: pd.Timestamp, ref_price: float, reason: str) -> None:
            nonlocal cash, total_costs, total_slip
            pos = positions.pop(sym)
            fill = ref_price * (1 - cfg.slippage_pct)
            value = pos.qty * fill
            cost = value * cfg.sell_cost_pct + cfg.dp_charge_per_sell
            cash += value - cost
            total_costs += cost
            total_slip += pos.qty * ref_price * cfg.slippage_pct
            trades.append(dict(date=t, symbol=sym, side="sell", qty=pos.qty, price=fill,
                               value=value, cost=cost, reason=reason))
            closed.append(dict(symbol=sym, entry_date=pos.entry_date, exit_date=t,
                               entry_price=pos.entry_price, exit_price=fill, qty=pos.qty,
                               pnl=value - cost - pos.cost_basis,
                               ret=(value - cost) / pos.cost_basis - 1,
                               days=int((t - pos.entry_date).days), reason=reason))

        for t in dates:
            # 1) execute pending orders at today's open: sells first, then buys
            carry: list[_Order] = []
            for o in [o for o in pending if o.side == "sell"]:
                if o.symbol not in positions:
                    continue
                px = opens.at[t, o.symbol] if o.symbol in opens.columns else np.nan
                if np.isnan(px):
                    carry.append(o)          # no trade today, try again tomorrow
                    continue
                sell(o.symbol, t, float(px), o.reason)

            buys = [o for o in pending if o.side == "buy"]
            if buys:
                mtm = cash + sum(
                    pos.qty * (opens.at[t, s] if not np.isnan(opens.at[t, s]) else self._last_close(s, t))
                    for s, pos in positions.items())
                target_value = mtm / cfg.top_n
                for o in sorted(buys, key=lambda o: o.rank or 0):
                    if o.symbol in positions or len(positions) >= cfg.top_n:
                        continue
                    px = opens.at[t, o.symbol]
                    if np.isnan(px):
                        continue                 # skip; next rebalance will retry
                    fill = float(px) * (1 + cfg.slippage_pct)
                    budget = min(target_value, cash)
                    qty = math.floor(budget / (fill * (1 + cfg.buy_cost_pct)))
                    if qty <= 0:
                        continue
                    value = qty * fill
                    cost = value * cfg.buy_cost_pct
                    cash -= value + cost
                    total_costs += cost
                    total_slip += qty * float(px) * cfg.slippage_pct
                    positions[o.symbol] = Position(qty, fill, t, value + cost)
                    trades.append(dict(date=t, symbol=o.symbol, side="buy", qty=qty, price=fill,
                                       value=value, cost=cost, reason=o.reason))
            pending = carry

            # 2) hard stops on today's range
            for sym in list(positions):
                pos = positions[sym]
                lo, op = lows.at[t, sym], opens.at[t, sym]
                if np.isnan(lo):
                    continue
                stop = pos.entry_price * (1 - cfg.stop_loss_pct)
                if lo <= stop:
                    ref = min(float(op), stop) if not np.isnan(op) else stop
                    sell(sym, t, ref, "stop")
                    pending = [o for o in pending if o.symbol != sym]

            # 3) mark to market
            equity = cash + sum(pos.qty * self._close_or_last(sym, t) for sym, pos in positions.items())
            eq_hist.append(equity)
            cash_hist.append(cash)
            npos_hist.append(len(positions))

            # 4) weekly signal -> orders for next open
            if t in signal_dates:
                regime_on = bool(self.regime.at[t])
                sel = rules.select(self.scores.loc[t], list(positions), cfg, regime_on)
                # a carried-over sell is cancelled if the stock is back inside the buffer
                pending = [o for o in pending if not (o.side == "sell" and o.symbol in sel.keep)]
                pending_syms = {o.symbol for o in pending}
                for sym in sel.drop:
                    if sym not in pending_syms:
                        pending.append(_Order(sym, "sell", "rebalance" if regime_on else "regime"))
                for sym in sel.add:
                    pending.append(_Order(sym, "buy", "rebalance", sel.ranks.get(sym)))
                signals.append(dict(date=t, regime_on=regime_on, target=sel.target, add=sel.add,
                                    drop=sel.drop, eligible=len(sel.ranks)))

        idx = pd.DatetimeIndex(dates)
        trades_df = pd.DataFrame(trades, columns=["date", "symbol", "side", "qty", "price", "value", "cost", "reason"])
        closed_df = pd.DataFrame(closed, columns=["symbol", "entry_date", "exit_date", "entry_price", "exit_price",
                                                  "qty", "pnl", "ret", "days", "reason"])
        bench = self.benchmark.reindex(idx) if self.benchmark is not None else None
        return BacktestResult(pd.Series(eq_hist, idx, name="equity"), pd.Series(cash_hist, idx, name="cash"),
                              pd.Series(npos_hist, idx, name="positions"), trades_df, closed_df, signals,
                              bench, cfg, total_costs, total_slip)

    def _close_or_last(self, sym: str, t: pd.Timestamp) -> float:
        c = self.p.close.at[t, sym]
        return float(c) if not np.isnan(c) else self._last_close(sym, t)
