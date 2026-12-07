"""Known-answer scenarios, invariants and look-ahead checks for the engine."""
import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import Backtester
from app.backtest.report import summarize, render_html
from app.data.adjust import build_panels
from app.strategy import rules
from tests.conftest import bdays, make_series, to_long

N = 400


def market(n=N, n_random=30, seed=0, winner=True):
    dates = bdays(n)
    closes = {f"R{i:02d}": make_series(n, drift=0.0, vol=0.02, seed=seed + i) for i in range(n_random)}
    if winner:
        closes["WIN"] = 100 * 1.004 ** np.arange(1, n + 1)       # steady ~2% a week
    return dates, closes


# ---------------------------------------------------------------- known answers
def test_buy_and_hold_matches_stock(small_cfg):
    dates = bdays(N)
    c = make_series(N, drift=0.002, vol=0.01, seed=7)
    p = build_panels(to_long({"ONE": c}, dates))
    cfg = small_cfg.with_overrides(dict(top_n=1, stock_dma=0, min_price=0.0))
    res = Backtester(p, cfg).run()
    buys = res.trades[res.trades.side == "buy"]
    assert len(buys) == 1 and (res.trades.side == "sell").sum() == 0
    t0 = buys.date.iloc[0]
    qty = buys.qty.iloc[0]
    held = res.equity.loc[t0:]
    leftover = res.cash.loc[t0]
    np.testing.assert_allclose(held.values, leftover + qty * p.close["ONE"].loc[t0:].values)
    # equity return tracks the stock to within the uninvested cash fraction
    eq_ret = held.iloc[-1] / held.iloc[0]
    st_ret = p.close["ONE"].iloc[-1] / p.close["ONE"].loc[t0]
    assert eq_ret == pytest.approx(st_ret, rel=1e-3)


def test_planted_winner_is_owned(small_cfg):
    dates, closes = market()
    p = build_panels(to_long(closes, dates))
    res = Backtester(p, small_cfg).run()
    first_buy = res.trades[(res.trades.symbol == "WIN") & (res.trades.side == "buy")].date.min()
    assert pd.notna(first_buy)
    owned_days = 0
    held = set()
    by_date = res.trades.groupby("date")
    for t in res.equity.loc[first_buy:].index:
        if t in by_date.groups:
            for _, tr in by_date.get_group(t).iterrows():
                (held.add if tr.side == "buy" else held.discard)(tr.symbol)
        owned_days += "WIN" in held
    assert owned_days / len(res.equity.loc[first_buy:]) > 0.95


def test_regime_crash_moves_to_cash_next_open(small_cfg):
    dates, closes = market()
    p = build_panels(to_long(closes, dates))
    idx_vals = np.concatenate([np.linspace(100, 200, 300), np.linspace(200, 120, N - 300)])
    index = pd.Series(idx_vals, index=dates)
    cfg = small_cfg.with_overrides(dict(use_regime_filter=True))
    res = Backtester(p, cfg, regime_index=index).run()
    regime = rules.regime_series(index, cfg.regime_dma)
    first_on = next(s["date"] for s in res.signals if s["regime_on"])
    off_signal = next(s["date"] for s in res.signals if s["date"] > first_on and not s["regime_on"])
    next_day = dates[dates.get_loc(off_signal) + 1]
    assert res.n_positions.loc[off_signal] > 0
    assert res.n_positions.loc[next_day] == 0
    exits = res.trades[(res.trades.date == next_day) & (res.trades.side == "sell")]
    assert set(exits.reason) == {"regime"}
    # every buy comes from a signal day with the regime on
    for d in res.trades[res.trades.side == "buy"].date:
        assert bool(regime.loc[dates[dates.get_loc(d) - 1]])
    # and while it stays off, the book stays empty
    after = res.n_positions.loc[next_day:]
    still_off = regime.loc[next_day:]
    assert (after[still_off.cumprod().astype(bool)] == 0).all()


def test_regime_required_when_enabled(small_cfg):
    dates, closes = market(n=100)
    with pytest.raises(ValueError):
        Backtester(build_panels(to_long(closes, dates)), small_cfg.with_overrides(dict(use_regime_filter=True)))


def test_stop_gap_fills_at_open(small_cfg):
    dates = bdays(N)
    c = 100 * 1.004 ** np.arange(1, N + 1)
    df = to_long({"ONE": c}, dates)
    cfg = small_cfg.with_overrides(dict(top_n=1, stock_dma=0, min_price=0.0, stop_loss_pct=0.20))
    p0 = build_panels(df)
    first = Backtester(p0, cfg).run().trades
    entry_day = first[first.side == "buy"].date.iloc[0]
    k = dates.get_loc(entry_day) + 10
    # gap down 30% at day k open, without a corporate-action signature (prev_close == last close)
    sel = (df.date >= dates[k].strftime("%Y-%m-%d"))
    for col in ["open", "high", "low", "close"]:
        df.loc[sel, col] *= 0.7
    df.loc[df.date == dates[k].strftime("%Y-%m-%d"), "prev_close"] = c[k - 1]
    df.loc[sel & (df.date > dates[k].strftime("%Y-%m-%d")), "prev_close"] *= 0.7
    p = build_panels(df)
    res = Backtester(p, cfg).run()
    stop = res.trades[(res.trades.side == "sell") & (res.trades.reason == "stop")].iloc[0]
    assert stop.date == dates[k]
    assert stop.price == pytest.approx(p.open["ONE"].iloc[k])   # gap below stop -> filled at open


# ---------------------------------------------------------------- costs & invariants
def test_costs_reconcile(small_cfg):
    dates, closes = market(seed=3)
    p = build_panels(to_long(closes, dates))
    cfg = small_cfg.with_overrides(dict(buy_cost_pct=0.00125, sell_cost_pct=0.0011,
                                        slippage_pct=0.0015, dp_charge_per_sell=16.0))
    res = Backtester(p, cfg).run()
    t = res.trades
    assert res.total_costs == pytest.approx(t.cost.sum())
    b, s = t[t.side == "buy"], t[t.side == "sell"]
    np.testing.assert_allclose(b.cost, b.value * 0.00125)
    np.testing.assert_allclose(s.cost, s.value * 0.0011 + 16.0)
    # buy fills 0.15% above open, sell fills 0.15% below open (rebalance trades)
    for _, tr in t[t.reason == "rebalance"].iterrows():
        op = p.open.at[tr.date, tr.symbol]
        assert tr.price == pytest.approx(op * (1.0015 if tr.side == "buy" else 0.9985))
    # cash accounting: final cash = initial - buys - buy costs + sells - sell costs
    expected_cash = cfg.initial_capital - (b.value + b.cost).sum() + (s.value - s.cost).sum()
    assert res.cash.iloc[-1] == pytest.approx(expected_cash)


def test_invariants_with_missing_data(small_cfg):
    dates, closes = market(seed=5)
    df = to_long(closes, dates)
    rng = np.random.default_rng(0)
    drop = rng.random(len(df)) < 0.03                      # 3% of bars missing
    df = df[~drop]
    p = build_panels(df)
    cfg = small_cfg.with_overrides(dict(buy_cost_pct=0.001, sell_cost_pct=0.001, slippage_pct=0.001))
    res = Backtester(p, cfg).run()
    assert (res.cash >= -1e-6).all()
    assert (res.n_positions <= cfg.top_n).all()
    for _, tr in res.trades.iterrows():
        assert not np.isnan(p.open.at[tr.date, tr.symbol]) or tr.reason == "stop"
    assert np.isfinite(res.equity).all()


def test_rebalance_fills_are_next_day(small_cfg):
    dates, closes = market(seed=9)
    p = build_panels(to_long(closes, dates))
    res = Backtester(p, small_cfg).run()
    sig = {s["date"] for s in res.signals}
    rebal = res.trades[res.trades.reason == "rebalance"]
    assert len(rebal) > 0
    for d in rebal.date.unique():
        assert dates[dates.get_loc(d) - 1] in sig     # filled the trading day after a signal


# ---------------------------------------------------------------- look-ahead
def _scramble_after(df, closes, cut, seed):
    """Randomise every bar after `cut`, keeping prev_close consistent so no fake splits appear."""
    rng = np.random.default_rng(seed)
    df2 = df.copy()
    future = pd.to_datetime(df2.date) > cut
    for sym in closes:
        m = future & (df2.symbol == sym)
        f = np.cumprod(1 + 0.05 * rng.standard_normal(m.sum()))
        for col in ["open", "high", "low", "close"]:
            df2.loc[m, col] = df2.loc[m, col].values * f
        g = df2[df2.symbol == sym].sort_values("date")
        df2.loc[g.index, "prev_close"] = np.concatenate([[g.close.iloc[0]], g.close.values[:-1]])
    return df2


@pytest.mark.parametrize("k", [150, 233, 300, 371])
def test_no_lookahead(small_cfg, k):
    dates, closes = market(seed=11)
    df = to_long(closes, dates)
    sig_dates = rules.weekly_signal_dates(dates)
    cut = sig_dates[sig_dates <= dates[k]][-1]          # cut exactly on a signal day: the hardest case
    p1 = build_panels(df)
    p2 = build_panels(_scramble_after(df, closes, cut, seed=k))

    # scores on and before the cut must not change when only the future changes
    s1, s2 = rules.compute_scores(p1, small_cfg), rules.compute_scores(p2, small_cfg)
    pd.testing.assert_frame_equal(s1.loc[:cut], s2.loc[:cut])

    base, pert = Backtester(p1, small_cfg).run(), Backtester(p2, small_cfg).run()
    pd.testing.assert_series_equal(base.equity.loc[:cut], pert.equity.loc[:cut])
    assert [s for s in base.signals if s["date"] <= cut] == [s for s in pert.signals if s["date"] <= cut]
    assert not base.equity.loc[cut:].equals(pert.equity.loc[cut:])   # the scramble did change the future


# ---------------------------------------------------------------- report
def test_summary_and_html(small_cfg):
    dates, closes = market(seed=13)
    p = build_panels(to_long(closes, dates))
    bench = pd.Series(100 * 1.001 ** np.arange(N), index=dates)
    res = Backtester(p, small_cfg, benchmark=bench).run()
    s = summarize(res)
    assert s["final_equity"] == pytest.approx(res.equity.iloc[-1], abs=0.01)
    assert s["benchmark"]["cagr"] > 0
    assert s["round_trips"] == (res.trades.side == "sell").sum()
    html = render_html(res, s)
    assert "<svg" in html and "Yearly returns" in html
