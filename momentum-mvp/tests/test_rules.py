import numpy as np
import pandas as pd

from app.config import StrategyConfig
from app.data.adjust import build_panels
from app.strategy import rules
from tests.conftest import bdays, make_series, to_long

CFG = StrategyConfig(top_n=10, buffer_rank=25)


def scores_with_ranks(n=40):
    syms = [f"S{i:02d}" for i in range(1, n + 1)]
    return pd.Series(np.linspace(100, 1, n), index=syms)   # S01 rank 1 ... S40 rank 40


def test_buffer_keeps_rank_24_and_drops_rank_26():
    s = scores_with_ranks()
    sel = rules.select(s, ["S24", "S26"], CFG)
    assert "S24" in sel.keep and "S26" in sel.drop
    assert sel.target[:1] == ["S24"]
    assert sel.add == [f"S{i:02d}" for i in range(1, 10)]   # 9 free slots filled by best ranks
    assert len(sel.target) == 10


def test_buffer_boundary_is_inclusive():
    sel = rules.select(scores_with_ranks(), ["S25"], CFG)
    assert sel.keep == ["S25"]


def test_holding_not_eligible_is_dropped():
    s = scores_with_ranks()
    s["S05"] = np.nan                               # e.g. fell below its 200 DMA
    sel = rules.select(s, ["S05"], CFG)
    assert sel.drop == ["S05"] and "S05" not in sel.target


def test_regime_off_goes_to_cash():
    sel = rules.select(scores_with_ranks(), ["S01", "S02"], CFG, regime_on=False)
    assert sel.target == [] and sel.add == [] and sel.drop == ["S01", "S02"]


def test_full_portfolio_no_adds():
    held = [f"S{i:02d}" for i in range(11, 21)]     # ranks 11-20, all inside buffer
    sel = rules.select(scores_with_ranks(), held, CFG)
    assert sel.add == [] and sel.drop == [] and sorted(sel.target) == sorted(held)


def test_ties_are_deterministic():
    s = pd.Series([1.0, 1.0, 1.0], index=["C", "A", "B"])
    assert rules.rank_row(s).index.tolist() == ["A", "B", "C"]


def test_eligibility_filters():
    n = 120
    dates = bdays(n)
    closes = {
        "UP": make_series(n, drift=0.004, vol=0.005, seed=1),
        "DOWN": make_series(n, drift=-0.004, vol=0.005, seed=2),     # below its DMA
        "CHEAP": make_series(n, drift=0.004, vol=0.005, start=20, seed=3),
    }
    df = to_long(closes, dates)
    df.loc[df.symbol == "CHEAP", "traded_value"] = 50e7
    illiquid = to_long({"THIN": make_series(n, drift=0.004, vol=0.005, seed=4)}, dates, traded_value=1e6)
    p = build_panels(pd.concat([df, illiquid]))
    cfg = StrategyConfig(momentum_lookback=40, momentum_skip=5, vol_window=40, stock_dma=30, liquidity_window=20)
    sc = rules.compute_scores(p, cfg)
    last = sc.iloc[-1]
    assert last.notna().to_dict() == {"CHEAP": False, "DOWN": False, "THIN": False, "UP": True}


def test_universe_restricts_scores():
    n = 120
    closes = {s: make_series(n, drift=0.004, vol=0.005, seed=i) for i, s in enumerate(["A", "B"])}
    p = build_panels(to_long(closes, bdays(n)))
    cfg = StrategyConfig(momentum_lookback=40, momentum_skip=5, vol_window=40, stock_dma=30, liquidity_window=20)
    sc = rules.compute_scores(p, cfg, universe=["a"])
    assert sc["B"].isna().all() and sc["A"].iloc[-1] > 0


def test_weekly_signal_dates_handle_holiday_friday():
    d = pd.DatetimeIndex(pd.to_datetime(["2024-03-25", "2024-03-26", "2024-03-27", "2024-03-28",  # Fri 29 holiday
                                         "2024-04-01", "2024-04-05"]))
    out = rules.weekly_signal_dates(d)
    assert [x.strftime("%Y-%m-%d") for x in out] == ["2024-03-28", "2024-04-05"]


def test_regime_series():
    s = pd.Series([1, 2, 3, 4, 3, 1], index=bdays(6), dtype=float)
    r = rules.regime_series(s, 3)
    assert r.tolist() == [False, False, True, True, False, False]


def test_price_filter_uses_raw_prices():
    # Stock trades at ~₹300 raw, then a 1:10 split. Adjusted pre-split prices are ~₹30,
    # but at the time it really traded at ₹300, so it must be eligible before the split.
    n = 120
    dates = bdays(n)
    c = 300 * 1.003 ** np.arange(n)
    df = to_long({"SPLIT": c}, dates)
    k = 100
    post = df.date >= dates[k].strftime("%Y-%m-%d")
    for col in ["open", "high", "low", "close", "prev_close"]:
        df.loc[post, col] = df.loc[post, col] / 10
    p = build_panels(df)
    assert p.close["SPLIT"].iloc[k - 1] < 50 <= p.raw_close["SPLIT"].iloc[k - 1]
    cfg = StrategyConfig(momentum_lookback=40, momentum_skip=5, vol_window=40, stock_dma=30, liquidity_window=20)
    sc = rules.compute_scores(p, cfg)
    assert sc["SPLIT"].iloc[k - 1] > 0              # eligible before the split (raw ₹300+)
    assert np.isnan(sc["SPLIT"].iloc[k + 5])        # after the split it really is below ₹50
