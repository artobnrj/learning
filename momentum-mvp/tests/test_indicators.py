import numpy as np
import pandas as pd
import pytest

from app.strategy import indicators as ind


def frame(values, col="A"):
    return pd.DataFrame({col: values}, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_momentum_hand_calculated():
    c = frame(np.arange(1, 21))                    # 1..20
    m = ind.momentum(c, lookback=5, skip=2)
    # at row 10 (value 11): close[8]=9 / close[3]=4 - 1
    assert m["A"].iloc[10] == pytest.approx(9 / 4 - 1)
    assert m["A"].iloc[:7].isna().all()           # needs skip+lookback rows of history


def test_sma_hand_calculated():
    c = frame([1, 2, 3, 4, 5])
    s = ind.sma(c, 3)
    assert s["A"].tolist()[2:] == [2.0, 3.0, 4.0]
    assert s["A"].iloc[:2].isna().all()


def test_volatility_constant_growth_is_zero():
    c = frame(100 * 1.01 ** np.arange(100))
    v = ind.volatility(c, 20)
    assert v["A"].iloc[-1] == pytest.approx(0.0, abs=1e-12)


def test_volatility_alternating_returns():
    # returns +1%, -1% alternating -> sample std known exactly
    rets = np.array([0.01, -0.01] * 30)
    c = frame(100 * np.cumprod(np.concatenate([[1.0], 1 + rets])))
    v = ind.volatility(c, 20)
    expected = pd.Series(rets[-20:]).std() * np.sqrt(252)
    assert v["A"].iloc[-1] == pytest.approx(expected)


def test_avg_traded_value_treats_missing_as_zero():
    tv = frame([10.0, np.nan, 20.0, 30.0])
    a = ind.avg_traded_value(tv, 2)
    assert a["A"].tolist()[1:] == [5.0, 10.0, 25.0]


def test_smoothness_share_of_up_days():
    c = frame([100, 101, 100, 101, 102, 103])     # returns: +,-,+,+,+
    s = ind.smoothness(c, 5)
    assert s["A"].iloc[-1] == pytest.approx(4 / 5)


def test_indicators_are_causal():
    rng = np.random.default_rng(1)
    c = frame(100 * np.cumprod(1 + 0.01 * rng.standard_normal(300)))
    base = ind.momentum(c, 60, 5), ind.volatility(c, 60), ind.sma(c, 50)
    c2 = c.copy()
    c2.iloc[200:] *= 1.5                            # change the future only
    new = ind.momentum(c2, 60, 5), ind.volatility(c2, 60), ind.sma(c2, 50)
    for a, b in zip(base, new):
        pd.testing.assert_frame_equal(a.iloc[:200], b.iloc[:200])
