import numpy as np
import pandas as pd
import pytest

from app.data import yahoo
from app.data.adjust import build_panels


def yf_frame(tickers, n=5, order="ticker_first"):
    idx = pd.date_range("2024-01-01", periods=n, freq="B", tz="Asia/Kolkata")
    cols, data = [], []
    for j, t in enumerate(tickers):
        base = 100.0 * (j + 1)
        vals = {"Open": base + np.arange(n), "High": base + np.arange(n) + 2,
                "Low": base + np.arange(n) - 2, "Close": base + np.arange(n) + 1,
                "Volume": np.full(n, 1000.0)}
        for f, v in vals.items():
            cols.append((t, f) if order == "ticker_first" else (f, t))
            data.append(v)
    return pd.DataFrame(np.array(data).T, index=idx, columns=pd.MultiIndex.from_tuples(cols))


@pytest.mark.parametrize("order", ["ticker_first", "field_first"])
def test_frame_to_long(order):
    df = yahoo.frame_to_long(yf_frame(["RELIANCE.NS", "TCS.NS"], order=order))
    assert sorted(df.symbol.unique()) == ["RELIANCE", "TCS"]
    r = df[df.symbol == "RELIANCE"].reset_index(drop=True)
    assert r.date.tolist()[:2] == ["2024-01-01", "2024-01-02"]
    assert r.close.tolist() == [101, 102, 103, 104, 105]
    assert r.prev_close.tolist() == [101, 101, 102, 103, 104]   # no split events for the detector
    assert r.traded_value.iloc[0] == 101 * 1000


def test_no_adjustment_applied_to_yahoo_prices():
    df = yahoo.frame_to_long(yf_frame(["A.NS"]))
    p = build_panels(df)
    assert p.close["A"].tolist() == p.raw_close["A"].tolist()


def test_missing_ticker_rows_dropped():
    raw = yf_frame(["A.NS", "DEAD.NS"])
    raw.loc[:, ("DEAD.NS", slice(None))] = np.nan
    df = yahoo.frame_to_long(raw)
    assert df.symbol.unique().tolist() == ["A"]


def test_index_to_long():
    out = yahoo.index_to_long(yf_frame(["^NSEI"]), {"Nifty 50": "^NSEI", "Missing": "^XYZ"})
    assert out.name.unique().tolist() == ["Nifty 50"] and len(out) == 5


def test_read_symbols_nse_csv(tmp_path):
    f = tmp_path / "ind_nifty500list.csv"
    f.write_text("Company Name,Industry,Symbol,Series,ISIN Code\n"
                 "Reliance Industries Ltd.,Oil,RELIANCE,EQ,INE002A01018\n"
                 "Tata Consultancy Services Ltd.,IT,TCS,EQ,INE467B01029\n", encoding="utf-8")
    assert yahoo.read_symbols(str(f)) == ["RELIANCE", "TCS"]


def test_read_symbols_plain(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("infy\nTCS\n\n", encoding="utf-8")
    assert yahoo.read_symbols(str(f)) == ["INFY", "TCS"]


def test_ticker_mapping():
    assert yahoo.to_yahoo("M&M") == "M&M.NS"
    assert yahoo.to_yahoo("^NSEI") == "^NSEI"
    assert yahoo.from_yahoo("M&M.NS") == "M&M"
