import pandas as pd
import pytest

from app.data.adjust import build_panels, align_index


def long(rows):
    return pd.DataFrame(rows, columns=["symbol", "series", "date", "open", "high", "low", "close",
                                       "prev_close", "volume", "traded_value"])


def test_split_makes_series_continuous():
    # 1:2 split on day 4: raw close drops to 53, NSE reports prev close 104/2 = 52
    df = long([
        ("A", "EQ", "2024-01-01", 100, 100, 100, 100, 100, 10, 1000),
        ("A", "EQ", "2024-01-02", 102, 102, 102, 102, 100, 10, 1000),
        ("A", "EQ", "2024-01-03", 104, 104, 104, 104, 102, 10, 1000),
        ("A", "EQ", "2024-01-04", 53, 53, 53, 53, 52, 20, 1000),
    ])
    p = build_panels(df)
    assert p.close["A"].tolist() == pytest.approx([50, 51, 52, 53])
    assert p.raw_close["A"].tolist() == [100, 102, 104, 53]
    # return across the split equals the true economic return
    assert p.close["A"].iloc[3] / p.close["A"].iloc[2] - 1 == pytest.approx(53 / 52 - 1)


def test_two_events_compound():
    # 1:1 bonus on day 2 (factor 0.5) then 1:5 split on day 4 (factor 0.2)
    df = long([
        ("A", "EQ", "2024-01-01", 0, 0, 0, 1000, 1000, 1, 1),
        ("A", "EQ", "2024-01-02", 0, 0, 0, 500, 500, 1, 1),
        ("A", "EQ", "2024-01-03", 0, 0, 0, 510, 500, 1, 1),
        ("A", "EQ", "2024-01-04", 0, 0, 0, 102, 102, 1, 1),
    ])
    p = build_panels(df)
    assert p.close["A"].tolist() == pytest.approx([100, 100, 102, 102])


def test_no_adjustment_without_event():
    df = long([
        ("A", "EQ", "2024-01-01", 100, 101, 99, 100, 99, 10, 1000),
        ("A", "EQ", "2024-01-02", 100, 103, 99, 102, 100, 10, 1000),
        ("A", "EQ", "2024-01-03", 102, 106, 101, 105, 102, 10, 1000),
    ])
    p = build_panels(df)
    assert p.close["A"].tolist() == [100, 102, 105]


def test_align_index_forward_fills_only():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-02", "2024-01-04"]))
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    out = align_index(s, pd.DatetimeIndex(dates))
    assert pd.isna(out.iloc[0])                     # never back-filled
    assert out.tolist()[1:] == [1.0, 1.0, 2.0]
