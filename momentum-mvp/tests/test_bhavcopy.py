import io
import zipfile
from datetime import date

import httpx
import pytest

from app.data import bhavcopy, db
from app.data.backfill import run_backfill

LEGACY = (
    "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
    "RELIANCE,EQ,2550.0,2580.5,2540.0,2575.25,2576.0,2549.9,5000000,12876250000.0,02-JAN-2023,150000,INE002A01018,\n"
    "SOMEBOND,N1,1000,1000,1000,1000,1000,1000,10,10000,02-JAN-2023,1,INE000000001,\n"
)

UDIFF = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
    "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
    "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,"
    "Rsvd1,Rsvd2,Rsvd3,Rsvd4\n"
    "2024-07-08,2024-07-08,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,,,,,RELIANCE INDUSTRIES LTD,"
    "3190.0,3200.0,3150.0,3175.5,3176.0,3195.0,,3175.5,,,4000000,12702000000.0,120000,F1,1,,,,,\n"
)

INDEX = (
    '"Index Name","Index Date","Open Index Value","High Index Value","Low Index Value",'
    '"Closing Index Value","Points Change","Change(%)","Volume","Turnover (Rs. Cr.)","P/E","P/B","Div Yield"\n'
    '"Nifty 50","02-01-2023","18131.70","18215.15","18086.50","18197.45","92.15","0.51","2","3","21","4","1.3"\n'
    '"Nifty200 Momentum 30","02-01-2023","20000","20100","19900","20050.5","1","0.1","-","-","-","-","-"\n'
)


def zipped(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def test_parse_legacy_zip():
    df = bhavcopy.parse_bhavcopy(zipped("cm02JAN2023bhav.csv", LEGACY))
    r = df[df.symbol == "RELIANCE"].iloc[0]
    assert (r.series, r.date, r.close, r.prev_close, r.traded_value) == \
           ("EQ", "2023-01-02", 2575.25, 2549.9, 12876250000.0)
    assert set(df.series) == {"EQ", "N1"}          # series filtering happens at load time


def test_parse_udiff():
    df = bhavcopy.parse_bhavcopy(UDIFF.encode())
    r = df.iloc[0]
    assert (r.symbol, r.series, r.date, r.open, r.close, r.prev_close) == \
           ("RELIANCE", "EQ", "2024-07-08", 3190.0, 3175.5, 3195.0)


def test_parse_unknown_format():
    with pytest.raises(ValueError):
        bhavcopy.parse_bhavcopy(b"a,b\n1,2\n")


def test_parse_index():
    df = bhavcopy.parse_index_closes(INDEX.encode())
    assert df.set_index("name").loc["Nifty 50", "close"] == 18197.45
    assert df.date.unique().tolist() == ["2023-01-02"]


def test_url_order_by_date():
    assert "cm02JAN2023bhav" in bhavcopy.bhavcopy_urls(date(2023, 1, 2))[0]
    assert "BhavCopy_NSE_CM_0_0_0_20240708" in bhavcopy.bhavcopy_urls(date(2024, 7, 8))[0]
    assert bhavcopy.index_url(date(2023, 1, 2)).endswith("ind_close_all_02012023.csv")


def test_backfill_with_mock_transport(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "cm02JAN2023bhav" in url:
            return httpx.Response(200, content=zipped("cm02JAN2023bhav.csv", LEGACY))
        if "ind_close_all_02012023" in url:
            return httpx.Response(200, content=INDEX.encode())
        return httpx.Response(404)

    client = bhavcopy.make_client(httpx.MockTransport(handler))
    path = str(tmp_path / "t.db")
    s = run_backfill(path, date(2022, 12, 30), date(2023, 1, 3), client=client, pause=0)
    # 30 Dec (Fri), 2 Jan (Mon), 3 Jan (Tue); weekend skipped
    assert s.days_total == 3 and not s.errors
    assert s.holidays == ["2022-12-30", "2023-01-03"]
    with db.connect(path) as conn:
        prices = db.load_prices(conn)
        assert prices.symbol.tolist() == ["RELIANCE"]
        assert db.load_index(conn, "Nifty 50").iloc[0] == 18197.45

    n_calls = len(calls)
    run_backfill(path, date(2022, 12, 30), date(2023, 1, 3), client=client, pause=0)
    assert len(calls) == n_calls                   # everything already fetched -> no requests
