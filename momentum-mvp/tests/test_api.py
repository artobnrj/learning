import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings, get_settings
from app.data import db
from app.notify import telegram
from tests.conftest import bdays, make_series, to_long

N = 520  # enough history for the default 252-day / 200-DMA windows


@pytest.fixture
def client(tmp_path):
    path = str(tmp_path / "api.db")
    dates = bdays(N)
    closes = {f"R{i:02d}": make_series(N, drift=0.0005, vol=0.015, seed=i) for i in range(20)}
    closes["WIN"] = 100 * 1.003 ** np.arange(1, N + 1)
    with db.connect(path) as conn:
        db.upsert_prices(conn, to_long(closes, dates))
        ds = dates.strftime("%Y-%m-%d")
        db.upsert_index(conn, pd.DataFrame({"name": "Nifty 50", "date": ds,
                                            "close": 10000 * 1.0005 ** np.arange(N)}))
        db.upsert_index(conn, pd.DataFrame({"name": "Nifty200 Momentum 30", "date": ds,
                                            "close": 20000 * 1.0006 ** np.arange(N)}))
    settings = Settings(db_path=path, reports_dir=str(tmp_path / "reports"),
                        telegram_bot_token="t", telegram_chat_id="c")
    main.app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_health_and_summary(client):
    assert client.get("/health").json() == {"status": "ok"}
    s = client.get("/data/summary").json()
    assert s["symbols"] == 21 and s["price_rows"] == 21 * N
    assert {i["name"] for i in s["indices"]} == {"Nifty 50", "Nifty200 Momentum 30"}


def test_backtest_flow(client):
    r = client.post("/backtest", json={"overrides": {"top_n": 5}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["config"]["top_n"] == 5
    assert body["benchmark"]["cagr"] > 0 and "cagr" in body["strategy"]
    html = client.get(body["report_url"])
    assert html.status_code == 200 and "<svg" in html.text
    trades = client.get(f"/backtest/{body['run_id']}/trades").json()["closed_trades"]
    assert isinstance(trades, list)


def test_backtest_rejects_bad_override(client):
    assert client.post("/backtest", json={"overrides": {"nope": 1}}).status_code == 422


def test_scan_with_holdings_and_universe(client):
    client.put("/holdings", json={"holdings": [{"symbol": "win", "entry_price": 400.0, "qty": 10}]})
    s = client.get("/scan", params={"capital": 200000}).json()
    assert s["regime_on"] is True
    assert [h["symbol"] for h in s["hold"]] == ["WIN"]
    assert s["hold"][0]["stop"] == 320.0
    assert len(s["buy"]) == 9 and all(b["suggested_qty"] > 0 for b in s["buy"])

    client.put("/universe", json={"symbols": ["WIN", "R01"]})
    s2 = client.get("/scan").json()
    assert s2["eligible"] <= 2


def test_scan_notify_sends_formatted_message(client, monkeypatch):
    sent = {}
    monkeypatch.setattr(telegram, "send", lambda token, chat, text: sent.update(token=token, chat=chat, text=text))
    r = client.post("/scan/notify")
    assert r.status_code == 200
    assert sent["chat"] == "c" and "BUY (Monday open):" in sent["text"] and "Regime: ON" in sent["text"]


def test_scan_empty_db(tmp_path):
    settings = Settings(db_path=str(tmp_path / "empty.db"), reports_dir=str(tmp_path))
    main.app.dependency_overrides[get_settings] = lambda: settings
    try:
        r = TestClient(main.app).get("/scan")
        assert r.status_code == 400
    finally:
        main.app.dependency_overrides.clear()


def test_telegram_send_posts_json():
    import httpx
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"] = str(req.url), req.content
        return httpx.Response(200, json={"ok": True})

    out = telegram.send("TOKEN", "42", "hi", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert out == {"ok": True}
    assert seen["url"] == "https://api.telegram.org/botTOKEN/sendMessage"
    assert b'"chat_id":"42"' in seen["body"].replace(b" ", b"")
