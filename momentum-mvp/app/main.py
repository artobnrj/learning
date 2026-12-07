"""FastAPI service for the momentum rotation MVP.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import uuid
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import services
from .backtest.report import render_html, summarize
from .config import DEFAULT_CONFIG, Settings, get_settings
from .data import db
from .data.backfill import BackfillStatus, run_backfill
from .notify import telegram

app = FastAPI(title="Momentum MVP", version="0.1.0")

_backfill_status = BackfillStatus()
_runs: "OrderedDict[str, Any]" = OrderedDict()   # last few backtest runs kept in memory
MAX_RUNS = 10


# ---- models -----------------------------------------------------------------
class BackfillRequest(BaseModel):
    start: date
    end: date
    force: bool = False


class UniverseRequest(BaseModel):
    symbols: list[str]


class Holding(BaseModel):
    symbol: str
    entry_date: date | None = None
    entry_price: float | None = None
    qty: int | None = None


class HoldingsRequest(BaseModel):
    holdings: list[Holding]


class BacktestRequest(BaseModel):
    start: date | None = None
    end: date | None = None
    overrides: dict[str, Any] = Field(default_factory=dict,
                                      description="Any StrategyConfig field, e.g. {\"top_n\": 8}")


def _cfg(overrides: dict[str, Any] | None):
    try:
        return DEFAULT_CONFIG.with_overrides(overrides)
    except (TypeError, ValueError) as e:
        raise HTTPException(422, str(e))


# ---- routes -----------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/config")
def config() -> dict:
    return DEFAULT_CONFIG.to_dict()


@app.post("/data/backfill", status_code=202)
def backfill(req: BackfillRequest, bg: BackgroundTasks, settings: Settings = Depends(get_settings)) -> dict:
    if req.end < req.start:
        raise HTTPException(422, "end must be on or after start")
    if _backfill_status.running:
        raise HTTPException(409, "A backfill is already running")
    _backfill_status.__init__()
    _backfill_status.running = True
    bg.add_task(run_backfill, settings.db_path, req.start, req.end, force=req.force, status=_backfill_status)
    return {"accepted": True, "status_url": "/data/status"}


@app.get("/data/status")
def backfill_status() -> dict:
    return vars(_backfill_status) | {"errors": _backfill_status.errors[-20:],
                                     "holidays": len(_backfill_status.holidays)}


@app.get("/data/summary")
def data_summary(settings: Settings = Depends(get_settings)) -> dict:
    with db.connect(settings.db_path) as conn:
        n, d0, d1, syms = conn.execute(
            "SELECT COUNT(*), MIN(date), MAX(date), COUNT(DISTINCT symbol) FROM prices").fetchone()
        idx = conn.execute("SELECT name, COUNT(*), MIN(date), MAX(date) FROM indices "
                           "WHERE name IN (?, ?) GROUP BY name",
                           (DEFAULT_CONFIG.regime_index, DEFAULT_CONFIG.benchmark_index)).fetchall()
        uni = len(db.get_universe(conn))
    return {"price_rows": n, "first_date": d0, "last_date": d1, "symbols": syms,
            "universe_size": uni,
            "indices": [{"name": r[0], "rows": r[1], "first": r[2], "last": r[3]} for r in idx]}


@app.put("/universe")
def put_universe(req: UniverseRequest, settings: Settings = Depends(get_settings)) -> dict:
    with db.connect(settings.db_path) as conn:
        n = db.set_universe(conn, req.symbols)
    return {"symbols": n}


@app.get("/universe")
def get_universe(settings: Settings = Depends(get_settings)) -> dict:
    with db.connect(settings.db_path) as conn:
        return {"symbols": db.get_universe(conn)}


@app.put("/holdings")
def put_holdings(req: HoldingsRequest, settings: Settings = Depends(get_settings)) -> dict:
    with db.connect(settings.db_path) as conn:
        n = db.set_holdings(conn, [h.model_dump(mode="json") for h in req.holdings])
    return {"holdings": n}


@app.get("/holdings")
def get_holdings(settings: Settings = Depends(get_settings)) -> dict:
    with db.connect(settings.db_path) as conn:
        return {"holdings": db.get_holdings(conn)}


@app.post("/backtest")
def backtest(req: BacktestRequest, settings: Settings = Depends(get_settings)) -> dict:
    cfg = _cfg(req.overrides)
    try:
        res = services.run_backtest(settings.db_path, cfg,
                                    req.start.isoformat() if req.start else None,
                                    req.end.isoformat() if req.end else None)
    except ValueError as e:
        raise HTTPException(400, str(e))
    summary = summarize(res)
    run_id = uuid.uuid4().hex[:8]
    _runs[run_id] = (res, summary)
    while len(_runs) > MAX_RUNS:
        _runs.popitem(last=False)
    Path(settings.reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(settings.reports_dir) / f"backtest_{run_id}.html").write_text(render_html(res, summary), encoding="utf-8")
    return {"run_id": run_id, "report_url": f"/backtest/{run_id}/report", **summary}


def _run(run_id: str):
    if run_id not in _runs:
        raise HTTPException(404, "Unknown run_id (runs are kept in memory; re-run the backtest)")
    return _runs[run_id]


@app.get("/backtest/{run_id}/report", response_class=HTMLResponse)
def backtest_report(run_id: str) -> str:
    res, summary = _run(run_id)
    return render_html(res, summary)


@app.get("/backtest/{run_id}/trades")
def backtest_trades(run_id: str) -> dict:
    res, _ = _run(run_id)
    ct = res.closed_trades.copy()
    for c in ("entry_date", "exit_date"):
        ct[c] = ct[c].astype(str)
    return {"closed_trades": ct.round(4).to_dict(orient="records")}


@app.get("/scan")
def scan(capital: float | None = None, settings: Settings = Depends(get_settings)) -> dict:
    try:
        return services.scan_from_db(settings.db_path, DEFAULT_CONFIG, capital)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/scan/notify")
def scan_notify(capital: float | None = None, settings: Settings = Depends(get_settings)) -> dict:
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        raise HTTPException(400, "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
    result = scan(capital, settings)
    telegram.send(settings.telegram_bot_token, settings.telegram_chat_id, telegram.format_scan(result))
    return {"sent": True, "scan": result}
