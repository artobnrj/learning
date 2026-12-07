"""Fetch NSE bhavcopy + index closes for a date range into SQLite."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

import httpx

from . import bhavcopy, db

log = logging.getLogger(__name__)


@dataclass
class BackfillStatus:
    running: bool = False
    start: str | None = None
    end: str | None = None
    days_done: int = 0
    days_total: int = 0
    rows_written: int = 0
    holidays: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    finished_at: float | None = None


def weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def run_backfill(db_path: str, start: date, end: date, *, force: bool = False,
                 client: httpx.Client | None = None, pause: float = 0.3,
                 status: BackfillStatus | None = None,
                 on_progress: Callable[[BackfillStatus], None] | None = None) -> BackfillStatus:
    status = status or BackfillStatus()
    days = weekdays(start, end)
    status.running, status.start, status.end = True, start.isoformat(), end.isoformat()
    status.days_total, status.days_done = len(days), 0
    own_client = client is None
    client = client or bhavcopy.make_client()
    try:
        with db.connect(db_path) as conn:
            done_eq = set() if force else db.fetched_dates(conn, "equity")
            done_ix = set() if force else db.fetched_dates(conn, "index")
            for d in days:
                key = d.isoformat()
                try:
                    if key not in done_eq:
                        raw = bhavcopy.fetch(client, bhavcopy.bhavcopy_urls(d))
                        if raw is None:
                            db.mark_fetched(conn, key, "equity", "holiday")
                            status.holidays.append(key)
                        else:
                            status.rows_written += db.upsert_prices(conn, bhavcopy.parse_bhavcopy(raw))
                            db.mark_fetched(conn, key, "equity", "ok")
                        time.sleep(pause)
                    if key not in done_ix:
                        raw = bhavcopy.fetch(client, [bhavcopy.index_url(d)])
                        if raw is None:
                            db.mark_fetched(conn, key, "index", "holiday")
                        else:
                            db.upsert_index(conn, bhavcopy.parse_index_closes(raw))
                            db.mark_fetched(conn, key, "index", "ok")
                        time.sleep(pause)
                    conn.commit()
                except Exception as e:  # keep going; failed days are retried next run
                    msg = f"{key}: {type(e).__name__}: {e}"
                    log.warning(msg)
                    status.errors.append(msg)
                status.days_done += 1
                if on_progress:
                    on_progress(status)
    finally:
        if own_client:
            client.close()
        status.running = False
        status.finished_at = time.time()
    return status
