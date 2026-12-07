"""SQLite storage for raw EOD prices, index closes, universe list and live holdings."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    series TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    prev_close REAL,
    volume REAL,
    traded_value REAL,
    PRIMARY KEY (symbol, series, date)
);
CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date);

CREATE TABLE IF NOT EXISTS indices (
    name TEXT NOT NULL,
    date TEXT NOT NULL,
    close REAL NOT NULL,
    PRIMARY KEY (name, date)
);

CREATE TABLE IF NOT EXISTS universe (
    symbol TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS holdings (
    symbol TEXT PRIMARY KEY,
    entry_date TEXT,
    entry_price REAL,
    qty INTEGER
);

CREATE TABLE IF NOT EXISTS fetch_log (
    date TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (date, kind)
);
"""

PRICE_COLS = ["symbol", "series", "date", "open", "high", "low", "close",
              "prev_close", "volume", "traded_value"]


@contextmanager
def connect(db_path: str) -> Iterator[sqlite3.Connection]:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_prices(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = df[PRICE_COLS].itertuples(index=False, name=None)
    conn.executemany(
        f"INSERT OR REPLACE INTO prices ({','.join(PRICE_COLS)}) VALUES ({','.join('?' * len(PRICE_COLS))})",
        rows,
    )
    return len(df)


def upsert_index(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    conn.executemany(
        "INSERT OR REPLACE INTO indices (name, date, close) VALUES (?, ?, ?)",
        df[["name", "date", "close"]].itertuples(index=False, name=None),
    )
    return len(df)


def load_prices(conn: sqlite3.Connection, series: Iterable[str] = ("EQ",),
                end: str | None = None) -> pd.DataFrame:
    series = tuple(series)
    q = f"SELECT {','.join(PRICE_COLS)} FROM prices WHERE series IN ({','.join('?' * len(series))})"
    params: list = list(series)
    if end:
        q += " AND date <= ?"
        params.append(end)
    df = pd.read_sql_query(q + " ORDER BY date, symbol", conn, params=params)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_index(conn: sqlite3.Connection, name: str) -> pd.Series:
    df = pd.read_sql_query(
        "SELECT date, close FROM indices WHERE name = ? ORDER BY date", conn, params=[name]
    )
    s = pd.Series(df["close"].values, index=pd.to_datetime(df["date"]), name=name, dtype=float)
    return s


def set_universe(conn: sqlite3.Connection, symbols: Iterable[str]) -> int:
    syms = sorted({s.strip().upper() for s in symbols if s and s.strip()})
    conn.execute("DELETE FROM universe")
    conn.executemany("INSERT INTO universe (symbol) VALUES (?)", [(s,) for s in syms])
    return len(syms)


def get_universe(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT symbol FROM universe ORDER BY symbol")]


def set_holdings(conn: sqlite3.Connection, holdings: list[dict]) -> int:
    conn.execute("DELETE FROM holdings")
    conn.executemany(
        "INSERT INTO holdings (symbol, entry_date, entry_price, qty) VALUES (?, ?, ?, ?)",
        [(h["symbol"].upper(), h.get("entry_date"), h.get("entry_price"), h.get("qty")) for h in holdings],
    )
    return len(holdings)


def get_holdings(conn: sqlite3.Connection) -> list[dict]:
    cur = conn.execute("SELECT symbol, entry_date, entry_price, qty FROM holdings ORDER BY symbol")
    return [dict(zip(["symbol", "entry_date", "entry_price", "qty"], r)) for r in cur]


def mark_fetched(conn: sqlite3.Connection, date: str, kind: str, status: str) -> None:
    conn.execute("INSERT OR REPLACE INTO fetch_log (date, kind, status) VALUES (?, ?, ?)",
                 (date, kind, status))


def fetched_dates(conn: sqlite3.Connection, kind: str) -> set[str]:
    return {r[0] for r in conn.execute(
        "SELECT date FROM fetch_log WHERE kind = ? AND status IN ('ok', 'holiday')", (kind,))}
