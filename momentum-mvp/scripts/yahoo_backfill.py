"""Load free Yahoo Finance data into the same SQLite DB the backtester reads.

Usage:
  # 1. Download the Nifty 500 list from NSE (ind_nifty500list.csv), then:
  python -m scripts.yahoo_backfill --symbols ind_nifty500list.csv --start 2014-01-01
  # 2. Backtest against the Nifty 50:
  python -m scripts.run_backtest --start 2015-03-01 --set "benchmark_index=Nifty 50"

Optional extra indices: --index "Momentum ETF=MOMOMENTUM.NS" (ETF history starts 2022).
Use a separate DB from the bhavcopy one: MOMENTUM_DB=data/yahoo.db
"""
from __future__ import annotations

import argparse
import time

from app.config import get_settings
from app.data import db, yahoo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True, help="NSE index CSV or one symbol per line")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--index", action="append", default=[], metavar="NAME=TICKER")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--no-universe", action="store_true",
                    help="don't save the list as the backtest universe")
    args = ap.parse_args()

    symbols = yahoo.read_symbols(args.symbols)
    indices = dict(yahoo.DEFAULT_INDICES)
    indices.update(dict(kv.split("=", 1) for kv in args.index))
    path = get_settings().db_path
    print(f"{len(symbols)} symbols, indices {indices}, DB {path}")

    total, missing = 0, []
    with db.connect(path) as conn:
        for i in range(0, len(symbols), args.batch):
            chunk = symbols[i:i + args.batch]
            raw = yahoo.download([yahoo.to_yahoo(s) for s in chunk], args.start, args.end)
            rows = yahoo.frame_to_long(raw)
            missing += sorted(set(chunk) - set(rows.symbol))
            total += db.upsert_prices(conn, rows)
            conn.commit()
            print(f"  {min(i + args.batch, len(symbols))}/{len(symbols)} symbols, {total} rows", flush=True)
            time.sleep(1)

        raw = yahoo.download(list(indices.values()), args.start, args.end)
        n = db.upsert_index(conn, yahoo.index_to_long(raw, indices))
        print(f"Index rows: {n}")
        if not args.no_universe:
            db.set_universe(conn, symbols)

    if missing:
        print(f"No data for {len(missing)} symbols: {', '.join(missing[:30])}{' ...' if len(missing) > 30 else ''}")


if __name__ == "__main__":
    main()
