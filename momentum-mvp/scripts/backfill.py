"""Pull NSE bhavcopy + index closes into SQLite.

Usage: python -m scripts.backfill 2015-01-01 2026-12-04
Safe to re-run: days already fetched are skipped (use --force to refetch).
"""
from __future__ import annotations

import argparse
import logging
from datetime import date

from app.config import get_settings
from app.data.backfill import run_backfill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=date.fromisoformat)
    ap.add_argument("end", type=date.fromisoformat)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pause", type=float, default=0.3, help="seconds between requests")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def progress(s):
        if s.days_done % 20 == 0 or s.days_done == s.days_total:
            print(f"{s.days_done}/{s.days_total} days, {s.rows_written} rows, "
                  f"{len(s.holidays)} holidays, {len(s.errors)} errors", flush=True)

    s = run_backfill(get_settings().db_path, args.start, args.end, force=args.force,
                     pause=args.pause, on_progress=progress)
    for e in s.errors[-10:]:
        print("ERROR", e)


if __name__ == "__main__":
    main()
