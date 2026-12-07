"""Weekly job: fetch the latest days, run the scan, send it to Telegram.

Cron (Friday 19:30 IST, server in UTC => 14:00 UTC):
  0 14 * * 5  cd /path/momentum-mvp && /usr/bin/python3 -m scripts.weekly_scan --capital 200000
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

from app import services
from app.config import DEFAULT_CONFIG, get_settings
from app.data.backfill import run_backfill
from app.notify import telegram


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print instead of sending to Telegram")
    args = ap.parse_args()
    s = get_settings()

    if not args.no_fetch:
        today = date.today()
        run_backfill(s.db_path, today - timedelta(days=10), today)

    result = services.scan_from_db(s.db_path, DEFAULT_CONFIG, args.capital)
    text = telegram.format_scan(result)
    if args.dry_run or not (s.telegram_bot_token and s.telegram_chat_id):
        print(text)
        print(json.dumps(result, indent=2, default=str))
    else:
        telegram.send(s.telegram_bot_token, s.telegram_chat_id, text)
        print("Sent to Telegram")


if __name__ == "__main__":
    main()
