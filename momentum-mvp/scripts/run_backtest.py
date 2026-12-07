"""Run a backtest from the CLI and write an HTML report.

Usage: python -m scripts.run_backtest --start 2016-01-01 --set top_n=8 --set buffer_rank=20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import services
from app.backtest.report import render_html, summarize
from app.config import DEFAULT_CONFIG, get_settings


def _parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    overrides = dict(kv.split("=", 1) for kv in args.set)
    cfg = DEFAULT_CONFIG.with_overrides({k: _parse_value(v) for k, v in overrides.items()})
    settings = get_settings()
    res = services.run_backtest(settings.db_path, cfg, args.start, args.end)
    summary = summarize(res)
    out = Path(args.out or Path(settings.reports_dir) / "backtest.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(res, summary), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2, default=str))
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
