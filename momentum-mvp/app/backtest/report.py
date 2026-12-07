"""Performance metrics and a self-contained HTML report."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .engine import BacktestResult


def series_metrics(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < 2 or s.iloc[0] <= 0:
        return {}
    days = (s.index[-1] - s.index[0]).days or 1
    total = s.iloc[-1] / s.iloc[0] - 1
    cagr = (s.iloc[-1] / s.iloc[0]) ** (365.25 / days) - 1
    r = s.pct_change().dropna()
    vol = r.std() * math.sqrt(252) if len(r) > 1 else 0.0
    sharpe = (r.mean() / r.std() * math.sqrt(252)) if len(r) > 1 and r.std() > 0 else 0.0
    dd = s / s.cummax() - 1
    yearly = s.groupby(s.index.year).last()
    first = s.iloc[0]
    yr = (yearly / yearly.shift(1).fillna(first) - 1).round(4)
    return dict(start=str(s.index[0].date()), end=str(s.index[-1].date()),
                total_return=round(float(total), 4), cagr=round(float(cagr), 4),
                volatility=round(float(vol), 4), sharpe=round(float(sharpe), 2),
                max_drawdown=round(float(dd.min()), 4),
                max_drawdown_date=str(dd.idxmin().date()),
                yearly_returns={int(k): float(v) for k, v in yr.items()})


def summarize(res: BacktestResult) -> dict:
    eq = res.equity
    m = series_metrics(eq)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1 / 365.25)
    traded = float(res.trades["value"].sum()) if len(res.trades) else 0.0
    ct = res.closed_trades
    out = dict(
        strategy=m,
        benchmark=series_metrics(res.benchmark) if res.benchmark is not None else {},
        trades=int(len(res.trades)),
        round_trips=int(len(ct)),
        win_rate=round(float((ct["pnl"] > 0).mean()), 4) if len(ct) else None,
        avg_win_pct=round(float(ct.loc[ct["pnl"] > 0, "ret"].mean()), 4) if (ct["pnl"] > 0).any() else None,
        avg_loss_pct=round(float(ct.loc[ct["pnl"] <= 0, "ret"].mean()), 4) if (ct["pnl"] <= 0).any() else None,
        avg_holding_days=round(float(ct["days"].mean()), 1) if len(ct) else None,
        stops_hit=int((ct["reason"] == "stop").sum()) if len(ct) else 0,
        annual_turnover=round(traded / 2 / float(eq.mean()) / years, 2),
        total_costs=round(res.total_costs, 2),
        total_slippage=round(res.total_slippage, 2),
        exposure=round(float((res.n_positions > 0).mean()), 4),
        final_equity=round(float(eq.iloc[-1]), 2),
        config=res.config.to_dict(),
    )
    return out


def _svg_chart(series: dict[str, pd.Series], width=900, height=320) -> str:
    colors = ["#2563eb", "#9ca3af"]
    norm = {k: (v.dropna() / v.dropna().iloc[0]) for k, v in series.items() if v is not None and v.dropna().size > 1}
    if not norm:
        return ""
    allv = pd.concat(norm.values())
    lo, hi = float(np.log(allv.min())), float(np.log(allv.max()))
    hi = hi if hi > lo else lo + 1e-9
    x0, x1 = norm[next(iter(norm))].index[0], norm[next(iter(norm))].index[-1]
    span = (x1 - x0).days or 1
    pad = 40

    def pt(d, v):
        x = pad + (d - x0).days / span * (width - 2 * pad)
        y = height - pad - (math.log(v) - lo) / (hi - lo) * (height - 2 * pad)
        return f"{x:.1f},{y:.1f}"

    lines, legend = [], []
    for i, (name, s) in enumerate(norm.items()):
        pts = " ".join(pt(d, v) for d, v in s.items())
        c = colors[i % len(colors)]
        lines.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.6" points="{pts}"/>')
        legend.append(f'<text x="{pad + i * 260}" y="20" fill="{c}" font-size="13">'
                      f'{html.escape(name)} ({s.iloc[-1]:.2f}x)</text>')
    axis = (f'<text x="{pad}" y="{height - 10}" font-size="11" fill="#6b7280">{x0.date()}</text>'
            f'<text x="{width - pad - 70}" y="{height - 10}" font-size="11" fill="#6b7280">{x1.date()}</text>')
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Equity curve, log scale">'
            + "".join(lines) + "".join(legend) + axis + "</svg>")


def _table(rows: list[tuple[str, str, str]]) -> str:
    body = "".join(f"<tr><td>{html.escape(a)}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return f"<table><tr><th></th><th>Strategy</th><th>Benchmark</th></tr>{body}</table>"


def _pct(v) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def render_html(res: BacktestResult, summary: dict | None = None) -> str:
    s = summary or summarize(res)
    st, bm = s["strategy"], s["benchmark"] or {}
    rows = [
        ("CAGR", _pct(st.get("cagr")), _pct(bm.get("cagr"))),
        ("Max drawdown", _pct(st.get("max_drawdown")), _pct(bm.get("max_drawdown"))),
        ("Volatility", _pct(st.get("volatility")), _pct(bm.get("volatility"))),
        ("Sharpe (rf=0)", str(st.get("sharpe")), str(bm.get("sharpe", "–"))),
        ("Total return", _pct(st.get("total_return")), _pct(bm.get("total_return"))),
    ]
    years = sorted(set(st.get("yearly_returns", {})) | set(bm.get("yearly_returns", {})))
    yr_rows = [(str(y), _pct(st.get("yearly_returns", {}).get(y)), _pct(bm.get("yearly_returns", {}).get(y)))
               for y in years]
    stats = [("Trades", s["trades"]), ("Round trips", s["round_trips"]), ("Win rate", _pct(s["win_rate"])),
             ("Avg win", _pct(s["avg_win_pct"])), ("Avg loss", _pct(s["avg_loss_pct"])),
             ("Avg holding (days)", s["avg_holding_days"]), ("Stops hit", s["stops_hit"]),
             ("Annual turnover", f'{s["annual_turnover"]}x'), ("Costs paid", f'₹{s["total_costs"]:,.0f}'),
             ("Slippage", f'₹{s["total_slippage"]:,.0f}'), ("Time invested", _pct(s["exposure"])),
             ("Final equity", f'₹{s["final_equity"]:,.0f}')]
    stats_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in stats)
    chart = _svg_chart({"Strategy": res.equity, res.config.benchmark_index: res.benchmark})
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Momentum backtest</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;margin:12px 0}}td,th{{padding:4px 12px;border-bottom:1px solid #e5e7eb;text-align:right}}
td:first-child,th:first-child{{text-align:left}}h2{{margin-top:28px}}</style></head><body>
<h1>Momentum rotation backtest</h1><p>{st.get('start')} to {st.get('end')}. Log-scale equity, both series start at 1.0.</p>
{chart}<h2>Summary</h2>{_table(rows)}<h2>Yearly returns</h2>{_table(yr_rows)}
<h2>Trading stats</h2><table>{stats_html}</table>
<p style="color:#6b7280;font-size:13px">Fills at next open with slippage; costs per config. Survivorship bias applies if a
fixed index list was used as the universe.</p></body></html>"""
