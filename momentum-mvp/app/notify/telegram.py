"""Send the weekly scan to Telegram."""
from __future__ import annotations

import httpx

API = "https://api.telegram.org/bot{token}/sendMessage"


def format_scan(scan: dict) -> str:
    lines = [f"Momentum scan, close of {scan['as_of']}"]
    if scan.get("regime_close") is not None:
        state = "ON" if scan["regime_on"] else "OFF (move to cash)"
        lines.append(f"Regime: {state}  {scan['regime_index']} {scan['regime_close']:.0f} "
                     f"vs 200 DMA {scan['regime_dma']:.0f}")

    def fmt(items: list[dict], with_qty: bool = False, with_stop: bool = False) -> list[str]:
        out = []
        for it in items:
            s = f"  {it['symbol']}"
            if it.get("rank"):
                s += f"  #{it['rank']}"
            if it.get("last_close"):
                s += f"  ₹{it['last_close']:,.2f}"
            if with_qty and it.get("suggested_qty"):
                s += f"  qty {it['suggested_qty']}"
            if with_stop and it.get("stop"):
                s += f"  stop ₹{it['stop']:,.2f}"
            out.append(s)
        return out or ["  none"]

    lines += ["", "BUY (Monday open):"] + fmt(scan["buy"], with_qty=True)
    lines += ["", "SELL (Monday open):"] + fmt(scan["sell"])
    lines += ["", "HOLD:"] + fmt(scan["hold"], with_stop=True)
    lines += ["", f"Eligible stocks: {scan['eligible']}"]
    return "\n".join(lines)


def send(token: str, chat_id: str, text: str, client: httpx.Client | None = None) -> dict:
    own = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        r = client.post(API.format(token=token), json={"chat_id": chat_id, "text": text})
        r.raise_for_status()
        return r.json()
    finally:
        if own:
            client.close()
