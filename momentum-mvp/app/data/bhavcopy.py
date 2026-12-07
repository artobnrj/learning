"""Download and parse NSE end-of-day files.

Two equity bhavcopy formats exist:
  * legacy  (until early July 2024):  cmDDMONYYYYbhav.csv.zip
  * UDiFF   (from July 2024):         BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip
Index closes come from ind_close_all_DDMMYYYY.csv.

NSE has changed these URLs before. If downloads start failing, check the URL
templates below first.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date

import httpx
import pandas as pd

LEGACY_URL = ("https://nsearchives.nseindia.com/content/historical/EQUITIES/"
              "{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip")
UDIFF_URL = ("https://nsearchives.nseindia.com/content/cm/"
             "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip")
INDEX_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{ddmmyyyy}.csv"
UDIFF_START = date(2024, 7, 8)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

NORMALIZED_COLS = ["symbol", "series", "date", "open", "high", "low", "close",
                   "prev_close", "volume", "traded_value"]


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            raw = zf.read(name)
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [str(c).strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]


def parse_bhavcopy(raw: bytes) -> pd.DataFrame:
    """Parse either bhavcopy format into the normalized schema (equity rows only)."""
    df = _read_csv_bytes(raw)
    cols = set(df.columns)
    if {"SYMBOL", "SERIES", "CLOSE", "PREVCLOSE"} <= cols:
        out = pd.DataFrame({
            "symbol": df["SYMBOL"].astype(str).str.strip(),
            "series": df["SERIES"].astype(str).str.strip(),
            "date": pd.to_datetime(df["TIMESTAMP"].astype(str).str.strip(), format="%d-%b-%Y"),
            "open": df["OPEN"], "high": df["HIGH"], "low": df["LOW"], "close": df["CLOSE"],
            "prev_close": df["PREVCLOSE"],
            "volume": df["TOTTRDQTY"], "traded_value": df["TOTTRDVAL"],
        })
    elif {"TckrSymb", "SctySrs", "ClsPric", "PrvsClsgPric"} <= cols:
        if "FinInstrmTp" in cols:
            df = df[df["FinInstrmTp"].astype(str).str.strip() == "STK"]
        out = pd.DataFrame({
            "symbol": df["TckrSymb"].astype(str).str.strip(),
            "series": df["SctySrs"].astype(str).str.strip(),
            "date": pd.to_datetime(df["TradDt"].astype(str).str.strip(), format="%Y-%m-%d"),
            "open": df["OpnPric"], "high": df["HghPric"], "low": df["LwPric"], "close": df["ClsPric"],
            "prev_close": df["PrvsClsgPric"],
            "volume": df["TtlTradgVol"], "traded_value": df["TtlTrfVal"],
        })
    else:
        raise ValueError(f"Unrecognised bhavcopy columns: {sorted(cols)[:12]}")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    for c in ["open", "high", "low", "close", "prev_close", "volume", "traded_value"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.dropna(subset=["close"]).reset_index(drop=True)[NORMALIZED_COLS]


def parse_index_closes(raw: bytes) -> pd.DataFrame:
    df = _read_csv_bytes(raw)
    out = pd.DataFrame({
        "name": df["Index Name"].astype(str).str.strip(),
        "date": pd.to_datetime(df["Index Date"].astype(str).str.strip(), format="%d-%m-%Y")
                  .dt.strftime("%Y-%m-%d"),
        "close": pd.to_numeric(df["Closing Index Value"], errors="coerce"),
    })
    return out.dropna(subset=["close"]).reset_index(drop=True)


def bhavcopy_urls(d: date) -> list[str]:
    legacy = LEGACY_URL.format(yyyy=d.strftime("%Y"), mon=d.strftime("%b").upper(), dd=d.strftime("%d"))
    udiff = UDIFF_URL.format(yyyymmdd=d.strftime("%Y%m%d"))
    return [udiff, legacy] if d >= UDIFF_START else [legacy, udiff]


def index_url(d: date) -> str:
    return INDEX_URL.format(ddmmyyyy=d.strftime("%d%m%Y"))


def fetch(client: httpx.Client, urls: list[str]) -> bytes | None:
    """Return the first successful body, or None if every URL 404s (holiday / not published)."""
    for url in urls:
        r = client.get(url)
        if r.status_code == 200 and r.content:
            return r.content
        if r.status_code not in (403, 404):
            r.raise_for_status()
    return None


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(headers=HEADERS, timeout=30.0, follow_redirects=True, transport=transport)
