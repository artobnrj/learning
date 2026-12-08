# Momentum rotation MVP (NSE, FastAPI)

Weekly momentum rotation for Indian equities. One question to answer first:
**does this beat the Nifty200 Momentum 30 index after costs?**

## Strategy

| Step | Rule (all values in `app/config.py`) |
|---|---|
| Universe | All NSE `EQ` stocks, or a list you upload. Avg daily traded value ≥ ₹10 Cr (63 days), raw price ≥ ₹50 |
| Eligibility | Close above its own 200 DMA |
| Score | 12-month return skipping the last 2 weeks ÷ 1-year annualised volatility |
| Portfolio | Top 10, equal weight at entry |
| Buffer | A holding is sold only when it falls out of the top 25 |
| Regime | Nifty 50 below its 200 DMA on the signal day: sell everything |
| Hard stop | 20% below entry, checked daily on the low; a gap below the stop fills at the open |
| Timing | Signal on the last trading day of the week, fills at the next open |
| Costs | Buy 0.125%, sell 0.11% + ₹16 DP charge, 0.15% slippage each side |

## Setup

```bash
cd momentum-mvp
pip install -r requirements.txt
export MOMENTUM_DB=data/momentum.db          # default
export TELEGRAM_BOT_TOKEN=...  TELEGRAM_CHAT_ID=...   # optional
```

## 1. Load data (run on your machine or VM)

```bash
python -m scripts.backfill 2015-01-01 2026-12-04
```

About 3,000 weekdays with two requests each, so expect 30 to 60 minutes. Safe to re-run;
fetched days are skipped. Holidays show up as 404s and are logged as `holiday`.

Each day pulls the equity bhavcopy (legacy format before July 2024, UDiFF after) and
`ind_close_all`, which holds both the Nifty 50 (regime) and Nifty200 Momentum 30 (benchmark).

## 1b. Or load free Yahoo Finance data (quicker, less accurate)

```bash
# Download ind_nifty500list.csv from niftyindices.com / NSE first
export MOMENTUM_DB=data/yahoo.db
python -m scripts.yahoo_backfill --symbols ind_nifty500list.csv --start 2014-01-01
python -m scripts.run_backtest --start 2015-03-01 --set "benchmark_index=Nifty 50"
```

About 5 to 10 minutes. Prices are adjusted for splits and dividends. Trade-offs vs bhavcopy:
the universe is today's Nifty 500 (survivorship bias, so results will look better than reality),
the benchmark is the Nifty 50 (Nifty200 Momentum 30 has no long Yahoo history; the ETFs start in 2022),
and Yahoo has occasional gaps and bad ticks on smaller stocks. Use it to iterate fast,
then confirm the final numbers on bhavcopy data.

## 2. Backtest

```bash
python -m scripts.run_backtest --start 2016-03-01
python -m scripts.run_backtest --start 2016-03-01 --set top_n=8 --set buffer_rank=20
```

Writes `reports/backtest.html` (equity curve vs benchmark, yearly returns, trade stats).
Start at least 13 months after your first data date so the 252-day indicators have history;
with no `--start` the engine skips the warm-up automatically.

## 3. Run the API

```bash
uvicorn app.main:app --reload       # docs at http://localhost:8000/docs
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/config` | Liveness, default parameters |
| POST | `/data/backfill` | `{"start","end","force"}`, runs in the background |
| GET | `/data/status`, `/data/summary` | Backfill progress, what is in the DB |
| PUT/GET | `/universe` | Optional fixed symbol list (e.g. Nifty 500) |
| PUT/GET | `/holdings` | Your live positions, used for the buffer rule and stop levels |
| POST | `/backtest` | `{"start","end","overrides":{...}}` returns metrics and a `run_id` |
| GET | `/backtest/{run_id}/report` | HTML report |
| GET | `/backtest/{run_id}/trades` | Closed trades |
| GET | `/scan?capital=200000` | This week's buy / sell / hold list with suggested quantities |
| POST | `/scan/notify` | Same, sent to Telegram |

## 4. Weekly job

```cron
# Friday 19:30 IST (server on UTC)
0 14 * * 5  cd /path/momentum-mvp && python3 -m scripts.weekly_scan --capital 200000
```

Fetches the last 10 days, runs the scan with your saved holdings, sends it to Telegram.
You place orders manually on Monday morning and set GTT stops from the `stop` column.
After you trade, update `/holdings`.

## Tests

```bash
python -m pytest -q
```

56 tests on synthetic data, no network needed:

- **Hand-calculated:** momentum, volatility, DMA, liquidity, smoothness, split and bonus adjustment
- **Known answers:** buy-and-hold equals the stock, a planted steady winner is held over 95% of the time,
  regime crash moves to cash at the next open, gap-down stop fills at the open
- **Accounting:** every cost equals value × rate, final cash reconciles to the trade log
- **Invariants:** cash never negative, never more than `top_n` positions, no fills on missing bars
- **Look-ahead:** prices after a signal day are scrambled at four cut points; scores, signals and
  equity up to the cut must be identical
- **Parsers and API:** both bhavcopy formats, index file, backfill against a mock server, all endpoints

The tests were also checked against deliberately injected bugs (look-ahead in momentum, same-day
close fills, off-by-one in the buffer, wrong stop fill, adjusted price in the price filter);
each one makes the suite fail.

## Known limitations (read before trusting a result)

1. **Survivorship bias with a fixed list.** Uploading today's Nifty 500 as the universe means the
   backtest only picks from stocks that survived. Leaving `/universe` empty uses every liquid `EQ`
   stock on each date, which includes later-delisted names and avoids this.
2. **Symbol renames** break a stock's history into two symbols. Rare, but they lose momentum history.
3. **Dividends are not adjusted.** Returns are price-only, a small understatement (~1% a year).
4. **Split detection is a heuristic** (NSE's adjusted previous close vs the last close, 1% threshold).
   Spot-check a few known splits against a charting site after the backfill.
5. **Costs are approximations.** Check them against a real contract note and edit `config.py`.
6. **NSE URLs change.** If backfill returns only 404s, check the templates in `app/data/bhavcopy.py`.

## Before going live

- Spot-check 5 stocks' adjusted prices and 200 DMA against Kite or TradingView
- Compare the scan's top picks with current Nifty200 Momentum 30 constituents: high overlap, not total
- If the backtest shows something like 40%+ CAGR with a small drawdown, assume a bug until proven otherwise
- Go/no-go: beat the benchmark after costs with max drawdown under 25% across most sub-periods,
  not only over the full run
