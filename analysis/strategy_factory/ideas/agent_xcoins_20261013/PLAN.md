# Crowd-contrarian edge on more coins — pre-registered plan (2026-10-13)

Written before any outcome on the new coins was computed (the downloader was running; no backtest on XRP/BNB/DOGE/ADA/LINK
had been run). Exploration only, not evidence.

## Question
Does CROWD_MA200 (fixed on BTC/ETH/SOL) generalise, unchanged, to five other liquid Binance USD-M perpetuals:
XRPUSDT, BNBUSDT, DOGEUSDT, ADAUSDT, LINKUSDT?

## Data
- New immutable snapshot `data/snapshots/xcoins_20261013/` (tool `tools/agent_xcoins_download.py`, manifest.json with
  sources, rows, first/last, sha256, gaps): 1h perp klines (data.binance.vision monthly + daily), daily metrics
  (data.binance.vision futures/um/daily/metrics), funding (fapi /fapi/v1/fundingRate). 2022-01-01 → 2026-10-10 23:59 UTC.
- BTC/ETH/SOL from the existing pipeline (`tools/combo_context_study.build()`, snapshot refresh_20261011), unchanged.
- Never data before 2022-01-01.

## Causality (same as combo_context_study)
Hourly known-time grid 2022-01-01 01:00 → 2026-10-11 00:00. Kline opened at T is known at T+1h. Metrics row known at
create_time + 5 min; as-of with a 2h staleness limit (`known()`), older → missing. Funding settled at f is charged at ceil(f, 1h).
z = 90-day rolling z-score (min 30 days) on the hourly grid; z24 = 24h mean (min 12 h). Decision only at 00:00 UTC known time.

## Rules (unchanged, no re-tuning)
- **CROWD_MA200 (primary)**: z24 of `count_long_short_ratio`; z24 > 0.5 short, < −0.5 long, else flat; full size when the side
  agrees with sign(daily close − 200-day SMA of daily closes, ≥ 60 days), half size otherwise (and half when the SMA is not yet defined,
  exactly as in `tools/crowd_forward.decisions`). Held 24h, re-decided daily.
- **TOP_FOLLOW (secondary)**: z24 of `sum_toptrader_long_short_ratio`; > 1.5 long, < −1.5 short, else flat.
- Execution identical to `tools/crowd_basket.daily_book`: hourly mark-to-close, 10 bps per side on weight changes, minus held × actual funding.

## Books
- Per coin: the coin alone at ±1 of equity (full size) — reported for per-coin sign/Sharpe.
- 5-coin book: each new coin ±1/5 of equity. 8-coin book: each of the 8 coins ±1/8. 3-coin reference: BTC/ETH/SOL ±1/3.
- Sharpe = mean/std of daily returns × √365. Trades = runs of the same nonzero side per coin.

## Windows
Selection 2022-03-01 → 2025-11-01; untouched test 2025-11-01 → 2026-10-11; last 3 months 2026-07-11 → 2026-10-11.

## Sanity check first
My implementation must reproduce BTC/ETH/SOL CROWD_MA200 (selection ≈ +364%, test ≈ +51.4%) before any new-coin result is read.

## Pre-registered verdict (fixed now)
The mechanism **GENERALISES** iff all three hold:
1. at least 4 of the 5 new coins have positive CROWD_MA200 total return in SELECTION;
2. the 5-coin book has SELECTION Sharpe ≥ 0.7;
3. the 5-coin book has positive TEST total return.
Otherwise: "does not generalise" (if 1 or 2 fails) or "generalises in selection only" (if only 3 fails).
Also reported (descriptive, not part of the verdict): daily-return correlation of the 5-coin book with the 3-coin book
(selection / test), and whether the 8-coin book improves Sharpe and max DD vs the 3-coin book in each window.
TOP_FOLLOW results are reported alongside, with no verdict attached.
