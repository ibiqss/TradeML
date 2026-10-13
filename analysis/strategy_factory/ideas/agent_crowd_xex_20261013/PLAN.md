# Cross-exchange crowd signal — pre-registered plan (2026-10-13)

Written before any cross-exchange test outcome was computed. Exploration only, not evidence.

## Question
Does crowd positioning (account long/short ratio) from another exchange confirm or strengthen CROWD_MA200,
which today depends on Binance `count_long_short_ratio` alone?

## Data
- Snapshot `data/snapshots/crowd_xex_20261013/` (tools/agent_crowd_xex_fetch.py; manifest with URLs, rows, sha256).
- A source is eligible for the backtest only if it has hourly (or finer) rows from <= 2022-06-01 through >= 2026-10-10.
  Per its docs, only Bybit `/v5/market/account-ratio` (1h, earliest 2020-07-20) qualifies. OKX contract ratio serves the latest
  1,440 rows (1H ~ 60 days; 1D ~ 3.9 years, daily only); Gate `contract_stats` has 180 days; Bitget/HTX 30 rows. These are not eligible.
- On 2026-10-13 api.bybit.com and www.okx.com were not reachable from the research machine (TLS reset), so the eligible
  source is missing from this snapshot. The backtest below runs only after a Bybit backfill is saved to a NEW snapshot dir
  (same tool, `--sources bybit`), and this plan applies to it unchanged.
- Never data before 2022-01-01.

## Timestamps
A row stamped T with period P is used only from known time T + P (1h rows: T + 1h), aligned to the hourly known-time grid with
`combo_context_study.known` (2h staleness limit). Binance stays as in `combo_context_study.build()` (create_time + 5 min).

## Features (fixed, no tuning)
- `x_z` = 90-day z-score (min 30 days) of the other exchange's long/short account ratio (`combo_context_study.z`), z24 = 24h mean.
- Binance `bn_z24` = 24h mean of `global_ls_z` (unchanged).

## Rules (all: 00:00 UTC daily decision, threshold 0.5, 200-day SMA full/half size, +-1/3 equity per coin, 24h hold, 10 bps/side + funding)
- BASE   CROWD_MA200 (Binance alone) — always reported on the same windows.
- XA     same rule on `x_z24` alone.
- XC     consensus: z24 of the hourly mean of available z's (Binance, X); if only one is available, that one.
- XF     agreement filter: trade the Binance side only when bn_z24 and x_z24 are both beyond +-0.5 with the same sign; else flat.
Execution: `crowd_basket.daily_book` and `crowd_basket.metrics` (imported, unchanged). Trades = runs of the same nonzero side per coin.

## Windows
Selection 2022-03-01 -> 2025-11-01; untouched test 2025-11-01 -> 2026-10-11; last 3 months 2026-07-11 -> 2026-10-11.

## Decision rule (fixed now)
A variant "strengthens" the signal only if, in SELECTION, its Sharpe >= BASE Sharpe + 0.10 and max DD is no worse than BASE.
At most one variant may be named (highest selection Sharpe among those passing). The test window is reported for all variants
but is not used to choose. Also reported: correlation of daily returns BASE vs XA, and the share of decision days where Binance
and X sides agree. If XA alone is positive in selection with Sharpe >= 0.7, the crowd effect is called "not Binance-specific".

## Descriptive only (not a test)
For the short sources (Gate 180 days), only the hourly correlation of the raw ratio and of its 24h change with Binance's ratio over
the overlap is reported. No PnL from short sources.
