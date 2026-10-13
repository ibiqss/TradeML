# Order-book depth imbalance — pre-registered plan (2026-10-13, written before any outcome)

Exploration only, not evidence. Tool: `tools/agent_book_study.py` (new file). No existing file edited.

## Data and timing
- `data/snapshots/refresh_20261011/orderbook_context/{SYM}USDT_bookdepth_1h.parquet` (Binance Vision USD-M `bookDepth`,
  cumulative notional within ±p% of mid, ~30 s snapshots aggregated per hour; `timestamp` = hour start via `floor("1h")`).
- Bands used: ±1% (`1_0`) and ±2% (`2_0`) — full coverage from 2023-01-01. ±0.2% only ~20% coverage → not used. ±5% not used.
- Known time = `timestamp + 1h` (aggregate usable only after its hour closes). Placed on the hourly grid of
  `tools/combo_context_study.py` with `known()` (2 h staleness → NaN, never carried further). Hours with
  `book_snapshot_count < 60` or `book_max_gap_seconds > 120` are dropped before `known()` (treated as missing).
- Hourly imbalance `imb = (bid - ask) / (bid + ask)` from `book_imbalance_{band}_mean`.
- `imb24` = 24 h rolling mean of known hourly imb (min 18 valid hours); `imb_z` = 90-day z (min 30 days) of `imb24`
  (same convention as `global_ls_z` / `cc.z`).
- Earlier history: local data start 2023-01-01; Binance Vision bookDepth is not expected before that (check attempted only).

## Common backtest
- Decision at 00:00 UTC known time (uses information up to the bar closed at 00:00), held from the next hour, as
  `tools/crowd_basket.daily_book`: ±1/3 equity per coin, 10 bps per side on position changes, real hourly funding.
- 4-hourly decisions are not tested (turnover/cost; the CROWD rule is daily).
- Windows: selection 2023-03-01 → 2025-10-31 (first two months burn-in for the 90 d z); untouched test
  2025-11-01 → 2026-10-10 ("last 11 months"); last 3 months 2026-07-11 → 2026-10-10.
- Metrics: total %, daily Sharpe ×√365, max DD, trades (= coin-days where a new non-zero position is entered or flipped).
- Selection only by **plateau of selection Sharpe** (defined per hypothesis). Test numbers are reported, never used to pick.

## H1 — depth imbalance as a directional signal (standalone)
Mechanism: resting liquidity on one side is either (follow) passive demand/supply that the price drifts toward, or
(fade) liquidity provided against an aggressive flow that eventually wins. Sign is not known a priori → both in the grid.
- Daily signal: `s = +1 if imb_z > k, -1 if imb_z < -k, else 0`; `follow`: position = s, `fade`: position = -s.
- Hold: `1d` (re-decided daily) or `3d` (position = mean of the last 3 daily signals, overlapping 3-day horizon).
- Grid: band {1%, 2%} × k {0.5, 1.0, 1.5} × sign {follow, fade} × hold {1d, 3d} = 24 cells.
- Plateau score = mean selection Sharpe of the cell and its k-neighbours (same band/sign/hold). Pick = max score.

## H2 — absorption (price moves against a thickening book → reversal)
Mechanism: price falls while bids thicken relative to asks (passive buyers absorbing selling) → long; mirror for short.
- `ret24_z` = cc `ret_24h_z` (90 d z of 24 h log return). `dimb_z` = 90 d z of `imb24 - imb24.shift(24)`.
- Long if `ret24_z <= -k` and `dimb_z >= m`; short if `ret24_z >= k` and `dimb_z <= -m`; else flat.
- Hold {1d, 3d} as in H1. Grid: band {1%, 2%} × k {1.0, 1.5} × m {0.5, 1.0} × hold = 16 cells.
- Plateau score = mean selection Sharpe of the cell and the cells differing by one step in k or m (same band/hold).

## H3 — confirmation filter / sizing for CROWD_MA200
CROWD_MA200 as `tools/crowd_basket.crowd_ma200` (side from global L/S z24, SMA200 half size).
"Agree" = book leans toward the contrarian trade: `side * imb_z > t` (bid-heavy supports a long). Fixed direction, not fitted.
- Size multiplier: agree → 1.0, disagree → d. Grid: band {1%, 2%} × t {-0.5, 0, 0.5} × d {0, 0.5} = 12 cells.
  (d = 0 is a pure filter; no up-sizing beyond the base rule, so the ±1/3 cap holds.)
- If imb_z is missing → multiplier 1 (fall back to base rule).
- Plateau score = mean selection Sharpe of the cell and its t-neighbours (same band/d). Pick = max score.

## Admission (fixed, from the task)
- New standalone leg (H1, H2 picks): selection Sharpe ≥ 0.5 AND daily correlation with the EW A+B+C basket < 0.3 on
  selection AND EW(A,B,C,new) selection Sharpe > EW(A,B,C) selection Sharpe.
  A = CROWD_MA200, B = TOP_FOLLOW, C = ARCH_TREND_LONG (strategy_rotation_20261013/library.parquet).
- Modification of CROWD_MA200 (H3 pick): selection Sharpe > CROWD_MA200's AND max DD shallower, CROWD_MA200
  recomputed on the same 2023-03-01 → 2025-10-31 window.
- Correlation of each pick with the basket and with CROWD_MA200 reported for selection and test.
- Failing picks are reported as failures; no post-hoc rescue grid.
