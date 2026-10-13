# Cross-exchange crowd ratio — collector spec (2026-10-13)

Why: CROWD_MA200 depends on one metric (Binance `count_long_short_ratio`). Only Bybit serves deep public history; the other
exchanges keep 30 rows to 180 days, so their history only exists if we record it ourselves from now on.

## History available on 2026-10-13 (public, no key)
| exchange | endpoint | period | history served | status from research PC |
|---|---|---|---|---|
| Bybit | `GET https://api.bybit.com/v5/market/account-ratio?category=linear&symbol=BTCUSDT&period=1h&startTime&endTime&limit=500` | 5min..1d | docs: earliest start 2020-07-20 | TLS reset (not fetched) |
| OKX | `GET https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract?instId=BTC-USDT-SWAP&period=1H&end&limit=100` | 5m/1H/1D... | latest 1,440 rows (1H ~ 60 d, 1D ~ 3.9 y; third-party doc listing, not verified) | TLS reset (not fetched) |
| OKX | `GET https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio?ccy=BTC&period=1H` | 5m/1H/1D | coin-level (all OKX contracts), short history | TLS reset |
| Gate | `GET https://api.gateio.ws/api/v4/futures/usdt/contract_stats?contract=BTC_USDT&interval=1h&from&limit=100` | 5m..1d | 180 days (`from` older than 180 d is rejected) | fetched |
| Bitget | `GET https://api.bitget.com/api/v2/mix/market/account-long-short?symbol=BTCUSDT&period=1h` | 5m..4h (no 1d) | latest 30 rows only | fetched |
| HTX | `GET https://api.hbdm.com/linear-swap-api/v1/swap_elite_account_ratio?contract_code=BTC-USDT&period=60min` | 5min..1day | latest 30 rows; top-trader ("elite") accounts only | fetched |

## What the server should record (start now)
Symbols: BTC, ETH, SOL USDT perpetuals. Poll each endpoint once per hour at HH:07 UTC (and keep `fetched_at`), request the
latest page, upsert by (exchange, symbol, period, timestamp), never delete. Store raw JSON lines per day plus a parquet roll-up.

| exchange | params | fields to keep | rate limit (docs, approximate) | why poll |
|---|---|---|---|---|
| Bybit | period=1h, limit=5 | buyRatio, sellRatio, timestamp | IP ~600 req / 5 s | history is backfillable; record only to measure publication delay and revisions |
| OKX contract | instId={C}-USDT-SWAP, period=1H, limit=5; also period=5m, limit=24 | ts, ratio | rubik ~5 req / 2 s per IP | only 60 days of 1H kept |
| OKX ccy | ccy={C}, period=1H | ts, ratio | ~5 req / 2 s | coin-level crowd across OKX contracts |
| Gate | contract={C}_USDT, interval=1h, limit=5 | time, lsr_account, long_users, short_users, top_lsr_account, top_long_account, top_short_account, top_lsr_size, lsr_taker, open_interest_usd, mark_price | public futures ~200 req / 10 s | only 180 days kept; also gives raw user counts |
| Bitget | symbol={C}USDT, period=1h (and 5m) | ts, longAccountRatio, shortAccountRatio, longShortAccountRatio | ~1 req / s per IP | only 30 rows kept: polling must never pause > 24 h |
| HTX | contract_code={C}-USDT, period=60min | ts, buy_ratio, sell_ratio, locked_ratio | generous | 30 rows kept; top-trader only (secondary) |

Load: about 18 requests/hour in total, far below every limit. Retry with exponential backoff; on 429 back off 60 s.

## Timestamp convention for research
A row stamped T with period P is used from T + P only. The collector's `fetched_at` lets us check that every value existed
at T + P (if a value first appears later, use `fetched_at` as its known time). A row stamped with the current, still-open
hour (Gate returns it) must be ignored until the hour has closed.

## Immediate one-off (needs a network that reaches api.bybit.com)
`python tools/agent_crowd_xex_fetch.py --out data/snapshots/crowd_xex_bybit_<date> --sources bybit` (≈ 85 requests per symbol),
then `python tools/agent_crowd_xex_study.py <out> --snapshot data/snapshots/crowd_xex_bybit_<date> --source bybit --diag ""`
runs the pre-registered PLAN.md unchanged. OKX 1D (if it really reaches 2022-11) is daily only and is not covered by the plan.
