# Proprietary Data Goldmine Readiness Audit

- **Generated (UTC):** `2026-12-07T13:00:04.766739+00:00`
- **Schema:** `data_goldmine_audit_v1`
- **READY_FOR_OOS:** none
- **PILOT_READY:** none
- **COLLECTING:** xex_crowd, deribit_quotes, liquidation_archive
- **MISSING:** none

## Executive Summary

| Stream | Status | Files | Size (MB) | Unique Days | Coverage | Target / ETA |
|---|---|---:|---:|---:|---:|---|
| xex_crowd | COLLECTING | 56 | 177.32 | 56 | 100.0% (hourly) | 2027-04-10 |
| deribit_quotes | COLLECTING | 27 | 61.16 | 27 | 4 clean Fri 10UTC (100.0% hr) | 2027-05-10 |
| liquidation_archive | COLLECTING | 171 | 78.26 | 57 | 100.0% (daily) | 2027-04-09 |

## 1. Cross-Exchange Crowd (`xex_crowd`)

- **Directory:** `/var/lib/tradebot/xex_crowd` (exists: `True`)
- **Date Range:** `2026-10-13T20:05:27.857994+00:00 -> 2026-12-07T12:07:42.098090+00:00` (56 unique UTC days / 56 span days)
- **Exchanges (6):** binance, bitget, bybit, gate, htx, okx
- **Symbols (3):** BTC, ETH, SOL
- **Records / Errors:** 49560 records, 5 errors/nulls (`0.01%`)
- **Hourly Coverage:** 1313 / 1313 hours (`100.00%`, gaps: 0, longest gap: 0h)
- **Readiness:** `COLLECTING` - Collecting toward 60d pilot / 180d OOS thresholds.
- **180d ETA:** `2027-04-10` (observed-rate ETA: `2027-04-10`)

## 2. Deribit Option Quotes (`deribit_quotes`)

- **Directory:** `/var/lib/tradebot/deribit_quotes` (exists: `True`)
- **Date Range:** `2026-11-11T15:47:04.006873+00:00 -> 2026-12-07T13:00:22.561629+00:00` (27 unique UTC days / 27 span days)
- **Currencies:** BTC, ETH
- **Friday 10:00 UTC Snapshots:** 4 clean / 4 observed (expected in span: 4, `100.00%`)
- **Hourly Coverage:** 623 / 623 hours (`100.00%`, gaps: 0)
- **Quote Quality:** 1246 snapshots (4 failed, 0 empty), 312990 option rows (21509 null bid/ask, combined null/empty rate `6.87%`)
- **Readiness:** `COLLECTING` - Collecting toward 8 pilot / 26 OOS clean Friday 10:00 UTC snapshots.
- **26-Friday ETA:** `2027-05-10`

## 3. Liquidation & Stream Archive (`liquidation_archive`)

- **Directory:** `/opt/tradebot/data/stream_archive` (exists: `True`)
- **Heartbeat:** `FRESH` (status: `running`, age: `0.0 min`, updated_at: `2026-12-07T13:00:18.357130+00:00`)
- **Files & Size:** 171 files ({'.jsonl': 171}), `78.26 MB` (`0.0764 GB`)
- **Date Span & Coverage:** `2026-10-12 -> 2026-12-07` (57 / 57 days = `100.00%`, scope: `all_files`)
- **Symbols:** BTCUSDT, ETHUSDT, SOLUSDT (parsed records: 201812, parse errors: 0)
- **Disk Growth:** `1.3729 MB/day` (recent 7d: `2.7375 MB/day`)
- **80% Disk Projection (45 GB drive = 36.0 GB cap):** `6655.8 d` (assuming 20 GB `/opt/tradebot` base: `11876.8 d`)
- **Readiness:** `COLLECTING` - Collecting toward 60d pilot / 180d OOS thresholds.
- **180d ETA:** `2027-04-09`
- **Host Drive Usage:** 26.05 / 44.07 GB (59.1% used, 18.00 GB free)
