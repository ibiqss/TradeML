# Data layout

Data is grouped by role rather than by whichever lab fetched it:

- `historical/` and `spot_historical/` — canonical candle stores
- `futures_context/` — OI, funding and futures context
- `microstructure/`, `microstructure_spot/`, `orderbook_context/` — flow and
  order-book inputs. `update_aggtrades.py --timeframe 1h|5m` writes the
  matching closed-bar flow store; 5M shadow sleeves require the 5M store.
- `liquidation_labels/` — stale COIN-M historical teacher labels. They are not
  current USD-M liquidation truth and a missing event is never interpreted as
  zero.
- `stream_archive/` — append-only live stream inputs for recovery. Raw
  `aggTrade` storage is disabled on the small shadow host; completed Spot/perp
  flow bars, compact partial-depth diagnostics and sparse `forceOrder`
  snapshots are retained instead.
- `liquidation_stream_context/` — optional causal bars built from the locally
  observed `forceOrder` archive. Binance publishes the latest forced order per
  symbol per 1000 ms, so these bars are explicitly snapshot-quality rather
  than a complete liquidation tape.
- `liquidation_collector.py` — server-side standalone collector for the public
  Binance `!forceOrder@arr` stream. It writes only the configured BTC/ETH/SOL
  symbols, uses idempotent durable appends, and emits a heartbeat consumed by
  the shadow healthcheck.
- `delivery_futures/`, `cross_venue_spot/` — explicitly named auxiliary data

The research manifest must identify the exact input snapshot used by a run.
Never infer data freshness from a directory name alone.

Registrations pin these files by path + SHA-256, so refreshes must not rewrite
them in place (several canonical files already carry up to four registered
hashes, which makes older registrations unverifiable). Refresh into a new dated
snapshot instead; it copies the canonical files first and extends only the
copies, then writes `manifest.json` with hashes and coverage. It needs network
access to Binance (blocked on some local networks — use a VPN or the server):

```bash
python scripts/refresh_market_data_snapshot.py --snapshot data/snapshots/refresh_20261008 --backfill-start 2023-09-01
```

New registrations pin the snapshot paths, including the new
`futures_context/<SYMBOL>_mark_price_5m.parquet` required by the 5m stop model.

Maintained broad context binding: `docs/MARKET_CONTEXT_V7.md`. The v7 rule
adapter consumes explicitly registered peer/spot/mark/index/premium, OI/metrics,
funding, flow and book-summary sources. Historical files without actual receipt
proof remain diagnostic. `ReferenceMarketStore.snapshot(new_path)` freezes
actual collector evidence without rewriting old pins; `--extended-context` is
an opt-in for future completed 5m metrics, not a historical receipt backfill.

Coverage and rebuild commands:

```bash
python data/market_data_coverage.py --days 180 --strict
python data/update_aggtrades.py --symbol SOL --market futures --days 180 --timeframe 5m
python data/rebuild_aggtrade_timeframe.py --symbol SOL --market futures
python data/liquidation_stream.py --symbol SOL --timeframe 5m
```

Official-source boundary: Data Vision provides historical candles, trades,
aggTrades, metrics and book-depth snapshots. It does not provide a current,
market-wide historical USD-M forced-liquidation tape. The public live
`forceOrder` stream is collected prospectively; the authenticated REST forced
orders endpoint only returns the account's own forced orders.
