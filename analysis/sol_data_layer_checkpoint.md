# SOL Data Layer Checkpoint

Date: 2026-04-27

## Decision

The project will treat `SOLUSDT_15m.parquet` as the canonical research dataset
for the next phase. CSV remains legacy fallback only.

Live trading, strategy promotion, ML optimization, and multi-symbol expansion
stay out of scope until this layer remains green.

## Canonical Raw Schema

Required raw/exchange columns:

- `timestamp`
- `open`
- `high`
- `low`
- `close`
- `volume`
- `quote_volume`
- `num_trades`
- `taker_buy_volume`
- `taker_buy_quote_volume`

Derived context columns are normalized by `data/historical_schema.py`:

- `taker_sell_volume`
- `taker_sell_quote_volume`
- `taker_buy_ratio`
- `delta_volume`
- `delta_ratio`

## Implemented Components

- `data/historical_schema.py`
  - canonical output columns
  - exchange-client-free normalization
  - derived taker/delta context
- `data/historical_loader.py`
  - parquet-first loader
  - CSV fallback for legacy support
  - single `load_historical_ohlcv` entrypoint
- `data/update_historical.py`
  - shared schema helpers
  - incremental Binance Futures update path
  - canonical parquet/csv output support
- `analysis/backtest_data_audit.py`
  - `--data-only` mode for dependency-light data/schema audit

## Current Verification

Fetch dry-run:

```bash
python data/update_historical.py --symbol SOL --timeframe 15m --dry-run --format parquet
```

Result:

```text
Dry-run validated SOLUSDT 15m; no files were written
Rows after merge: 86,602 (+203)
Fetched rows: 205
Start: 2023-11-07 11:30:00
End:   2026-04-27 13:45:00
taker_buy_volume NaN: 0
delta_ratio range: -0.6264 - 0.6840
```

Data audit:

Command:

```bash
python analysis/backtest_data_audit.py --symbol SOL --data-only --save analysis/historical_data_trust_report.json
```

Result:

```text
HISTORICAL_DATA_TRUST_REPORT: PASS
SOLUSDT_15m: PASS | rows=86399 | 2023-11-07 11:30:00 -> 2026-04-25 11:00:00
```

Focused tests:

```text
tests/test_backtest_data_audit.py tests/test_historical_data_storage.py: 10 passed
tests/test_feature_layer.py tests/test_context_features.py: 9 passed
tests/test_hypothesis_lab.py: 8 passed
tests/test_historical_data_storage.py: 6 passed
```

## Next Gate

Proceed to feature-layer hardening only if:

- data-only audit remains PASS
- loader/storage tests remain PASS
- no new data source is added before SOL 15m feature readiness is stable
