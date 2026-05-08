# SOL 15m Feature Layer Plan

## Scope

Build a deterministic feature layer on top of canonical `SOLUSDT_15m.parquet`.
The raw Parquet file remains the source of truth. Rolling/context features are
computed separately so window changes do not mutate raw historical data.

## Inputs

- `data/historical/SOLUSDT_15m.parquet`
- Canonical raw columns:
  - `timestamp`
  - `open`, `high`, `low`, `close`
  - `volume`, `quote_volume`, `num_trades`
  - `taker_buy_volume`, `taker_sell_volume`
  - `taker_buy_quote_volume`, `taker_sell_quote_volume`
  - `taker_buy_ratio`, `delta_volume`, `delta_ratio`

## Feature Groups

### 1. Price Location

- `vwap_96`
- `vwap_dev_pct_96`
- `vwap_z_96`
- `rolling_high_50`
- `rolling_low_50`
- `overextension_up_pct_50`
- `overextension_down_pct_50`

### 2. Flow / Taker Context

- `cvd`
- `cvd_window_96`
- `cvd_slope_12`
- `delta_ratio_sma_20`
- `taker_buy_ratio_sma_20`
- `taker_buy_ratio_z_96`

### 3. Volume Context

- `volume_sma_20`
- `volume_sma_96`
- `rvol_20`
- `rvol_96`
- `quote_rvol_20`
- `num_trades_rvol_20`

### 4. Volatility / Regime

- `atr_14`
- `atr_pct_14`
- `atr_pct_rank_200`
- `range_pct`
- `body_pct`
- `upper_wick_pct`
- `lower_wick_pct`

### 5. Buckets For Diagnostics

- `vwap_z_bucket`
- `delta_ratio_bucket`
- `rvol_bucket`
- `atr_regime_bucket`
- `overextension_bucket`
- `taker_buy_ratio_bucket`

## Output

Initial output should be computed on demand, not persisted by default.

Optional cached artifact later:

- `data/features/SOLUSDT_15m_features.parquet`

## Implementation Steps

1. Add `analysis/feature_layer.py`.
2. Add a single public function:
   - `build_feature_frame(df: pd.DataFrame) -> pd.DataFrame`
3. Keep raw columns unchanged and append feature columns.
4. Update `analysis/hypothesis_lab.py` to use the shared feature builder instead
   of duplicating feature calculations.
5. Add tests for feature formulas and bucket boundaries.
6. Run SOL-only audit and hypothesis lab smoke test.

## Acceptance Criteria

- Raw SOL Parquet remains unchanged.
- Feature builder accepts the canonical SOL 15m frame.
- No lookahead: all rolling features use current/past bars only.
- No required feature column is fully null after warmup.
- `taker_buy_ratio` stays within `[0, 1]`.
- `delta_ratio` stays within `[-1, 1]`.
- Tests pass.
- `py analysis/backtest_data_audit.py --symbol SOL` remains PASS.

## Out Of Scope For This Step

- 1m data
- BTC/ETH canonical conversion
- on-chain data
- order book historical store
- live gate activation
- strategy promotion
