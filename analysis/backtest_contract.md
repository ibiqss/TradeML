# Backtest Contract

This contract defines the execution assumptions used by research backtests.
Strategy labs may change signals, filters, and parameters, but they must not
silently change these rules.

## Scope

- Timeframe: 15m closed candles.
- Primary use: research, hypothesis tests, indicator selection, and walk-forward validation.
- Non-goal: exact exchange replay with order-book queue position.
- No live promotion is implied by a passing backtest.

## Data Contract

- Input data must be canonical OHLCV with a timestamp index or timestamp column.
- Historical source of truth is `data/historical/{SYMBOL}USDT_15m.parquet`.
- Required market columns: `open`, `high`, `low`, `close`, `volume`.
- Preferred context columns: `quote_volume`, `num_trades`, `taker_buy_volume`, `taker_buy_quote_volume`.
- Data must pass timestamp continuity, OHLC invariants, non-negative volume, and taker volume checks.
- Runtime features must not mutate raw OHLCV columns.

## Signal Timing

- Signals are evaluated from the last closed candle.
- A signal on candle `N` may enter no earlier than candle `N+1`.
- Same-bar entry and exit on the entry candle is disallowed.
- When `entry_latency_bars > 0`, entry is delayed by that many additional bars.
- While a position is open, fresh entries are ignored.
- After a position closes, the engine does not open a new position on the same bar.

## Entry Model

- Entry fills at the scheduled bar open.
- Market entry pays taker fee.
- Market entry receives adverse slippage.
- Position size is based on stop distance and `risk_per_trade`.
- Leverage affects allowed notional/position size, not PnL multiplication.
- Minimum notional and size step constraints are applied before opening.

## Exit Ordering

Exit checks run before new signal checks on each bar.

1. Intrabar hard exits: SL, trailing stop, TP.
2. Close-based exits: max time, retrace, stale, volume dry-up, momentum fade.
3. Position management updates for future bars: partial close and trailing stop update.

If SL and TP are both touched in the same candle, the default policy is conservative:
SL wins. Other policies are research-only and must be explicit.

## Cost Model

- Default live-parity TP execution is market/taker.
- Market exits receive adverse slippage and taker fee.
- Optional TP limit/maker behavior exists only when explicitly configured.
- Pipeline defaults include fee, slippage, spread, and funding assumptions from `analysis/scoring.py`.
- Live slippage feedback may adjust defaults only within hard caps.

## Accounting

- Capital starts from `initial_capital` at the beginning of each `run()`.
- A reused backtest instance must reset capital, position, trades, equity curve, and pause state.
- Entry fee is deducted at entry.
- Exit fee is deducted from realized PnL.
- Funding is applied on schedule while a position is open.
- Closed trades append post-close equity to the equity curve.
- Final EOD closes are included in PnL and drawdown.
- Capital can go to zero but is not floored to a fake positive value.

## Metrics

- `total_pnl_pct` is based on ending capital versus initial capital.
- `max_drawdown` is calculated from the equity curve including closed-trade equity changes.
- Profit factor is gross profit divided by absolute gross loss.
- Sharpe and Sortino are daily-equity metrics and cannot remain positive when total PnL is negative.
- Partial close rows are trade events; summary metrics that need full-trade counts should use core trades where appropriate.

## Research Gates

A strategy or hypothesis result is not trusted unless:

- historical data audit passes,
- backtest engine audit passes,
- cost model audit passes,
- live/backtest parity audit passes,
- relevant unit tests pass,
- walk-forward or window consistency is acceptable,
- no strategy is promoted directly from a single in-sample result.

