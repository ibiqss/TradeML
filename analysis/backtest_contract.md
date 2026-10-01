# Backtest Contract

This contract defines the execution assumptions used by research backtests.
Strategy labs may change signals, filters, and parameters, but they must not
silently change these rules.

## Scope

- Timeframe: 1h closed candles.
- Primary use: research, hypothesis tests, indicator selection, and walk-forward validation.
- Non-goal: exact exchange replay with order-book queue position.
- No live promotion is implied by a passing backtest.

## Data Contract

- Input data must be canonical OHLCV with a timestamp index or timestamp column.
- Historical source of truth is `data/historical/{SYMBOL}USDT_1h.parquet`.
- Required market columns: `open`, `high`, `low`, `close`, `volume`.
- Preferred context columns: `quote_volume`, `num_trades`, `taker_buy_volume`, `taker_buy_quote_volume`.
- Data must pass timestamp continuity, OHLC invariants, non-negative volume, and taker volume checks.
- Runtime features must not mutate raw OHLCV columns.

## Signal Timing

- A signal is evaluated only from fully closed candle `N`; it cannot enter on
  `N`. With zero additional latency, it fills at the open of `N+1`.
- `entry_latency_bars` adds bars of delay beyond the `N+1` open (`0` means
  `N+1`; `1` means `N+2`).
- Once the entry fills at a bar's open, that bar's intrabar SL/TP path,
  including the entry candle, is processed exactly once. An SL or TP may
  therefore close the position on the entry candle.
- While a position is open, fresh entries are ignored.
- After a position closes, the engine does not open a new position on the same bar.

### Look-ahead audit

- The canonical ledger records both `signal_bar_index` and `entry_bar_index`.
- A valid trade must satisfy `signal_bar_index < entry_bar_index` and
  `signal_time < entry_time`; missing or inverted metadata fails the ledger
  audit.
- Custom signal builders should be checked with
  `analysis/lookahead_audit.py::audit_signal_causality`: changing only rows
  after a cutoff must not change signals on or before that cutoff.

## Entry Model

- Entry fills at the scheduled bar open.
- Market entry pays taker fee.
- Market entry receives adverse slippage.
- Position size is based on stop distance and `risk_per_trade`.
- The provisional upper-bound research/shadow scenario is
  `analysis/strategy_factory/risk_profiles/shadow_10x_risk5.json`: leverage
  cap `10x`, wallet-risk budget `5%` per trade, `85%` wallet-utilization cap,
  and a `0.4%` cost buffer. Leverage is a notional cap, not a blind PnL
  multiplier. Wallet PnL is the price return multiplied by the stop-sized
  notional.
- `5%` and `10x` are not selected parameters. After candidate-specific stop
  and exit validation, `economic_optimization_lab.py` searches risk `0.5%-5%`
  and leverage `1x-10x`; selection must survive holdout, walk-forward, cost,
  funding, drawdown, and margin/ruin checks.
- Risk sizing is `min(leverage_cap * wallet_utilization,
  risk_budget_pct / (stop_distance_pct + cost_buffer_pct))`. A missing,
  inverted, or over-wide protective stop blocks the fill; it is never replaced
  with a fabricated backtest result.
- The five frozen catalogue surfaces remain 1x fixed-notional evidence until
  their causal stop/exit fields are replayed under this profile. The readiness
  report is `analysis/reports/execution_profiles_10x_risk5_20260903.md`.
- Minimum notional and size step constraints are applied before opening.

## Motif Research Backtest

Mechanism-first motif research may use the simpler canonical motif engine in
`analysis/strategy_factory/motif_backtest.py` before a blueprint reaches the
full strategy harness.

This engine is intended for forced-flow and event-zone studies. Its signal and
entry timing follows the canonical Signal Timing contract above.

- Positions are non-overlapping.
- Exit is fixed-time by default.
- Optional hard ATR stop/TP may be enabled explicitly.
- Trailing stops, partial closes, stale exits, and optimizer-style behavior are
  disabled.
- The output is a trade ledger plus MFE/MAE/path metrics.
- Passing this motif backtest does not create a strategy candidate or live
  promotion.

Motif backtest is an intermediate bridge:

```text
event study -> motif backtest -> blueprint validation harness
```

It does not replace the full strategy harness for approved blueprint
validation.

## Exit Ordering

Exit checks run before new signal checks on each bar.

1. Intrabar hard exits: SL, trailing stop, TP.
2. Close-based exits: max time, retrace, stale, volume dry-up, momentum fade.
3. Position management updates for future bars: partial close and trailing stop update.

If SL and TP are both touched in the same candle, the default policy is conservative:
SL wins. Other policies are research-only and must be explicit.

### Structural + Time Thesis Stop

Leveraged LONG/SHORT bundles may declare `stop_policy=structural_plus_time`.
The initial stop is derived from a closed signal-candle reference level (for
example `low20_prev` for LONG or `high20_prev` for SHORT) plus an ATR buffer.
A configured catastrophic guard is
always checked intrabar and clamps an excessively wide structural stop toward
entry. A structural trigger may be `intrabar`, `close1`, or `close2`; close
confirmation is decided only after the candle closes and fills at the next
open. After `time_arm_bars`, a thesis-failure predicate (adverse return plus
flow, optionally EMA) must persist for `time_persistence_bars`; the checkpoint
or rolling confirmation then fills at the next open. Structural and time exits
are recorded with separate reasons and never silently fall back to MAX_TIME.

## Cost Model

- Default live-parity TP execution is market/taker.
- Market exits receive adverse slippage and taker fee.
- Optional TP limit/maker behavior exists only when explicitly configured.
- Maker entry is not modeled as a fee discount alone. The 5m maker execution
  lab records causal limit touch, timeout, cancellation/taker fallback, missed
  winners, avoided losers, and entry adverse selection. Queue position and
  partial-fill uncertainty still require shadow fill telemetry.
- Pipeline defaults include fee, slippage, spread, and funding assumptions from `analysis/scoring.py`.
- Live slippage feedback may adjust defaults only within hard caps.
- Event-study reports expose fee, spread, RVOL, range-expansion, large-trade,
  and large-delta cost components separately. The exit-side estimate is read
  from the scheduled exit candle only for realized PnL accounting; it cannot
  influence signal generation.

## Research Performance

- Event-study random controls and trade-sequence Monte Carlo use bounded NumPy
  batches for sampling and drawdown paths. This changes execution of the
  diagnostic calculations, not the signal or fill contract.
- A vectorized backend is an optional benchmark path, not a required runtime
  dependency. Stateful SL/TP, trailing, funding, and ledger transitions remain
  in the canonical engine so parity is not traded for raw speed.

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
- canonical trade ledger audit passes,
- walk-forward trade matrix is reported,
- Monte Carlo trade-sequence path risk is reported,
- hostile execution scenario matrix is reported,
- cost model audit passes,
- live/backtest parity audit passes,
- relevant unit tests pass,
- walk-forward or window consistency is acceptable,
- no strategy is promoted directly from a single in-sample result.

## Discipline Pack

Validation reports must carry the backtest discipline pack:

- `backtest_ledger_audit_pass`
- `stress_backtest_ledger_audit_pass`
- `walk_forward_pass`
- `monte_carlo_pass`
- `scenario_stress_pass`

If any of these fields are missing or false, the standard 1h workbench gate
must fail the blueprint. These fields do not prove edge; they only prove that
the reported edge survived the minimum execution and path-risk discipline.
