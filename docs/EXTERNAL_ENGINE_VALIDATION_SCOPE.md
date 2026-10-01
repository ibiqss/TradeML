# External backtest engine validation — scope correction (2026-09-07)

The earlier `analysis/reports/independent_raw_engine_replay_20260907/`
artifact supplied historical entry/exit events to VectorBT and Backtrader.
It checked scheduled order-price/PnL arithmetic, **not** the entire strategy's
signal-to-position lifecycle. Its `RAW_ENGINE_REPLAY_PASS` must not be used
as a full-strategy or scientific acceptance. Its registrations were made
after the original run and are not prospective registrations.

The earlier files remain preserved as evidence; no baseline is overwritten.

## Replacement test

`analysis/strategy_factory/three_reference_strategy_backtrader.py` registers
fixed experiments before execution. It builds all closed-bar setups from
OHLCV, flow, historical OI and funding context using the frozen recipe.
`analysis/strategy_factory/backtrader_reference_strategy.py` receives only
OHLCV and contemporaneous setup/context lines. Backtrader creates orders,
fills and closes positions, handles entry delay, horizon/extension and the
LONG loss pause. Historical trades are loaded afterward for comparison.

The three exact reference identities are:

- `LONG_FROZEN_CORE_69K`: N+5 entry, H48 with selected BTC/SOL H96 extension;
  global two-loss/48h window/48h pause. Raw reference has no protective stop.
- `SHORT_CAUSAL_RANKER_SIDEWAYS_H96`: frozen per-symbol ranker thresholds,
  next-open entry, H96. **Not** the old sideways feature-guard H72 candidate.
- `SHORT_CAUSAL_RANKER_TRANSITION_H96`: frozen per-symbol ranker thresholds,
  next-open entry, H96. **Not** the old symbol-latency targeted candidate.

This does not rename or replace the five historical catalog identities.

## What a match does and does not establish

- A per-trade match supports execution-contract consistency across engines.
- Shared feature/signal equations are intentional: this is the same strategy
  in another execution engine, not independently discovered alpha.
- Same-close Backtrader COC fills are a benchmark assumption. A next-open
  execution variant is reported separately, never silently substituted.
- LONG skipped-opportunity reservations are reported separately from an
  actual-accepted-position-only scheduler.
- SHORT historical models fitted forward labels crossing the training
  boundary. Original-fit reconstruction is diagnostic. A fixed-quantile,
  purged-fit, post-training-only control is separate. Full-sample training
  PnL is not OOS performance and inspected holdout is not untouched.
- Fixed 20bps raw costs are not a new funding/liquidity/wallet stress test.
- Engine parity never automatically validates Monte Carlo, model walk-forward,
  economic stress, portfolio risk, shadow readiness or live trading.

No search, promotion, deletion or CSV export is authorized by this validator.
