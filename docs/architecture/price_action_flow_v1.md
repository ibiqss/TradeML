# Price-action forecast flow v1

The current approved shadow registry is regime/sleeve-first. That structure can
miss a leader expansion when the long side is not represented for that symbol
or when a lagging regime label still says `downtrend`. The new lane treats
price action as the primary observation and regime as supporting evidence.

```text
closed OHLCV + optional flow/OI
          |
          v
range + impulse + structure features
          |
          v
breakout -> acceptance/failure -> pullback/reclaim
          |
          v
forecast state + side + confidence + invalidation
          |
          v
path labels (8/24/48 bars) -> research validation -> immutable shadow bundle
```

The forecast layer answers two different questions:

1. What path is currently more likely: expansion, continuation, failure, or
   range rotation?
2. Is the path actionable now, or should the runtime wait for acceptance or a
   pullback?

It does not claim to know the absolute future price. The first version is an
auditable causal score, not an opaque ML probability. Calibration can be added
after the event labels are stable and the same feature schema is available in
backtest and shadow.

## BTC expansion postmortem

The June-August 2026 BTC move illustrates the missed opportunity. The first
1h closes above the prior 20-bar high appeared while the lagging EMA-based
`trend_regime_bucket` was still `downtrend`. A regime gate therefore delayed
or removed the long path even though price had already started accepting higher
levels. The active registry also contains no BTC long continuation sleeve:
BTC is present in the short 5m sleeve and the sideways short 1h sleeve.

The new research lane must report `time_to_first_forecast`, `acceptance_rate`,
`failure_rate`, MFE/MAE and forward returns per asset and window. A positive
BTC screenshot is not a validation result; it is a regression fixture showing
that the engine must have an observable, causal expansion path.

## Boundary

`analysis/strategy_factory/price_action_forecast.py` and its blueprint are
research-only. They do not alter the four-sleeve registry, live config, or
shadow runtime. Promotion requires a new versioned bundle after the normal
data, ledger, walk-forward, stress and parity gates.

