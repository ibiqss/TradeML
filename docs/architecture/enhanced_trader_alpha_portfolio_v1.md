# Enhanced Trader alpha portfolio v1

This document describes the research-only alpha layer. It is intentionally
separate from the current approved sleeve registry and from live order
execution.

## Decision flow

```text
closed candle + optional context
              |
       causal feature layer
              |
  five independent alpha families
              |
     SignalDecision evidence
              |
 allocator: conflict/correlation/risk checks
              |
 research backtest / immutable shadow bundle
```

The families are `trend_continuation`, `volatility_expansion`,
`liquidity_reversal`, `balance_rotation`, and `relative_strength`. Each family
is evaluated on every available closed candle for BTC, ETH and SOL on 1h and
5m. A family emits a signal description only; it does not know about exchange
orders.

## Causality and context

`analysis/strategy_factory/alpha_features.py` builds normalized structure,
range, ATR, volatility, impulse, volume, sweep/reclaim and cross-asset
features. Optional aggTrade, funding, basis, premium and open-interest data is
merged backward by timestamp. Missing context reduces evidence availability;
it never creates a forced trade.

`price_action_forecast.py` remains a research primitive used by the common
feature layer. It is not an approved strategy.

## Risk boundary

The allocator defaults to isolated margin and 10x exchange leverage. The 10x
setting does not create alpha and does not replace stop-based sizing:

- account risk per accepted trade: 0.25%
- maximum aggregate open portfolio risk: 0.75%
- same-symbol opposing entries: rejected
- correlated same-direction symbols: charged against the same portfolio cap
- liquidation buffer below invalidation: rejected by the conservative research
  estimate

## Research and shadow boundary

`alpha_research_runner.py` writes only an explicit report path. The report is
marked `research_only`, `live_promotion: false`, and
`strategy_candidate_generation: false`. It never writes the active registry,
approved strategies or live configs. A future shadow bundle must remain
immutable and must pass at least 21 observation days, 30 independent shadow
decisions and timestamp/side/invalidation parity before a live recommendation
is even considered.

The pre-registered mechanism lab is `analysis/strategy_factory/alpha_mechanism_lab.py`.
It evaluates fixed blueprints without GA/combo search. Validation uses a
first-signal-wins, non-overlapping fixed-horizon trade stream; raw signal event
counts are retained separately for diagnosis. Shifted and random controls use
the same executable signal stream. The current full-history 1h and 5m reports
are research evidence only and do not create an alpha candidate.

The first focused mechanism study is
`analysis/strategy_factory/trend_continuation_context_lab.py`. It treats
`breakout_acceptance_continuation` as one mechanism and audits each optional
context separately for event coverage, source staleness, rank association,
permutation control and one-context ablation. For 5m, premium/mark/index
context may use the latest closed 1h source through a causal backward merge
when a native 5m export is absent; source granularity and age remain visible
in the report.
