# High-volatility LONG pullback continuation — research draft

Research-only draft. It is not loaded by the strategy workbench and does not
authorize live promotion.

- Market mechanism: a controlled pullback in a high-volatility uptrend remains
  above the prior 20-hour structural floor, then positive 15M order flow may
  resume continuation.
- Setup: local ATR rank 0.65–0.94, efficiency/return directional condition,
  EMA55 above EMA200, close above EMA55, bounded range expansion, and a
  near-high or upper/mid pullback structure.
- Causal trigger: the closed 1H candle is actionable only at `t + 1h`; use a
  closed 15M VWAP/delta or MSS/delta confirmation and enter at the next 15M
  open. A prior-closed EMA20 minus 0.20 ATR limit arm is also screened.
- Invalidation: loss of the structural floor/EMA55, aggressive selling, absent
  context, or any failed validation gate.
- Exits under test: fixed 8–16 hour horizon and ATR stop/target variants.
- Required gates: at least 80 pooled trades, PF >= 1.20, positive last 120d
  and holdout, shifted/random controls beaten, walk-forward, Monte Carlo, and
  cost stress.

The draft remains an idea until a complete, passing research result justifies
promoting it into `blueprints/`.
