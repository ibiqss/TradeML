# Missing LONG regimes — mechanism handoff

Status: **design only / UNRUN**. This note is not a blueprint, result, gate,
candidate, or shadow permission. It is deliberately outside
`mechanism_proposals/` so it cannot consume a campaign slot.

## Fixed scope

- Regimes: `SIDEWAYS_LOWVOL` and `TRANSITION` only.
- Side: `LONG` only; symbols: BTC, ETH, SOL; timeframe: 1h.
- Historical window: the locked 730-day window (`2024-08-22` through
  `2026-08-22`).
- The frozen `LONG_FROZEN_CORE_69K` ledger is the comparison reference, not a
  source of labels or a replacement signal.
- No stop, leverage, sizing, profit-taking, or post-entry label belongs in the
  mechanism test.

## Mechanism A — Sideways rejection → acceptance with tradable range

### Market story

In a low-volatility range, a long is not justified by a green candle alone. The
event of interest is a short-lived rejection at the local auction followed by
acceptance back into the range while participation and peer breadth recover.
Absolute ATR must be neither dead nor shock-like; `atr_rank_240` alone does not
express that state.

### Causal event graph

1. A closed bar in the recent window shows the pre-registered wick direction
   (`upper_wick >= q70`); the opposite direction (`upper_wick <= q30`) is a
   paired control, not a post-hoc choice.
2. Price remains in a pre-registered middle/upper range band and `atr_pct` is
   between train-only q25 and q75. This is a tradable range condition, not a
   volatility chase.
3. On a later closed bar, `return_3` crosses above zero.
4. `flow_mean_6` and `breadth_24` are non-negative on that same confirmation
   bar; `return_1` at q10 or `shock_ratio` at q90 invalidates the event.
5. Entry is the next executable open. Raw horizon is fixed at H72 before any
   evaluation result is seen.

### Why it is not a replay of rejected work

This is not the old `STRONG_CLOSE_065`, lower-band, sell-absorption headline,
or `failed_acceptance_reclaim`. Those outputs were pre-audit/underspecified and
remain diagnostic only. The distinctive question here is whether the signed
rejection→reacceptance event adds information after conditioning on absolute
ATR, with the opposite-wick control included.

### Falsification

Reject if the event is sparse, if the opposite control is indistinguishable,
if the sign changes across coins, or if evaluation/recent/WF/timing/random/
cost results do not persist. A positive full-sample number alone is not
evidence.

## Mechanism B — Transition pressure dislocation → residual acceptance

### Market story

A transition long should identify a market that is recovering from forced or
perp-led pressure, not merely a generic positive return. The useful event is a
temporary futures-pressure/premium dislocation followed by price acceptance
and confirmation that the target coin is recovering after removing common BTC
beta.

### Required causal context

The current safe DSL cannot express this mechanism. A future maintainer-level
capability must define, point-in-time and with publication lag:

- premium/mark-index pressure and its sign for the Binance perp;
- a train-only BTC/ETH/SOL residual (rolling beta and residual z-score);
- the event timestamp and a closed-bar acceptance/recovery trigger;
- stale/missing behavior that blocks the event rather than imputing a signal.

### Event graph to preregister after capability work

1. Pressure dislocation reaches a train-only extreme while the local transition
   range is not a shock (`shock_ratio` below its pre-registered upper bound).
2. The target residual stops deteriorating and crosses back through zero on a
   later closed bar; this is the trigger, not the initial pressure print.
3. `close_location`, `flow_mean_6`, and `breadth_24` confirm acceptance.
4. Renewed adverse residual/return or a shock invalidates the setup.
5. Entry is next open; raw horizon H96 is fixed in advance.

### Falsification

Reject if the edge vanishes when BTC beta is removed, if premium timestamps are
not point-in-time, if only one coin carries the result, or if the paired
no-dislocation control performs the same. `relative_return_24` must not be
substituted for a residual z-score; that would be a different mechanism.

## Mechanism C — Sideways spot absorption after a perp-led flush

### Market story

The most useful Sideways alternative is not another candle threshold: it is an
inventory-transfer event. A perp-led sell flush can print a local low while
spot liquidity absorbs the forced flow. A long is considered only when the
perp pressure normalizes and price is accepted back into the range. This tests
whether the move is spot-supported rather than a temporary derivatives bounce.

### Required causal context

- Binance spot and perp trade/depth windows with a common event clock;
- signed taker/large-trade notional and an explicit spot-absorption label;
- premium/basis and OI with publication lag and stale blocking;
- a target-excluded peer/breadth snapshot.

### Event graph to preregister after data capability work

1. Perp selling/premium dislocation reaches a train-only extreme while spot
   depth absorbs instead of widening into a data gap.
2. Premium pressure contracts and the target closes back above the local range
   boundary on a later bar.
3. Spot-led flow, `close_location`, and peer breadth confirm acceptance.
4. A renewed perp/spot divergence, shock, or missing venue window invalidates.
5. Entry is next open; H72 is fixed before evaluation.

### Falsification

Reject if venue dropout changes the sign, if a Binance-only candle baseline is
indistinguishable, or if the result is carried by one symbol. The existing
cross-venue pilot has zero comparable primary events, so it is not evidence for
this mechanism yet.

## Mechanism D — Transition liquidation reset → supported recovery

### Market story

Transition recoveries may begin after forced long liquidation has exhausted
rather than after an arbitrary negative-return bucket. The proposed mechanism
is a liquidation burst at a local range low followed by declining liquidation
intensity, stable OI, and renewed spot/flow acceptance. This is deliberately a
forced-flow hypothesis, not a generic oversold rule.

### Required causal context

Historical liquidation events with symbol, side, quantity, execution time, and
source publication lag are mandatory. A missing liquidation window must block
the event; it may not be interpreted as zero liquidations. OI and funding must
share the same point-in-time contract.

### Event graph to preregister after data capability work

1. Long-liquidation notional reaches a train-only upper tail while
   `range_position_48` is low and `shock_ratio` remains below the catastrophic
   boundary.
2. A later closed bar shows liquidation intensity falling and `flow_delta`
   crossing above zero.
3. `close_location`, breadth, and OI stabilization confirm recovery.
4. Another liquidation burst, renewed range loss, or stale context invalidates.
5. Entry is next open; H96 is fixed before evaluation.

### Falsification

Reject if the control with no liquidation information performs the same, if the
effect is only a price oversold proxy, or if it fails leave-one-symbol-out,
timing, cost, and rolling checks. The existing liquidation coverage review is
`NEEDS_DATA`; no current result supports a candidate claim.

## Mechanism decision matrix

| Mechanism | Best-fit regime | Minimum context | First falsification question | Allowed state now |
|---|---|---|---|---|
| A: rejection→acceptance + tradable ATR | `SIDEWAYS_LOWVOL` | Closed candles, `upper_wick`, `atr_pct`, range, flow, breadth | Does the signed rejection add expectancy beyond the opposite-wick control? | DSL-ready design, UNRUN |
| B: premium dislocation→residual repair | `TRANSITION` | Premium/mark-index, OI, train-only beta residual, flow/breadth | Does the edge survive removal of BTC beta and no-dislocation control? | `CAPABILITY_REQUIRED` |
| C: perp flush→spot absorption | `SIDEWAYS_LOWVOL` | Spot/perp depth and trades, premium/basis, event clock | Does venue-confirmed spot support beat Binance-only and dropout controls? | `NEEDS_DATA` |
| D: liquidation reset→recovery | `TRANSITION` | Historical liquidation events, OI/funding, flow, range | Is the result still present after removing liquidation labels (oversold placebo)? | `NEEDS_DATA` |

This matrix is deliberately asymmetric: A can be expressed without inventing
features, while B–D cannot. A missing context source is a blocked experiment,
not a zero or a permissive fallback. No mechanism is promoted merely because it
is theoretically plausible or because a historical headline had a large bps
value.

## Priority and handoff boundary

Mechanism A is the first executable proposal once a maintainer seals a new
campaign, because its fields already exist and its control can be expressed in
the approved DSL. Mechanism B is the highest-information Transition direction,
but it must remain `CAPABILITY_REQUIRED` until premium and residual contracts
are added and independently tested. Mechanism C is the most informative
Sideways alternative after B, while D is the cleanest Transition forced-flow
question; both remain data tracks, not substitutes or current candidates.

No current campaign has a free slot. A maintainer must publish a new immutable
seal, source hashes, and trial budget before either graph can enter
`mechanism_proposals/`. Until then this handoff remains UNRUN and cannot be
linked to a shadow bundle.
