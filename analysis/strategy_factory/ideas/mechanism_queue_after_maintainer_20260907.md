# Deferred LONG mechanism hypotheses (not run)

This is a non-authoritative mechanism note. It contains no backtest result,
candidate status, shadow permission, or promotion decision. It exists so the
next maintainer-sealed campaign does not repeat the 73 already-consumed
proposals or silently substitute a proxy for a different mechanism.

## Why these two are the only bounded new directions

The current mechanism catalog exposes `upper_wick` and `atr_pct`, but a scan of
all 73 proposal JSON files found no use of either field. The remaining proposals
already cover range location, flow/OI turns, peer/breadth support, EMA/VWAP
reacceptance, compression, shocks, and horizon neighbors. These two fields can
therefore support a genuinely distinct, small hypothesis family without
inventing a new feature or an optimizer.

## Archived directional evidence (diagnostic only)

The old failure-attribution report is useful for choosing falsifiable directions,
but it is not an entry filter and it must not be promoted. Its pooled 730-day
descriptive buckets show `upper_wick` is not safely monotone in the intuitive
"less rejection is better" direction: the `<.15` bucket is negative (−2,240
 bps, PF 0.91, failure share 39.1%), while the `.45+` bucket is positive
 (+11,482 bps, PF 2.38, failure share 29.3%). The path medians point the same
 way (fast/late winners about 0.30 versus failures about 0.23). This may be a
 confound with close location, range position or flow; it is not proof of an
 upper-wick edge. A future proposal must therefore pre-register the direction
 (or an explicit rejection→reacceptance sequence) and test the opposite sign as
 a control rather than silently assuming `upper_wick < q`.

The same report gives a stronger but already familiar contextual clue: peer
return above .015 is positive (+23,693 bps over 317 trades), whereas .005–.015
 is slightly negative (−818 bps over 106) and 0–.005 is negative (−1,529 bps
 over 27). This is descriptive and overlaps existing peer/breadth proposals;
 it is not a new trial. `atr_pct` has no historical outcome bucket in the
 archived report, so its sign and band remain genuinely untested.

## SIDEWAYS_LOWVOL — clean acceptance in a moderate absolute-range state

Economic story: a sideways long should be admitted only when price is accepted
inside the range after a *causal* rejection/reacceptance event, while absolute
ATR is neither dead nor an extreme shock. Positive flow and peer breadth must
arrive on the same closed bar. Because the archived direction is ambiguous,
the proposal must state whether it tests high-wick rejection followed by
reclaim or low-wick clean acceptance; it may not choose the sign after looking
at evaluation outcomes.

Declarative ingredients (to be expressed in a future proposal, not executed
here):

- setup: `range_position_48` in a preregistered band; `atr_pct` between its
  train-only low and high quantiles; an explicitly signed `upper_wick` event
  (or a rejection event followed by reacceptance);
- trigger: `return_3` or `return_6` crosses above zero;
- confirmation: `flow_mean_6` and `breadth_24` are positive;
- invalidation: a bottom-quantile `return_1` or a shock-ratio extreme;
- raw horizon: one of the already allowed 48/72 bars, selected before seeing
  evaluation outcomes.

Falsification: reject if the upper-wick/ATR restriction only raises trade
selectivity without improving evaluation, recent slice, cost controls,
timing/random controls, and rolling evidence. No threshold may be chosen
from the inspected holdout.

### Pre-registered draft (not an intake)

If the maintainer opens a new sealed campaign, the first Sideways trial can be
fixed *before seeing evaluation data* as follows:

- `setup`: `within(6, upper_wick >= q70)` **and**
  `range_position_48` between `q50` and `q90` **and** `atr_pct` between `q25`
  and `q75`;
- `trigger`: `return_3 cross_above 0` on the current closed bar;
- `confirmation`: `flow_mean_6 >= q55` **and** `breadth_24 >= q50`;
- `invalidation`: `return_1 <= q10` **or** `shock_ratio >= q90`;
- fixed raw horizon: `72` bars.

The intended path is not “a large wick is bullish”; it is “a rejection occurred
recently, then price was accepted again with tradable absolute range and
supporting participation.” The campaign must include a pre-registered opposite
direction control (`upper_wick <= q30` with the same remaining graph) or reject
the directional story as unidentifiable. No threshold may be moved after seeing
the evaluation/holdout result.

## TRANSITION — rejection-to-reacceptance with absolute-volatility context

Economic story: a transition can briefly reject a higher auction, then recover
when the market accepts price back through the local range. A high upper wick
alone is not bullish; it must be followed by a causal reclaim and supported
flow/breadth while absolute ATR is in a tradable transition band. This is
different from the already-tested lower-wick/OI-flush and generic EMA/VWAP
recovery stories.

Declarative ingredients (to be expressed in a future proposal, not executed
here):

- setup: recent upper-wick rejection within the local range plus moderate
  `atr_pct` and non-extreme `shock_ratio`;
- trigger: `return_3` crosses above zero after the rejection window;
- confirmation: `close_location`, `flow_mean_6`, and `breadth_24` recover;
- invalidation: renewed lower-tail return or an upper-range shock without
  reacceptance;
- raw horizon: only an allowed 48/72/96-bar value, preregistered in advance.

Falsification: reject if the event is sparse, if upper-wick direction behaves
  like a generic volatility proxy, or if evaluation/rolling/cost/random evidence
  does not persist across BTC, ETH, and SOL.

### Pre-registered draft (not an intake)

For Transition, a separate first trial can be fixed as:

- `setup`: `within(12, upper_wick >= q70)` **and**
  `atr_pct` between `q25` and `q75` **and** `range_position_48 >= q50`;
- `trigger`: `return_6 cross_above 0` on the current closed bar;
- `confirmation`: `close_location >= q55`, `flow_mean_6 >= q55`, and
  `breadth_24 >= q50`;
- `invalidation`: `return_1 <= q10` **or** `shock_ratio >= q90`;
- fixed raw horizon: `96` bars.

The paired control must use the opposite wick sign (`upper_wick <= q30`) with
the same ATR/range/flow graph. A sparse event, a non-monotone sign comparison,
or failure of the evaluation, recent, cost, timing/random, and rolling checks
falsifies this mechanism. The two drafts are intentionally fixed; they are not
an invitation to search nearby quantiles.

## Maintainer intake checklist (not an experiment)

If and only if a maintainer publishes a new immutable campaign seal, the first
two intake records should preserve these exact questions without changing the
scope or thresholds:

| Intake label | Regime | Fixed question | Raw horizon |
|---|---|---|---:|
| `sideways_upper_wick_atr_acceptance_h72` | `SIDEWAYS_LOWVOL` | Does causal rejection→reacceptance, moderate `atr_pct`, range acceptance, and positive participation beat the frozen baseline? | 72 |
| `transition_upper_wick_atr_reacceptance_h96` | `TRANSITION` | Does the same event family, with the slower recovery trigger and explicit opposite-wick control, persist in transition? | 96 |

Both records must point to the new campaign's immutable source/code hashes and
the same BTC/ETH/SOL, 1h, 730-day window. The opposite-wick controls are paired
controls, not extra opportunities to pick the better sign after evaluation.
Neither label is a candidate, a metric, or a shadow permission until the
central `check → register → run → verify` path produces a receipt. The old
`failed_acceptance_reclaim`, barrier/ranker headlines, and all v2–v10 outputs
remain rejected diagnostic evidence and must not be used as a baseline for this
intake.

## Execution boundary

These hypotheses cannot be run in the current state. All usable campaign
budgets are consumed; the remaining v1 record is seal-invalid because its
archived `data.py` hash differs. A maintainer must create a new sealed campaign
with an explicit code/data snapshot before any proposal is registered. Until
then this note must remain `UNRUN` and must not be linked to a shadow bundle.
