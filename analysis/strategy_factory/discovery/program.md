# Enhanced Trader discovery program

This is the project-specific equivalent of an autoresearch `program.md`.
It governs proposal generation; it is not permission to edit the evaluator,
feature registry, blueprint registry, shadow bundle, or live configuration.

## Objective

Find a new, causal 1h market mechanism on BTCUSDT, ETHUSDT, and SOLUSDT over
the frozen recent data snapshot. Optimize for cost-adjusted evidence and
out-of-sample stability, not raw backtest return or proposal count.

## Discovery contract

- Every proposal must describe an economic mechanism, observable event,
  state transition, expected forward behavior, falsification test, and kill
  criteria.
- A feature is new only when it adds a new observable, state transition,
  relationship, mechanism graph, or reviewed data contract. Renaming a
  feature, changing a threshold, or changing a lookback is a refinement, not
  alpha discovery.
- The primary signal is computed on a closed 1h candle and is executed at the
  next 1h open in the canonical evaluator. The 5m dataset is downstream only
  for execution timing and parity; it cannot alter the 1h signal.
- All proposals are symmetric long/short unless the mechanism itself
  falsifies one side. BTC, ETH, and SOL must be evaluated pooled and per coin.
- Funding, basis, OI, flow, order-book, liquidation, and cross-coin context
  are conditioning evidence. They are not automatically causal triggers.
- Every proposal must include negative evidence and a shifted/matched/random
  control plan. A failed proposal is retained as research memory.

## Fixed campaign budget

The first campaign is at most 12 proposal intakes, 2 refinements, and 3 new
feature templates. The campaign fingerprint, data snapshot, evaluator
contract, cost model, execution profile, feature registry, and split manifest
are immutable for the campaign. Once the budget or holdout policy is sealed,
the agent cannot expand it from inside the discovery loop.

## Allowed actions

The agent may create declarative JSON proposal files inside the quarantine
proposal directory and run proposal validation/intake. It may read existing
research reports, negative-evidence records, feature metadata, and council
feedback to avoid repeating dead ends.

The agent may not:

- write `blueprints/*.json`, candidates, approved strategies, active registry,
  shadow pointers, or live configuration;
- change evaluator code, cost assumptions, validation gates, holdout dates, or
  risk limits to rescue a weak proposal;
- use future labels, centered windows, backfilled context, or lower-timeframe
  data in the 1h signal;
- call exchange or live execution code.

## Cycle memory

At the end of a cycle, retain the proposal content hash, semantic signature,
campaign fingerprint, source hashes, rejection reason, and any diagnostic or
negative-evidence artifact. The next cycle may refine a surviving mechanism or
propose a genuinely distinct graph; it must not silently overwrite prior
evidence.

## Promotion boundary

Proposal intake is not research quality, shadow eligibility, or live
promotion. A surviving proposal must later pass mechanism review, canonical
backtest, immutable holdout, and 1h/5m parity through separately authorized
adapters before it can even be considered for shadow observation.
