# New mechanism campaign request — maintainer seal only

This is a handoff checklist, not a campaign and not an executable plan. The
mechanism agent cannot create or reset a seal. It exists so the next run is
registered once, with a clean provenance boundary.

## Required immutable decisions

- New campaign identifier chosen by the maintainer; do not reuse `v1`–`v10`.
- Scope remains `SIDEWAYS_LOWVOL` and `TRANSITION`, `LONG`, BTC/ETH/SOL,
  1h, `2024-08-22T09:00Z` through `2026-08-22T09:00Z`.
- Existing `LONG_FROZEN_CORE_69K` is the comparison ledger only; it is not a
  label source and is not silently rewritten.
- Holdout is already seen and must remain marked as such. No threshold or sign
  may be selected from it.
- The maintainer chooses a finite trial budget and records it before any
  proposal is accepted. Paired opposite-direction controls count as planned
  trials, not free diagnostics.
- Current source, data, feature definitions, execution profile, and catalog
  hashes are captured in the registration. Any drift creates a new version.

## First executable intake

Register the fixed Sideways A graph from
`missing_long_regime_mechanism_handoff_20260907.md` together with its
opposite-wick control. It is the only one of the four graphs expressible in
the current DSL without adding a capability. The proposal must retain:

- causal `upper_wick` rejection → later acceptance;
- train-only `atr_pct` q25–q75 band and fixed range band;
- `return_3` cross-above trigger with flow/breadth confirmation;
- fixed H72, next-open entry, and explicit shock/return invalidation.

Do not turn this into a nearby quantile grid. If the paired sign is required,
pre-register it before evaluation and report both sides.

## Capability-gated intake

Transition B (premium dislocation → residual repair), Sideways C (perp flush →
spot absorption), and Transition D (liquidation reset → recovery) require
maintainer-level data/feature contracts first. Each contract must specify
publication lag, point-in-time availability, stale/missing blocking, symbol
coverage, and an independent control. Until those hashes and tests exist,
their state remains `CAPABILITY_REQUIRED` or `NEEDS_DATA`; no proxy feature is
allowed.

## Registration and execution boundary

After the seal exists, the normal order is:

```text
proposal JSON → check → registered plan → run → validate → verify
```

Every error consumes the declared budget and remains in the immutable record.
Only a receipt-linked report may provide metrics. No report from the prior
campaigns, no legacy headline, and no manually copied number may be used as a
new baseline or shadow bundle.

## Acceptance questions

The run must separately answer, for each regime and coin:

1. Does the mechanism add evaluation expectancy over the frozen reference?
2. Does the sign beat its paired control and shifted/random timing controls?
3. Does the effect persist in recent data, rolling folds, and conservative cost
   stress without a single-symbol/top-trade concentration?
4. If context is missing or stale, is the event blocked rather than imputed?

A positive answer is still `RESEARCH_MORE` until the full registered evidence
contract is present. No mechanism is shadow/live-ready from this handoff alone.
