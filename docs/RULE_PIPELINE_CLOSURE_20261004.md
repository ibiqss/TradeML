# Generic research → shadow closure, 2026-10-04

This is software infrastructure verification, not alpha research, strategy
acceptance, a server deployment, or live authorization. Work stayed in this
chat. No subagent chats, active strategy, historical identity/receipt rewrite,
freeze removal, commit or push was performed.

## The three outstanding capabilities

1. **Observed book execution:** the existing funded Backtrader broker now has
   an explicit event mode. Hourly raw decisions remain hourly; latency, depth,
   partial fills, immediate protection, entry expiry and reduce-only exits use
   observed clocks. Historical books must match a concrete registered collector
   SQLite snapshot. Stale/gapped/changed/metadata-only evidence cannot certify
   comparable execution. Event marks are checked against source-hour mark bars.
2. **Dated maintenance/liquidation:** contiguous notional tiers, deductions,
   cross-wallet MTM, margin/exposure/maintenance limits and liquidation fees are
   computed. Funding uses the then-open quantity; same-time settlement precedes
   entries/exits. Risk breaches halt the conservative event model permanently.
3. **Generic observation bridge:** `live_trading.rule_worker` verifies the
   admitted bundle/source closure/freeze each cycle, takes the existing owner
   lease, reads a consistent collector snapshot and drives the SAME engine.
   Frozen filters/tiers come from registration artifacts, not arbitrary runtime
   JSON. Every decision/order/partial fill/closed position has a durable common
   identity. Restart publication is idempotent; missed forward hours require
   reconciliation and never open retrospective entries.

Registered stress paths also stress displayed liquidity. Calendar-block MC
transports synchronized raw prices, marks, receipts, books/quantities and funding,
then recomputes signals and the full continuous lifecycle. Admission requires
positive terminal p05 and bounded p95 DD. Forward duration and >=80 closed-trade
threshold are preregistered and hashed into operational parameters; activation
fixes the start/end, and original exits run through a bounded runoff. Completed
window, minimum-trade shortfall and unfinished lifecycle are separate facts.

`RuleEconomicObserver.snapshot(new_path)` publishes a non-overwriting committed
SQLite backup without a missing WAL sidecar. Central `research_governance
rule-forward` authenticates historical authority and recomputes the full
SQLite/decision/order/fill/trade/wallet content before immutable JSON/Markdown
feedback publication. It preserves all historical checks and cannot grant live.

## Final regression evidence

All production-source edits were finished before the final runs below.

| Group | Passed | Skipped | Evidence under `.test_artifacts/` |
|---|---:|---:|---|
| Event execution, observer/worker, economic engine, collector/store, runtime and safety | 129 | 0 | `observed_runtime_release_final_v4_20261004.xml` |
| Full generic pipeline, exhaustive two partitions | 61 | 0 | `rule_pipeline_release_final_v4_a_20261004.xml`, `rule_pipeline_release_final_v4_b_20261004.xml` |
| Governance, contracts, mechanism boundary, false-PASS regressions, candle readiness/bridge and source-layout boundaries | 258 | 1 | `rule_governance_release_final_v4_20261004.xml` |
| **Total** | **448** | **1** | **No failures/errors in these final runs** |

Compile checks and whitespace checks passed. Earlier failed/interrupted test
outputs were retained, not removed to conceal failures. Tests found and closed
WAL snapshot deserialization and stale-quote entry-expiry bugs. A source-pin
guard also rejected a test registration after code changed during that earlier
run; the final runs use a fixed source set. The skip is platform-dependent.
Dependency deprecation warnings remain; green tests do not prove the entire
repository has zero possible defects.

## Honest completion boundary

Current capabilities are `rule_program_economic_v4` and
`rule_program_release_v4`. Old registrations/receipts are never silently upgraded.
The supported fixed-rule **1h OHLCV** domain is candidate-independent, not an
arbitrary-language executor. Context joins, trained models, dynamic/TP exits,
other cadences and multiple concurrent positions require maintained capability
extensions. Unsupported proposals stop explicitly, not in a separate lab.

Observed-book replay is a **conditional execution model**, not a guarantee of
actual exchange fills, queue priority, hidden liquidity or market impact. Latency,
fees, depth replenishment and event sampling assumptions remain explicit. Real
historical receipt/book/mark/funding/filter/tier data are prerequisites; hourly
two-year OHLCV cannot manufacture missing historical book observations. Missing
facts remain visible NOT_VALIDATED/NON_COMPARABLE, even though code now exists.

The freeze is still `FROZEN_STRATEGY_RETIREMENT`; both `allow_new_shadow_signals`
and `allow_live_orders` remain false. A new candidate needs all 16 historical
checks PASS, exact runtime safety and explicit activation authorization. Forward
feedback is not automatic live promotion. New mechanism discovery was not run.

Operating sequence: [RULE_PIPELINE_RUNBOOK](RULE_PIPELINE_RUNBOOK.md).
Schemas/assumptions: [DECLARATIVE_PIPELINE](DECLARATIVE_PIPELINE.md).
