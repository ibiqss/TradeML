# Enhanced Trader strategy layer v2

## Purpose

The current shadow runtime has a valid safety boundary and a useful research
lineage, but its strategy layer is too tightly coupled. The large
`RegimeShadowCandidateStrategy` adapter contains component identifiers,
signal predicates, exit metadata, candidate selection, and compatibility
dispatch in one class. That makes a reviewed bundle harder to evolve and makes
an implementation mismatch look like a registry or horizon problem.

This design keeps the existing approved bundles and paper/live safety gates,
while replacing the strategy implementation boundary incrementally.

## Target ownership

```text
StrategySpec + StrategyPlugin
        |
        v
SignalDecision  ---->  PortfolioAllocator  ---->  OrderIntent
        |                       |                      |
        +--> EvidenceSnapshot  +--> RiskDecision       +--> Paper/Testnet/Live
                |
                +--> ParityLedger / Dashboard
```

Each layer has one responsibility:

| Layer | Owns | Must not own |
| --- | --- | --- |
| Strategy plugin | causal setup/trigger/confirmation and invalidation | leverage, wallet sizing, exchange orders |
| Strategy spec | identity, input schema, timing and mechanism contract | runtime mutable state |
| Execution policy | entry, exit, fee/slippage and horizon semantics | signal discovery |
| Portfolio allocator | symbol/sleeve correlation, exposure and priority | rewriting a strategy signal |
| Risk engine | hard safety limits and kill switches | selecting a research edge |
| Broker/executor | paper/testnet/live fill behavior | changing strategy parameters |
| Evidence ledger | immutable decision, input and outcome records | promotion or deployment |

## Strategy plugin contract

The new strategy boundary should return a typed decision rather than a loose
`StrategyDecision` dictionary:

```python
class StrategyPlugin(Protocol):
    spec: StrategySpec

    def evaluate(self, context: StrategyContext) -> SignalDecision:
        ...
```

`StrategyContext` contains only completed, timestamped inputs:

- symbol and timeframe;
- last closed candle and causal feature snapshot;
- context freshness and source watermarks;
- current position/lifecycle state;
- immutable bundle identity.

`SignalDecision` must always contain:

- `decision_status`: `SIGNAL`, `NO_SIGNAL`, `BLOCKED_DATA`,
  `BLOCKED_REGIME`, `BLOCKED_LIFECYCLE`, or `ERROR`;
- `strategy_id` and `strategy_version`;
- `signal_time`, `setup_time`, and `entry_time` when a signal exists;
- `side`, if a signal exists;
- `reason_codes` suitable for aggregation;
- `required_inputs` and `observed_input_watermarks`;
- `evidence` containing the exact predicate values used;
- `feature_schema_hash` and `implementation_hash`.

The plugin does not calculate wallet size, leverage, exchange quantity, or
order placement. It may describe invalidation evidence, but the executable
stop/target/trailing policy is owned by the immutable execution profile.

## Bundle contract v2

An observation bundle should explicitly bind these objects:

```json
{
  "strategy_id": "sideways_long_sell_sweep_delay2",
  "strategy_version": "v2.0.0",
  "implementation_id": "builtin.sideways.lower_failed_auction",
  "implementation_hash": "sha256:...",
  "feature_schema_id": "research_context_v2",
  "feature_schema_hash": "sha256:...",
  "execution_profile_id": "closed_candle_next_open_fixed_horizon_1h_h12_v1",
  "portfolio_policy_id": "shadow_four_sleeve_default_v1",
  "research_run_id": "...",
  "live_execution_enabled": false
}
```

The runtime must refuse a bundle when the implementation, feature schema,
execution profile, or portfolio policy cannot be resolved exactly. It must
never infer an implementation from a candidate name or silently repair a
horizon suffix.

## Lifecycle states

Research quality and operational permission are separate dimensions:

```text
RESEARCH
  -> STRATEGY_APPROVED
  -> SHADOW_ELIGIBLE
  -> SHADOW_RUNNING
  -> SHADOW_VALIDATED
  -> LIVE_CANDIDATE
  -> LIVE_APPROVED
```

Any state can move to `PAUSED`, `REJECTED`, or `RESEARCH_MORE` without
changing the immutable research artifacts. `LIVE_APPROVED` additionally
requires the independent live approval manifest; it is never implied by
`SHADOW_VALIDATED`.

## Migration sequence

1. Add the typed contract and a registry-driven plugin resolver beside the
   current adapter.
2. Wrap one existing approved sleeve with the new interface and run golden
   replay tests against its current signal ledger.
3. Compare signal timestamps, side, evidence, entry timing, exit horizon and
   paper lifecycle. A mismatch blocks migration rather than being normalized.
4. Migrate the remaining approved sleeves one at a time.
5. Remove strategy predicates and exit metadata from the compatibility adapter
   only after all four sleeves pass the same replay/parity suite.
6. Keep the current bundles immutable; issue a new bundle version only when the
   implementation or execution semantics intentionally change.

## Required tests

Every plugin must have:

- schema and required-input tests;
- no-lookahead causality test;
- golden closed-candle replay test;
- shifted timing control report;
- paper lifecycle test for next-open entry and horizon exit;
- missing/stale context fail-closed test;
- implementation/feature hash mismatch test;
- multi-sleeve same-symbol isolation test;
- portfolio correlation and exposure test.

The approved strategy set is therefore not re-researched during this
migration. The migration proves that the new implementation produces the
same decisions and lifecycle under the existing reviewed contract.

## New strategy research lane

New strategies remain isolated from the approved shadow registry:

```text
idea -> complete blueprint -> mechanism review -> research run
     -> validation snapshot -> plugin contract test
     -> shadow candidate -> clean shadow cohort
```

No new strategy may change the approved runtime, live config, or registry by
filename convention. Promotion requires an explicit versioned bundle and
operator review.

