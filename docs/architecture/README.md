# Architecture

The current registered rule path is:

```text
Complete program + data/time + profile + preregistered plan
  -> Registration -> durable TrialReceipt -> raw decisions / execution / wallet
  -> immutable report + controls + central scientific gates
  -> ResearchRun / Manifest / ValidationSnapshot -> admitted ShadowBundle
  -> source-pinned rule worker -> decision/order/fill/position/exit SQLite
  -> frozen forward-window snapshot -> new governance feedback report
```

Every required historical check and runtime safety must pass before the
admitted bundle boundary. Failed/missing checks produce SHADOW_PAUSED. The
dashboard is read-only; live approval and server activation are separate
boundaries, not consequences of a research or shadow status.

See [PROJECT_STRUCTURE](../../PROJECT_STRUCTURE.md) for source ownership and
[DECLARATIVE_PIPELINE](../DECLARATIVE_PIPELINE.md) for current capabilities.
V2 financial profiles permit bounded simultaneous symbol positions in one
wallet, with reservations and aggregate funding/maintenance/risk. V6 composes
different raw programs and directions under common registered clock/exit/risk
policies, retaining component masks and deterministic conflict suppression.
The basket needs its own registration and all gates; individual PASS does not
transfer. Same-symbol hedging and different component clocks/exits are not
supported by this extension.

[Three-reference shadow contract](three_reference_shadow_contract.md) is a
historical migration document for retired candidates, not the current operator
workflow. Use [RULE_PIPELINE_RUNBOOK](../RULE_PIPELINE_RUNBOOK.md) for new runs.
