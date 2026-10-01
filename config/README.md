# Runtime configuration

Configuration is policy, not research output:

- `pipeline_freeze.json` — research/shadow freeze and safety boundary
- `live_approval.json` — independent live eligibility/approval state
- `risk.yaml`, `settings.yaml` — runtime defaults

Research code must not write active/live configuration files. Changes to the
freeze or approval files should be explicit, reviewed and visible in the audit
trail.

`strategy.research_paper_risk_budget_pct` is an explicit shadow/research
wallet-risk fraction. The current incubation profile is `0.05` (5%); it is
not the leverage setting and it does not enable live execution. A risk-sized
bundle may override it only with its own validated `risk_budget_pct`.
The versioned profile definition is
`analysis/strategy_factory/risk_profiles/shadow_10x_risk5.json`; it caps
leverage at 10x and requires a causal protective stop before a paper fill.
The paper wallet also fail-closes at the explicit
`research_paper_max_drawdown_pct` circuit breaker (currently 10%) and records
the halt in the durable state/ledger.
