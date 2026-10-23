# Test matrix

| Suite | Boundary | Command |
|---|---|---|
| `smoke` | layout/Git inventory, research ownership/import boundaries, operator workflow contracts, dashboard API, entrypoint import | `./scripts/run_test_matrix.ps1 -Suite smoke` |
| `research` | raw adapters/engine/traces, LONG independent raw replay, immutable multi-gate reporting, WF/MC/control/portfolio helpers, data/features/contracts | `./scripts/run_test_matrix.ps1 -Suite research` |
| `runtime` | durable store, shadow persistence/parity, live safety and bridge | `./scripts/run_test_matrix.ps1 -Suite runtime` |
| `dashboard` | layout plus dashboard API/read model | `./scripts/run_test_matrix.ps1 -Suite dashboard` |
| `strategy` | strategy gates, independent replay/source checks, backtest audit and realism | `./scripts/run_test_matrix.ps1 -Suite strategy` |
| `governance` | research governance, pipeline contracts/debugging, causality and validation foundation | `./scripts/run_test_matrix.ps1 -Suite governance` |
| `mechanism` | mechanism pipeline, reference strategy, governance/pipeline contracts and validation foundation | `./scripts/run_test_matrix.ps1 -Suite mechanism` |
| `production` | code behind the running paper / live books (CROWD, K2C4, TREND_LONG): research core, causality, engine mechanics, data integrity, paper runtime, live executor and dry simulation, server backup (2026-10-19 audit) | `./scripts/run_test_matrix.ps1 -Suite production` |
| `all` | every test under `tests/` | `./scripts/run_test_matrix.ps1 -Suite all` |

Tests remain flat so pytest discovery and imports stay predictable. The matrix
is an operator map, not a second test source tree.

`test_execution_assumptions.py` is in research/runtime/governance. It centrally
checks the separately registered delayed5m stop model, paired mark/trade facts,
cash-timed funding,0/10/20/40bps synthetic raw-price controls, no fake MC count,
pre-registration train-only power/cost blocking and diagnostic DSR/BH/BY math.
This is software/model evidence, not empirical16-gate power or strategy PASS.

Passing helper/fixture tests is not evidence that an actual candidate passed
WF/MC/random/portfolio gates. Use `all` for complete repository regression;
curated suites must include every registered execution/reporting test module
in at least one relevant suite. The operator contract test checks that map.

`test_native_economic_reporting.py` is included in research and governance.
It checks hash-bound native portfolio prerequisite attempts, immutable parent
and unrelated-gate preservation, draft-profile non-application and explicit
zero-run Monte Carlo reporting when the registered MTM source is missing.
These are reporting regressions, not a sized/funded strategy acceptance run.

`test_research_layout_boundaries.py` verifies one module identity for old/new
imports, no historical lab dependency in raw execution, pure rule/feature
ownership and preserved gate calculation ASTs. Registered execution tests pin
the new `research/` source roster; a source-layout migration cannot reuse old
report hashes. `test_registered_long_independent_signal.py` checks independent
raw masks, context suppression, the real engine lifecycle/ledger, forged proof
rejection and unknown publication clocks. The reporting integration exercises
WF → independent signal → WF successors without overwriting earlier evidence.
`test_research_architecture_regressions.py` adds mixed WF/MC/raw-control chains,
unrelated-evidence rejection, recipe-to-identity binding, legacy identity
read-only behavior, fail-closed LONG rule vocabulary and mutable/sliced-frame
cache counterexamples. These tests are included in research and governance.

`pytest.ini` enforces strict marker names. `unit` is currently used by tests;
`integration` and `e2e` are declared for future classification and currently
collect zero tests. They should not be populated with placeholder markers.

`test_rule_program_pipeline.py` is in research/runtime/governance. It exercises
unseen LONG/SHORT identities through the same raw engine, all masks and schedule
collisions, a separate scalar oracle, central batch-gate reporting, immutable
control claims, exact release profile/parameters, durable closed-candle receipts,
EMA history guards and restart-safe funded observer publication/invalidation.
It also checks atomic receipt capture/frozen SQLite proof, fake receipt metadata,
predeclared study cutoff/full lifecycle runoff, CLI profile preservation and
new candidates whose names resemble legacy IDs. Names cannot select an engine.
These synthetic tests are infrastructure evidence, not a strategy PASS or proof
of real exchange fills/liquidation/depth capacity.

`test_rule_multi_position.py` is in research/runtime/governance. It covers
concurrent three-symbol legs, deterministic priority, pending reservations,
aggregate exposure/margin/stop-risk limits, shared-wallet funding/halts,
summed-maintenance liquidation, partial-fill ownership and profile tampering.
These are synthetic software tests, not a profitable strategy or shadow approval.

`test_rule_mixed_portfolio.py` is in research/runtime/governance. It covers
distinct raw programs and LONG/SHORT directions in one wallet, full component
masks and deterministic conflict ownership, funding debit stress without
inflating credits, post-close direction switches, immutable component hashes,
central raw trial/independent oracle/gate reporting, all control kinds and
restart-safe component lifecycle SQLite feedback. Common clock/exit/risk
contracts are explicit; differing policies and same-symbol hedging are not
silently normalized. Synthetic tests do not confer candidate acceptance.

`test_rule_no_selection.py` is in research/runtime/governance. It covers full
SIGNAL-absent/BLOCKED masks, strict JSON null/component ownership, native
registered decision traces, a separate scalar oracle, runtime no-signal behavior
and restart-safe SQLite publication. Old AS9 error receipts are not retried.

The staged CORE capability helpers are covered in research/governance by
`test_rule_primitives.py`, `test_rule_expression_graph.py`, `test_rule_lifecycle.py`,
`test_rule_lifecycle_contract.py` and `test_core_lifecycle_compatibility.py`.
Lifecycle/contract/shared-engine compatibility tests are also in runtime.
They compare synthetic past-only values and checkpoint/loss state with separate
oracles, actual engine stops/funding and restart. They do not establish v8
admission, a complete migrated strategy or candidate profitability.

`test_rule_lifecycle_program.py` is in research/runtime/governance. It checks
v3 syntax, central-versus-scalar whole masks, checkpoint history, version
isolation, exact funded-engine policy binding, and rejection of release/runtime
and even direct observer construction until that integration is complete.

`test_rule_signal_lifecycle.py` is in research/governance. It covers the v2
lifecycle (closed-signal exit and signal continuation): policy validation,
decision statuses for unknown/late signals, next-open exits in both exit modes,
reservation release and re-entry, continuation chains and caps, exit-before-
continuation, component ownership in one wallet, the safe codec/hash binding,
the 5m stop model, and the separate oracle's detection of altered decisions.
It also covers volatility-scaled stops and risk-budget sizing: clamps and the
notional cap, rejection on unknown volatility, the live protective level,
pending entries reserving their own stop distance, and oracle recomputation.
It further covers per-component horizons, component risk budgets and the
wallet net-exposure limit, hedged same-symbol books, take profit and scale-out
books. `test_rule_pipeline_capabilities.py` (research/governance) covers the
decision cadence, the portfolio-level hypothesis, linked legs (all-or-none
entry, same-open cancellation, joint exit), maker entries (fill, expiry, fee
reconciliation) and the causal rolling-ridge feature against its reference.
`test_portfolio_research_capabilities.py` (research/governance) covers the
blueprint-preregistered daily mark-to-market portfolio test (period rules,
UTC-day returns, one pooled decision, publication on the registered report
chain), the daily-Sharpe power plan (locked haircut, calibration days disjoint
from tested days) and the forward lockbox binding (window fixed by the source
registration time; program/profile/code drift rejected).

`test_rule_lifecycle_economic.py` and `test_rule_lifecycle_registered.py` are in
research/runtime/governance. They execute actual synthetic funded checkpoint
extensions, direction-signed position return, original receipt clocks, missing
or late measurements, entry-bar stops, cash-net closed losses and shared
component ownership. Policies/measurements roundtrip through the opt-in v3 safe
codec and hashes; forged rechecksummed metadata still fails the registered hash.
Every software control kind regenerates its lifecycle with extended-horizon
runoff. Timed close uses the actual candle close, not the next open. Native v8
registration, prior claim, source-isolated worker, ledger, separate whole-bar
checkpoint oracle and closed-outcome causality share one governed report.
These are synthetic software facts, not CORE profitability or shadow admission.

`test_core_migration_recipe.py` is in research/governance. It compares all
migrated component features to separate scalar expressions, and the original
frozen equations/masks on a warmed synthetic path. Missing OI deliberately
blocks where the legacy exclusion was permissive. This is neither historical
profit nor point-in-time acceptance. V3 optional-context/coalesce regressions
also live in the existing market-context/primitive suites.

`test_observed_rule_execution.py` is in research/runtime/governance. It adds
observed event-clock LONG/SHORT fills, partial protection/exit, funding quantity,
dated tier continuity/liquidation fees, stale/deadline rejection, collector
SQLite content checks, registered raw execution/control replay, observer full
lifecycle snapshots and deleted-event rejection, worker restart/dedup/denied
admission/release drift. All market facts are synthetic SOFTWARE fixtures;
passing them neither creates an alpha candidate nor attests provider authenticity.
