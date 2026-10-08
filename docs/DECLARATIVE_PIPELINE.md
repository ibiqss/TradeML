# Candidate-independent rule capability

This is infrastructure, not a new alpha proposal, strategy acceptance, server
release, or removal of the local freeze. The example program is syntax only.
Operator sequence and honest completion boundary: [RULE_PIPELINE_RUNBOOK](RULE_PIPELINE_RUNBOOK.md).
Economic assumptions, new delayed5m **diagnostic-only** stop support, costs,
power planning and unresolved data/control boundaries:
[EXECUTION_ASSUMPTIONS](EXECUTION_ASSUMPTIONS.md). None grants shadow admission.

## Executable definition

`research/strategies/rule_program.py` interprets a bounded, versioned JSON
program. Candidate/family/version names do not select signal equations. LONG
and SHORT use the same interpreter and existing funded Backtrader lifecycle.
No Python from a proposal, arbitrary imports, prepared trades, or ad-hoc engine.

The supported v1 capability is hourly raw OHLCV; past-only lags/differences,
returns, rolling aggregates, EMA, arithmetic, comparisons/crosses, boolean and
historical-window rules; setup/trigger/confirmation/invalidation; next-available
hourly-open entry, fixed horizon, fixed margin/leverage, protective mark stop,
actual timestamped funding, common-wallet risk and dated quantity/price filters.
V2 financial profiles permit a preregistered number of concurrent positions
across the synchronized symbol universe, with one net position per symbol.
Unfilled entry orders reserve slots, margin, costs, exposure and planned stop
risk before another leg is admitted. Funding/partial fills/protective exits are
owned per symbol; drawdown, maintenance and liquidation use one shared wallet.
This is an explicit execution capability, not support for every conceivable mechanism.
Registered market-context joins are maintained in v7 / program v2; see
[MARKET_CONTEXT_V7](MARKET_CONTEXT_V7.md) for exact sources, clocks and limitations.
Fixed hourly price regimes are derived on each source asset's native history,
before the context join: [REGIME_LABELS_V1](REGIME_LABELS_V1.md). This adds context,
not a fitted regime model or an approved strategy.
Trained models, dynamic/TP exits, other bar cadences, and other
portfolio constraints and same-symbol hedging require maintained capability
extensions and new versions. A simple program declares one LONG or SHORT
side. A registered rule portfolio may compose different raw programs/directions
under the shared wallet and explicit deterministic conflict policy below.
They fail `CAPABILITY_REQUIRED`; no mechanism-specific lab is created.

## Mixed rule portfolio

`tradebotu_rule_portfolio_v1` has exact fields `schema_version`, `side="MIXED"`,
`timeframe`, `fields`, `entry`, `exit`, `components`, `component_priority` and
`conflict_policy="registered_component_priority_one_net_position"`.
The bounded roster contains 1..24 components. Each has exact `component_id`,
`candidate_id`, `candidate_version`, `symbols`, `program` (a complete raw-rule
v1 definition) and `program_hash` (its canonical JSON SHA-256). Component IDs
and candidate/version pairs must be unique. Priority lists every component
exactly once; the union of component symbols equals the registered scope.

Components explicitly share the portfolio's fields, 1h timeframe, entry clock
and fixed timed-exit contract. Financial sizing/mark stop/limits are the common
v2 profile. Different clocks/exits cannot be silently normalized: author a new
explicit definition/version or request a maintained capability extension.
Coin-specific and cross-coin raw signal rules may differ, including direction.
LONG/SHORT opportunities on the same coin compete by registered component
priority; no simultaneous hedge, opposite-netting fill or future-PnL selection.
Missing required component data blocks that symbol rather than hiding an
unknown high-priority signal behind a lower-priority trade.

The portfolio is a new candidate with its own registration, budget, identity
and all 16 gates. Prior component approvals/profits are not joint acceptance.
Every component SIGNAL/NO_SIGNAL/BLOCKED mask and conflict suppression survives
in the raw trace and observer decision record. Accepted order/fill/trade rows
carry component ID, candidate/version, executable hash and actual direction.
The separate scalar oracle checks every component and priority selection.
Random controls randomize each raw component before conflict arbitration;
timing/stress/forward/joint raw-calendar MC retain the same funded wallet.
Funding stress multiplies only actual debit cashflows, never credits based on
a fictitious single basket direction. Source/definition drift requires a new
registration; the observer cannot restart with a different component roster.

## Financial portfolio contract

`fixed_margin_mark_stop_cash_funding_v2` diagnostic profiles and operational
`registered_rule_execution_profile_v2` profiles add exactly `max_positions`,
`max_positions_per_symbol` (currently exactly 1), and `max_open_stop_risk_pct`.
The first is an integer from 1 through the registered symbol count. The last
is a positive, finite percentage of current shared equity; it includes
mark-to-stop distance plus declared closing costs/reserve, not a guaranteed
maximum loss under gaps or stale execution. Runtime admission preserves the
existing 5% aggregate planned-stop-risk / 20x leverage boundary.

The maintainer explicitly authors a new profile, e.g.
`create_profile(economic_profile, program, new_id, max_positions=3,
max_open_stop_risk_pct=5.0)`. These are syntax examples, not approved risk settings.
Margins and gross exposure are aggregate, including pending entry remainders;
same-time contention uses immutable `symbol_priority`. Liquidation compares
shared equity to SUMMED dated maintenance plus declared liquidation costs;
a triggered cross-wallet liquidation flattens every leg as quotes permit.
Missing liquidity/deadline violations remain non-comparable, not fictitious fills.
V1 bytes/hashes keep their single-position semantics. New fields cannot be
smuggled into a v1 profile; old reports/receipts are never rehashed/upgraded.

## Registration and execution

Author a complete research blueprint and v2 base plan; pin OHLCV, mark, funding,
catalog, baseline, program and economic profile inputs. The economic profile
uses `fixed_margin_mark_stop_cash_funding_v1` for diagnostics. For an exact
operational contract, `research.execution.rule_release.create_profile` authors
a **new** `registered_rule_execution_profile_v2` before registration.
`RuleExecutionProfile.to_dict()` preserves its bytes/fields/hash semantics; no
legacy `ExecutionProfile` conversion or old receipt upgrade is permitted.
The binder derives one complete entry/exit/risk/portfolio/data/execution policy
object, used unchanged as the trial parameters and `ResearchRun` parameters.
Identity is derived without inserting itself into its own parameter hash.
The registered parameters also pin the complete `runtime_source_hashes`
dependency roster, including clock/fetch/adapter helpers. Admission cannot be
reused after a helper changes merely because the six top-level role files
match. Runtime checks the complete roster before inference/replay and rejects
in-memory program/contract changes. An operational observer requires these
expected pins before it creates state; diagnostic current-code replay is separate.

OHLCV v1 adapter versions are `rule_program_economic_v6` and
`rule_program_release_v6`; context program/portfolio v2 uses the corresponding
`v7` versions. Maximum label horizon includes fixed holding time,
entry latency and the possible missed-open receipt delay. Purge must cover
that complete horizon; binding does not silently change the caller's split.

`analysis.strategy_factory.rule_plan.bind_rule_plan` binds the program/profile,
captures executable code, defines a fixed trial roster and constructs identity.
It refuses an existing registered experiment. The caller must supply correct
scope, exposure/family history, hypothesis, split and purge. It does not search,
register, or replace historical catalog identities. A single frozen program is
not train-time parameter optimization or model refit.

`lock_rule_controls` adds the immutable random/timing/stress/MC case roster
**before** registration. Defaults are 1000 random and 1000 MC paths; smaller
counts are diagnostic/test counts, never full gate success.

Central CLI, from the persistent project virtual environment:

```text
python -m analysis.strategy_factory.research_governance bind-rule <binding_request.json>
python -m analysis.strategy_factory.research_governance rule-lock-controls <control_lock_request.json>
python -m analysis.strategy_factory.research_governance rule-preflight <bound_plan.json>
python -m analysis.strategy_factory.research_governance register <bound_plan.json>
python -m analysis.strategy_factory.research_governance execute <execute_request.json>
python -m analysis.strategy_factory.registered_trial_reporting <execute_request.json>
python -m analysis.strategy_factory.registered_trial_reporting --independent <source_report_request.json>
python -m analysis.strategy_factory.research_governance rule-controls <source_report_request.json>
python -m analysis.strategy_factory.research_governance rule-gates <gate_request.json>
```

Binding request has exactly `plan`, `program_artifact`, `profile_artifact`.
Control-lock request has exactly `plan` (the bound plan), `random_runs`,
`monte_carlo_runs`; use 1000 each for eventual scientific admission. Both
commands print a new plan object for saving under a new path, not a registration
or an in-place edit. Register the final locked plan, not the intermediate output.
Execute request has `registration={path,sha256}` and `trial_id`.
Source-report request has `source_report={path,sha256}`.
Gate request has `source_report={path,sha256}` and
`controls_artifact={path,sha256}` (or null when controls have not run).
All market reads/execution follow durable trial claims. Workers execute captured
first-party code. Every control has a durable, protocol/selected-result-bound
slot before computation; interruption/error consumes it. Immutable results are
reused on restart. Existing registration, claims, seals, and reports stay intact.
Control slots are keyed by the selected raw result, not a mutable parent report
hash. Adding evidence to a report cannot reopen a failed/interrupted slot or
create another validation budget. Whole-assessment and per-slot locks protect
concurrent requests; reused assessments are content-recomputed before return.
Observed historical receipts later than that raw trial's claim are rejected;
future observation is a separate preregistered forward-capture workflow.

## Time, decisions and cohorts

`data/decision_schedule.py` is the shared observed-receipt hourly entry clock:
decision availability cannot precede close; a receipt after close misses that
open and schedules the next one, plus declared latency. Past out-of-order
backfills block decisions until their data is available. Missing/stale inputs
cannot create a signal. No backward fill at a missed open.

Legacy nominal-close contracts remain separate/readable. The new trace contains
every source candle's SIGNAL/NO_SIGNAL/BLOCKED decision and reason, original
source ownership, scheduled entry, collision suppression and engine decision.
Trade rows retain original source signal times and actual availability.

`continuous_wallet_signal_cohorts_v1` does not reset positions/wallet at report
boundaries. Only outcomes available within train enter selection. Train-crossing
and purge-gap trades remain in the full immutable ledger/wallet but outside
headline train/evaluation cohorts; reconciliation reports their excluded count.
Train diagnostics are separate from OOS headlines. These semantics are new and
explicit, not applied retrospectively to old strict-gap reports.

Continuous signals can otherwise leave a final position/order unfinished. A
maintainer may explicitly preregister `execution.study_window` with exactly
`schema_version=closed_lifecycle_study_v1` and an aware UTC/hour-aligned
`signal_end`. It must follow evaluation start and leave maximum label horizon
plus one execution candle before scope end. Raw decisions remain unchanged;
post-cutoff signals are marked `preregistered_lifecycle_runoff`, not deleted.
Existing positions exit through their original stops/time/risk rules on the
remaining raw data. Controls cannot reopen that window. This is a finite-study
measurement boundary, not a new runtime exit or a forced synthetic final fill.
Without it, unfinished lifecycle evidence remains NON_COMPARABLE. Binding never
chooses a favorable cutoff from outcomes or rewrites an old registration.

## Computation versus acceptance

The separately implemented scalar/numpy oracle compares **every** true/false/
blocked mask, including warm-up and observed receipt gating. Typed proof is
recomputed by the existing governance validator; arbitrary JSON + hash cannot
be an independent-signal PASS. Same-interpreter execution replay authenticates
artifacts but is not independent signal evidence.

Generic controls compute fixed-rule forward (zero model refits), random raw
signal placements through the real lifecycle, latency, S1–S4 cost/funding
stress, and joint weekly phase-locked MC. MC rebases raw price/mark blocks,
recomputes the program, preserves settlement offsets, and reexecutes one wallet
without resetting orders/stops at joins. OOS controls are explicit counterfactual
cohorts, not silently substituted for canonical whole-ledger results. Exact
claims/results, numerical comparisons, errors and readable Markdown are retained.
Control cohort ownership is the **original observed source availability**, not
the transported engine owner's candle-close label. Runoff includes base entry
latency plus the worst additional timing delay and full exit horizon.

**The control artifacts alone are not scientific gate PASS artifacts.**
`rule-gates` publishes a typed, immutable batch successor in the same report
chain. Governance reexecutes selected raw inputs, every completed control and
the separate causal-prefix oracle; it verifies each durable control claim and
recomputes measurements/statuses. Missing/failed/interrupted cases cannot be
hidden by a summary. Canonical metrics stay unchanged. Fixed-rule forward
admission uses preregistered calendar folds of the canonical continuous wallet,
not the counterfactual control wallet; it records zero fitted models/refits and
excludes outcomes unavailable by each fold's end. It is not model walk-forward.

All 16 gate slots carry explicit measurements/reasons. Cost/portfolio admission
requires `observed_depth_mark_events_v1`, not hourly OHLC alone. The maintained
`ObservedEventBroker` extends the SAME funded Backtrader broker; hourly signal
clocks stay hourly while fills, partial quantities, funding and liquidation use
observed-event clocks. Positive simulation results are conditional on the
declared latency/TTL/quote-age/mark-age/depth/rule assumptions, not proof of
real exchange execution. Preflight validity is not candidate admission.

An event-mode profile adds exactly `event_execution`: bounded integer
`latency_ms`, `entry_ttl_ms`, `exit_ttl_ms`, `max_quote_age_ms`, `max_mark_age_ms`,
`max_observation_gap_ms`, and finite `liquidation_fee_bps`. New immutable versions
are required; old profiles/receipts are never converted. Register separate
`observed_execution_events`, `observed_market_capture` (collector SQLite),
`historical_exchange_rules`, and `historical_maintenance_tiers` inputs. Every
book/mark/receipt must equal the concrete collector snapshot; metadata JSON,
missing/changed events and post-claim historical receipts are rejected.

Before binding an event release, explicitly preregister
`execution.forward_observation_policy` with exactly
`schema_version=registered_rule_forward_window_v1`, integer `duration_hours`
(1..8784), and `minimum_closed_trades` (at least 80). The same policy is hashed
into operational parameters. Worker activation starts at the next hourly
boundary and durably fixes the end; restarting cannot choose another window.
Signal generation stops at that declared measurement end; original stops/time
exits run through the declared full-horizon runoff, never a synthetic forced
last close. Feedback distinguishes progress, completed window, minimum-trade
shortfall and unfinished lifecycle. A completed window is NOT a quality PASS.

Captured full or top-only books are swept conservatively without inventing
deeper liquidity. Partial entries are protected before the next event, unfilled
entry remainder expires on an independent timer, exits remain reduce-only, and
missed exit deadlines/coverage gaps prohibit comparable evidence. Funding at
an equal timestamp precedes entries/exits and uses the then-open quantity.
Dated contiguous notional tiers use maintenance deductions and cross-wallet
MTM; liquidation precedes voluntary stop execution and includes a declared fee.
Risk breaches permanently halt this conservative event mode. MC transports the
joint raw/mark/book/depth/receipt/funding calendar blocks, rebases prices and
inverse-scales quantities to preserve captured notional liquidity, then runs
the same lifecycle. MC acceptance also requires positive terminal p05, not just
bounded p95 DD. Stress paths reduce displayed capacity as well as stressing
fees/residual slippage/funding/latency. All this is MODEL validation.

Hourly OHLC/mark bars cannot prove intrabar quote ordering, observed partial
fills/depth capacity, or historical tier/liquidation execution. Funding completeness
needs a real expected-settlement schedule; never assume perpetual eight-hour
settlements. Sparse funding records are actual cash events, not completeness proof.
The optional per-symbol `funding_schedule` input has schema
`funding_settlement_schedule_v1`, exact symbol/start/end, ordered aware
`settlements`, and a `source_artifact` pinned separately as
`funding_schedule_source`. The validator checks its provider's actual date
roster and every cash event, including rate and settlement mark price. The
separate provider source has exactly `schema_version=registered_funding_cash_records_v1`,
`symbol`, `start`, `end`, and ordered `events` containing `timestamp`,
`funding_rate`, `mark_price`. An empty capture remains NOT_VALIDATED. A second
date-only metadata list is rejected; neither it nor a guessed frequency is
proof. This verifies captured content integrity, not provider authenticity.
Missing facts/unsupported admission methods remain NOT_VALIDATED/NON_COMPARABLE
or CAPABILITY_REQUIRED. Do not manufacture observations or copy old PASSs.

## Runtime boundary

`live_trading/strategies/declarative.py` shares the raw interpreter and verifies
program/identity/side/scope and candle receipt hashes. Its factory requires a
fully verified admitted bundle, unfrozen pipeline and `no_trade` primary. It
does not promote orders. Raw inference capability alone does not certify the
generic funded wallet, stop/funding fills, restart/idempotency or release parity.

The generic-configured fetcher appends actual local closed-candle receipts and
raw snapshot revisions to `data/candle_observation_store.py`'s SQLite store.
Partial websocket messages never certify a final candle. Identical refreshes
preserve first receipt across restart; corrections append rather than rewrite.
This is future observation provenance, not fabricated historical receipt data.
An `available_at` column alone remains `unverified-declared-times` and cannot
produce a point-in-time PASS. A raw OHLCV reference may pin `receipt_artifact`
(`path`, `sha256`), separately registered as `observed_closed_candle_receipts`
for the same symbol. The actual collector SQLite snapshot must cover every raw
revision, hash and post-close receipt; metadata JSON is rejected. Use
`CandleObservationStore.snapshot(new_path)` to freeze committed records without
overwriting a previous snapshot. Do not register the still-changing collector
database. Capture batches are atomic; a malformed member rolls back the batch.
These checks establish captured-record integrity, not external cryptographic
attestation of the exchange or retroactive proof for uncaptured history.
Finite feature windows require complete warmup. Recursive EMA requires the
entire explicitly anchored history; a truncated runtime buffer blocks instead
of silently reseeding. Generic program references resolve through the frozen
manifest, including collision-renamed files, not mutable source basenames.

`live_trading/core/rule_observer.py` exposes a candidate-independent funded
conformance observer over complete synchronized raw/receipt/mark/funding facts.
It invokes the exact research engine, persists facts/checkpoints/trade IDs,
deduplicates restart publication, and permanently invalidates consumed evidence
when a correction/late settlement would change past decisions. It never places
orders or grants admission. This is **conditional hourly financial conformance**,
not observed exchange fill parity. Legacy paper sizing/wallet code rejects the
new financial profile instead of silently substituting its own 100-USDT wallet.
`live_trading/rule_worker.py` now connects an admitted frozen bundle to a
consistent public-market SQLite snapshot and this observer. It requires an
unfrozen pipeline and all gate/safety permission at startup and each cycle;
it has no order client. Exchange filters/tiers resolve only from the frozen
registration's immutable artifacts, never an arbitrary runtime JSON. A durable
owner lease prevents double writers. Startup seed decisions cannot open
retrospective positions; missed forward hours require reconciliation. Decision,
order, partial fill and closed-position events share an identity and survive
restart. This is delayed closed-hour FORWARD CONDITIONAL BOOK REPLAY, not an
exchange emulator guaranteeing actual fill ordering/queue priority.

The existing public collector has an explicit `--rule-capture` opt-in for
durable top-book/previously received mark snapshots. Top-only capacity remains
top-only; no secret/order endpoint is added. The worker can project sampled
mark OHLC from observed marks when no mark-kline source exists; event stops,
liquidation and MTM still use captured event marks, not guessed extrema.
Neither collector opt-in nor worker deployment/activation was performed here.

`RuleEconomicObserver.snapshot(new_path)` freezes committed SQLite without
overwriting. Central governance `rule-forward` takes `source_report` and
`observer_snapshot` refs and reexecutes the entire raw/decision/order/fill/ledger
chain. Missing/deleted events or modified wallets cannot pass. The immutable
feedback JSON and Markdown preserve all historical checks; no live permission
or historical gate upgrade follows from forward publication.

The existing `research_orchestrator` packaging CLI recognizes the exact
registered financial profile from the unchanged parameters. It requires the
governed `--protocol-report`, rejects a diagnostic-to-operational conversion,
and does not instantiate the old default profile for generic rules. Its generic
scope defaults to `registered`; `--scope`, `--timeframe` and any explicitly
supplied `--horizon-bars` cannot contradict the registration. A candidate name
resembling `MECH_LONG_` does not invoke the old v1 campaign verifier for a v2
report. Unresolved gates still produce only an auditable SHADOW_PAUSED artifact.
Generic CLI metrics/gates come solely from that verified report; external
metrics/gate JSON overrides are rejected. The CLI does not invent a runtime
safety certificate: safety is recomputed from exact runtime source pins,
the event-mode financial profile, bounded risk, protective mark stop, no-live
policy and data-blocking policies. Unresolved checks still pause. Paused/expired
outputs never change the admitted-release latest pointer, even when requested.

Regression coverage: `tests/test_rule_program_pipeline.py` and
`tests/test_observed_rule_execution.py`, `tests/test_market_context_pipeline.py` plus research,
governance and runtime matrices. Passing tests are software evidence, not alpha.

## Staged CORE lifecycle maintenance (2026-10-06)

Program/portfolio v3 explicitly opts into adapter v8. Its context aliases
also pin `required_for_decision`. Ordered finite same-row
`coalesce` is not a time backfill; optional aliases remain audited and cannot
attest historical receipt availability. Canonical OHLCV `delta_ratio` is base
volume taker delta in [-1,1], not quote delta. Older schemas reject this extension.
The hourly diagnostic research path executes the same funded engine with closed-observation
checkpoints and loss pause, captured transitive source hashes, whole-bar oracle,
cash/outcome causality and raw controls. Runtime/observer/release and observed
event v8 execution remain CAPABILITY_REQUIRED; no fixed-exit fallback is allowed.
V1/v2 do not inherit new operators or policies. No actual CORE market trial or
shadow permission follows from synthetic tests. See
`docs/RULE_LIFECYCLE_EXTENSION_V8.md` for remaining migration/runtime work.

Diagnostic portfolio v3 may explicitly register
`portfolio_wallet_policy=explicit_single_position_v1_compatibility` to retain
the exact original v1 **one-position** financial profile. It cannot infer v2
concurrency or a new profit-giveback cap; both plan and engine reject implicit
compatibility. The policy is source/parameter/engine-hash bound and applies to
raw controls too. This is not a release/shadow capability or old PASS transfer.
