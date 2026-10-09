# Registered rule backtest contract

Current operating contract: 2026-10-04, `rule_program_economic_v6` /
`rule_program_release_v6`. Process authority is
[RESEARCH_PROTOCOL](../docs/RESEARCH_PROTOCOL.md); supported syntax and profile
schemas are in [DECLARATIVE_PIPELINE](../docs/DECLARATIVE_PIPELINE.md).
The [runbook](../docs/RULE_PIPELINE_RUNBOOK.md) defines the operator sequence.
This document is not a second approval system or a strategy acceptance report.

## Scope and immutable registration

The generic capability executes a complete fixed-rule strategy from closed 1h
raw OHLCV through decisions, orders, fills, positions and the funded ledger.
A prepared trade list is accounting diagnosis, not executable strategy proof.
Register the final program, financial profile, source hashes, data snapshots,
scope, trial roster, selection rule and control protocol before execution.
Every authoritative trial claims a durable receipt before computation;
errors, interruptions and retries remain visible in the locked trial budget.
Changes to those inputs require a new registration, never an old receipt rewrite.

One simple program declares one LONG or SHORT side and may operate on several
synchronized symbols. A registered `tradebotu_rule_portfolio_v1` composes
different raw programs and directions under common clock/exit/financial
policies. Components carry exact candidate/version/program hashes; every raw
mask is retained and conflicts follow locked priority with one net position
per symbol. The basket needs its own identity/registration and all gates,
not copied individual approvals. Same-symbol hedging, different component
clocks/exits, context/model joins, TP/dynamic exits and other bar cadences
are not generic v6 capabilities. Unsupported definitions stop at
`CAPABILITY_REQUIRED`; they do not select another lab or bypass governance.
Shared mechanisms and coin-specific hypotheses may both be researched, but
separate backtests do not establish joint-wallet portfolio acceptance.

## Data and decision time

- Registered immutable snapshots, not a mutable filename alone, bind a run.
  `data/historical/` remains a source location; it is not evidence of availability.
- Validate UTC identity, OHLC/volume invariants, symbol identity and continuity.
  UTC-naive historical files require the explicit compatibility adapter.
- Candle open/close, `available_at` and `decision_at` are distinct. Do not invent
  observed receipt times for historical candles or context data.
- Missing, stale, out-of-order or gapped required data blocks usable decisions.
  Corrected consumed data invalidates the affected operational evidence; it
  cannot silently rewrite an earlier decision under its existing snapshot hash.
- Features cannot mutate raw input columns or consult future outcomes.
  Causality and independent verification cover the complete eligible decision
  mask, including NO_SIGNAL/BLOCKED and position suppression, not just trades.
- Operational event execution additionally needs observed books/marks, dated
  exchange filters and maintenance tiers. Funding coverage requires the pinned
  calendar and separate typed provider cash-record evidence. Unknown facts
  remain NOT_VALIDATED/NON_COMPARABLE rather than synthetic PASS.

## Signal Timing: signal, receipt and order clock

A signal uses only an available, fully closed candle. The operational entry
rule is `observed_receipt_next_open`: the eligible open follows actual receipt
availability and the registered extra latency. Receipt arriving after an open
does not receive that missed price retroactively. Event fills also respect the
registered event latency, book availability, liquidity and timeout policy.

Every eligible candidate/symbol/candle has a decision and a reason. An occupied
symbol is suppressed; it does not hide a missing or extra raw signal from the
independent decision comparison. Pending entries occupy slots too. Same-time
competition follows immutable `symbol_priority`, not input dictionary order.
The existing lifecycle's close/reentry ordering is reused; concurrency does not
create an alternate same-bar execution shortcut.

## Cost Model: financial profile and concurrency

Current operational profiles use `registered_rule_execution_profile_v2`.
Diagnostic v2 uses `fixed_margin_mark_stop_cash_funding_v2`. In addition to
fixed USDT margin, leverage, capital, costs, mark stop and risk limits, v2 pins:

- `max_positions`: integer 1 through registered symbol count;
- `max_positions_per_symbol`: exactly 1;
- `max_open_stop_risk_pct`: finite positive aggregate planned-stop-risk bound.

This replaces the hardcoded single common-wallet position restriction, not
all risk constraints. Runtime admission retains the existing 20x leverage and
5% aggregate planned-stop-risk ceiling; example values are not approved risk
settings. Historical economic/release v1 stays single-position with its original
fields, bytes and hashes. New fields cannot be smuggled into a v1 profile.

One wallet accounts for all legs. Pending entry remainders reserve slots,
margin, entry/closing costs, exposure and planned stop risk before the next
leg is admitted. Partial fills must not spend that cash twice or duplicate a
position's closing reserve. Gross exposure, margin utilization, drawdown,
funding debit and maintenance are aggregate limits, not independent accounts.
Planned stop risk includes mark-to-stop distance and declared closing costs;
it is not a guaranteed loss ceiling under gaps or missing liquidity.

## Exit Ordering: protective exits, funding and liquidation

The supported generic exit is a fixed protective MARK_PRICE stop plus the
registered timed exit (`timed_next_open` or `timed_close`). It does not supply
TP, ATR/thesis/trailing rules just because an old research engine had them.
The actual protection of a filled quantity remains per symbol; stopping one
leg cannot cancel another leg's protection. Partial fills/exits and the timed
exit keep their complete lifecycle and quantity ownership.

Hourly `mark_cross_adverse_trade_range_v1` is an explicitly adverse diagnostic
approximation, not recovered intrabar quote order. Operational
`observed_depth_mark_events_v1` consumes timestamped observed books/marks and
dated rules, models latency, partial liquidity and adverse costs, and keeps
execution-quality limits visible. Neither mode claims actual exchange queue
position or guaranteed fills. Missing/stale execution data cannot invent a
favorable fill or permit a new entry with unvalued open legs.

Funding applies at its actual cash timestamp, signed direction and held
quantity, not as an average per-trade fee. Same-time funding precedes quote
execution under the registered event ordering. Cross-wallet liquidation tests
shared equity against summed dated maintenance plus liquidation costs; a
trigger remains latched and flattens every leg as its quotes permit. Funding
or portfolio risk breaches block new entries and invoke the registered exits.

## Accounting and metrics

The registered initial equity starts one lifecycle; fees, partial quantities,
cash funding, realized PnL and open-position mark-to-market reconcile to its
wallet path. Capital is not reset to manufacture profitable fold/block joins.
Controls preserve state and lifecycle through their prescribed boundaries.
Evaluation cutoff/runoff must be preregistered; missing end-of-data exits are
not fabricated market closes. Unfinished or non-comparable paths remain visible.

Report trade counts, net PF and net returns on the declared evaluation basis,
separately from train-only selection diagnostics. Sized wallet USDT returns,
entry-notional bps and leverage-free historical diagnostics are different
bases and cannot be substituted. Drawdown includes synchronized marks of open
legs, not only post-close equity. Partial-fill events are not extra completed
trades. Any Sharpe/Sortino statistic needs an explicit sampling basis; its sign
is not a substitute for a reconciled wallet path or a gate result.

Fee, slippage and reserve assumptions are frozen with the profile. Shadow
feedback cannot silently change them, the signals or allocation; an altered
strategy/profile needs a new version and evidence. Historical absence of
funding, filter, tier or order-book facts is never cured by matching a hash.

## Research Gates: scientific gates and shadow boundary

All 16 required checks in `research_governance.CHECKS` plus computed runtime
safety are required for shadow admission. Their typed calculation artifacts
must match the candidate, version, profile, scope, source closure and registered
execution trace. Metadata, a copied PASS flag or an existing file/hash alone
is not calculation evidence. Missing/failed checks produce SHADOW_PAUSED;
REPORT_CONTRACT_PASS does not imply scientific PASS or observation permission.

Fixed-rule forward evaluation is not model refit. Model-dependent candidates
need a supported preregistered purged rolling refit, not one model back-applied
to its training history. Random/timing controls reexecute raw decisions and
lifecycle. Monte Carlo uses joint calendar blocks and the shared funded
wallet; iid trade-sequence bootstrap or a sum of separate-account profits is
diagnostic only. Stress reruns actual execution, not a constant return penalty.

Software regression tests establish bounded implementation behavior, not a
profitable candidate or complete historical market facts. Forward evidence is
collected in a preregistered shadow window and returned as a new immutable
governance report; it never automatically authorizes live orders.

## Historical diagnostic engines

Legacy optimized/motif/event-study/5m maker and structural-exit labs may remain
for reading old evidence. Their clocks, sizing, TP/trailing/thesis features,
trade-bootstrap summaries and boolean "discipline packs" do not define this
generic execution contract or admit a new shadow bundle. Retired catalog and
three-reference reports keep their identities and hashes. Reproducing an old
profit table is comparison diagnosis, not migration or current acceptance.
