# CORE rehabilitation: maintained lifecycle extension under construction

Status as of 2026-10-06: **hourly diagnostic v8 research execution implemented;
faithful CORE migration and release/runtime/observed-event integration unfinished**.
Human authorization covers central capability maintenance only. The maintained
entry point is still `rule_program`; program v1/v2 and adapter v6/v7 semantics
must not silently change. There is no new engine or acceptance lane.

## Scope and preserved semantics

The intended opt-in extension is program/portfolio v3 with adapter v8, a new
source closure and immutable strategy identity. Source changes do not upgrade
old receipts, reports or registrations. Historical selection used development
and validation returns; those periods remain seen. A faithful migration is a
new candidate, not an independent rediscovery or a fresh holdout.

The old CORE contract must retain:

- Signal at the closed candle; registered latency 4, entry at the fifth next
  open in the legacy diagnostic clock. Receipt-aware entry can miss that open
  and must report the difference rather than fill in the past.
- Base timed exit after 48 held bars. At that closed checkpoint, BTC/SOL may
  extend to 96 according to the preserved conditions. ETH has no extension.
  The canonical prepared CORE shock is **true range / previous ATR14**, because
  regime preparation overwrites the earlier high-minus-low shock feature.
- Shared loss pause: two cash-net closed losses whose outcome availability is
  within an inclusive 48-hour window; pause until the qualifying endpoint plus
  48 hours. A decision exactly at expiry is allowed. Stops and funding are part
  of the actual closed cash outcome, not an unrealized winner/loser label.
- The original recorded recipe/exclusion thresholds. A later ablation or
  improvement requires its own preregistered version/trial, not a migration fix.

Risk profiles, admission thresholds, campaign history and the live/server
boundary are unchanged. The archived 200-USDT/single-position profile and the
10,000-USDT research/three-position profile are not like-for-like economics.

## New primitives and their exact meaning

`research/strategies/rule_primitives.py` supplies bounded, past-only primitives.
Its scalar counterpart is `research/validation/rule_primitives_reference.py`.
They are wired into the central v3 syntax/mask and diagnostic execution path:

- Explicit rolling `min_periods`, with 1 <= min_periods <= bars <= 10,000.
- `rolling_rank`: the current value's ascending average-tie rank, divided by
  the finite count of its trailing window. An unknown current value has no rank.
- Rolling median and existing rolling statistics with an explicit finite-count
  warmup. Standard deviation is sample standard deviation (ddof=1).
- Row min/max/median with an explicit minimum finite operand count. This can
  express true range and a peer median without an implicit forward fill.
- Clip with pinned finite constants. Unknown values stay unknown.
- Ordered `coalesce` chooses the first finite same-row operand, never an older
  row. Each v3 context alias explicitly pins `required_for_decision`: a required
  alias blocks even when an alternative expression is finite; an optional alias
  may only use a declared available fallback. It remains in the source/receipt
  audit. V1/v2 reject this extension. Canonical candle `delta_ratio` is signed
  BASE-volume taker delta, not quote delta; its valid range is [-1,1].

Finite history requirements use the **full window**, not only warmup length.
Nested windows add their history; an EMA ancestor still requires the complete
anchored prefix. A feature cannot create a missing receipt or confer PIT PASS.

`rule_expression_graph.py` and the separate `rule_expression_reference.py`
compose these primitives with existing past-only expressions. They have bounded
expanded graphs and detached frame/definition snapshots. Nested true-range,
ATR-rank, EMA slope and peer median are tested on synthetic data; the authoritative
program parser opts into the graph only for v3. True-range's prior-close
dependency makes ATR14 + rank240 require 253 prior bars, not 252.

`research/execution/rule_lifecycle.py` supplies opt-in closed-observation
policies/state. The independent oracle lives in
`research/validation/rule_lifecycle_reference.py`:

- Loss state consumes unique immutable closed-trade envelopes. Observation time
  is monotonic and cannot precede outcome availability. Redelivery is idempotent;
  changing the same trade's return/time is rejected. Snapshot restoration
  recomputes its pause and rejects inconsistent/duplicated state. Restoration
  requires the independently supplied registered policy; state cannot upgrade it.
- Late outcomes only affect decisions from their receipt onward. Their old
  outcome time is not replaced by receipt time to manufacture a new pause.
  A query before the state's clock is rejected, not rewritten retrospectively.
- A checkpoint consumes value/available_at envelopes. Missing, non-finite or
  late measurements cannot extend. Its fallback remains the base timed exit.
  `NOT_DUE` carries no replacement horizon: later bars cannot accidentally reset
  an already extended position. Only the fixed checkpoint changes the horizon.
- `position_return_bps` comes from the actual owned position and current
  closed executable price, direction signed; a future exit/PnL/label is forbidden.

## Required integration before claiming capability completion

1. Implemented/tested: exact v3 program/portfolio validation, bounded graph
   traversal and unchanged rejection by older schema versions; explicitly
   equal portfolio loss policy. Central and separate scalar masks are compared.
2. Implemented/tested: raw features and measurement availability compiled by the central interpreter
   into the existing funded Backtrader strategy. Preserve every bar's setup,
   eligibility, suppression, checkpoint and actual order/fill/cash ownership.
3. Implemented/tested for diagnostic research: lifecycle policies/measurements
   are in engine/economic hashes and the opt-in v3 safe ZIP/JSON codec. Transitive
   helper hashes enter locked parameters and therefore strategy identity, as
   well as the captured code roster. Purge, runoff and label horizon reserve the
   **extended** horizon. Runtime verification remains unfinished.
4. Implemented/tested: the separate scalar producer compares whole signal masks
   and every checkpoint measurement envelope. Causality independently compares
   actual closed cash-net outcomes, their availability/observation clocks,
   checkpoint owner/status and every bar's loss-pause state. It does not claim
   an independent exchange fill simulator.
5. Implemented/tested in synthetic control runs: random, timing, stress and calendar-block MC execute the same lifecycle.
   MC regenerates features at synthetic joins; it may not transport a prior
   checkpoint result or loss pause. Counterfactual losses come from its own cash
   ledger. Forward reporting still uses the existing governance boundary.
6. Runtime/observer restart state and event identity must retain pending entries,
   active extended horizon, consumed closed outcomes and pause state, without
   duplicate positions or a changed source/profile hash.
7. Repair portfolio no-selection NaN at the authoritative representation and
   test strict JSON serialization through execution, reference and runtime;
   preserve AS9's consumed error receipts. Do not allow NaN JSON or hide rows.

The authoritative no-selection representation was repaired on 2026-10-06 after
AS14 reached 12/12 terminal publications and its summary was reconciled. A scalar
None constructor produced float NaN; explicit object-list None now gives JSON
null and runtime's correct absent-component branch. Old AS9 error receipts were
not retried/rewritten. This source change requires fresh registration/identity
for subsequent execution; it does not revalidate any old research result.

Helpers passing software tests do not complete this list or admit CORE. Actual
new registered raw trials and all required gates remain necessary afterwards.
Unknown historical receipts, funding schedule and exchange-event facts remain
NOT_VALIDATED; no shadow/live approval can be inferred from these helpers.

`validate_rule_plan` allows v8 only with the exact diagnostic hourly profile,
new source identity and full extended-horizon binding. The separately supplied
engine contract must match the hashed measurement inputs. A bare/unfunded replay
rejects them instead of dropping policies. Native synthetic registration/claim,
isolated worker, codec, ledger, independent evidence and governance passed.
Runtime adapter, direct observer construction, release parameters and observed
event v8 execution explicitly reject with CAPABILITY_REQUIRED. The actual CORE
recipe/feature/fallback migration now has three explicit component programs and
a hash-bound basket under `ideas/long_core_rehabilitation_20261006`; synthetic
old-equation/independent-oracle comparisons passed. Its market results and
admission remain unproven.

During this integration a pre-existing timed-close defect was reproduced:
the funded broker's close-on-close flag was disabled, so `exit_mode=close`
executed at the following open and overstated its held horizon. It is enabled
now; entries/risk exits explicitly opt out. Tests distinguish the actual close
price and funding exactly at/beyond the exit boundary. CORE's next-open exit
rule is unchanged. This source repair does not rewrite any old result.

## Source-isolation constraint for the current work

AS14 finished all 12 raw trials and its reconciled summary before common edits.
Its receipts/results/identities remain intact. The following changes are not
silently transferred to it; subsequent confirmation needs a new source identity
or an explicitly maintained captured-source replay. AS15 is proposed/unrun.

The pre-integration 82-file registered code closure is preserved for audit in
`work/verification/core_maintenance_pre_integration_sources_20261006_v1.json`
(SHA256 8045ac6aa23a2a34f7876c928612f0c10479106765343bdaf31ee4b29088b473).
It is an archival byte snapshot, not runtime code, a new execution registry,
gate evidence or authorization to import archived implementations.

## Explicit original single-wallet diagnostic compatibility (2026-10-07)

A diagnostic **portfolio v3** may opt into
`execution.portfolio_wallet_policy = explicit_single_position_v1_compatibility`
with an exact `fixed_margin_mark_stop_cash_funding_v1` profile. Plan validation
and the funded engine both require the explicit policy; default portfolio
admission still requires v2. The original v1 total position limit stays one,
even when distinct components cover several symbols/directions. No v2 aggregate
mark-to-stop cap is inferred. The compatibility contract, original profile hash,
engine policy and source identity are pinned before claim; raw controls use
the identical wallet policy. Scalar programs, other profiles/policies and
release/runtime cannot use this diagnostic compatibility flag.

This corrects CORE migration, not an economic improvement: an entry-cost bound
does not preserve original v1 lifecycle semantics when mark-to-stop exposure
also includes unrealized-profit giveback. Prior v1/v2 failed binding trials and
their reports are retained. A new version/registration is mandatory. Missing
PIT/exchange facts, all scientific gates and v8 runtime limitations remain.

## Lifecycle v2: closed-signal exit and signal continuation (2026-10-08)

Opt-in `registered_rule_lifecycle_v2` for v3 programs/components adds two
policies; `registered_rule_lifecycle_v1` and every existing registration are
unchanged.

- `signal_exit = {schema_version: closed_signal_exit_v1, min_hold_bars, condition}`.
  `condition` is an ordinary program rule. From `min_hold_bars` up to the
  current horizon, a true closed-bar value exits at the NEXT open with reason
  `SIGNAL_EXIT`, in both timed exit modes (a rule known at a close cannot fill
  at that close). The timed entry reservation is released, so a new setup can
  be evaluated from the following bar.
- `continuation = {schema_version: closed_signal_continuation_v1, max_horizon_bars}`.
  At the current horizon, while the program's own final entry signal is still
  true, the position is held for another base horizon (no exit/re-entry cost),
  capped at `max_horizon_bars`; exits then report `MAX_TIME_EXTENDED`.
- Same-bar order: exit, then continuation, then a v1 checkpoint, then the timed
  exit. Continuation and checkpoint extension cannot share an owner. Portfolio
  level lifecycles stay v1; signal policies belong to component programs.
- Values travel as closed envelopes `{value: bool|null, available_at}` on the
  decision receipt clock (engine contract/inputs v2). Unknown, ineligible or
  late values never exit and never continue.
- `rule_reference.reference_lifecycle_signals` recomputes the envelopes with the
  separate scalar interpreter; `compare_funded_lifecycle` replays every actual
  position bar by bar, checks each recorded decision, the decision roster and
  the realized exit age/reason; the independent-signal evidence compares every
  envelope. The oracle now also accepts the 5m stop model.
- Release/runtime profiles remain unsupported for v3 lifecycles.

### Volatility-scaled stop and risk-budget sizing (capability 2, 2026-10-08)

`position_risk` (lifecycle v2) = `{schema_version: closed_volatility_position_risk_v1,
volatility, stop_multiple, min_stop_fraction, max_stop_fraction,
risk_per_trade_pct, max_notional_multiple}`.

- `volatility` is a program expression in return-fraction units (e.g. a
  rolling std of 1-bar returns, or ATR/close), evaluated on the signal bar
  and delivered as a closed numeric envelope (`volatility_inputs`).
- Stop fraction = clamp(`stop_multiple` x volatility, min, max). Notional =
  equity at the entry open x `risk_per_trade_pct`/100 / stop fraction, capped
  at `max_notional_multiple` x the profile's fixed-margin notional; margin =
  notional / leverage. Every existing wallet check (cash, gross exposure,
  margin, aggregate open-stop risk, maintenance) uses these actual values,
  and pending entries reserve their own stop distance.
- Unknown, non-positive or not-yet-received volatility rejects the entry
  (`volatility_unavailable`); it never falls back to the fixed stop.
- Ledger rows carry `entry_volatility`, `stop_fraction`, `sized_notional_usdt`,
  `sizing_equity_usdt`, `risk_budget_usdt`. The oracle recomputes volatility
  with the separate interpreter and the stop/size with separate arithmetic;
  independent-signal evidence compares every volatility envelope.
- Not a release/runtime profile capability; observed-book execution remains
  outside v3 lifecycles.

### Per-component holding horizons (capability 3, 2026-10-09)

In a v3 portfolio, components may declare their own `exit.horizon_bars`;
timeframe, fields, entry and exit mode stay shared, and the portfolio's exit
horizon must equal the longest component horizon. Differing horizons force
engine contract v2 with `base_horizons {owner: bars}` (peak = base horizon).
Each position takes its owner's horizon at entry; the entry reservation,
timed exit, MAX_TIME/MAX_TIME_EXTENDED labels, checkpoint, signal exit,
continuation and runoff all use that owner horizon. Per-component stops are
expressed with `position_risk` (capability 2). The oracle derives the owner
horizons independently and replays each position on its own clock.

### Component risk budgets and wallet net exposure (capability 4, 2026-10-09)

- `risk_budget = {schema_version: component_risk_budget_v1, max_gross_exposure_pct,
  max_open_stop_risk_pct}` on a component (or single) program caps that owner's
  own open legs (at the opening mark) plus pending entries plus the candidate,
  as % of equity. Breach rejects the entry with `component_risk_budget`.
- `exposure_limit = {schema_version: net_directional_exposure_v1, max_net_exposure_pct}`
  is a wallet policy: it lives in the portfolio-level lifecycle (the only v2
  field allowed there) or a single program. |long notional - short notional|
  including pending legs and the candidate must stay within the cap, else
  `net_directional_exposure_limit`.
- These apply on top of the profile's wallet limits. Each limited entry row
  records `limit_equity_usdt`, `owner_gross_exposure_pct`,
  `owner_open_stop_risk_pct` and `net_exposure_pct`; the oracle recomputes them
  from the ledger (open legs, earlier same-open legs by symbol priority, the
  candidate) and checks every cap.

### Hedged books and scale-out (capabilities 5-6, 2026-10-09)

- `conflict_policy = registered_component_priority_hedged_sides` (v3, context-free
  portfolios): LONG and SHORT components on a coin trade separate engine books
  (`SOLLONG`, `SOLSHORT`), so both sides can be held at once in one wallet.
- `take_profit = {schema_version: closed_take_profit_v1, take_profit_r}`: an OCO
  limit sibling of the protective stop at entry x (1 +/- r x stop fraction).
  The stop child is processed first, so a bar crossing both exits at the stop
  (conservative, also under the 5m stop model). Exits report `TAKE_PROFIT`.
- `scale_out = {schema_version: closed_scale_out_v1, fraction, take_profit_r}` on a
  component: the signal enters a target part A (its fraction, with the take
  profit) and a runner part B (the rest) on books `...A`/`...B`. Rows carry
  `book` and `underlying_symbol`; one entry still has exactly one exit row.
- `research.execution.rule_execution.book_view` performs the re-keying (prices,
  marks, clocks, funding, dated rules and 5m subbars copied per book; the
  profile's `max_positions` scales with the books per coin). Book portfolios run
  in `run_raw` and the oracle; the registered report chain rejects them with
  `CAPABILITY_REQUIRED` until it is book-aware.

### Decision cadence, linked legs, maker entries, model feature (7-11)

- `entry.decision_cadence_hours` (v3; 1, 2, 3, 4, 6, 8, 12 or 24): entries are
  decided only on 1h bars whose close is on that UTC grid (`outside_decision_cadence`).
  Continuation is evaluated on the same grid; choose horizons that are
  multiples of the cadence.
- `research/validation/portfolio_hypothesis.py`: one-hypothesis (M=1) daily
  statistics of a whole run (Sharpe, t, PSR, drawdown) with per-component PnL
  and the correlation of component daily PnL. Diagnostic, not a gate.
- `link_group = {schema_version: linked_legs_v1, group}`: single-symbol legs on
  distinct coins enter all-or-none at one open (a rejected leg cancels the
  group's same-open brackets) and close together: when one leg closes for any
  reason, its siblings exit at the next open with `LINKED_EXIT`.
- `maker_entry = {schema_version: maker_limit_entry_v1, offset_bps, ttl_bars,
  maker_fee_bps_per_side}`: a limit entry offset from the open, valid for
  `ttl_bars` (< horizon), filled only when price trades through; the entry pays
  the maker fee (no slippage). Unfilled orders expire with their bracket.
- `rolling_ridge` feature op `{inputs, target, horizon_bars, train_bars,
  refit_bars, min_train, ridge}`: a causal rolling ridge forecast of the
  h-bar forward return, trained at refit bars only on rows whose label is closed
  (i + h <= t). History is an anchored prefix. The scalar reference solves the
  same normal equations with separate Gaussian elimination.

## Portfolio research support (2026-10-09)

- v3 portfolio components share latency/receipt but may each declare their own
  `decision_cadence_hours`; the wallet itself has no decision grid.
- Blueprint `portfolio_hypothesis = {schema_version:
  portfolio_daily_mtm_hypothesis_v1, periods, alpha, min_days, decision_rule}`
  preregisters ONE pooled one-sided test of daily mark-to-market wallet
  returns (last hourly equity of each UTC day) over ordered, disjoint periods.
  `python -m research.validation.portfolio_hypothesis <request.json>` with
  `source_report={path,sha256}` publishes the immutable evidence and Markdown
  next to the sealed report. It is not one of the 16 gates and admits nothing.
- `research_feasibility.method = portfolio_daily_sharpe_power_v1`
  (`calibration_artifact`, `prior_haircut`, `alpha`, `power`, `max_hypotheses`):
  the prior is the calibration window's own daily Sharpe times (1 − haircut);
  calibration days may not fall inside a tested period. Registration still
  stops on `POWER_COST_BLOCKED`.
- `research/validation/forward_protocol.py`: a source registration pins a
  `preregistered_forward_lockbox_v1` catalog document; a later forward
  registration must reuse the identical program/profile/code bytes and test
  exactly the checkpoint window fixed by the source registration time.
- The lifecycle oracle no longer expects a signal decision at a close where a
  wallet halt or linked exit already closed the position, and values open legs
  at the mark open when marks are passed (as `rule_gates` now does).
