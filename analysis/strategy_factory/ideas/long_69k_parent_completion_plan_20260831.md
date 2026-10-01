# LONG 69k — Parent Strategy Completion Plan

## Scope lock

This plan concerns the 250-trade frozen LONG parent and its existing
H48/H96 extension mix.  The V21 wallet replay is the economic reference:

- initial wallet: 100 USD
- selected result: 11,113.58 USD net profit, 11,213.58 USD final equity
- parent risk: 5.0% of wallet
- continuation-add overlay: 2.5% of wallet
- global open-risk cap: 20.0%

The add overlay is frozen during parent research.  It is not evidence that a
new parent entry, exit, or regime mechanism works.

## Non-negotiable parent reference

The parent reference must keep the exact current signal universe, entry
latency, global loss-window scheduler, extension mix, fee/slippage scenario,
and catastrophe-stop replay.  Every candidate report must include a paired
comparison against that reference, separately for base and stress.

## Workstreams

### 1. Reproducible parent contract

Deliverables:

- immutable source manifest: source reports, ledgers, data hashes, code hashes
- one explicit parent blueprint: setup, signal mask, entry, extension,
  invalidation, vertical barrier, costs, scheduler and portfolio constraints
- canonical reconstruction audit: signal count, accepted-trade count and every
  entry/exit timestamp match the frozen parent ledger

Acceptance:

- 250 parents and 69,255.75 net bps reproduce exactly before overlays
- any non-matching input is labelled NON_COMPARABLE and cannot be ranked

### 2. Entry and setup maturation

Question: after the 1h setup is armed, which 5m state says it is executable
rather than merely interesting?

Pre-registered families:

- immediate continuation versus bounded pullback/reclaim
- accepted-price state: signal AVWAP/VWAP position, reclaim, and 5m structure
- flow/OI persistence and adverse-leverage veto
- relative-strength and peer-breadth state

Rules:

- decision only on completed bars, fill only at the next executable open
- every policy records skipped winners, skipped losers, fill probability,
  delay cost and post-entry MAE/MFE
- broad blind delay, universal pullback, and future-path routing are excluded

Acceptance:

- selected policy is positive in train, tune, untouched lockbox and stress
- it beats the parent on an economic basis after missed-fill/delay accounting
- it passes timing-shift and random-entry controls without using lockbox to
  choose thresholds

### 3. Regime, symbol and portfolio context

Question: is the same parent edge equally valid across market state and coin?

Pre-registered context dimensions:

- range location, realized-volatility/shock state and expansion/compression
- BTC-peer breadth and target-relative strength
- OI 6h/24h, funding/basis and flow/delta persistence
- symbol identity and concurrent BTC/ETH/SOL exposure

Method:

- fit bins only on the chronological train segment
- report the raw supported subset separately from weighted sizing
- neighbourhood, leave-one-symbol-out and chronological walk-forward are
  mandatory; a weight increase is never called independent alpha

Acceptance:

- only a broad, causally measured expectancy gradient may become a filter or
  a bounded risk multiplier

### 4. Parent invalidation and horizon

Question: when is the long thesis structurally broken, and when is H48 worth
extending?

Candidate families:

- volatility-normalized catastrophe stop, including gap-at-open fills
- closed-bar structural failure: range loss plus adverse flow/OI plus peer
  deterioration; no PnL-only stop
- H48 continuation-value checkpoint for the existing H96 subset

Rules:

- recovery winners are a protected cohort; saved loser bps must exceed
  sacrificed winner bps in tune and lockbox
- a generic stale, break-even or fixed trailing stop is not a valid result

Acceptance:

- base, stress, lockbox and rolling walk-forward improve or remain neutral
- stop distance/risk remain executable at 10x and are not inferred from
  terminal return labels

### 5. Profit realization

Question: can a rare, causal profit-collapse event harvest tail giveback
without converting recovery winners into false exits?

Method:

- first establish MFE, realized PnL and giveback distributions by symbol and
  regime
- test only a narrow pre-registered profit-collapse family after the parent
  contract is fixed
- report trigger count, loser saved, winner sacrificed, top-1/top-3
  contribution and no-trigger lockbox cases

Acceptance:

- positive exit alpha remains positive after removing its top contributor and
  repeats in forward folds; otherwise it remains rejected

### 6. Add overlay reattachment

The existing V21 add1/add2 output is frozen until the parent workstreams are
complete.  Reattachment requires:

- same frozen parent parity
- add-only causal timing test passing shifted and random controls
- combined risk, notional and overlapping-symbol exposure replay
- no claim of alpha merely from greater leverage or allocation

### 7. Execution, costs and shadow readiness

Required before a bundle:

- canonical, VectorBT and Backtrader parity on the selected parent ledger
- maker/taker, spread, gap, partial-fill, missed-fill, funding and
  implementation-shortfall scenarios
- exchange bracket/stop semantics and reduce-only close reconciliation
- base/stress wallet ledger, global drawdown halt and concurrent-exposure test
- shadow fill reconciliation before any live eligibility discussion

## Decision sequence

1. Freeze and reconstruct parent.
2. Diagnose parent paths and pre-entry states.
3. Select at most one entry/regime hypothesis using train+tune.
4. Validate it on lockbox, stress, timing controls and independent engines.
5. Only then research structural invalidation/horizon on that fixed entry.
6. Only then research profit realization and reattach the add overlay.

No full-sample-only result, risk-weight escalation, or post-entry terminal
label may advance a parent strategy to shadow.

## 2026-08-31 implementation record

Completed during the strategy-preparation pass:

1. The frozen parent was reconstructed event-for-event: 250 parents and
   +69,255.75 raw net bps, with the exact N+5 entries and H48/H96 exits.
2. The three existing contextual gates were ablated before the loss scheduler.
   Removing gates 1/2/3 reduced full raw bps by 1,428.78 / 890.50 /
   3,012.23 respectively; removing all gates reduced it by 6,077.48 bps.
   This makes the gates part of the parent profile, not optional decoration.
3. A stop-aware parent runner now derives the rolling two-loss pause from the
   *actual stopped exit times*.  This exposed an old V21 mismatch: a 6% stop
   releases two losing outcomes earlier, which replaces one historical ETH
   parent and changes the 100 USD parent-only projection from 6,129.39 USD to
   6,022.51 USD.  The latter is the only valid safety-profile reference.
4. No new 5m sign, absorption, or funding entry filter was added.  Each
   reduced the correctly scheduler-replayed parent economics.  The V21 add
   overlay is therefore disabled by default rather than being mistaken for
   independently validated alpha.

Immediate next gates are current-mix timing/random controls, then independent
engine parity.  Only after those pass can the parent receive a shadow
observation package; add reattachment remains a separate gate.

## 2026-08-31 nine-step completion run

The plan is now executed through the research-only orchestrator
`analysis/strategy_factory/long_69k_parent_nine_step_completion.py`.  It writes
the JSON/Markdown completion reports and never promotes a strategy.  The
entry-specific replay is in
`analysis/strategy_factory/long_69k_parent_entry_maturation.py`; unlike a
paired subset diagnostic it replays the actual delayed open and H48 path.

The orchestrator's statuses are authoritative.  `completed` means the
workstream's contract/diagnostic ran; `research_more`, `partial`, and
`rejected_keep_core` mean the evidence did not earn a new parent rule.  This
prevents a failed validation gate from being reported as a completed strategy
step.
