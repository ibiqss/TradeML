# Event-Driven U.S. Equity Research Plan

Plan date: 2026-07-22

## Objective

Find out whether a deterministic, event-conditioned U.S. equity strategy has a
repeatable net edge after realistic timing, spread, slippage, corporate actions,
and portfolio constraints. The first target is a one-to-five-session long
strategy after earnings-related gaps. The objective is falsification, not fast
deployment.

The initial data budget is fixed at USD 0. The free phase is a feasibility and
mechanism screen. It is not permitted to weaken the full validation gates merely
because free history is shorter.

## Architecture

```text
SEC / company events ------> canonical event ledger -----> event features ----+
                                                                              |
point-in-time instruments -> universe snapshots ----------> identity joins ----+--> event study
                                                                              |        |
SIP bars + actions --------> canonical market tables -----> price features ----+        v
                                                                                  portfolio backtest
                                                                                         |
IBKR account/orders <------ execution adapter <------ shadow/paper reconciler <---------+
```

Research datasets never depend on the broker session. The execution adapter
consumes a frozen strategy artifact but cannot rewrite research history.

## Phase 0 - free-provider spike

Deliverables:

- Complete `FEEDBACK.md` decisions.
- Confirm that an IBKR account can access U.S. stocks and a paper username.
- Follow `free_data_plan.md` and compare free feeds using the same ten symbols
  and event dates.
- Verify historical minute coverage, delisted-symbol access, ticker changes,
  splits, dividends, exchange calendars, licensing, and export rights.
- Record the zero price, plan name, API limits, and retrieval date. Do not encode vendor
  pricing in strategy logic.

Exit gate: one free provider passes the feasibility acceptance checklist. No
trial requiring payment details and no subscription may be started.

## Phase 1A - zero-cost feasibility dataset

Use SEC EDGAR public filing data and a free market-data tier. The initial market
candidate is Massive Stocks Basic, whose 2026-07-22 pricing page advertises two
years of history, minute aggregates, reference data, corporate actions, full U.S.
market coverage, and a five-call-per-minute limit. Entitlements must be tested in
practice and recorded; the website description alone is not treated as proof.

Build a small audited dataset first, then expand only if retrieval is stable:

- SEC 8-K filings, especially Item 2.02 and associated earnings exhibits;
- point-in-time ticker/reference records;
- corporate actions and delisted-symbol checks;
- unadjusted minute bars for the pilot universe;
- derived regular-session 15-minute bars;
- SPY/QQQ/sector context where the free entitlement permits it.

Allowed outcomes are `REJECT`, `REDESIGN`, or `PROMISING_NEEDS_MORE_DATA`.
Two years of free data cannot satisfy the blueprint's five-year full-validation
gate and therefore cannot advance a strategy to paper trading.

## Phase 1B - canonical data foundation

Build these immutable tables:

1. `instrument_master`: stable `security_id`, ticker-as-of-date, exchange,
   security type, active interval, CIK, FIGI when available.
2. `universe_membership`: membership decision timestamp, eligibility reason,
   liquidity fields, and effective interval.
3. `corporate_actions`: splits, cash/stock dividends, mergers, spinoffs, ticker
   changes, and delistings.
4. `market_bars_1m`: unadjusted OHLCV and transaction count in UTC, including
   session classification.
5. `events`: source time, receipt time, stable security identity, event type,
   document identifier, and content hash.
6. `market_context`: SPY, QQQ, sector ETF, breadth, and volatility context where
   licensed data exists.

Every ingestion produces coverage, duplicate, invariant, timestamp, hash, and
freshness reports. Adjusted 15-minute and daily bars are derived from raw data;
raw files are never overwritten.

Exit gate: the data audit passes for at least five years and the selected
universe can be reconstructed for arbitrary historical dates. This phase remains
blocked while operating only on a two-year free entitlement; it will require a
future owner decision or enough newly accumulated history.

## Phase 2 - mechanism study before strategy backtest

For every eligible earnings event, measure forward returns and paths without a
trading strategy:

- close-to-open gap;
- first 15/30/60-minute relative volume;
- return from 10:00 ET to close, next close, session 3, and session 5;
- maximum favorable/adverse excursion;
- excess return versus SPY and the security's sector ETF;
- results by market regime, sector, liquidity bucket, gap bucket, and event
  timing bucket;
- matched non-event days and randomly shifted event-placebo controls.

Pre-register buckets before running the full sample. Do not search arbitrary
indicator combinations.

Exit gate: the hypothesized continuation is directionally present out of sample,
beats controls, and is not explained by one year, sector, or a few securities.

## Phase 3 - portfolio backtest

Implement only after Phase 2 passes:

- signal on the first completed regular-session 15-minute bar;
- entry no earlier than the next bar;
- long-only in the first blueprint;
- portfolio cash, simultaneous signals, exposure caps, and rejected orders;
- commissions, half-spread, size-dependent slippage, and gap-through-stop risk;
- exits exactly as frozen in the blueprint;
- no parameter change after holdout inspection.

Required reports:

- full trade and rejected-signal ledgers;
- annual/quarterly and regime matrices;
- walk-forward folds and final untouched holdout;
- fee/spread/slippage stress matrix;
- event-time-shift, random-event, and matched-day controls;
- bootstrap/Monte Carlo sequence risk;
- security and sector concentration;
- capacity and turnover;
- drawdown duration and worst gap loss.

Exit gate: all blueprint validation gates pass. A pass means `PAPER_REVIEW`, not
deployment.

## Phase 4 - shadow and IBKR paper

Shadow mode calculates decisions from live feeds but submits no orders. It logs
the decision time, broker quote, expected fill, and later realized path. After
shadow stability, IBKR paper mode may submit orders through a dedicated adapter.

Paper fills are not treated as proof of live fill quality. IBKR documents that
paper fills use a simulator and top-of-book behavior, so every paper fill is
re-priced against contemporaneous bid/ask data.

Suggested minimum observation gate:

- at least ninety calendar days;
- at least sixty eligible decisions;
- zero unknown positions or reconciliation breaks;
- zero orders outside the frozen universe/session policy;
- stressed paper expectancy remains positive;
- operational kill switch and restart recovery tests pass.

Exit gate: owner signs a separate live-risk specification. No automatic move to
live is permitted.

## Phase 5 - limited live pilot

This phase is intentionally not designed yet. It requires explicit owner scope,
capital, tax/account review, broker permissions, and a new safety audit. Initial
live risk must be materially below the backtest risk assumption.

## LLM policy

Version 1 has `llm_mode: disabled`. A future LLM experiment is allowed only in
shadow mode and only as an additional structured feature. It must have a frozen
model/prompt/schema, source-time-safe inputs, human-labeled evaluation data, and
an ablation showing incremental holdout value. It may never place orders, size
positions, or override safety rules.

## Kill criteria

Stop or redesign the hypothesis when any of these occurs:

- point-in-time universe or event timestamps cannot be reconstructed;
- the edge disappears under ordinary spread/slippage assumptions;
- placebo controls match the claimed effect;
- most PnL comes from one security, sector, quarter, or overnight gap;
- results require post-event revisions or data unavailable at decision time;
- parameter stability is narrow;
- the untouched holdout is negative;
- data cost or operational complexity is disproportionate to plausible edge.

## Current external-source rationale

- SEC EDGAR APIs provide filings and structured facts without an API key:
  https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- Massive documents SIP-derived U.S. equity minute files, delisted tickers, and
  point-in-time ticker events; raw flat files are unadjusted and therefore still
  require corporate-action processing:
  https://massive.com/docs/flat-files/stocks/overview
- IBKR supports Web/TWS API paper accounts but explicitly documents simulated
  fills and historical-data pacing/availability limits:
  https://www.interactivebrokers.com/campus/glossary-terms/paper-trading-account/
  https://www.interactivebrokers.com/campus/ibkr-api-page/twsapi-doc/

These links justify architecture boundaries, not a purchase recommendation.
