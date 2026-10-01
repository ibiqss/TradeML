# U.S. Equity Research

This directory defines the research-only path for moving TradeBOTU from a
Binance-specific strategy lab to event-driven U.S. equity research. It does not
connect to Interactive Brokers, download paid data, place orders, or modify the
crypto live bot.

The frozen v1 contract uses raw 1m bars, 15m decisions, 1D context, SEC 8-K
Item 2.02 events, a 09:15 ET filing cutoff, a 09:45 ET decision and the 10:00 ET
minute open as the earliest entry reference. D+3 close is the primary horizon.

The successor catalyst-reaction research is defined separately in
`blueprints/sec_catalyst_opening_reaction_v1.json`. Discovery uses provider-native
15m bars and initially measures 15/30/60/120-minute paths rather than presenting
OHLCV paths as executable PnL. Raw 1m data is reserved for execution validation
only after a catalyst subgroup shows useful opportunity density.

Build the latest liquid `$5-$50` common-stock candidate snapshot with:

```powershell
python -m analysis.equity_research.catalyst_universe --as-of-session 2026-07-22
```

The snapshot applies the prior-close and trailing 20-session median dollar
volume rules. It intentionally marks the 60-session listing-history rule as
pending until event-level history is built.

Build the two-year SEC catalyst-candidate population with:

```powershell
python -m analysis.equity_research.sec_catalyst_index `
  --start 2024-07-22 `
  --end 2026-07-22
```

This stage uses SEC quarterly master indexes plus active and delisted Massive
common-stock references. It does not call a filing an eligible event until the
acceptance timestamp, 8-K item, event-date identity and 60-session market
history have been enriched.

Enrich the candidate population in small resumable SEC batches with:

```powershell
python -m analysis.equity_research.sec_catalyst_enrich `
  --start 2024-07-22 `
  --end 2026-07-22 `
  --max-ciks 250
```

Each completed CIK is checkpointed independently. This avoids the 1.48 GB SEC
bulk submissions archive and lets interrupted runs resume without repeating
completed requests.

Backfill the accessible grouped daily history and apply event-date eligibility:

```powershell
python -m analysis.equity_research.catalyst_daily_history `
  --start 2024-07-23 `
  --end 2026-07-22
python -m analysis.equity_research.catalyst_market_eligibility
```

Discovery uses provider-native 15m bars because the free REST limit makes an
exhaustive 1m universe download unnecessarily expensive. A 1m validation is
reserved for a subgroup that first shows useful 15m opportunity density.

Create the outcome-blind 50-ticker discovery pilot before the rate-limited 15m
backfill. The cohort is stratified across four price bands and five liquidity
bands without reading future returns:

```powershell
python -m analysis.equity_research.catalyst_pilot_cohort --ticker-count 50
```

```powershell
python -m analysis.equity_research.catalyst_15m_backfill `
  --eligible-events data/equity_research/catalyst_pilot_cohort/catalyst_pilot_events.parquet `
  --history-start 2024-07-23 `
  --history-end 2026-07-22 `
  --max-tickers 51 `
  --output-root data/equity_research/catalyst_15m_pilot
python -m analysis.equity_research.catalyst_reaction_study `
  --eligible-events data/equity_research/catalyst_pilot_cohort/catalyst_pilot_events.parquet `
  --daily-history data/equity_research/catalyst_market_history/canonical/catalyst_candidate_daily_history.parquet `
  --intraday-bars data/equity_research/catalyst_15m_pilot/canonical/catalyst_provider_15m.parquet `
  --bars-15m data/equity_research/catalyst_15m_pilot/canonical/catalyst_provider_15m.parquet `
  --coverage data/equity_research/catalyst_15m_pilot/catalyst_15m_coverage.parquet
```

## Implemented pipeline

```powershell
python -m analysis.equity_research.sec_document_backfill --event-index data/equity_research/fixtures/sec/canonical/sec_8k_item_202_event_index.parquet
python -m analysis.equity_research.event_window_backfill --canonical-events data/equity_research/sec_documents/canonical/sec_8k_item_202_events.parquet --history-start 2024-07-22 --history-end 2026-07-21
python -m analysis.equity_research.event_study --blueprint analysis/equity_research/blueprints/post_earnings_gap_continuation_long_v1.json --canonical-events data/equity_research/sec_documents/canonical/sec_8k_item_202_events.parquet --minutes-1m data/equity_research/event_windows/canonical/event_windows_1m_split_adjusted.parquet --bars-15m data/equity_research/event_windows/canonical/event_windows_15m.parquet --bars-1d data/equity_research/event_windows/canonical/event_windows_1d.parquet --coverage data/equity_research/event_windows/event_window_coverage.parquet --market-window-report data/equity_research/event_windows/event_window_backfill_report.json
```

Each stage emits hashes, parameters, explicit missing-data reasons and
`promotion_allowed:false`. The ten-symbol pilot is pipeline acceptance only.

## Fixed decisions

- Research and execution are separate systems.
- Interactive Brokers is the intended paper/live execution adapter, not the
  canonical historical-data warehouse.
- SEC EDGAR is the primary filing source.
- Historical bars, symbol history, delistings, and corporate actions come from
  a specialized point-in-time market-data provider.
- Version 1 is deterministic and has no LLM dependency.
- Initial external-data budget is locked at USD 0 per month.
- Free-data feasibility may reject a hypothesis but cannot approve it for paper
  or live trading when the full-history gate is not met.
- All timestamps are stored in UTC. Exchange-session decisions use an official
  XNYS/XNAS calendar and `America/New_York` conversion.
- Raw data is immutable. Adjusted series and features are derived datasets.
- Passing research gates never promotes a strategy into paper or live trading.

## Directory map

```text
equity_research/
  README.md                         scope and workflow
  FEEDBACK.md                       decisions for the owner
  research_plan.md                  phased delivery plan
  free_data_plan.md                 zero-cost feasibility route
  data_sources.yaml                 provider roles and open decisions
  contract_validator.py             dependency-free structural checks
  contracts/
    data_contract.md                point-in-time dataset rules
    backtest_contract.md            event timing and execution realism
    event_record.schema.json        machine-readable event envelope
  blueprints/
    post_earnings_gap_continuation_long_v1.json
    sec_catalyst_opening_reaction_v1.json
  examples/
    synthetic_event_record.json
```

Future implementation directories are reserved but must not be created until
their phase begins:

```text
adapters/       SEC, market-data, calendar, and IBKR boundaries
datasets/       canonical table builders; actual data stays under data/
features/       deterministic event and price features
event_studies/  pre-backtest mechanism tests
backtests/      portfolio/event replay engines
paper/          shadow and IBKR paper reconciliation
reports/        generated research reports
```

## Research state machine

```text
IDEA
  -> BLUEPRINT_READY
  -> DATA_READY
  -> EVENT_STUDY_PASS
  -> BACKTEST_PASS
  -> PAPER_REVIEW
  -> LIVE_REVIEW
```

Every transition requires an immutable evidence manifest and an explicit owner
decision. There is no automatic promotion path.

## First hypothesis

The included blueprint studies long continuation after a verified earnings
event, a positive opening gap, and unusual participation. It intentionally uses
price/volume confirmation instead of LLM sentiment. Its thresholds are research
hypotheses, not approved trading parameters.

Run the contract checks with:

```powershell
python -m analysis.equity_research.contract_validator `
  --blueprint analysis/equity_research/blueprints/post_earnings_gap_continuation_long_v1.json `
  --event analysis/equity_research/examples/synthetic_event_record.json
```

Run the five-call free-account capability probe with:

```powershell
python -m analysis.equity_research.massive_capability_probe `
  --market-date 2026-07-20
```

The probe authenticates through a header, never writes the API key to its report,
and performs no bulk download.

Build the ten-symbol one-day fixture with:

```powershell
python -m analysis.equity_research.massive_fixture_builder `
  --market-date 2026-07-20
```

Build the SEC Item 2.02 metadata fixture with:

```powershell
python -m analysis.equity_research.sec_event_fixture `
  --start-date 2024-07-22
```

Run the unit tests with:

```powershell
python -m pytest tests/test_equity_research_contracts.py -q -p no:cacheprovider
```

## Non-goals for version 1

- No automatic natural-language sentiment.
- No options, CFDs, equity perpetuals, or leveraged ETFs.
- No premarket fills or market-on-open assumptions.
- No short selling until borrow and locate data are modeled.
- No use of today's index constituents as a historical universe.
- No live credentials or broker implementation.
