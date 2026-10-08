# TradeBOTU — Project Guide

## Mechanism proposals and maintained capability (2026-10-04)

New proposals use the v2 process in `docs/RESEARCH_PROTOCOL.md` and the current
capability in `docs/DECLARATIVE_PIPELINE.md`. The old mechanism-v1 CLI is
historical, not the new authoritative runner. Research agents may author
proposal JSON only; do not write/edit Python, features, backtests, gates,
campaign policy or generated reports. Unsupported mechanisms require a
maintainer capability change, not a new ad-hoc lab.
Do not reseal/reset campaigns, alter historical identities or claim raw gate
success is leveraged economic/shadow acceptance. Existing references stay intact.

## Mandatory Research Protocol (2026-09-05)

Before ANY strategy research, read `docs/RESEARCH_PROTOCOL.md` completely.
It is the single process specification; templates are under
`analysis/strategy_factory/templates/`. The 2026-09-05 backtest audit invalidated
the previous five-strategy acceptance. Do not repeat old PASS/ready claims.

- Register an immutable experiment plan before a new authoritative run using
  `python -m analysis.strategy_factory.research_governance register <plan.json>`.
- Preserve the five catalog identities. Never silently change candidate, scope,
  signal, profile, horizon, scenario, or historical baseline.
- Produce the mandatory JSON research report AND an evidence-linked Markdown
  summary. Record every trial, including failures/errors, within the locked budget.
- Validate with `python -m analysis.strategy_factory.research_governance validate <report.json>`.
- Training PnL is diagnostic only. Previously inspected holdout is not untouched.
  Missing/unknown checks are never PASS; temporal slices are not model walk-forward;
  same-implementation replay is not independent signal verification.
- Legacy scripts may be inspected but cannot bypass the registered-report boundary
  to generate new shadow bundles. Never refreeze drifted output merely to make parity pass.
- No automatic strategy search, live promotion, deletion, or unsolicited CSV export
  while repairing this foundation. Research failures do not authorize changing the user's goal.
- Report contract validity separately from scientific validity and observation permission.

## Project Overview

Binance Futures uzerinde SOL/ETH/BTC odakli strategy research ve shadow
observation workspace. Yeni genel kural hattı 1h ham OHLCV ve v7/program-v2
kayıtlı piyasa bağlamı kullanır (`docs/MARKET_CONTEXT_V7.md`); legacy
5m kodu yeni genel 5m kabul yeteneği değildir. Aktif aday yoktur; eski üçlü
2026-10-02 tarihinde emekliye ayrılmıştır.

Eski GA/combo merkezli strateji uretim akisi aktif alandan kaldirildi. Bundan
sonra research akisi once eksiksiz bir strategy blueprint ister:

- market mechanism
- setup
- trigger
- confirmation
- invalidation
- exit model
- risk model
- validation gates

Eksik blueprint backtest'e alinmaz. Eski probe ve failed-research dosyalari
`archive/strategy_rebuild_20260508/failed_research/` altindadir.

## Active Core

Candidate-independent raw-rule execution capability and its exact admission
limitations are documented in `docs/DECLARATIVE_PIPELINE.md`. Use the central
governance boundary; a generic execution/control result is not shadow readiness.
Research agents still may not add Python/engines or alter policies. Maintainer
binding of proposal JSON into a complete v2 program/plan is a separate step.

- Historical data: `data/update_historical.py`, `data/historical_loader.py`,
  `data/historical_schema.py`
- Feature layer: `analysis/feature_layer.py`
- Backtest core: `analysis/optimized_backtest.py`, `analysis/scoring.py`,
  `analysis/backtest_contract.md`
- Audits/evidence: `analysis/backtest_data_audit.py`,
  `analysis/evidence_ledger.py`
- Registered research implementation: `research/features/`,
  `research/strategies/`, `research/execution/`, `research/validation/`
- Strategy factory/governance CLI and stable execution engine:
  `analysis/strategy_factory/`

For the current source ownership map read `PROJECT_STRUCTURE.md` and
`research/README.md`. The old adapter/decision/generator import paths are
compatibility aliases, not separate implementations. Pure production builders
must not import historical search/autopsy/lab modules. Source-path/hash changes
require a new immutable registration; never rewrite an old receipt or evidence
to make it fit the new layout. Gate implementations delegate through the same
`research_governance` acceptance boundary, not a second approval system.

## Strategy Factory Flow

1. Free-form notes live under `analysis/strategy_factory/ideas/`.
2. A testable idea must become a blueprint under
   `analysis/strategy_factory/blueprints/*.json`.
3. `analysis/strategy_factory/workbench_1h.py` audits complete blueprints.
4. Workbench output is research-only and must not create live configs,
   approved strategies, or strategy candidates.

Validation gates are intentionally strict:

- minimum 80 closed trades
- evaluation (training excluded) PF >= 1.20
- last 120 days positive
- last 30 percent holdout positive
- fee/slippage stress positive
- shifted/random controls beaten
- max drawdown reported

These are validation/reporting gates and shadow admission gates. Contract and
safety checks alone never permit **shadow observation**: all required research
checks, including method-correct forward validation, calendar-block Monte Carlo, random
control, timing controls, independent signal, and portfolio risk, must be
explicitly `PASS`. Missing/failed evidence produces a `SHADOW_PAUSED` audit
artifact. Observation permission is never a quality pass and never promotes a
strategy to live.

The current registered v2 financial profile explicitly pins concurrency and
aggregate stop-risk limits: multiple symbols share cash/margin/funding and
cross-wallet liquidation, with one net position per symbol. V1 remains
single-position and is never silently upgraded. Fixed rules use continuous
calendar forward evaluation, not model refit. Trained models require their
own maintained purged rolling-refit capability. Shared versus coin-specific
mechanisms are research hypotheses; neither six strategies nor a strategy in
every regime is mandatory. `tradebotu_rule_portfolio_v1` composes distinct raw
programs/directions with a common registered clock/exit/risk contract, exact
component identities/hashes and deterministic conflict priority. The basket
is a new candidate and must pass all gates; individual approvals do not
transfer. Same-symbol hedging, different component clocks/exits,
model/dynamic exits and other cadences are not implied by this support.
Registered context is an explicit v7/program-v2 extension, not an implicit v1
upgrade. Unknown historical availability is diagnostic and cannot admit shadow.

## Live Architecture

Live bot code is still present, but strategy research does not auto-promote into
live trading.

- `live_trading/live_botv2.py` — live entrypoint
- `live_trading/core/bot.py` — orchestration, sync, heartbeat, multi-symbol loop
- `live_trading/core/data_fetcher.py` — REST/WebSocket candles and market context
- `live_trading/core/order_executor.py` — market/SL/TP execution
- `live_trading/core/entry_engine.py` — pre-entry checks and order placement
- `live_trading/core/exit_engine.py` — exits, close bookkeeping, SL safety
- `live_trading/core/risk_engine.py` — sizing, drawdown, exposure, cooldown
- `live_trading/core/decision_ledger.py` — runtime decision/outcome ledger
- `live_trading/core/market_context.py` — aggTrade/depth context snapshots

## Useful Commands

```bash
python data/update_historical.py --symbol SOL --timeframe 1h --dry-run --format parquet
python analysis/backtest_data_audit.py --symbol SOL --data-only --save analysis/historical_data_trust_report.json
python analysis/strategy_factory/workbench_1h.py --symbol SOL --save analysis/reports/strategy_workbench_1h_report.json --ledger
python deploy/preflight_check.py
pwsh -File scripts/run_test_matrix.ps1 -Suite smoke
pwsh -File scripts/run_test_matrix.ps1 -Suite research
python deploy/shadow_preflight_check.py
```

Real `--live` execution is disabled by policy while
`config/pipeline_freeze.json` is active.

## Runtime Notes

- Closed-candle analysis is preferred for live/backtest parity.
- Strategy ideas are not executable strategies.
- No research lab should write `analysis/strategy_candidate.json`,
  `strategies/approved/*.json`, or `strategies/active/active.json`.
- Binance symbol normalization is shared across REST, WebSocket, leverage, and
  exposure.
- Safety-critical closes use reduce-only market orders.

## Secrets

- `.env` contains API keys.
- Never commit `.env`.
