# TradeBOTU — Project Guide

## Mechanism-only agent lane (2026-09-07)

For the two missing LONG mechanisms, read `docs/MECHANISM_AGENT_HANDOFF.md`.
Research agents may author proposal JSON only and invoke the central
`analysis.strategy_factory.mechanism_pipeline` CLI. Do not write/edit Python,
features, backtests, gates, campaign policy or generated reports. Unsupported
mechanisms require a maintainer capability change, not a new ad-hoc lab.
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

Binance Futures uzerinde SOL/ETH/BTC odakli 1h/5m strategy research ve shadow
observation workspace.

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

- Historical data: `data/update_historical.py`, `data/historical_loader.py`,
  `data/historical_schema.py`
- Feature layer: `analysis/feature_layer.py`
- Backtest core: `analysis/optimized_backtest.py`, `analysis/scoring.py`,
  `analysis/backtest_contract.md`
- Audits/evidence: `analysis/backtest_data_audit.py`,
  `analysis/evidence_ledger.py`
- Strategy factory: `analysis/strategy_factory/`

## Strategy Factory Flow

1. Free-form notes live under `analysis/strategy_factory/ideas/`.
2. A testable idea must become a blueprint under
   `analysis/strategy_factory/blueprints/*.json`.
3. `analysis/strategy_factory/workbench_1h.py` audits complete blueprints.
4. Workbench output is research-only and must not create live configs,
   approved strategies, or strategy candidates.

Validation gates are intentionally strict:

- minimum 80 closed trades
- full sample PF >= 1.20
- last 120 days positive
- last 30 percent holdout positive
- fee/slippage stress positive
- shifted/random controls beaten
- max drawdown reported

These are validation/reporting gates and shadow admission gates. Contract and
safety checks alone never permit **shadow observation**: all required research
checks, including rolling walk-forward, calendar-block Monte Carlo, random
control, timing controls, independent signal, and portfolio risk, must be
explicitly `PASS`. Missing/failed evidence produces a `SHADOW_PAUSED` audit
artifact. Observation permission is never a quality pass and never promotes a
strategy to live.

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
