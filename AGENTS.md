# TradeBOTU — Project Guide

## Project Overview

Binance Futures uzerinde SOL/USDT odakli 15m strategy research workspace.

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
3. `analysis/strategy_factory/workbench_15m.py` audits complete blueprints.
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
python data/update_historical.py --symbol SOL --timeframe 15m --dry-run --format parquet
python analysis/backtest_data_audit.py --symbol SOL --data-only --save analysis/historical_data_trust_report.json
python analysis/strategy_factory/workbench_15m.py --symbol SOL --save analysis/reports/strategy_workbench_15m_report.json --ledger
python deploy/preflight_check.py
python -m pytest tests/test_feature_layer.py tests/test_historical_data_storage.py tests/test_backtest_realism.py tests/test_backtest_data_audit.py tests/test_evidence_ledger.py tests/test_strategy_blueprint.py tests/test_strategy_workbench_15m.py -q -p no:cacheprovider
python live_trading/live_botv2.py --live
```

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
