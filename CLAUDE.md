# TradeBOTU — Project Guide

## Project Overview
Binance Futures uzerinde SOL/USDT ve BTC/USDT icin 15m scalping botu.
Discovery akisi artik eski GA merkezli akis yerine Pipeline V2 etrafinda donuyor:
- signal screening
- combo building
- parameter optimization
- walk-forward validation

Gate'i gecen strateji once `analysis/strategy_candidate.json` olarak uretilir, sonra `strategies/approved/` altina alinip `strategies/active/active.json` pointer'i ile live'a verilir.

## Tech Stack
- Python 3.13, CCXT, Pandas, NumPy, LightGBM
- Telegram Bot API
- Multiprocessing / offline search tooling

## Canonical Paths
- Active strategy pointer: `strategies/active/active.json`
- Approved live strategies: `strategies/approved/*.json`
- Live bot entrypoint: `live_trading/live_botv2.py`
- Pipeline orchestrator: `ml/strategy_pipeline.py`
- Parameter optimizer: `ml/parameter_optimizer.py`
- Walk-forward validator: `ml/walk_forward_validator.py`

## Live Architecture
- `live_trading/core/bot.py` — orchestration, sync, heartbeat, multi-symbol loop
- `live_trading/core/data_fetcher.py` — REST + WebSocket candles, raw klines parity
- `live_trading/core/order_executor.py` — market / SL / TP execution, fill verification
- `live_trading/core/entry_engine.py` — pre-entry checks + order placement
- `live_trading/core/exit_engine.py` — exits, close bookkeeping, SL safety
- `live_trading/core/risk_engine.py` — sizing, drawdown, exposure, cooldown
- `live_trading/strategies/indicator_combo.py` — active combo loader + signal metadata

## Discovery Pipeline
1. `ml/strategy_pipeline.py`
2. candidate written to `analysis/strategy_candidate.json`
3. optional promotion to `strategies/approved/*.json`
4. `strategies/active/active.json` updated
5. live bot resolves pointer and trades

## Runtime Notes
- Strategy loading is pointer-aware and shared across live/tools
- Binance symbol normalization is shared across REST, WebSocket, leverage, and exposure
- Safety-critical closes use reduce-only market orders
- Closed-candle analysis is preferred for live/backtest parity

## Commands

```bash
python ml/strategy_pipeline.py --symbol SOL --trials 200
python ml/parameter_optimizer.py --input strategies/active/active.json --trials 300
python ml/walk_forward_validator.py --symbol SOL
python analysis/live_vs_backtest.py --strategy strategies/active/active.json
python deploy/preflight_check.py
python -m pytest tests/ -q
python live_trading/live_botv2.py --live
```


## Secrets
- `.env` contains API keys
- never commit `.env`
