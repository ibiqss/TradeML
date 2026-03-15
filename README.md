# TradeBOTU

Binance Futures scalping bot + strategy discovery pipeline.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env

# Discover, optimize, and validate a candidate
python ml/strategy_pipeline.py --symbol SOL --trials 200

# Promote the approved strategy into the active pointer
python scripts/promote_strategy.py --input analysis/strategy_candidate.json

# Run the live bot
python live_trading/live_botv2.py --live
```

## Strategy Lifecycle

```text
ml/strategy_pipeline.py
  -> analysis/strategy_candidate.json
  -> strategies/approved/<strategy>.json
  -> strategies/active/active.json
  -> live_trading/live_botv2.py reads the pointer
```

- Canonical active strategy path: `strategies/active/active.json`
- The pointer resolves to a real strategy file under `strategies/approved/`
- Legacy `strategies/active.json` remains only for backward-compatible tooling

## Pipeline

```text
Phase 1: ml/signal_screener.py
Phase 2: ml/combo_builder.py
Phase 3: ml/parameter_optimizer.py
Phase 4: ml/walk_forward_validator.py
```

Useful commands:

```bash
python ml/strategy_pipeline.py --symbol SOL --trials 300 --skip-to 3
python ml/parameter_optimizer.py --input strategies/active/active.json --trials 300
python ml/walk_forward_validator.py --symbol SOL
python analysis/live_vs_backtest.py --strategy strategies/active/active.json
python deploy/preflight_check.py
python -m pytest tests/ -q
```

## Live Runtime

- Entry point: `live_trading/live_botv2.py`
- Orchestrator: `live_trading/core/bot.py`
- Live strategy loader: `live_trading/strategies/indicator_combo.py`
- Active config loader: `live_trading/core/config.py`
- Market data: `live_trading/core/data_fetcher.py`
- Order safety: `live_trading/core/order_executor.py`, `live_trading/core/entry_engine.py`, `live_trading/core/exit_engine.py`

## Key Runtime Guarantees

- Active strategy resolution is pointer-aware and shared across live/tools
- Binance symbol normalization is shared across REST, WebSocket, leverage, and exposure tracking
- Exit flows use reduce-only market closes for safety-critical position reductions
- Closed-candle analysis is used for live signal/filter checks to reduce live/backtest drift

## Important Paths

```text
analysis/strategy_candidate.json
strategies/active/active.json
strategies/approved/*.json
logs/runtime/trade_history.json
logs/runtime/position_state.json
config/settings.yaml
config/risk.yaml
```

## Deploy

```bash
python deploy/preflight_check.py
python deploy/deploy.py --dry-run
python deploy/deploy.py
```

`deploy/deploy.py` uploads runtime code, `config/`, and the active strategy pointer + target.
